"""Compile the solver's inner loops (``_kernels.c``) when the package is installed.

Without a C compiler or Python's own C headers, on Windows, or with
``AREAQNH_NATIVE=0``, the package installs without them and the solver takes
its numpy paths: the same forecasts, more slowly. Run this file to compile
them for a checkout.
"""

from __future__ import annotations

import hashlib
import os
import re
import shlex
import shutil
import subprocess
import sys
import sysconfig
from pathlib import Path

SOURCE = "src/areaqnh/_kernels.c"
NOT_BUILT = "areaqnh: C code not built, using the numpy paths"

MAC_SDK_DIRS = (
    Path("/Library/Developer/CommandLineTools/SDKs"),
    Path("/Applications/Xcode.app/Contents/Developer/Platforms/MacOSX.platform/Developer/SDKs"),
)


def compile_kernels(root: Path) -> Path | None:
    """Build the extension module beside its source; ``None`` when it can't be, or isn't wanted."""
    source = root / SOURCE
    for old in source.parent.glob("_kernels*.so"):
        old.unlink()
    compiler = _find_compiler()
    if not compiler:
        return None
    include = Path(sysconfig.get_paths()["include"])
    if not (include / "Python.h").exists():
        print(f"{NOT_BUILT} (no Python.h in {include})", file=sys.stderr)
        return None
    target = source.with_name("_kernels" + sysconfig.get_config_var("EXT_SUFFIX"))
    made = target.with_suffix(f".{os.getpid()}.tmp")
    # areaqnh.native compares the hash, so that a library left over from
    # another version of the source is not used.
    digest = hashlib.sha256(source.read_bytes()).hexdigest()
    command = [
        *compiler, "-std=c11", "-O3", "-ffp-contract=off", "-fPIC", "-shared", "-fvisibility=hidden",
        *(["-undefined", "dynamic_lookup"] if sys.platform == "darwin" else []),
        f'-DSOURCE_SHA256="{digest}"', f"-I{include}", "-o", str(made), str(source), "-lm",
    ]
    error = _build_on_mac(command) if sys.platform == "darwin" else _run(command)
    if error is not None:
        made.unlink(missing_ok=True)
        print(f"{NOT_BUILT}{_why(error)}", file=sys.stderr)
        return None
    made.replace(target)
    return target


def _find_compiler() -> list[str]:
    """The C compiler's command; empty when there is none, or the C code isn't wanted."""
    if os.environ.get("AREAQNH_NATIVE", "1") == "0" or sys.platform == "win32":
        return []
    return shlex.split(os.environ.get("CC", "")) or [c for c in ("cc", "gcc", "clang") if shutil.which(c)][:1]


def _run(command: list[str], sdk: Path | None = None) -> Exception | None:
    """What went wrong, or ``None``. ``sdk`` is the macOS SDK to build with, in place of the default."""
    env = {**os.environ, "SDKROOT": str(sdk)} if sdk else None
    try:
        subprocess.run(command, check=True, capture_output=True, text=True, timeout=300, env=env)
    except (OSError, subprocess.SubprocessError) as exc:
        return exc
    return None


def _build_on_mac(command: list[str]) -> Exception | None:
    """:func:`_run`, tried again with the older SDKs installed, newest first.

    Apple has shipped macOS SDKs that its own linker can't read: macOS 27's
    lists an architecture, arm64e.x1, that older linkers don't know. An SDK
    that ``SDKROOT`` names is left alone.
    """
    error = _run(command)
    if error is None or _named_sdk():
        return error
    for sdk in _older_sdks():
        if _run(command, sdk) is None:
            print(f"areaqnh: the default macOS SDK didn't work, so the C code is built with {sdk.name}",
                  file=sys.stderr)
            return None
    return error


def _why(error: Exception) -> str:
    """The rest of the message for a build that failed: the compiler's own words, or what to do about the SDK."""
    said = getattr(error, "stderr", None) or ""
    unread = "tapi" in said or (".tbd" in said and "unknown architecture" in said)
    if sys.platform != "darwin" or not unread:
        return f" ({error})\n{said}"
    named = _named_sdk()
    sdk = f"the macOS SDK that SDKROOT names ({named})" if named else "the installed macOS SDK"
    return (
        f": Apple's linker can't read {sdk}, which is newer than the linker.\n"
        "  To fix it, update Xcode or the Command Line Tools so that they match, or set SDKROOT to an older SDK\n"
        f"  (see {MAC_SDK_DIRS[0]}), then build again. Until then the solver works, more slowly."
    )


def _named_sdk() -> str | None:
    """The SDK ``SDKROOT`` names, or ``None`` when it is unset or only names the default one.

    Apple's own ``make`` and ``python3`` can set ``SDKROOT`` to the default
    SDK for everything they start, so that is not somebody's choice.
    """
    named = os.environ.get("SDKROOT")
    if not named or Path(named).name == "MacOSX.sdk" or named == "macosx":
        return None
    defaults = [(folder / "MacOSX.sdk").resolve() for folder in MAC_SDK_DIRS]
    return None if Path(named).resolve() in defaults else named


def _older_sdks() -> list[Path]:
    """The versioned macOS SDKs installed, newest first, without the default one and any newer."""
    found: dict[tuple[int, ...], Path] = {}
    for folder in MAC_SDK_DIRS:
        default = _sdk_version((folder / "MacOSX.sdk").resolve())
        for sdk in sorted(folder.glob("MacOSX*.sdk")):
            version = _sdk_version(sdk.resolve())  # MacOSX26.sdk is a link to MacOSX26.5.sdk
            if version and (not default or version < default):
                found.setdefault(version, sdk.resolve())
    return [found[v] for v in sorted(found, reverse=True)]


def _sdk_version(sdk: Path) -> tuple[int, ...]:
    m = re.fullmatch(r"MacOSX(\d+(?:\.\d+)*)\.sdk", sdk.name)
    return tuple(int(n) for n in m[1].split(".")) if m else ()


if __name__ == "__main__":
    built = compile_kernels(Path(__file__).resolve().parent)
    print(f"built {built}" if built else "not built")
    raise SystemExit(0 if built else 1)
else:
    from hatchling.builders.hooks.plugin.interface import BuildHookInterface

    class CustomBuildHook(BuildHookInterface):
        def initialize(self, version, build_data):
            if self.target_name != "wheel":
                return
            root = Path(self.root)
            built = compile_kernels(root)
            if built is not None:
                build_data["artifacts"].append(str(built.relative_to(root)))
                build_data["pure_python"] = False
                build_data["infer_tag"] = True
