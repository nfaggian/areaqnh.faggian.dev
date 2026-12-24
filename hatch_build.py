"""Compile the solver's small C kernels when the package is installed.

They only make the solver faster: with no C compiler (or if compiling
fails) the package installs without them and the solver takes its plain
Python paths, which give the same forecasts. Set ``AREAQNH_NATIVE=0`` to
leave them out on purpose.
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

SOURCE = "src/areaqnh/_native.c"
FAST_SOURCE = "src/areaqnh/_fast.c"

MAC_SDK_DIRS = (
    Path("/Library/Developer/CommandLineTools/SDKs"),
    Path("/Applications/Xcode.app/Contents/Developer/Platforms/MacOSX.platform/Developer/SDKs"),
)
_works: dict[str, Path] = {}  # the older macOS SDK that linked, kept for the second library


def _find_compiler() -> list[str]:
    return shlex.split(os.environ.get("CC", "")) or [c for c in ("cc", "gcc", "clang") if shutil.which(c)][:1]


def _named_mac_sdk() -> str | None:
    """The SDK ``SDKROOT`` names, or ``None`` when it is unset or only names the default one.

    Apple's own ``make`` and ``python3`` can set ``SDKROOT`` to the default
    SDK for everything they start, so that is not somebody's choice.
    """
    named = os.environ.get("SDKROOT")
    if not named or Path(named).name == "MacOSX.sdk" or named == "macosx":
        return None
    defaults = [(folder / "MacOSX.sdk").resolve() for folder in MAC_SDK_DIRS]
    return None if Path(named).resolve() in defaults else named


def _older_mac_sdks() -> list[Path]:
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


def _sdk_unreadable(exc: Exception) -> bool:
    """True when the linker could not read the macOS SDK, which is newer than it knows."""
    said = getattr(exc, "stderr", "") or ""
    return "tapi" in said or (".tbd" in said and "unknown architecture" in said)


def _run(commands: list[list[str]], made: Path, target: Path, sdk: Path | None = None) -> Exception | None:
    """Build ``target`` with the first of ``commands`` that works; the last one's error when none does."""
    env = {} if sdk is None else {"env": {**os.environ, "SDKROOT": str(sdk)}}
    error = None
    for command in commands:
        try:
            subprocess.run(command, check=True, capture_output=True, text=True, timeout=300, **env)
            made.replace(target)
            return None
        except (OSError, subprocess.SubprocessError) as exc:
            error = exc
            made.unlink(missing_ok=True)
    return error


def _compile(commands: list[list[str]], made: Path, target: Path, failed: str) -> Path | None:
    """Build ``target`` with the first of ``commands`` that works; say ``failed`` and why when none does.

    Apple has shipped macOS SDKs that its own linker can't read (macOS 27's
    lists an architecture, arm64e.x1, that older linkers don't know). So on
    a Mac a build that fails is tried again with the older SDKs installed,
    newest first, unless ``SDKROOT`` already names one.
    """
    mac = sys.platform == "darwin"
    named = _named_mac_sdk() if mac else None
    retry = mac and not named
    error = _run(commands, made, target, _works.get("sdk") if retry else None)
    if error is None:
        return target
    if retry:
        for sdk in _older_mac_sdks():
            if _run(commands, made, target, sdk) is None:
                _works["sdk"] = sdk
                print(f"areaqnh: the default macOS SDK didn't work, so the C code is built with {sdk.name}",
                      file=sys.stderr)
                return target
    if mac and _sdk_unreadable(error):
        print(
            f"{failed}: Apple's linker can't read "
            + (f"the macOS SDK that SDKROOT names ({named})" if named else "the installed macOS SDK")
            + ", which is newer than the linker.\n"
            "  To fix it, update Xcode or the Command Line Tools so that they match, or set SDKROOT to an older SDK\n"
            f"  (see {MAC_SDK_DIRS[0]}), then build again. Until then the solver works, more slowly.",
            file=sys.stderr,
        )
        return None
    print(f"{failed} ({error})", file=sys.stderr)
    print(getattr(error, "stderr", "") or "", file=sys.stderr)
    return None


def compile_kernels(root: Path) -> Path | None:
    """Build ``_native.c`` into a shared library beside it; ``None`` when it can't be."""
    source = root / SOURCE
    target = source.with_name("_kernels.so")  # not _native.so, which Python would import
    target.unlink(missing_ok=True)
    if os.environ.get("AREAQNH_NATIVE", "1") == "0" or sys.platform == "win32":
        return None
    compiler = _find_compiler()
    if not compiler:
        return None
    # The library carries the hash of its source, so that one left over from
    # an older checkout is not used (see areaqnh._native).
    digest = hashlib.sha256(source.read_bytes()).hexdigest()
    made = target.with_suffix(f".{os.getpid()}.tmp")
    command = [
        *compiler, "-std=c11", "-O3", "-ffp-contract=off", "-fPIC", "-shared", "-fvisibility=hidden",
        f'-DSOURCE_SHA256="{digest}"', "-o", str(made), str(source), "-lm",
    ]
    return _compile([command], made, target, "areaqnh: C kernels not built, using the plain Python paths")


def compile_fast(root: Path) -> Path | None:
    """Build ``_fast.c`` into a Python C extension beside it; ``None`` when it can't be."""
    source = root / FAST_SOURCE
    if not source.exists():
        return None
    ext_suffix = sysconfig.get_config_var("EXT_SUFFIX") or ".so"
    target = source.with_name(f"_fast{ext_suffix}")
    for old in source.parent.glob("_fast*.so"):
        old.unlink(missing_ok=True)
    if os.environ.get("AREAQNH_NATIVE", "1") == "0" or sys.platform == "win32":
        return None
    compiler = _find_compiler()
    if not compiler:
        return None
    inc = sysconfig.get_paths().get("include")
    if not inc or not (Path(inc) / "Python.h").exists():
        return None
    made = target.with_suffix(f".{os.getpid()}.tmp")
    base = [
        *compiler, "-std=c99", "-O3", "-ffp-contract=off", "-fPIC", "-shared",
        f"-I{inc}", "-Wno-unused-parameter",
    ]
    if sys.platform == "darwin":
        base += ["-undefined", "dynamic_lookup"]
    attempts = [
        [*base, "-fopenmp", "-o", str(made), str(source), "-lm"],
        [*base, "-o", str(made), str(source), "-lm"],
    ]
    return _compile(attempts, made, target, "areaqnh: _fast C extension not built, using fallback")


if __name__ == "__main__":
    root = Path(__file__).resolve().parent
    built = compile_kernels(root)
    built_fast = compile_fast(root)
    print(f"built {built}" if built else "not built")
    print(f"built {built_fast}" if built_fast else "fast not built")
    raise SystemExit(0 if built else 1)
else:
    from hatchling.builders.hooks.plugin.interface import BuildHookInterface

    class CustomBuildHook(BuildHookInterface):
        def initialize(self, version, build_data):
            if self.target_name != "wheel":
                return
            root = Path(self.root)
            for built in (compile_kernels(root), compile_fast(root)):
                if built is not None:
                    build_data["artifacts"].append(str(built.relative_to(root)))
                    build_data["pure_python"] = False
                    build_data["infer_tag"] = True
