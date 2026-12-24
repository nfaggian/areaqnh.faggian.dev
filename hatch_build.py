"""Compile the solver's small C kernels when the package is installed.

They only make the solver faster: with no C compiler (or if compiling
fails) the package installs without them and the solver takes its plain
Python paths, which give the same forecasts. Set ``AREAQNH_NATIVE=0`` to
leave them out on purpose.
"""

from __future__ import annotations

import hashlib
import os
import shlex
import shutil
import subprocess
import sys
import sysconfig
from pathlib import Path

SOURCE = "src/areaqnh/_native.c"
FAST_SOURCE = "src/areaqnh/_fast.c"


def _find_compiler() -> list[str]:
    return shlex.split(os.environ.get("CC", "")) or [c for c in ("cc", "gcc", "clang") if shutil.which(c)][:1]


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
    try:
        subprocess.run(command, check=True, capture_output=True, text=True, timeout=300)
        made.replace(target)
    except (OSError, subprocess.SubprocessError) as exc:
        print(f"areaqnh: C kernels not built, using the plain Python paths ({exc})", file=sys.stderr)
        print(getattr(exc, "stderr", "") or "", file=sys.stderr)
        made.unlink(missing_ok=True)
        return None
    return target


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
    last_exc = None
    for command in attempts:
        try:
            subprocess.run(command, check=True, capture_output=True, text=True, timeout=300)
            made.replace(target)
            return target
        except (OSError, subprocess.SubprocessError) as exc:
            last_exc = exc
            made.unlink(missing_ok=True)
    if last_exc is not None:
        print(f"areaqnh: _fast C extension not built, using fallback ({last_exc})", file=sys.stderr)
        print(getattr(last_exc, "stderr", "") or "", file=sys.stderr)
    return None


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
