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
from pathlib import Path

SOURCE = "src/areaqnh/_native.c"


def compile_kernels(root: Path) -> Path | None:
    """Build ``_native.c`` into a shared library beside it; ``None`` when it can't be."""
    source = root / SOURCE
    target = source.with_name("_kernels.so")  # not _native.so, which Python would import
    target.unlink(missing_ok=True)
    if os.environ.get("AREAQNH_NATIVE", "1") == "0" or sys.platform == "win32":
        return None
    compiler = shlex.split(os.environ.get("CC", "")) or [c for c in ("cc", "gcc", "clang") if shutil.which(c)][:1]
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
            built = compile_kernels(Path(self.root))
            if built is not None:
                build_data["artifacts"].append(str(built.relative_to(self.root)))
                build_data["pure_python"] = False
                build_data["infer_tag"] = True
