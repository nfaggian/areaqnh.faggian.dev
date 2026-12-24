"""Build configuration for the optional C99 + OpenMP extension ``areaqnh._fast``."""

from __future__ import annotations

import os
import subprocess
import sys
import tempfile

from setuptools import Extension, setup

try:
    from setuptools.command.editable_wheel import editable_wheel as _EditableWheel
except ImportError:  # pragma: no cover - older setuptools
    _EditableWheel = None


def _supports_flag(cc: str, flag: str) -> bool:
    """Return True if the C compiler accepts ``flag`` for a trivial link."""
    if sys.platform == "win32":
        return False
    with tempfile.TemporaryDirectory() as tmp:
        src = os.path.join(tmp, "probe.c")
        out = os.path.join(tmp, "probe")
        with open(src, "w", encoding="utf-8") as fh:
            fh.write("int main(void) { return 0; }\n")
        try:
            res = subprocess.run(
                [cc, flag, src, "-o", out],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                check=False,
            )
            return res.returncode == 0
        except OSError:
            return False


cmdclass: dict = {}
if _EditableWheel is not None:

    class _EditableWheelInplace(_EditableWheel):
        """Also place the compiled extension inside ``src/areaqnh/``.

        Tools that prepend ``src/`` to ``sys.path`` (such as pytest with
        ``pythonpath = ["src", "tests"]`` or ``python tests/hardcases/run.py``)
        bypass the PEP 660 editable finder and import directly from ``src/``.
        Running ``build_ext --inplace`` ensures ``areaqnh._fast`` is always
        found there as well.
        """

        def run(self) -> None:
            super().run()
            self.reinitialize_command("build_ext", inplace=True)
            self.run_command("build_ext")

    cmdclass["editable_wheel"] = _EditableWheelInplace


extra_compile_args: list[str] = []
extra_link_args: list[str] = []

if sys.platform == "win32":
    extra_compile_args = ["/O2"]
else:
    cc = os.environ.get("CC", "cc")
    extra_compile_args = ["-O3", "-std=c99"]
    if _supports_flag(cc, "-fopenmp"):
        extra_compile_args.append("-fopenmp")
        extra_link_args.append("-fopenmp")

setup(
    cmdclass=cmdclass,
    ext_modules=[
        Extension(
            "areaqnh._fast",
            sources=["src/areaqnh/_fast.c"],
            extra_compile_args=extra_compile_args,
            extra_link_args=extra_link_args,
            optional=True,
        )
    ],
)
