"""The C kernels of ``_native.c``, when they were compiled (see ``hatch_build.py``).

:data:`lib` is ``None`` when there is no compiled library, when it was built
from another version of the source, or with ``AREAQNH_NATIVE=0``. Callers
then take their plain Python path, which gives the same forecast.
"""

from __future__ import annotations

import ctypes
import hashlib
import os
from pathlib import Path

_P, _D, _I = ctypes.c_void_p, ctypes.c_double, ctypes.c_int


def _load():
    source = Path(__file__).with_suffix(".c")
    library = source.with_name("_kernels.so")
    if os.environ.get("AREAQNH_NATIVE", "1") == "0" or not library.exists() or not source.exists():
        return None
    try:
        found = ctypes.CDLL(str(library))
        built_from = ctypes.c_char_p.in_dll(found, "source_sha256").value
    except (OSError, ValueError):
        return None
    if built_from != hashlib.sha256(source.read_bytes()).hexdigest().encode():
        return None
    found.slab_stats.argtypes = [_P] * 5 + [ctypes.c_int64, _D, _D, _D, _I, _I] + [_P] * 4
    found.slab_stats.restype = None
    found.strip_table.argtypes = [_I, _I] + [_P] * 6 + [_D, _P, _I, _D, _D, _D, _I, _I, _P, _P, _P]
    found.point_test.argtypes = [_P, _I] + [_P] * 5 + [_D, _P, _P]
    return found


lib = _load()


def address(a):
    """Where a contiguous array's data starts (``None`` for ``None``)."""
    return None if a is None else a.ctypes.data
