"""Optional ahead-of-time host arithmetic. No device or statistical policy."""
from __future__ import annotations

import os
import sys

import numpy as np

if "GOMP_SPINCOUNT" not in os.environ and "OMP_WAIT_POLICY" not in os.environ:
    os.environ["GOMP_SPINCOUNT"] = "0"

try:
    from . import _accelerator
except ImportError:
    _accelerator = None


def available():
    return _accelerator is not None


def workers():
    # If Numba owns an active thread pool, honour its per-caller mask.
    pool = sys.modules.get("numba")
    if pool is not None and hasattr(pool, "get_num_threads"):
        return pool.get_num_threads()
    for name in ("NUMBA_NUM_THREADS", "OMP_NUM_THREADS"):
        value = os.environ.get(name, "").split(",")[0].strip()
        if value.isdecimal() and int(value) > 0:
            return int(value)
    return len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else os.cpu_count() or 1


def invoke(name, arrays, scalars=(), threads=None):
    if not available():
        return False
    return _accelerator.run(name, tuple(arrays), tuple(scalars), threads if threads is not None else workers())


def run(name, tensors, scalars):
    if not available():
        return False
    arrays = tuple(t.numpy() if t is not None else None for t in tensors)
    numbers = tuple(getattr(s, "value", s) for s in scalars)
    return invoke(name.decode() if isinstance(name, bytes) else name, arrays, numbers)
