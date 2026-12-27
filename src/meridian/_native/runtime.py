"""Own a stream and a memory pool for the current CPU thread and GPU.

Only NVIDIA distributions in this installation are considered. Use the
same public device number as the driver, push/pop the primary context,
and do not alter the user's stream, pool or matmul settings.
"""

from __future__ import annotations

import contextlib
import functools
from importlib.metadata import PackageNotFoundError, distribution
import os
import pathlib
import shutil
import tempfile
import threading

from .driver import Device, cu, checked
from .buffer import using


def _dist_lib(pkg_prefix, lib_prefix):
    for suffix in ("", "-cu12", "-cu13"):
        try:
            dist = distribution(pkg_prefix + suffix)
        except PackageNotFoundError:
            continue
        matches = [
            dist.locate_file(f) for f in dist.files or () if f.name.startswith("lib" + lib_prefix + ".so.")
        ]
        if len(matches) == 1 and matches[0].is_file():
            return matches[0]
    return None


def _system_cufft():
    import ctypes
    import ctypes.util

    dirs = []
    for raw in os.environ.get("LD_LIBRARY_PATH", "").split(os.pathsep):
        if raw:
            dirs.append(raw)
    conda_prefix = os.environ.get("CONDA_PREFIX")
    if conda_prefix:
        dirs.append(os.path.join(conda_prefix, "lib"))
    dirs.extend(("/usr/local/cuda/lib64", "/usr/lib/x86_64-linux-gnu", "/usr/lib64"))
    for base in dirs:
        d = pathlib.Path(base)
        if not d.is_dir():
            continue
        for pat in ("libcufft.so.*", "libcufft.so"):
            hits = sorted(h for h in d.glob(pat) if h.is_file())
            if hits:
                return hits[0]
    found = ctypes.util.find_library("cufft")
    if found:
        p = pathlib.Path(found)
        if p.is_file():
            return p
        try:
            ctypes.CDLL(found)
            return pathlib.Path(found)
        except OSError:
            return None
    return None


@functools.lru_cache(None)
def libraries():
    cufft = _dist_lib("nvidia-cufft", "cufft") or _system_cufft()
    if cufft is None:
        return None
    out = {"cufft": cufft}
    for suffix in ("", "-cu12", "-cu13"):
        try:
            compiler = distribution("nvidia-cuda-nvrtc" + suffix)
        except PackageNotFoundError:
            continue
        found = {}
        for lib in ("nvrtc-builtins", "nvrtc"):
            matches = [
                compiler.locate_file(f) for f in compiler.files or () if f.name.startswith("lib" + lib + ".so.")
            ]
            if len(matches) != 1 or not matches[0].is_file():
                break
            found[lib] = matches[0]
        else:
            out.update(found)
            break
    return out


def _system_lib(base_name, patterns):
    import ctypes
    import ctypes.util

    dirs = []
    for raw in os.environ.get("LD_LIBRARY_PATH", "").split(os.pathsep):
        if raw:
            dirs.append(raw)
    conda_prefix = os.environ.get("CONDA_PREFIX")
    if conda_prefix:
        dirs.append(os.path.join(conda_prefix, "lib"))
    dirs.extend(("/usr/local/cuda/lib64", "/usr/lib/x86_64-linux-gnu", "/usr/lib64"))
    for base in dirs:
        d = pathlib.Path(base)
        if not d.is_dir():
            continue
        for pat in patterns:
            hits = sorted(h for h in d.glob(pat) if h.is_file())
            if hits:
                return hits[0]
    found = ctypes.util.find_library(base_name)
    if found:
        p = pathlib.Path(found)
        if p.is_file():
            return p
        return pathlib.Path(found)
    return None


@functools.lru_cache(maxsize=1)
def cublas_path():
    """Locate optional libcublas without importing PyTorch or initializing a context."""
    hit = _dist_lib("nvidia-cublas", "cublas")
    if hit is not None:
        return hit
    return _system_lib("cublas", ("libcublas.so.*", "libcublas.so"))


def has_cublas() -> bool:
    return cublas_path() is not None


def _load_fft(path):
    """Map cuFFT from a private regular file, not an inflated container layer.

    On some remote/compressed image filesystems a single dlopen faults the
    *entire* image into RAM. A bounded transfer to a local inode permits
    normal demand paging. No persistent cache, no process-global search path.
    """
    import ctypes

    if not path.is_file():
        return ctypes.CDLL(str(path))
    try:
        with tempfile.TemporaryDirectory() as directory:
            copy = pathlib.Path(directory) / path.name
            if path.stat().st_dev == copy.parent.stat().st_dev:
                return ctypes.CDLL(str(path))
            with open(path, "rb") as source, open(copy, "xb") as output:
                shutil.copyfileobj(source, output, 1 << 20)
            return ctypes.CDLL(str(copy))
    except OSError:
        # Lack of a local filesystem is not a reason to skip the fit.
        return ctypes.CDLL(str(path))


_extensions = {}
_extensions_lock = threading.Lock()


def local_fft(path):
    # A unique inode for each new thread would map the same library again.
    with _extensions_lock:
        if path not in _extensions:
            _extensions[path] = _load_fft(path)
        return _extensions[path]


_devices = threading.local()
_driver_pid = None


def device(spec):
    paths = libraries()
    if paths is None or cu.lib is None:
        return None
    global _driver_pid
    if _driver_pid is not None and _driver_pid != os.getpid():
        raise RuntimeError("Use a spawned process, not fork(), after initializing CUDA")
    (status,) = cu.cuInit(0)
    if status != cu.SUCCESS:
        return None
    _driver_pid = os.getpid()
    if not checked(cu.cuDeviceGetCount()):
        return None
    _, sep, number = str(spec).partition(":")
    if sep:
        index = int(number)
    else:
        current = checked(cu.cuCtxGetCurrent())
        index = int(checked(cu.cuCtxGetDevice())) if int(current) else 0
    if getattr(_devices, "pid", None) != os.getpid():
        _devices.pool = {}
        _devices.pid = os.getpid()
    dev = _devices.pool.get(index)
    if dev is None or dev.closed:
        dev = Device(index, paths)
        _devices.pool[index] = dev
    return dev


_images = {}
_compile_lock = threading.Lock()


def prepare(dev):
    """Share only immutable, context-free cubins, never CUDA handles.

    A new thread can have a new context after another thread has used FFT.
    Recompiling there would hold both libraries' working sets at once.
    """
    if dev.prepared:
        return
    from .kernels import startup_units

    with _compile_lock:
        images = _images.get(dev.arch)
        if images is None:
            required = set(startup_units())
            dev.compile(required)
            images = {key: dev.artifacts[key] for key in required if key in dev.artifacts}
            if len(images) == len(required):
                for binary in images.values():
                    binary.flags.writeable = False
                _images[dev.arch] = images
        else:
            dev.artifacts.update((key, val) for key, val in images.items() if key not in dev.modules)
    dev.prepared = True


@contextlib.contextmanager
def execute(dev):
    prepare(dev)
    with dev, using(dev):
        import numpy as _np
        from . import api as _api

        prev_flag = dev._deferred_index_error
        prev_has = dev._has_deferred_index
        own_host = dev._deferred_index_host is None
        if own_host:
            dev._deferred_index_host = _np.zeros((), dtype=_np.int32)
        dev._deferred_index_error = _api.zeros((), dtype=_api.int32, device=dev.place)
        dev._has_deferred_index = False
        ok = False
        try:
            dev.scratch = {}
            yield
            ok = True
        finally:
            try:
                if ok:
                    dev.check_index_error()
            finally:
                dev._deferred_index_error = prev_flag
                dev._has_deferred_index = prev_has
                if own_host:
                    dev._deferred_index_host = None
                if prev_flag is None:
                    dev.scratch.clear()
                    dev.layouts.clear()
                    dev.formats.clear()
                    dev.trim()
