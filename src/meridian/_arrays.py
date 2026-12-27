"""One array implementation for a public operation, on the host or a CUDA stream.

Both devices store a finished map as views of NumPy arrays. Only a private
operator called directly with another library's tensors uses its namespace;
public operations never import it, nor change behaviour when it is installed.
"""
from __future__ import annotations

import contextlib
import contextvars
import functools
import sys
import threading
import weakref


_active = contextvars.ContextVar("array_scope", default=None)
_HOST = object()


def native():
    """True inside a native CUDA execution scope (CUDA kernels can launch)."""
    scope = _active.get()
    return scope is not None and scope is not _HOST


def _namespace():
    scope = _active.get()
    if scope is None:
        # Private tensor-in, tensor-out primitives predate the estimator.
        # Do not import a framework to check for such a caller.
        caller = sys.modules.get("torch")
        if caller is not None:
            return caller
    elif scope is not _HOST:
        return scope
    from ._native import api
    return api


def __getattr__(name):
    if name.startswith("__"):
        raise AttributeError(name)
    return getattr(_namespace(), name)


@contextlib.contextmanager
def no_grad():
    caller = sys.modules.get("torch") if _active.get() is None else None
    if caller is None:
        yield
    else:
        with caller.no_grad():
            yield


def cached(cache):
    if native():
        return _active.get().state().scratch.setdefault(id(cache), {})
    return cache


def randperm_prefix(n, limit, generator):
    module = _namespace()
    if module is sys.modules.get("torch"):
        return module.randperm(n, generator=generator)[:limit]
    return module.randperm(n, generator=generator, prefix=min(limit, n))


SEARCH_WIDTH = 256  # one column per thread of the all-row search block


def _eligible(model):
    return (
        sys.platform == "linux"
        and str(model.device_str).split(":")[0] in ("auto", "cuda")
    )


def _device(model):
    if not _eligible(model):
        return None
    from ._native.runtime import device
    dev = device(model.device_str)
    # The fused byte screen uses Ampere asynchronous copies and signed
    # byte matrix products. Other machines use host arrays.
    if dev is None or dev.cc[0] < 8:
        return None
    if "nvrtc" not in dev.paths:
        from ._native.kernels import complete
        if not complete(dev.arch):
            return None
    return dev


class HostQuery(Exception):
    """The planner chose a host operation while running on the GPU."""


def require_backend(device):
    if native() and device.type == "cpu":
        raise HostQuery


# A model has one reference cache. Lease it per operation, independently of
# other models, without making locks part of fitted state or a checkpoint.
_leases = weakref.WeakValueDictionary()
_guard = threading.Lock()


def _lease(model):
    with _guard:
        key = id(model)
        lock = _leases.get(key)
        if lock is None:
            lock = _leases[key] = threading.RLock()
        return lock


def _map(item, convert):
    if isinstance(item, dict):
        return {key: _map(value, convert) for key, value in item.items()}
    if isinstance(item, (list, tuple)):
        return type(item)(_map(value, convert) for value in item)
    return convert(item)


def migrate(state):
    """An older pickle may have deserialised tensors; borrow their host buffers."""
    caller = sys.modules.get("torch")
    if caller is None:
        return state
    from ._native.linear import Matrix

    def host(item):
        if isinstance(item, caller.Tensor):
            return Matrix.host(item.detach().cpu().numpy())
        return item

    return _map(state, host)


def on_host(method):
    @functools.wraps(method)
    def call(*args, **kw):
        token = _active.set(_HOST)
        try:
            return method(*args, **kw)
        finally:
            _active.reset(token)

    return call


def entry(method):
    fit = method.__name__ in {"fit", "fit_meridian_megascale", "_fit_reference"}
    append = method.__name__ == "partial_fit"

    @on_host
    def host(self, args, kwargs):
        # A CPU reader shares the original fitted host storage. The cache,
        # not the checkpoint, is the only state specific to the last device.
        if self.__dict__.get("_dev_cache") is not None and "owner" in self._dev_cache:
            self._dev_cache = None
        spec = self.device_str
        if str(spec).split(":")[0] == "cuda":
            self.device_str = "cpu"
        try:
            result = method(self, *args, **kwargs)
            if fit:
                self._native_fit = False
            return result
        finally:
            self.device_str = spec

    @functools.wraps(method)
    def call(self, *args, **kwargs):
        if _active.get() is not None:
            return method(self, *args, **kwargs)
        with _lease(self):
            dev = _device(self)
            if dev is None:
                if str(self.device_str).split(":")[0] == "cuda":
                    import warnings
                    warnings.warn(
                        'No supported NVIDIA device or CUDA libraries; using the CPU. '
                        'For Linux on Ampere or later install "meridian-embed[cuda]".',
                        RuntimeWarning, stacklevel=2,
                    )
                return host(self, args, kwargs)
            from ._native import api, runtime

            # Restart appending from the original state, never from a prefix
            # already containing some of the incoming rows.
            previous = vars(self).copy() if append else None
            token = _active.set(api)
            cache = getattr(self, "_dev_cache", None)
            if fit or (cache is not None and cache.get("owner") is not dev):
                self._dev_cache = None
            try:
                with runtime.execute(dev):
                    result = method(self, *args, **kwargs)
                    if fit:
                        self._native_fit = True
                    elif getattr(self, "_dev_cache", None) is not None:
                        self._dev_cache["owner"] = dev
                    return result
            except HostQuery:
                if previous is not None:
                    vars(self).clear()
                    vars(self).update(previous)
            finally:
                _active.reset(token)
            return host(self, args, kwargs)

    return call


def allocation_error(error):
    if native() and isinstance(error, _active.get().cuda.OutOfMemoryError):
        return True
    module = sys.modules.get("torch")
    return module is not None and isinstance(error, module.cuda.OutOfMemoryError)


def run_starts(x):
    """Last nonzero position in a vector of run boundaries."""
    if _active.get() is None and _namespace() is sys.modules.get("torch"):
        return _namespace().cummax(x, dim=0).values
    if x.ndim != 1 or x.dtype != _namespace().int64:
        raise TypeError("Expected an int64 vector of run offsets")
    if not x.is_cuda:
        import numpy as np
        return x.host(np.maximum.accumulate(x.buffer))
    from ._native.order import prefix_inplace
    y = x.clone()
    prefix_inplace(x.gpu, y, x.dtype, 1, len(x), starts=True)
    return y


def legacy_caller(method):
    """Expose a tensor view only to an extension requesting a tensor device."""
    run = entry(method)

    @functools.wraps(method)
    def call(self, *args, **kw):
        caller = sys.modules.get("torch")
        if (_active.get() is None and caller is not None and method.__name__ == "_get_dev_state"
                and isinstance(args[0] if args else kw.get("dev"), caller.device)):
            from copy import copy
            from ._native.buffer import View

            def share(item):
                return caller.from_numpy(item.numpy()) if isinstance(item, View) else item

            with _lease(self):
                reader = copy(self)
                reader.__dict__.update(_map(vars(self) | {"_dev_cache": None}, share))
                return method(reader, *args, **kw)
        return run(self, *args, **kw)

    return call


def array_helper(function):
    """Accept NumPy arrays at the standalone geometry and diagnostic boundary.

    Calls from an estimator have a device scope already. A direct caller
    with NumPy arrays gets NumPy back, even if a tensor package was loaded.
    """
    @functools.wraps(function)
    def call(*args, **kwargs):
        if _active.get() is not None:
            return function(*args, **kwargs)
        import numpy as np
        if not any(isinstance(value, np.ndarray) for value in (*args, *kwargs.values())):
            return function(*args, **kwargs)
        from ._native.linear import Matrix

        def wrap(value):
            return Matrix.host(value) if isinstance(value, np.ndarray) else value

        def unwrap(value):
            return value.numpy() if isinstance(value, Matrix) else value

        token = _active.set(_HOST)
        try:
            result = function(*_map(args, wrap), **_map(kwargs, wrap))
            return _map(result, unwrap)
        finally:
            _active.reset(token)

    return call
