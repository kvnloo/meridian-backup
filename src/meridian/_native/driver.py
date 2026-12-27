"""Private stream-ordered device storage and kernel dispatch for embedding and placement."""

from __future__ import annotations

import contextlib
import ctypes as ct
import math
import os
import threading
import weakref

import numpy as np
from . import ffi as cu

P = ct.c_void_p
I = ct.c_int
Z = ct.c_size_t


class DeviceFull(MemoryError, RuntimeError):
    pass


def checked(status):
    code, *out = status
    if code == cu.OUT_OF_MEMORY:
        raise DeviceFull("CUDA out of memory")
    if code != cu.SUCCESS:
        raise RuntimeError(f"CUDA: {code!r}")
    return None if not out else out[0] if len(out) == 1 else tuple(out)


def abi(fn, *args):
    code = fn(*args)
    if code:
        raise RuntimeError(f"{fn.__name__} returned {code}")


def options(arch, fast):
    flags = [f"--gpu-architecture=sm_{arch}".encode()]
    if fast:
        flags.append(b"--use_fast_math")
    return flags


class Compiler:
    """Generate native code for a known compute capability before runtime allocations."""

    def __init__(self, arch, paths):
        if "nvrtc" not in paths or "nvrtc-builtins" not in paths:
            raise RuntimeError(
                f"Precompiled CUDA images are unavailable for sm_{arch} and nvidia-cuda-nvrtc is not installed"
            )
        self.arch = arch
        self.builtins = ct.CDLL(str(paths["nvrtc-builtins"]))
        self.lib = ct.CDLL(str(paths["nvrtc"]))

    def binary(self, source, fast=False):
        lib = self.lib
        program = P()
        abi(lib.nvrtcCreateProgram, ct.byref(program), source.encode(), b"math.cu", 0, None, None)
        flags = options(self.arch, fast)
        try:
            cmd = (ct.c_char_p * len(flags))(*flags)
            size = Z()
            if lib.nvrtcCompileProgram(program, len(cmd), cmd):
                abi(lib.nvrtcGetProgramLogSize, program, ct.byref(size))
                log = ct.create_string_buffer(size.value)
                abi(lib.nvrtcGetProgramLog, program, log)
                raise RuntimeError(log.value.decode(errors="replace"))
            abi(lib.nvrtcGetCUBINSize, program, ct.byref(size))
            code = np.empty(size.value, dtype=np.uint8)
            abi(lib.nvrtcGetCUBIN, program, P(code.ctypes.data))
            return code
        finally:
            abi(lib.nvrtcDestroyProgram, ct.byref(program))

    def close(self):
        # The same library may be open in another application. Release only
        # the two handles this compiler opened, not global process state.
        import _ctypes

        for lib in (self.lib, self.builtins):
            _ctypes.dlclose(lib._handle)
        self.lib = self.builtins = None


def checked_call(fn, *args):
    checked(fn(*args))


def _retire(pid, ordinal, ctx, resources):
    # This callback must not keep the Device alive. A module, pool and primary
    # stream belong to the context; host pins and allocations keep their owner
    # alive themselves until their final use (even after a thread exits).
    if os.getpid() != pid:
        return  # never operate on CUDA handles inherited across fork()
    try:
        checked(cu.cuCtxPushCurrent(ctx))
        try:
            try:
                if resources.main_stream is not None:
                    checked(cu.cuStreamSynchronize(resources.main_stream))
            finally:
                resources.close()
        finally:
            checked(cu.cuCtxPopCurrent())
    finally:
        checked(cu.cuDevicePrimaryCtxRelease(ordinal))


class Stream:
    def __init__(self, state, *, primary=False):
        self.handle = checked(cu.cuStreamCreate(cu.NON_BLOCKING))
        if primary:
            # A finalizer bound to state would root state.stream indefinitely.
            state.resources.callback(checked_call, cu.cuStreamDestroy, self.handle)
        else:
            self._end = weakref.finalize(self, state.dispose, cu.cuStreamDestroy, self.handle)

    @property
    def cuda_stream(self):
        return int(self.handle)

    def wait_event(self, event):
        checked(cu.cuStreamWaitEvent(self.handle, event.handle, 0))

    def synchronize(self):
        checked(cu.cuStreamSynchronize(self.handle))


class Event:
    def __init__(self, state):
        self.state = state
        self.handle = checked(cu.cuEventCreate(cu.DISABLE_TIMING))
        self._end = weakref.finalize(self, state.dispose, cu.cuEventDestroy, self.handle)

    def synchronize(self):
        checked(cu.cuEventSynchronize(self.handle))

    def record(self, stream):
        checked(cu.cuEventRecord(self.handle, stream.handle))


class Allocation:
    def __init__(self, state, size):
        if size < 0 or size > (1 << 63) - 1:
            raise ValueError("Invalid allocation extent")
        self.size = size
        self.ptr = 0
        self.state = state
        if size:
            stream = state.stream
            self.ptr = state.acquire(size, stream)
            self._end = weakref.finalize(self, state.free, self.ptr, size, stream)
            state.live += size
            state.peak = max(state.peak, state.live)

    def data_ptr(self):
        return self.ptr


class _Arguments:
    """CUDA reads arguments during a launch. Only the owner thread fills these slots."""

    def __init__(self, size):
        self.words = (ct.c_uint64 * size)()
        self.single = (ct.c_float * (2 * size)).from_buffer(self.words)
        self.base = ct.addressof(self.words)
        self.address = (P * size)()
        self._ptr = ct.addressof(self.address)
        for i in range(size):
            self.address[i] = self.base + i * 8
        self._dirty = []

    def pack(self, device, args):
        words = self.words
        address = self.address
        base = self.base
        dirty = self._dirty
        if dirty:
            for idx in dirty:
                address[idx] = base + idx * 8
            dirty.clear()
        for i, a in enumerate(args):
            t = type(a)
            if t is int:
                if not -2147483648 <= a < 2147483648:
                    raise OverflowError("Use an explicit 64-bit kernel parameter")
                words[i] = a
            elif t is float:
                self.single[i * 2] = a
            elif a is None:
                words[i] = 0
            elif t is Allocation:
                if a.state is not device:
                    raise ValueError("Kernel argument belongs to the host or a different device")
                words[i] = a.ptr
            elif hasattr(a, "_address"):
                if a.gpu is not device:
                    raise ValueError("Kernel argument belongs to the host or a different device")
                words[i] = a._address
            elif hasattr(a, "data_ptr"):
                if getattr(a, "gpu", device) is not device:
                    raise ValueError("Kernel argument belongs to the host or a different device")
                words[i] = a.data_ptr()
            elif isinstance(a, (float, np.floating)):
                self.single[i * 2] = a
            elif isinstance(a, (int, np.integer)):
                if not -2147483648 <= a < 2147483648:
                    raise OverflowError("Use an explicit 64-bit kernel parameter")
                words[i] = int(a)
            else:
                address[i] = ct.addressof(a)
                dirty.append(i)
        return self._ptr


class Device:
    """One explicitly owned primary-context reference and private memory pool.

    Use from one host thread with `with device:`. Keep changes to the current
    context scoped. Cross-stream consumers must explicitly enqueue both fences.
    """

    def __init__(self, index, paths):
        checked(cu.cuInit(0))
        self.index = int(index)
        self.ordinal = checked(cu.cuDeviceGet(self.index))
        self.paths = paths

        def attr(key):
            code = getattr(cu, key)
            return checked(cu.cuDeviceGetAttribute(code, self.ordinal))

        self.cc = attr("COMPUTE_CAPABILITY_MAJOR"), attr("COMPUTE_CAPABILITY_MINOR")
        self.arch = 10 * self.cc[0] + self.cc[1]
        self.sm = attr("MULTIPROCESSOR_COUNT")
        self.smem = attr("MAX_SHARED_MEMORY_PER_BLOCK")
        self.optin = attr("MAX_SHARED_MEMORY_PER_BLOCK_OPTIN")
        self.threads = attr("MAX_THREADS_PER_MULTIPROCESSOR")
        self.context = self.pool = self.stream = self.region = None
        self.live = self.peak = self.read = self.written = 0
        self.modules, self.artifacts, self.kernels = {}, {}, {}
        self.prepared = self.closed = False
        self.owner, self.pid = threading.get_ident(), os.getpid()
        self.depth = self.pins = 0
        self.planner = self.index_error = None
        self._deferred_index_error = None
        self._deferred_index_host = None
        self._has_deferred_index = False
        from .buffer import Place
        self.place = Place('cuda', self.index)
        self.returned = []
        self.layouts = {}
        self.formats = {}
        self._args = _Arguments(16)
        self._cublas = None

    def check_index_error(self):
        if not self._has_deferred_index or self.planner is not None:
            return
        flag = self._deferred_index_error
        self._has_deferred_index = False
        if flag is not None and int(flag):
            flag.zero_()
            raise IndexError("Index out of range")

    def compile(self, units):
        todo = set(units) - self.artifacts.keys() - self.modules.keys()
        if todo:
            from .kernels import installed
            self.artifacts.update(installed(self.arch, todo))
            todo.difference_update(self.artifacts)
        if todo:
            worker = Compiler(self.arch, self.paths)
            try:
                # Distinct NVRTC programs share a library, not mutable
                # compiler state. Keep at most two live programs: further
                # parallelism trades startup latency for a larger peak.
                if len(todo) == 1:
                    key = todo.pop()
                    self.artifacts[key] = worker.binary(*key)
                else:
                    from concurrent.futures import ThreadPoolExecutor

                    keys = sorted(todo, key=lambda k: (-len(k[0]), k))
                    with ThreadPoolExecutor(max_workers=2) as pool:
                        images = pool.map(lambda k: worker.binary(*k), keys)
                        self.artifacts.update(zip(keys, images))
            finally:
                worker.close()

    def _retain(self):
        ctx = checked(cu.cuDevicePrimaryCtxRetain(self.ordinal))
        resources = contextlib.ExitStack()
        resources.main_stream = None
        release = weakref.finalize(self, _retire, self.pid, self.ordinal, ctx, resources)
        self.resources = resources
        try:
            checked(cu.cuCtxPushCurrent(ctx))
            try:
                props = cu.PoolProps(
                    alloc_type=cu.ALLOCATION_PINNED, location_type=cu.LOCATION_DEVICE, device=self.index
                )
                pool = checked(cu.cuMemPoolCreate(ct.byref(props)))
                resources.callback(checked_call, cu.cuMemPoolDestroy, pool)
                stream = Stream(self, primary=True)
                resources.main_stream = stream.handle
                keep = ct.c_uint64(-1)
                checked(cu.cuMemPoolSetAttribute(pool, cu.RELEASE_THRESHOLD, ct.byref(keep)))
                from .region import Region
                region = None
                if checked(cu.cuDeviceGetAttribute(cu.VIRTUAL_ADDRESS_MANAGEMENT_SUPPORTED, self.ordinal)):
                    try:
                        region = Region(self.ordinal, stream.handle)
                    except DeviceFull:
                        # A fragmented virtual address space need not mean
                        # that the driver's ordinary pool cannot fit the job.
                        pass
                    else:
                        resources.callback(region.close)
            finally:
                checked(cu.cuCtxPopCurrent())
        except BaseException:
            release()
            raise
        self.region = region
        self.context, self.pool, self.stream, self._release = ctx, pool, stream, release

    def __enter__(self):
        if self.closed or self.owner != threading.get_ident() or self.pid != os.getpid():
            raise RuntimeError("CUDA device is closed or belongs to a different thread or process")
        if self.context is None:
            self._retain()
        checked(cu.cuCtxPushCurrent(self.context))
        self.depth += 1
        return self

    def __exit__(self, *exc):
        self.depth -= 1
        try:
            self.drain()
        finally:
            checked(cu.cuCtxPopCurrent())

    def dispose(self, fn, *args):
        if not self.closed and self.pid == os.getpid():
            checked(cu.cuCtxPushCurrent(self.context))
            try:
                checked(fn(*args))
            finally:
                checked(cu.cuCtxPopCurrent())

    def free(self, ptr, size, stream):
        if self.region is not None and self.region.owns(ptr):
            # The owning thread alone maintains the free list. A finalizer
            # on any thread can enqueue a returned address without CUDA.
            self.returned.append((ptr, size, stream))
        elif self.depth and self.owner == threading.get_ident() and stream is self.stream and self.planner is None:
            # A finalizer can run under the wrong library context. Hand this
            # address back to its owner. No new allocation until consumed.
            self.returned.append((ptr, size, stream))
        else:
            self.dispose(cu.cuMemFreeAsync, ptr, stream.handle)
        self.live -= size

    def _reclaim(self, ptr, size, stream):
        if self.region is not None and self.region.owns(ptr):
            self.region.give(ptr, size)
        else:
            checked(cu.cuMemFreeAsync(ptr, stream.handle))

    def drain(self):
        while self.returned:
            self._reclaim(*self.returned.pop())

    def acquire(self, size, stream):
        if self.returned:
            # Claim the address before inspection: a finalizer can append
            # a different one between any separate peek and pop.
            ptr, n, origin = self.returned.pop()
            if n == size and origin is stream:
                return ptr
            self._reclaim(ptr, n, origin)
            self.drain()
        if self.region is not None and stream.handle == self.region.stream:
            try:
                return self.region.take(size)
            except DeviceFull:
                self.region.trim()
        return int(checked(cu.cuMemAllocFromPoolAsync(size, self.pool, stream.handle)))

    def cublas(self):
        """Return optional lazy (lib, handle) bound to self.stream with IEEE FP32 math, or None."""
        if self._cublas is not None:
            return self._cublas or None
        from . import runtime as _rt

        path = _rt.cublas_path()
        if path is None:
            self._cublas = False
            return None
        try:
            if path.is_file():
                for lt in sorted(path.parent.glob("libcublasLt.so*")):
                    if lt.is_file():
                        ct.CDLL(str(lt), mode=ct.RTLD_GLOBAL)
                        break
            lib = ct.CDLL(str(path))
            create = lib.cublasCreate_v2
            create.argtypes, create.restype = (ct.POINTER(P),), ct.c_int
            destroy = lib.cublasDestroy_v2
            destroy.argtypes, destroy.restype = (P,), ct.c_int
            set_stream = lib.cublasSetStream_v2
            set_stream.argtypes, set_stream.restype = (P, P), ct.c_int
            set_math = lib.cublasSetMathMode
            set_math.argtypes, set_math.restype = (P, ct.c_int), ct.c_int
            sgemm = lib.cublasSgemm_v2
            sgemm.argtypes = (P, ct.c_int, ct.c_int, ct.c_int, ct.c_int, ct.c_int,
                              ct.POINTER(ct.c_float), cu.D, ct.c_int, cu.D, ct.c_int,
                              ct.POINTER(ct.c_float), cu.D, ct.c_int)
            sgemm.restype = ct.c_int
            dgemm = lib.cublasDgemm_v2
            dgemm.argtypes = (P, ct.c_int, ct.c_int, ct.c_int, ct.c_int, ct.c_int,
                              ct.POINTER(ct.c_double), cu.D, ct.c_int, cu.D, ct.c_int,
                              ct.POINTER(ct.c_double), cu.D, ct.c_int)
            dgemm.restype = ct.c_int
            h = P()
            if create(ct.byref(h)) != 0:
                self._cublas = False
                return None
            if set_stream(h, self.stream.handle) != 0 or set_math(h, 0) != 0:
                destroy(h)
                self._cublas = False
                return None
            self._cublas = (lib, h, sgemm, dgemm, destroy)
            return self._cublas
        except OSError:
            self._cublas = False
            return None

    def close(self):
        if self.closed:
            return
        if self.live or self.depth or self.pins:
            raise RuntimeError("Cannot release CUDA device with live allocations, calls or pins")
        self.closed = True
        if self.context is not None:
            if self._cublas:
                _, h, _, _, destroy = self._cublas
                checked(cu.cuCtxPushCurrent(self.context))
                try:
                    destroy(h)
                finally:
                    checked(cu.cuCtxPopCurrent())
            self._cublas = None
            self._release()
        self.fft = None
        self.kernels.clear()
        self.modules.clear()
        self.artifacts.clear()

    def trim(self):
        self.drain()
        self.stream.synchronize()
        if self.region is not None:
            self.region.trim(synced=self.stream.handle == self.region.stream)
        checked(cu.cuMemPoolTrimTo(self.pool, 0))

    def capacity(self):
        self.drain()
        return checked(cu.cuMemGetInfo())

    def reserved(self, high=False):
        self.drain()
        name = cu.RESERVED_HIGH if high else cu.RESERVED_CURRENT
        pooled = int(checked(cu.cuMemPoolGetAttribute(self.pool, name)))
        if self.region is None:
            return pooled
        # The sum of the two high-water marks is a conservative bound
        # when the secondary stream or a spill also uses the driver pool.
        return pooled + (self.region.peak if high else self.region.backed)

    def allocate(self, size):
        if self.planner is not None:
            return self.planner.allocate(int(size))
        return Allocation(self, int(size))

    def host_access(self):
        if self.planner is not None:
            self.planner.host_access()

    def upload(self, host):
        self.host_access()
        a = np.ascontiguousarray(host)
        out = self.allocate(a.nbytes)
        if a.nbytes:
            checked(cu.cuMemcpyHtoDAsync(out.ptr, a.ctypes.data, a.nbytes, self.stream.handle))
            self.stream.synchronize()
            self.read += a.nbytes
        return out

    def download(self, src, shape, dtype):
        self.host_access()
        out = np.empty(shape, dtype=dtype)
        if out.nbytes:
            if isinstance(src, Allocation) and src.size < out.nbytes:
                raise ValueError("Result exceeds source buffer")
            checked(
                cu.cuMemcpyDtoHAsync(out.ctypes.data, src.data_ptr(), out.nbytes, self.stream.handle)
            )
            self.stream.synchronize()
            self.written += out.nbytes
        return out

    @contextlib.contextmanager
    def use(self, stream):
        self.drain()
        old, self.stream = self.stream, stream
        try:
            yield stream
        finally:
            try:
                self.drain()
            finally:
                self.stream = old

    def kernel(self, source, name, fast):
        if isinstance(name, str):
            name = name.encode()
        key = source, bool(fast)
        kernel = self.kernels.get((key, name))
        if kernel is None:
            if key not in self.modules:
                self.compile([key])
                image = self.artifacts.pop(key)
                self.modules[key] = checked(cu.cuModuleLoadData(image.ctypes.data))
                self.resources.callback(checked_call, cu.cuModuleUnload, self.modules[key])
            kernel = checked(cu.cuModuleGetFunction(self.modules[key], name))
            self.kernels[key, name] = kernel
        return kernel

    recorder = None

    def clear(self, ptr, n):
        if self.recorder is not None:
            self.recorder.memory(ptr, None, n)
        checked(cu.cuMemsetD8Async(ptr, 0, n, self.stream.handle))

    def copy(self, dest, src, n):
        if self.recorder is not None:
            self.recorder.memory(dest, src, n)
        checked(cu.cuMemcpyDtoDAsync(dest, src, n, self.stream.handle))

    def launch(self, source, name, args, blocks, threads=256, fast=False, shared=0):
        if type(blocks) is int:
            gx, gy, gz = blocks, 1, 1
        else:
            n_b = len(blocks)
            gx = blocks[0]
            gy = blocks[1] if n_b > 1 else 1
            gz = blocks[2] if n_b > 2 else 1
        if type(threads) is int:
            bx, by, bz = threads, 1, 1
        else:
            n_t = len(threads)
            bx = threads[0]
            by = threads[1] if n_t > 1 else 1
            bz = threads[2] if n_t > 2 else 1
        if gx < 0 or gy < 0 or gz < 0 or not (1 <= bx * by * bz <= 1024):
            raise ValueError("Invalid CUDA grid")
        if gx == 0 or gy == 0 or gz == 0:
            return

        n_args = len(args)
        if n_args > len(self._args.words):
            self._args = _Arguments(n_args)
        ptr = self._args.pack(self, args)
        name_b = name.encode() if isinstance(name, str) else name
        kernel = self.kernels.get(((source, bool(fast)), name_b))
        if kernel is None:
            kernel = self.kernel(source, name, fast)
        if self.recorder is not None:
            self.recorder.kernel(kernel, (gx, gy, gz), (bx, by, bz), shared, args)
        raw = cu._raw_cuLaunchKernel
        if raw is not None:
            st = raw(kernel, gx, gy, gz, bx, by, bz, shared, self.stream.handle, ptr, 0)
            if st != 0:
                checked((st,))
        else:
            checked(cu.cuLaunchKernel(kernel, gx, gy, gz, bx, by, bz, shared, self.stream.handle, ptr, 0))
