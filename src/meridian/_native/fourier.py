"""Real transforms of a single solver plane, or an explicit batch of planes.

The tensor implementation transforms a plain matrix along rows, then
columns, leaving columns contiguous. An ordinary 2D plan on the same
matrix is mathematically equivalent but rounds in a different order. Match
both that operation sequence and the layout consumed by the field kernels.
"""
from __future__ import annotations

import ctypes as ct
import math
import weakref

import numpy as np

from .driver import DeviceFull, I, P, Z
from .products import _MATH


# CUDA data and direction codes from library_types.h and cufft.h.
_REAL, _COMPLEX = 0, 4
_FORWARD, _INVERSE = -1, 1
_Long = ct.c_longlong


def _invoke(fn, *args):
    status = fn(*args)
    if status == 2:  # CUFFT_ALLOC_FAILED
        raise DeviceFull(f"{fn.__name__} could not allocate FFT storage")
    if status:
        raise RuntimeError(f"{fn.__name__} returned {status}")


class RealFFT:
    def __init__(self, dev):
        from .runtime import local_fft

        self.state = weakref.proxy(dev)
        self.lib = local_fft(dev.paths["cufft"])
        self.plans = {}
        dev.resources.callback(self._destroy, self.lib, self.plans)

    @staticmethod
    def _destroy(lib, plans):
        while plans:
            _, (plan, _) = plans.popitem()
            _invoke(lib.cufftDestroy, plan)

    def _plan(self, shape, batch, src, dst, stride):
        key = shape, batch, src, dst, stride
        if key in self.plans:
            return self.plans[key]
        plan = I()
        _invoke(self.lib.cufftCreate, ct.byref(plan))
        try:
            size = Z()
            dims = (_Long * len(shape))(*shape)
            # A half spectrum has length floor(n/2)+1. Strided input
            # columns start one element apart. Output is always packed.
            width, half = shape[-1], shape[-1] // 2 + 1
            inp = 1 if stride > 1 else half if dst == _REAL else width
            out = half if src == _REAL else width
            embed = dims if len(shape) == 1 else None
            _invoke(self.lib.cufftSetAutoAllocation, plan, 0)
            _invoke(
                self.lib.cufftXtMakePlanMany, plan, len(shape), dims,
                embed, _Long(stride), _Long(inp), src,
                embed, _Long(1), _Long(out), dst,
                _Long(batch), ct.byref(size), _COMPLEX,
            )
            self.plans[key] = plan, size.value
        except BaseException:
            _invoke(self.lib.cufftDestroy, plan)
            raise
        return self.plans[key]

    def _apply(self, x, y, shape, batch, src, dst, stride=1, *, inverse=False):
        plan, need = self._plan(shape, batch, src, dst, stride)
        dev = self.state
        work = dev.allocate(need)

        def call(fn, addresses, *extra):
            if dev.recorder is not None:
                dev.recorder.vendor(_invoke, fn, plan, addresses, extra)
            _invoke(fn, plan, *map(P, addresses), *extra)

        call(self.lib.cufftSetStream, (), P(dev.stream.handle))
        call(self.lib.cufftSetWorkArea, (work.ptr,))
        if src == _REAL:
            call(self.lib.cufftExecR2C, (x, y))
        elif dst == _REAL:
            call(self.lib.cufftExecC2R, (x, y))
        else:
            call(self.lib.cufftExecC2C, (x, y), _INVERSE if inverse else _FORWARD)

    def volume(self, a, shape, *, inverse):
        """One contiguous 3-D real field and its half spectrum on this stream."""
        dev = self.state
        rows, cols, depth = shape
        if min(shape) < 1:
            raise ValueError("Invalid FFT dimensions")
        spec = (rows, cols, depth // 2 + 1)
        if a.shape != (spec if inverse else shape) or a.dtype != (np.complex64 if inverse else np.float32):
            raise ValueError("Incompatible 3-D FFT input")
        out_shape = shape if inverse else spec
        count = math.prod(out_shape)
        out = dev.allocate(count * (4 if inverse else 8))
        x = a.contiguous()
        if inverse or x.data_ptr() % 8:
            # Out-of-place C2R can modify the spectrum. The source may
            # still be needed by another field on this stream.
            x = x.clone()
        pair = (_COMPLEX, _REAL) if inverse else (_REAL, _COMPLEX)
        self._apply(x.data_ptr(), out.ptr, shape, 1, *pair)
        if inverse:
            dev.launch(_MATH, "normalise", (out, _Long(count), 1.0 / count), (count + 255) // 256)
        return a.wrap(out, out_shape, np.float32 if inverse else np.complex64)

    def execute(self, a, rows, cols, *, inverse):
        dev = self.state
        batch = math.prod(a.shape[:-2])
        if min(rows, cols, batch) < 1:
            raise ValueError("Invalid 2D FFT dimensions")
        half = cols // 2 + 1
        size = batch * rows * cols
        spectrum = batch * rows * half * 8
        out = dev.allocate(4 * size if inverse else spectrum)
        strides = None
        # A bare CUDA matrix has the two-axis layout. With leading batch
        # axes the tensor library executes a single batched 2-D plan.
        if a.ndim == 2:
            tmp = dev.allocate(spectrum)
            if inverse:
                x = a.T.contiguous()
                self._apply(x.data_ptr(), tmp.ptr, (rows,), half, _COMPLEX, _COMPLEX, inverse=True)
                self._apply(tmp.ptr, out.ptr, (cols,), rows, _COMPLEX, _REAL, rows)
            else:
                x = a.contiguous()
                if x.data_ptr() % 8:
                    x = x.clone()
                self._apply(x.data_ptr(), tmp.ptr, (cols,), rows, _REAL, _COMPLEX)
                self._apply(tmp.ptr, out.ptr, (rows,), half, _COMPLEX, _COMPLEX, half)
                strides = (1, rows)
        else:
            x = a.contiguous()
            if inverse or x.data_ptr() % 8:
                # A C2R plan can destroy its input, even out of place.
                x = x.clone()
            pair = (_COMPLEX, _REAL) if inverse else (_REAL, _COMPLEX)
            self._apply(x.data_ptr(), out.ptr, (rows, cols), batch, *pair)
        if inverse:
            dev.launch(_MATH, "normalise", (out, _Long(size), 1.0 / (rows * cols)), (size + 255) // 256)
        shape = (*a.shape[:-2], rows, cols if inverse else half)
        return a.wrap(out, shape, np.float32 if inverse else np.complex64, strides)
