"""The array-level linear operations used in a two-dimensional fit."""

from __future__ import annotations
import math
import numpy as np
from .products import dot
from .fourier import RealFFT
from .buffer import View
from .reduce import vector_norm
from .select import Ordered


def matmul(a, b, *, out=None, alpha=1, bias=None, distance=False):
    if not a.ndim or not b.ndim or a.device != b.device or a.dtype != b.dtype:
        raise ValueError("Expected compatible vectors or matrices")
    v = a.ndim == 1
    w = b.ndim == 1
    if v:
        a = a.unsqueeze(0)
    if w:
        b = b.unsqueeze(1)
    m, k = a.shape[-2:]
    l, n = b.shape[-2:]
    if l != k:
        raise ValueError("Different contraction dimensions")
    shape = np.broadcast_shapes(a.shape[:-2], b.shape[:-2])
    count = math.prod(shape)
    if bias is not None and (bias.gpu is not a.gpu or bias.shape != (n,) or bias.dtype != a.dtype):
        raise ValueError("Expected one bias per column")
    if a.is_cuda:

        def batch(t):
            if t.ndim <= 2:
                return t, 0
            if len(shape) == 1 and t.shape[0] == count:
                return t, t.strides[0]
            if math.prod(t.shape[:-2]) == 1:
                return t, 0
            t = t.expand(*shape, *t.shape[-2:]).contiguous()
            return t, math.prod(t.shape[-2:])

        u, x = batch(a)
        z, y = batch(b)
        strides = (*u.strides[-2:], *z.strides[-2:], x, y)
        weights = bias.contiguous() if bias is not None else None
        result = dot(a.gpu, u, z, (m, n, k), strides, a.dtype, weights, alpha, distance, count)
        ans = a.wrap(result, (*shape, m, n), a.dtype)
    elif distance:
        # Keep the square output and tile the difference along the features.
        tmp = np.zeros((*shape, m, n), dtype=a.dtype)
        for j in range(k):
            dif = a.buffer[..., j, None] - b.buffer[..., None, j, :]
            tmp += dif * dif
        ans = a.host(np.sqrt(tmp))
    else:
        # Matrix-vector products in BLAS can split a dot product across
        # threads. Use the thread-count-deterministic C++ kernel for 2-D
        # float32/float64 products when compiled, else contract in NumPy.
        z = None
        if not shape and a.dtype in (np.float32, np.float64) and m > 0 and n > 0 and k > 0:
            from .. import _host
            if _host.available():
                aa = np.ascontiguousarray(a.buffer)
                bb = np.ascontiguousarray(b.buffer)
                zz = np.empty((m, n), dtype=a.dtype)
                if _host.invoke("multiply", (aa, bb, zz)):
                    z = zz
        if z is None:
            z = np.einsum("...ik,...kj->...ij", a.buffer, b.buffer, optimize=False, order="C")
        if alpha != 1:
            z *= alpha
        if bias is not None:
            z += bias.buffer
        ans = a.host(z)
    if v:
        ans = ans.squeeze(-2)
    if w:
        ans = ans.squeeze(-1)
    return ans if out is None else out.copy_(ans)


def addmm(x, a, b, *, alpha=1, beta=1, out=None):
    if x.ndim == 1 and beta == 1:
        return matmul(a, b, bias=x, alpha=alpha, out=out)
    y = matmul(a, b, alpha=alpha)
    if beta != 0:
        y.add_(x, alpha=beta)
    return y if out is None else out.copy_(y)


def cdist(a, b, p=2.0, compute_mode=None):
    if p != 2:
        raise ValueError("Expected Euclidean distance")
    return matmul(a, b.transpose(-1, -2), distance=True)


def _lapack(fn):
    # The decompositions here are of patch-scale matrices, not dense
    # functions of the number of observations. Reuse NumPy's LAPACK.
    def apply(A, *args, **kw):
        def host(t):
            return t.cpu().numpy() if isinstance(t, View) else t

        def box(t):
            return A.asarray(np.asarray(t), device=A.device)

        result = fn(host(A), *(host(x) for x in args), **kw)
        if isinstance(result, tuple):
            return tuple(map(box, result))
        return box(result)

    return apply


def pinv(x, *, hermitian=False):
    rtol = np.finfo(x.dtype).eps * max(x.shape[-2:])
    return _lapack(np.linalg.pinv)(x, hermitian=hermitian, rcond=rtol)


class linalg:
    LinAlgError = np.linalg.LinAlgError
    norm = staticmethod(vector_norm)
    vector_norm = staticmethod(vector_norm)
    eigh = staticmethod(_lapack(np.linalg.eigh))
    eigvalsh = staticmethod(_lapack(np.linalg.eigvalsh))
    cholesky = staticmethod(_lapack(np.linalg.cholesky))
    det = staticmethod(_lapack(np.linalg.det))
    svd = staticmethod(_lapack(np.linalg.svd))
    solve = staticmethod(_lapack(np.linalg.solve))
    pinv = staticmethod(pinv)


class Matrix(Ordered):
    __matmul__ = mm = bmm = matmul

    def exponential_(self, *, generator):
        """Independent unit-rate clocks for sampling a bounded reference."""
        from .api import _generator

        if not self.is_cuda:
            r = _generator(generator, self.device).uniform(self.numel(), True)
            self.buffer[...] = -np.log1p(-r).reshape(self.shape)
            return self
        if self.dtype != np.float64 or not self.is_contiguous():
            raise ValueError("Expected contiguous CUDA double precision clocks")
        _generator(generator, self.device).sample(self.numel(), clocks=self)
        return self

    def addmm_(self, left, right, *, beta=1, alpha=1):
        return addmm(self, left, right, beta=beta, alpha=alpha, out=self)

    @classmethod
    def _plane(cls, a, inverse, s):
        r, b = a.shape[-2:]
        c = 2 * (b - 1) if inverse else b
        if s is not None:
            u, z = s
            if u != r or ((z // 2 + 1) != b if inverse else z != b):
                raise ValueError("Incompatible FFT size")
            c = z
        if a.dtype != (np.complex64 if inverse else np.float32):
            raise ValueError("Expected a single precision mesh")
        if not a.is_cuda:
            from scipy import fft
            # The last Hermitian column makes an odd batch; PocketFFT
            # rounds vector butterflies differently from the scalar tail.
            fn = fft.irfft2 if inverse else fft.rfft2
            return a.host(fn(a.buffer, s=(r, c), axes=(-2, -1), workers=1))
        q = a.gpu
        if getattr(q, "fft", None) is None:
            q.fft = RealFFT(q)
        return q.fft.execute(a, r, c, inverse=inverse)


def _line_transform(name):
    def apply(a, n=None, dim=-1):
        from scipy import fft
        return a.host(getattr(fft, name)(a.numpy(), n=n, axis=dim, workers=1))
    return apply


def _volume(a, inverse, shape):
    if not a.is_cuda:
        from scipy import fft
        fn = fft.irfftn if inverse else fft.rfftn
        return a.host(fn(a.numpy(), s=shape, workers=1))
    q = a.gpu
    if getattr(q, "fft", None) is None:
        q.fft = RealFFT(q)
    return q.fft.volume(a, tuple(shape), inverse=inverse)


class fft:
    @staticmethod
    def rfftn(a):
        return _volume(a, False, a.shape)

    @staticmethod
    def irfftn(a, s):
        return _volume(a, True, s)

    rfft = staticmethod(_line_transform("rfft"))
    irfft = staticmethod(_line_transform("irfft"))
    fft = staticmethod(_line_transform("fft"))
    ifft = staticmethod(_line_transform("ifft"))

    @staticmethod
    def rfft2(a, s=None):
        return a._plane(a, False, s)

    @staticmethod
    def irfft2(a, s=None):
        return a._plane(a, True, s)

    @staticmethod
    def fftfreq(n, d=1.0, *, dtype=np.float32, device=None):
        return Matrix.asarray(np.fft.fftfreq(n, d=d), dtype=dtype, device=device)
