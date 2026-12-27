"""Index-producing operations for center lists, chart keys and optimizer reductions."""

from __future__ import annotations
import math
import numpy as np
from .buffer import View, axis_at
from .numeric import _HEADER, ref, I
from .ops import where
from .reduce import Reduced, Result
from .order import rank, prefix_inplace, top_prefix


_LOOKUP = (
    _HEADER
    + r"""
template<class T> __device__ __forceinline__ I bound(Ref bins,I start,I width,T q,bool right){
    I a=0,b=width;
    while(a<b){I m=(a+b)/2;T t=read<T>(bins,start+m);
        if(right?!(t>q):!(t>=q))a=m+1;else b=m;
    }
    return a;
}
extern "C" __global__ void positions(Ref bins,Ref query,Ref out,I size,I width,I step,int right){
    I p=I(blockIdx.x)*blockDim.x+threadIdx.x;
    if(p>=size)return;
    I i=step ? (p/step)*width:0;
    I a=bins.kind>=6 || query.kind>=6 ? bound(bins,i,width,read<double>(query,p),right) : bound(bins,i,width,read<I>(query,p),right);
    write(out,p,a);
}
extern "C" __global__ void interval(const I *end,Ref target,I size,I width){
    I i=I(blockIdx.x)*blockDim.x+threadIdx.x;
    if(i>=size)return;
    I left=0,right=width;
    while(left<right){I m=(left+right)/2;if(end[m]<=i)left=m+1;else right=m;}
    write(target,i,left);
}
"""
)


def _ordered(x, dim, desc, keep=None, values=True, top=None, stable=True):
    dim = axis_at(dim, x.ndim)
    t = x.transpose(dim, -1)
    width = t.shape[-1]
    if keep is None:
        keep = width
    if not 0 <= keep <= width:
        raise ValueError("Invalid number of ranks")
    rows = math.prod(t.shape[:-1])
    shape = (*t.shape[:-1], keep)
    if not x.is_cuda:
        from .. import _arrays as xp
        a = t.buffer
        if (not desc and top is not None and a.ndim == 2 and a.dtype == np.float32
                and keep < width and a.flags.c_contiguous and not xp.native()):
            from .. import _host
            v = np.empty(shape, np.float32)
            ids = np.empty(shape, np.int64)
            if not _host.invoke("ordered_prefix", (a, v, ids)):
                from .._cpu import _compute
                from .._kernels_cpu import ordered_prefix
                _compute(ordered_prefix, a, v, ids)
            return Result(x.host(v).transpose(dim, -1), x.host(ids).transpose(dim, -1))
        if desc:
            if a.dtype.kind == "f":
                # Reverse the input as well as the output so ties stay stable.
                index = width - 1 - np.argsort(a[..., ::-1], axis=-1, kind="stable")[..., ::-1]
            else:
                index = np.argsort(~a, axis=-1, kind="stable")
        else:
            index = np.argsort(a, axis=-1, kind="stable")
        if keep != width:
            index = index[..., :keep].copy()
        v = x.host(np.take_along_axis(a, index, -1)) if values else None
        ids = x.host(index)
    else:
        data = t.contiguous()
        narrow = data.dtype == np.float16
        if narrow:
            data = data.float()
        if top is None:
            v, ix = rank(
                x.gpu, data, data.dtype, rows, width, keep, desc=desc, values=values, stable=stable
            )
        else:
            v, ix = top_prefix(x.gpu, data, data.dtype, rows, width, keep, desc, top)
        if values:
            v = x.wrap(v, shape, data.dtype).to(x.dtype)
        ids = x.wrap(ix, shape, np.int64)
    return Result(v.transpose(dim, -1) if values else None, ids.transpose(dim, -1))


def _one(x, dim, keep, k=None, omit_nan=False):
    if dim is None:
        if not x.numel():
            return x.new_empty(()).fill_(np.nan)
        if not x.is_cuda and k is None:
            # We need just the lower middle order statistic, not all
            # sorted values and an array of 64-bit indices of equal size.
            a = x.buffer.reshape(-1)
            if x.dtype.kind == "f":
                missing = np.isnan(a)
                if missing.any():
                    if not omit_nan or missing.all():
                        return x.new_empty(()).fill_(np.nan)
                    a = a[~missing]
            at = (len(a) - 1) // 2
            return x.host(np.asarray(np.partition(a, at)[at]))
        if x.is_cuda and x.dtype == np.float32 and k is None:
            from .order import median_float

            return median_float(x.contiguous(), omit_nan)
        return _one(x.flatten(), 0, False, k, omit_nan).values
    a = axis_at(dim, x.ndim)
    width = x.shape[a]
    if width == 0 or (k is not None and not 1 <= k <= width):
        raise ValueError("Rank out of range")
    whole = k is None and x.dtype.kind == "f"
    v, ix = _ordered(x, a, False, None if whole else (k or (width + 1) // 2))
    if whole:
        n = width - v.isnan().sum(a, True)
        pos = (
            ((n - 1).clamp_min(0) // 2)
            if omit_nan
            else where(n == width, (width - 1) // 2, width - 1).long()
        )
        v, ix = v.gather(a, pos), ix.gather(a, pos)
    else:
        key = (slice(None),) * a + (slice(-1, None),)
        v, ix = v[key].clone(), ix[key].clone()
    return Result(v if keep else v.squeeze(a), ix if keep else ix.squeeze(a))


def cumsum(x, dim, *, dtype=None, out=None):
    a = axis_at(dim, x.ndim)
    if dtype is None:
        dtype = np.int64 if x.dtype.kind in "biu" else x.dtype
    ty = np.dtype(dtype)
    if out is not None and (out.shape != x.shape or out.dtype != ty or out.gpu is not x.gpu):
        raise ValueError("Incorrect prefix shape or dtype")
    if not x.is_cuda:
        if out is None:
            return x.host(np.cumsum(x.buffer, axis=a, dtype=ty))
        np.cumsum(x.buffer, axis=a, dtype=ty, out=out.buffer)
        return out
    inner = np.float32 if ty == np.float16 else np.int32 if ty.itemsize < 4 else ty
    t = x.transpose(a, -1)
    p = out.transpose(a, -1) if out is not None else None
    if p is None or not p.is_contiguous() or p.dtype != inner:
        p = t.new_empty(t.shape, dtype=inner)
    p.copy_(t)
    prefix_inplace(x.gpu, p, p.dtype, math.prod(t.shape[:-1]), t.shape[-1])
    p = p.transpose(a, -1)
    return p.to(ty) if out is None else out.copy_(p)


def bincount(x, weights=None, minlength=0):
    if x.ndim != 1 or x.dtype.kind not in "iu" or minlength < 0:
        raise ValueError("Expected nonnegative integer bins")
    if weights is not None and weights.shape != x.shape:
        raise ValueError("Mismatched bin weights")
    if not x.is_cuda:
        a = np.bincount(
            x.buffer, weights=None if weights is None else weights.buffer, minlength=minlength
        )
        return x.host(a if weights is None else a.astype(weights.dtype))
    size = max(minlength, int(x.amax()) + 1) if len(x) else minlength
    if len(x) and int(x.amin()) < 0:
        raise ValueError("Negative bin")
    dtype = np.int64 if weights is None else weights.dtype
    result = x.new_zeros(size, dtype=dtype)
    return result.scatter_add_(
        0, x if x.dtype.itemsize >= 4 else x.int(), 1 if weights is None else weights
    )


def searchsorted(sorted_sequence, values, *, right=False, side=None, out_int32=False, out=None):
    x = sorted_sequence.contiguous()
    v = x.asarray(values, device=x.device).contiguous()
    if x.ndim < 1 or x.ndim > 1 and x.shape[:-1] != v.shape[:-1]:
        raise ValueError("Incompatible query shape")
    if side is not None:
        if side not in ("left", "right"):
            raise ValueError("Unknown side")
        right = side == "right"
    dtype = np.int32 if out_int32 else np.int64
    z = x.new_empty(v.shape, dtype=dtype)
    if x.is_cuda:
        n = v.numel()
        step = v.shape[-1] if x.ndim > 1 else 0
        args = ref(x), ref(v), ref(z), I(n), I(x.shape[-1]), I(step), int(right)
        x.gpu.launch(_LOOKUP, "positions", args, (n + 255) // 256)
    else:
        side = "right" if right else "left"
        if x.ndim == 1:
            z.buffer[...] = np.searchsorted(x.buffer, v.buffer, side)
        else:
            for idx in np.ndindex(x.shape[:-1]):
                z.buffer[idx] = np.searchsorted(x.buffer[idx], v.buffer[idx], side)
    return z if out is None else out.copy_(z)


def runlength(x, return_inverse=False, return_counts=False, dim=None):
    if dim is not None and (x.ndim != 1 or dim not in (0, -1)):
        raise ValueError("Run length is defined over a flat sequence")
    y = x.flatten()
    flags = y.new_empty(y.shape, dtype=np.bool_)
    if y.numel():
        flags[0] = True
        flags[1:] = y[1:] != y[:-1]
    starts = flags.nonzero().flatten()
    v = y[starts]
    result = [v]
    if return_inverse:
        result.append((flags.cumsum(0) - 1).view(x.shape))
    if return_counts:
        edge = y.new_empty(len(starts) + 1, dtype=np.int64)
        edge[:-1] = starts
        edge[-1] = len(y)
        result.append(edge.diff())
    return tuple(result) if len(result) > 1 else result[0]


def unique(x, sorted=True, return_inverse=False, return_counts=False, dim=None):
    if dim is not None and (x.ndim != 1 or dim not in (0, -1)):
        raise ValueError("Unique keys must be scalar")
    v, ix = x.flatten().sort(stable=True)
    data = runlength(v, return_inverse, return_counts)
    if not return_inverse:
        return data
    inverse = ix.new_empty(ix.shape)
    inverse[ix] = data[1]
    return data[0], inverse.view(x.shape), *data[2:]


def repeat_interleave(x, repeats=None, dim=None, *, output_size=None):
    emit = repeats is None
    if emit:
        repeats = x
    if isinstance(repeats, View) and repeats.ndim == 0:
        repeats = int(repeats)
    if dim is None:
        x = x.flatten()
        dim = 0
    dim = axis_at(dim, x.ndim)
    width = x.shape[dim]
    if not isinstance(repeats, View):
        repeats = x.new_empty(width, dtype=np.int64).fill_(repeats)
    if repeats.ndim != 1 or repeats.dtype not in (np.int32, np.int64) or len(repeats) not in (1, width):
        raise ValueError("Invalid repeat counts")
    repeats = repeats.to(x.device).expand(width)
    if width and int(repeats.amin()) < 0:
        raise ValueError("Negative repeat count")
    end = repeats.cumsum(0, dtype=np.int64)
    size = int(end[-1]) if width else 0
    if output_size is not None and size != output_size:
        raise ValueError("Wrong repeated size")
    if not x.is_cuda:
        source = np.arange(width, dtype=repeats.dtype) if emit else x.buffer
        return x.host(np.repeat(source, repeats.buffer, axis=dim))
    ids = x.new_empty(size, dtype=repeats.dtype)
    x.gpu.launch(_LOOKUP, "interval", (end, ref(ids), I(size), I(width)), (size + 255) // 256)
    return ids if emit else x.index_select(dim, ids)


class Ordered(Reduced):
    def sort(self, dim=-1, descending=False, *, stable=False):
        return _ordered(self, dim, descending, stable=stable)

    def argsort(self, dim=-1, descending=False, *, stable=False):
        return _ordered(self, dim, descending, values=False, stable=stable).indices

    def topk(self, k, dim=-1, largest=True, sorted=True):
        return _ordered(self, dim, largest, k, top=bool(sorted))

    def kthvalue(self, k, dim=-1, keepdim=False):
        return _one(self, dim, keepdim, k)

    def median(self, dim=None, keepdim=False):
        return _one(self, dim, keepdim)

    def nanmedian(self, dim=None, keepdim=False):
        return _one(self, dim, keepdim, omit_nan=True)

    cumsum = cumsum
    bincount = bincount
    unique_consecutive = runlength
    unique = unique
    repeat_interleave = repeat_interleave
