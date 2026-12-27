"""Checked integer and boolean indexing for the graph and movement kernels."""

from __future__ import annotations
import math
import operator
import numpy as np
from .numeric import _HEADER, describe, I, Grid, A
from .buffer import View, expand_key, axis_at
from .order import prefix_inplace

_INDEX = (
    _HEADER
    + r"""
// Shuffles are only of indices, not of values. Negative Python indices can
// wrap once in bracket notation, but not in gather or index_select.
__device__ __forceinline__ bool slot(Grid g,Ref index,I n,I stride,I i,I& offset,bool wrap){
    if(n<0)return true;
    I x=read<I>(index,pos(g,index,i));
    if(wrap && x<0)x+=n;
    if((U)x>=(U)n)return false;
    offset+=x*stride;
    return true;
}
__device__ __forceinline__ void reduce_float(float *p,float x,int op){
    if(!op){*p=x;return;}
    if(op==1){atomicAdd(p,x);return;}
    int *q=(int*)p, prev=*q;
    while(true){
        int bits=prev;float old=__int_as_float(bits);
        if(!isnan(x) && !(op==2?x<old:x>old))break;
        prev=atomicCAS(q,bits,__float_as_int(x));if(prev==bits)break;
    }
}
__device__ __forceinline__ void reduce_double(double *p,double x,int op){
    if(!op){*p=x;return;}
    if(op==1){atomicAdd(p,x);return;}
    U *q=(U*)p,prev=*q;
    while(true){
        U bits=prev;double old=__longlong_as_double(bits);
        if(!isnan(x) && !(op==2?x<old:x>old))break;
        prev=atomicCAS(q,bits,(U)__double_as_longlong(x));if(prev==bits)break;
    }
}
__device__ __forceinline__ void assign(Ref dst,I j,Ref src,I k,int op){
    if(dst.kind==7){reduce_float(((float*)dst.ptr)+j,read<float>(src,k),op);return;}
    if(dst.kind==8){reduce_double(((double*)dst.ptr)+j,read<double>(src,k),op);return;}
    if(dst.kind==9){((float2*)dst.ptr)[j]=complex_at(src,k);return;}
    if(dst.kind==6){write(dst,j,read<double>(src,k));return;}
    I value=read<I>(src,k);
    if(!op){write(dst,j,value);return;}
    if(dst.kind==4){
        int *p=((int*)dst.ptr)+j;
        if(op==1)atomicAdd(p,(int)value);
        else if(op==2)atomicMin(p,(int)value);
        else atomicMax(p,(int)value);
    }else{
        I *p=((I*)dst.ptr)+j;
        if(op==1)atomicAdd((U*)p,(U)value);
        else if(op==2)atomicMin(p,value);
        else atomicMax(p,value);
    }
}
extern "C" __global__ void indexed(Grid g,Ref base,Ref other,Ref a,Ref b,Ref c,
                                      I na,I nb,I nc,I sa,I sb,I sc,int *error,int op,int wrap){
    I i=I(blockIdx.x)*blockDim.x+threadIdx.x;
    if(i>=g.n)return;
    I k=pos(g,other,i),j=pos(g,base,i);
    if(!slot(g,a,na,sa,i,j,wrap) || !slot(g,b,nb,sb,i,j,wrap) || !slot(g,c,nc,sc,i,j,wrap)){
        atomicExch(error,1);
        // The page reports the failure on completion. Do not expose an
        // uninitialized gather result to any other operation in that page.
        if(op<0)write(other,k,0);
        return;
    }
    if(op<0)assign(other,k,base,j,0);else assign(base,j,other,k,op);
}
extern "C" __global__ void where_rows(Grid out,const I *prefix,I *result){
    I i=I(blockIdx.x)*blockDim.x+threadIdx.x;
    if(i>=out.n)return;
    I rank=prefix[i];
    if(rank==(i?prefix[i-1]:0))return;
    for (int a=out.axes-1;a>=0;a--){I q=i/out.size[a];result[(rank-1)*out.axes+a]=i-q*out.size[a];i=q;}
}
"""
)


def nonzero(x, *, as_tuple=False):
    if not x.is_cuda:
        if as_tuple:
            return tuple(x.host(a) for a in np.nonzero(np.atleast_1d(x.buffer)))
        return x.host(np.argwhere(x.buffer))
    if x.ndim > 8:
        raise ValueError("Too many array dimensions")
    if as_tuple and x.ndim == 0:
        x = x.reshape(1)
    p = x.bool().long().contiguous()
    prefix_inplace(x.gpu, p, p.dtype, 1, p.numel())
    n = int(p.reshape(-1)._slice(-1)) if p.numel() else 0
    out = x.new_empty((n, x.ndim), dtype=np.int64)
    if n and x.ndim:
        grid = Grid(x.numel(), A(*x.shape), x.ndim)
        x.gpu.launch(_INDEX, "where_rows", (grid, p, out), (x.numel() + 255) // 256)
    return tuple(out._slice((slice(None), j)) for j in range(x.ndim)) if as_tuple else out


def _launch(base, shape, stride, keys, sizes, steps, src=None, op=-1, wrap=False):
    if len(keys) > 3:
        raise ValueError("Too many independently indexed axes")
    if op >= 1 and base.dtype not in (np.int32, np.int64, np.float32, np.float64):
        raise TypeError("Unsupported scatter reduction")
    if op == -1:
        other = base.new_empty(shape)
    else:
        other = src
        if isinstance(other, (list, tuple, np.ndarray)):
            other = base.asarray(other, device=base.device)
        if isinstance(other, View):
            other = other.to(base.device)
            if other.buffer is base.buffer:
                other = other.clone()
    count = math.prod(shape)
    if not count:
        return other if op < 0 else base
    if any(n == 0 for n in sizes):
        raise IndexError("Empty index axis")
    if any(i.dtype not in (np.int32, np.int64) or i.gpu is not base.gpu for i in keys):
        raise TypeError("An index must be an integer array on the same device")
    pad = 3 - len(keys)
    dest = base._alias(shape, stride)
    args = describe(shape, dest, other, *keys, *([0] * pad))
    dev = base.gpu
    flag = dev.index_error
    if flag is not None:
        failed = flag
        immediate = False
    elif dev.planner is None and dev._deferred_index_error is not None:
        failed = dev._deferred_index_error
        immediate = False
        dev._has_deferred_index = True
    else:
        failed = base.new_zeros((), dtype=np.int32)
        immediate = True
    args.extend(I(n) for n in (*sizes, *([-1] * pad), *steps, *([0] * pad)))
    dev.launch(_INDEX, "indexed", (*args, failed, op, int(wrap)), (count + 255) // 256)
    if immediate and int(failed):
        raise IndexError("Index out of range")
    return other if op < 0 else base


def _key(x, k):
    if not x.is_cuda and not isinstance(k, View) and hasattr(k, "__array__"):
        # Masks returned by host array protocols may wrap the NumPy buffer.
        k = np.asarray(k)
    if isinstance(k, (list, np.ndarray)):
        # A Python list can select no columns without carrying a dtype.
        dtype = np.int64 if isinstance(k, list) and not k else None
        k = x.asarray(k, device=x.device, dtype=dtype)
    if isinstance(k, View):
        if k.ndim == 0 and k.dtype.kind == "i":
            return operator.index(k)
        if k.dtype.kind not in "ib":
            raise TypeError("Invalid array index")
        return k.to(x.device)
    return k


def _bracket(x, key, write=False, value=None):
    key = tuple(_key(x, t) for t in (key if isinstance(key, tuple) else (key,)))
    if not any(isinstance(k, View) for k in key):
        out = x._slice(key)
        if not write:
            return out
        if isinstance(value, (int, float, bool, np.generic)):
            out.fill_(value)
        else:
            out.copy_(value if isinstance(value, View) else x.asarray(value, device=x.device))
        return
    if not x.is_cuda:
        ix = tuple(k.buffer if isinstance(k, View) else k for k in key)
        if not write:
            return x.host(x.buffer[ix])
        x.buffer[ix] = value.cpu().buffer if isinstance(value, View) else value
        return
    basic = []
    slots = []
    steps = []
    sizes = []
    arrays = []
    axis = 0
    remaining = 0
    for k in expand_key(key, x.shape):
        if k is None:
            basic.append(k)
            remaining += 1
            continue
        if isinstance(k, View):
            if k.dtype.kind == "b":
                if k.shape != x.shape[axis : axis + k.ndim] or k.ndim == 0:
                    raise IndexError("Wrong mask shape")
                parts = nonzero(k, as_tuple=True)
            else:
                parts = (k,)
            for p in parts:
                slots.append(remaining)
                steps.append(x.strides[axis])
                sizes.append(x.shape[axis])
                arrays.append(p)
                basic.append(0)
                axis += 1
        else:
            if isinstance(k, slice):
                remaining += 1
            basic.append(k)
            axis += 1
    bshape = np.broadcast_shapes(*(k.shape for k in arrays))
    if not all(sizes):
        if math.prod(bshape):
            raise IndexError("Empty index axis")
        place = slots[0] if slots[0] == slots[-1] else 0
        rem = []
        i = 0
        for k in basic:
            if k is None:
                rem.append(1)
                continue
            if isinstance(k, slice):
                rem.append(len(range(*k.indices(x.shape[i]))))
            i += 1
        return None if write else x.new_empty((*rem[:place], *bshape, *rem[place:]))
    base = x._slice(tuple(basic))
    at = slots[0] if slots[0] == slots[-1] else 0
    shape = (*base.shape[:at], *bshape, *base.shape[at:])
    strides = (*base.strides[:at], *(0,) * len(bshape), *base.strides[at:])
    ix = [
        p.expand(bshape)._alias(
            (*bshape, *(1,) * (base.ndim - at)), (*p.expand(bshape).strides, *(0,) * (base.ndim - at))
        )
        for p in arrays
    ]
    return _launch(base, shape, strides, ix, sizes, steps, value, 0 if write else -1, True)


def _along(x, dim, index, src=None, op=-1, vector=False):
    dim = axis_at(dim, x.ndim)
    index = x.asarray(index, device=x.device)
    if vector:
        if index.ndim != 1:
            raise IndexError("Expected a vector")
        shape = list(x.shape)
        shape[dim] = len(index)
        if (not x.is_cuda and op == 1 and dim == 0 and isinstance(src, View)
                and not src.is_cuda and tuple(shape) == src.shape
                and not np.may_share_memory(x.buffer, src.buffer)
                and not np.may_share_memory(x.buffer, index.buffer)):
            from .. import _host
            if _host.invoke("add_rows", (x.buffer, index.buffer, src.buffer)):
                return x
        pos = [1] * x.ndim
        pos[dim] = len(index)
        index = index.reshape(pos).expand(shape)
    shape = index.shape
    if index.ndim != x.ndim or any(s > b and a != dim for a, (s, b) in enumerate(zip(shape, x.shape))):
        raise IndexError("Invalid gather shape")
    if not x.is_cuda:
        if index.numel() and (index.buffer.min() < 0 or index.buffer.max() >= x.shape[dim]):
            raise IndexError("Gather index out of range")
        key = list(np.ogrid[tuple(slice(n) for n in shape)])
        key[dim] = index.buffer
        key = tuple(key)
        if op < 0:
            return x.host(x.buffer[key])
        y = src.cpu().buffer if isinstance(src, View) else src
        if not op:
            x.buffer[key] = y
        else:
            (np.add, np.minimum, np.maximum)[op - 1].at(x.buffer, key, y)
        return x
    strides = list(x.strides)
    step = strides[dim]
    strides[dim] = 0
    return _launch(x, shape, tuple(strides), [index], [x.shape[dim]], [step], src, op)


class Indexed(View):
    def __getitem__(self, key):
        return _bracket(self, key)

    def __setitem__(self, key, value):
        _bracket(self, key, True, value)

    def nonzero(self, *, as_tuple=False):
        return nonzero(self, as_tuple=as_tuple)

    def gather(self, dim, index):
        return _along(self, dim, index)

    def index_select(self, dim, index):
        return _along(self, dim, index, vector=True)

    def index_copy_(self, dim, index, source):
        return _along(self, dim, index, source, 0, True)

    def index_add_(self, dim, index, source, *, alpha=1):
        return _along(self, dim, index, source if alpha == 1 else source * alpha, 1, True)

    def index_add(self, *args, **kw):
        return self.clone().index_add_(*args, **kw)

    def scatter_(self, dim, index, src):
        return _along(self, dim, index, src, 0)

    def scatter_add_(self, dim, index, src):
        return _along(self, dim, index, src, 1)

    def scatter_reduce_(self, dim, index, src, reduce, *, include_self=True):
        if not include_self:
            raise ValueError("Expected include_self")
        return _along(self, dim, index, src, {"sum": 1, "amin": 2, "amax": 3}[reduce])
