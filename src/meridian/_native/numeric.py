"""Indexing and numeric interchange shared by the CUDA array primitives."""

from __future__ import annotations

import ctypes as ct
import math
import struct
import numpy as np

I = ct.c_longlong
A = I * 8
_ZERO_STEP = A()
_PACK_F64 = struct.Struct("<d").pack
_UNPACK_I64 = struct.Struct("<q").unpack


class Grid(ct.Structure):
    _fields_ = (("n", I), ("size", A), ("axes", ct.c_int))


class Ref(ct.Structure):
    _fields_ = (("ptr", ct.c_void_p), ("bits", I), ("step", A), ("kind", ct.c_int))


types = tuple(map(np.dtype, ("?", "u1", "i1", "i2", "i4", "i8", "f2", "f4", "f8", "c8")))
_TYPE_IDX = {d: i for i, d in enumerate(types)}


def ref(x, strides=()):
    if hasattr(x, "_address"):
        if x.gpu is None:
            raise ValueError("Expected device storage, not a host view")
        return Ref(x._address, 0, strides if type(strides) is A else A(*strides), _TYPE_IDX[x.dtype])
    if hasattr(x, "data_ptr"):
        if not x.is_cuda:
            raise ValueError("Expected device storage, not a host view")
        return Ref(x.data_ptr(), 0, strides if type(strides) is A else A(*strides), _TYPE_IDX[x.dtype])
    t = type(x)
    if t is float:
        return Ref(None, _UNPACK_I64(_PACK_F64(x))[0], _ZERO_STEP, 8)
    if t is int:
        return Ref(None, ct.c_int64(x).value, _ZERO_STEP, 5)
    if t is bool:
        return Ref(None, 1 if x else 0, _ZERO_STEP, 0)
    if isinstance(x, (bool, np.bool_)):
        return Ref(None, 1 if bool(x) else 0, _ZERO_STEP, 0)
    if isinstance(x, (int, np.integer)):
        return Ref(None, ct.c_int64(int(x)).value, _ZERO_STEP, 5)
    if isinstance(x, (float, np.floating)):
        return Ref(None, _UNPACK_I64(_PACK_F64(float(x)))[0], _ZERO_STEP, 8)
    if isinstance(x, (complex, np.complexfloating)):
        bits = int.from_bytes(np.asarray(x, dtype=types[9]).tobytes(), "little")
        return Ref(None, bits, _ZERO_STEP, 9)
    raise TypeError(t)


def broadcast(shape, x):
    if not hasattr(x, "data_ptr"):
        return (0,) * len(shape)
    gap = len(shape) - len(x.shape)
    if gap < 0:
        raise ValueError("Operand has more dimensions than the output")
    step = [0] * gap
    for r, s, t in zip(x.shape, shape[gap:], x.strides):
        if r != s and r != 1:
            raise ValueError(f"Cannot broadcast {x.shape} to {shape}")
        step.append(t if r == s else 0)
    return tuple(step)


def _plan(shape, args):
    strides = [broadcast(shape, x) for x in args]
    # Adjacent dimensions can be merged only if every operand admits
    # the same row-major traversal. In particular, (0, s) is not merged.
    dims = []
    st = []
    for width, steps in zip(shape, zip(*strides)):
        if width == 1:
            continue
        if width < 0:
            raise ValueError("Negative extent")
        if dims and all(a == width * b for a, b in zip(st[-1], steps)):
            dims[-1] *= width
            st[-1] = steps
        else:
            dims.append(width)
            st.append(steps)
    if len(dims) > len(A()):
        raise ValueError("Too many disjoint strides")
    return Grid(math.prod(shape), A(*dims), len(dims)), tuple(A(*t) for t in zip(*st)) if st else (A(),) * len(args)


def describe(shape, *args):
    # Only strides and extents are reusable. Bind each scalar and pointer
    # anew, including the dtype and the offset of disjoint views.
    dev = getattr(args[0], "gpu", None)
    shape = tuple(shape)
    if dev is None:
        grid, steps = _plan(shape, args)
    else:
        key = shape, tuple((x.shape, x.strides) if hasattr(x, "data_ptr") else None for x in args)
        form = dev.formats.get(key)
        if form is None:
            form = dev.formats[key] = _plan(shape, args)
        grid, steps = form
    return [grid, *(ref(x, t) for x, t in zip(args, steps))]


_HEADER = r"""
typedef long long I;
typedef unsigned long long U;
struct Grid { I n, size[8]; int axes; };
struct Ref { void* ptr; I bits,step[8]; int kind; };
__device__ __forceinline__ I pos(const Grid& g, const Ref& x, I i){
    // Keep the common contiguous, matrix and page cases in registers.
    // Dynamically indexing arrays passed by value would cause a private
    // copy of every descriptor for every scalar thread.
    I off=0;
    #pragma unroll
    for (int axis=7;axis>=1;--axis) if(axis<g.axes){
        I q=i/g.size[axis];off+=(i-q*g.size[axis])*x.step[axis];i=q;
    }
    return off+i*x.step[0];
}
__device__ __forceinline__ float unhalf(unsigned short t){
    float f; asm("cvt.f32.f16 %0, %1;" : "=f"(f) : "h"(t));return f;
}
__device__ __forceinline__ unsigned short halfbits(float f){
    unsigned short t;asm("cvt.rn.f16.f32 %0, %1;" : "=h"(t) : "f"(f));return t;
}
__device__ __forceinline__ unsigned short store_half(double f){
    unsigned short t;asm("cvt.rn.f16.f64 %0, %1;" : "=h"(t) : "d"(f));return t;
}
template<class T> __device__ __forceinline__ unsigned short store_half(T x){return halfbits((float)x);}
template<class T> __device__ __forceinline__ T read(const Ref& x, I p){
    if(!x.ptr){
        if(x.kind==8)return (T)__longlong_as_double(x.bits);
        if(x.kind==9)return (T)__int_as_float((int)x.bits);
        return (T)x.bits;
    }
    switch(x.kind){
    case 0:case 1:return (T)((const unsigned char*)x.ptr)[p];
    case 2:return (T)((const signed char*)x.ptr)[p];
    case 3:return (T)((const short*)x.ptr)[p];
    case 4:return (T)((const int*)x.ptr)[p];
    case 5:return (T)((const I*)x.ptr)[p];
    case 6:return (T)unhalf(((const unsigned short*)x.ptr)[p]);
    case 7:return (T)((const float*)x.ptr)[p];
    case 8:return (T)((const double*)x.ptr)[p];
    default:return (T)((const float2*)x.ptr)[p].x;
    }
}
template<class T> __device__ __forceinline__ void write(const Ref& x, I p, T value){
    switch(x.kind){
    case 0:((unsigned char*)x.ptr)[p]=value!=0;break;
    case 1:case 2:((unsigned char*)x.ptr)[p]=(unsigned char)value;break;
    case 3:((short*)x.ptr)[p]=(short)value;break;
    case 4:((int*)x.ptr)[p]=(int)value;break;
    case 5:((I*)x.ptr)[p]=(I)value;break;
    case 6:((unsigned short*)x.ptr)[p]=store_half(value);break;
    case 7:((float*)x.ptr)[p]=(float)value;break;
    case 8:((double*)x.ptr)[p]=(double)value;break;
    default:((float2*)x.ptr)[p]=make_float2((float)value,0.f);break;
    }
}
__device__ __forceinline__ float2 complex_at(const Ref& x,I p){
    if(x.kind!=9)return make_float2(read<float>(x,p),0.f);
    return x.ptr?((const float2*)x.ptr)[p]:make_float2(__int_as_float((int)x.bits),__int_as_float((int)((U)x.bits>>32)));
}
"""
