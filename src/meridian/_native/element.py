"""Element-wise appends, arithmetic and table lookup, without a tensor runtime."""

from __future__ import annotations

import numpy as np
import ctypes as _ct
from .numeric import _HEADER, _TYPE_IDX, describe, types

_NAMES = (
    "copy add sub mul div pow clamp maximum minimum where eq ne ge le gt lt "
    "neg abs erfc exp log log1p sqrt rsqrt sin cos sinc round floor ceil finite nan "
    "and or xor inv lshift rshift mod floordiv trunc next addcmul range recip log2"
).split()
OPS = {k: i for i, k in enumerate(_NAMES)}
_ELEMENT = (
    _HEADER
    + "\nenum Ops{"
    + ",".join("op_" + k for k in _NAMES)
    + "};\n"
    + r"""
// One byte per lane, copied by value on launch. Temporary host inputs
// need not stay alive until the device reaches this operation.
struct Literal { unsigned char v[256]; };
extern "C" __global__ void literal(unsigned char* dst, int n, Literal c) {
    if(threadIdx.x<n)dst[threadIdx.x]=c.v[threadIdx.x];
}
template<class T> __device__ __forceinline__ T common(int op,T a,T b,T c){
    switch(op){
    case op_add:return a+b;case op_sub:return a-b;case op_mul:return a*b;
    case op_eq:return a==b;case op_ne:return a!=b;case op_ge:return a>=b;
    case op_le:return a<=b;case op_gt:return a>b;case op_lt:return a<b;
    case op_neg:return -a;case op_abs:return a<0?-a:a;
    case op_maximum:return a<b?b:a;case op_minimum:return a>b?b:a;
    case op_where:return a!=0?b:c;case op_clamp:return a<b?b:a>c?c:a;
    default:return a;
    }
}
__device__ __forceinline__ I integers(int op,I a,I b,I c,I i){
    switch(op){
    case op_inv:return ~a;
    case op_neg:return (I)(0ULL-(U)a);case op_abs:return a<0?(I)(0ULL-(U)a):a;
    case op_or:return a|b;case op_and:return a&b;case op_xor:return a^b;
    case op_lshift:return (I)((U)a<<b);case op_rshift:return a>>b;
    case op_add:return (I)((U)a+(U)b);case op_sub:return (I)((U)a-(U)b);
    case op_mul:return (I)((U)a*(U)b);
    case op_range:return (I)((U)a+(U)i*(U)b);
    case op_floordiv:return a/b-((a%b!=0)&&((a<0)!=(b<0)));
    case op_trunc:return a/b;
    case op_mod:{I r=a%b;return r!=0&&((r<0)!=(b<0))?r+b:r;}
    case op_finite:return 1;case op_nan:return 0;
    default:return common(op,a,b,c);
    }
}
template<class T> __device__ __forceinline__ T real(int op,T a,T b,T c,T extra,I i){
    switch(op){
    case op_div:return a/b;case op_recip:return T(1)/a;
    case op_range:return fma(T(i),b,a);
    case op_erfc:return erfc(a);
    case op_log2:return log2(a);case op_exp:return exp(a);case op_log:return log(a);case op_log1p:return log1p(a);
    case op_pow:return b==T(2)?a*a:b==T(.5)?sqrt(a):pow(a,b);
    case op_sqrt:return sqrt(a);case op_rsqrt:return rsqrt(a);
    case op_sin:return sin(a);case op_cos:return cos(a);
    case op_sinc:{T x=a*T(3.14159265358979323846);return a==0?T(1):sin(x)/x;}
    case op_floor:return floor(a);case op_round:return nearbyint(a);case op_ceil:return ceil(a);
    case op_finite:return isfinite(a);case op_nan:return isnan(a);
    case op_abs:return fabs(a);case op_next:return nextafter(a,b);
    case op_maximum:case op_minimum:if(isnan(b))return b;break;
    // Round the elementwise product, then accumulate with the scalar.
    case op_addcmul:return fma(b*c,extra,a);
    case op_add:return fma(b,extra,a);case op_sub:return fma(-b,extra,a);
    case op_floordiv:return floor(a/b);case op_trunc:return trunc(a/b);
    case op_mod:{T r=fmod(a,b);return r!=0&&((r<0)!=(b<0))?r+b:r;}
    }
    return common(op,a,b,c);
}
extern "C" __global__ void elements(Grid g,Ref d,Ref a,Ref b,Ref c,int op,int mode,double extra){
    I i=I(blockIdx.x)*blockDim.x+threadIdx.x;
    if(i>=g.n)return;
    I j=pos(g,d,i),u=pos(g,a,i),v=pos(g,b,i),w=pos(g,c,i);
    if(mode==9){
        float2 x=complex_at(a,u),y=complex_at(b,v);
        if(op==op_mul)x=make_float2(x.x*y.x-x.y*y.y,x.x*y.y+x.y*y.x);
        else if(op==op_add)x=make_float2(x.x+y.x,x.y+y.y);
        else if(op==op_sub)x=make_float2(x.x-y.x,x.y-y.y);
        else if(op==op_where)x=x.x!=0?y:complex_at(c,w);
        ((float2*)d.ptr)[j]=x;
    }else if(mode==8){
        double x=read<double>(a,u),y=read<double>(b,v),z=read<double>(c,w);
        write(d,j,real(op,x,y,z,extra,i));
    }else if(mode>=6){
        float x=read<float>(a,u),y=read<float>(b,v),z=read<float>(c,w);
        write(d,j,real(op,x,y,z,(float)extra,i));
    }else{
        I x=read<I>(a,u),y=read<I>(b,v),z=read<I>(c,w);
        write(d,j,mode==0 && op==op_inv ? (I)!x : integers(op,x,y,z,i));
    }
}
"""
)


_D_ONE = _ct.c_double(1.0)


def elements(dev, out, name, a, b=0, c=0, *, mode=None, extra=1.0):
    if mode is None:
        mode = out.dtype
    else:
        mode = np.dtype(mode) if type(mode) is not np.dtype else mode
    if mode.kind == "c" and (
        name not in ("mul", "add", "sub", "copy", "where") or out.dtype.kind != "c"
    ):
        raise TypeError("Unsupported complex operation")
    args = describe(out.shape, out, a, b, c)
    args.append(OPS[name])
    args.append(_TYPE_IDX[mode])
    args.append(_D_ONE if extra == 1.0 else _ct.c_double(extra))
    dev.launch(
        _ELEMENT,
        "elements",
        args,
        (args[0].n + 255) >> 8,
    )
    return out
