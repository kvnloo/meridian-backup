"""Seeded sampling shared with fitted layouts and ticket generation.

Use the documented ATen CUDA lane order (256 threads, vector draws) and
CPU MT19937 word order. Constants in the generator are part of its sequence,
not choices made from a data set. Sort equal keys stably before permuting ties.
"""

from __future__ import annotations

import ctypes as ct
import math
import numpy as np
from .._edge_storage import _VIEWS

U = ct.c_uint64

_DRAWS = _VIEWS + r"""
typedef unsigned long long U;
__device__ __forceinline__ uint4 values(U seed, U lane, U round) {
    uint4 x=make_uint4((unsigned)round,(unsigned)(round>>32),(unsigned)lane,(unsigned)(lane>>32));
    unsigned a=seed,b=seed>>32;
    #pragma unroll
    for(int r=0;r<10;r++) {
        constexpr unsigned u=0xd2511f53U,v=0xcd9e8d57U;
        x=make_uint4(__umulhi(v,x.z)^x.y^a,v*x.z,__umulhi(u,x.x)^x.w^b,u*x.x);
        a+=0x9e3779b9U; b+=0xbb67ae85U;
    }
    return x;
}
__device__ __forceinline__ float u01(unsigned x) { return (float)x*0x1p-32f + 0x1p-33f; }
extern "C" __global__ void sampling(U seed, U start, int kind, U width, U low, U n, void *dst) {
    U i=(U)blockIdx.x*blockDim.x+threadIdx.x, stride=(U)gridDim.x*blockDim.x;
    bool wide=kind>=2 || (kind==0 && width>=(1ULL<<28));
    int m=wide?2:4;
    for (U pos=i,r=start; pos<n;pos+=m*stride,r++) {
        uint4 t=values(seed,i,r);
        unsigned x[4]={t.x,t.y,t.z,t.w};
        if(kind==1){
            #pragma unroll
            for (int j=0;j<4;j++) if (pos+j*stride<n) {
                float z=u01(x[j]);
                ((float*)dst)[pos+j*stride]=(z==1.f?0.f:z);
            }
        } else if(kind>=2){
            #pragma unroll
            for (int j=0;j<2;j++) if(pos+j*stride<n) {
                double z=(double)((U)x[2*j]^((U)x[2*j+1]<<21))*0x1p-53+0x1p-54;
                // The double uniform source includes 1. A clock may
                // not be zero, so the last bin gets its half-ulp width.
                ((double*)dst)[pos+j*stride]=kind==3 ?
                    (z>=1.-0x1p-53?0x1p-53:-log(z)) : (z==1.?0.:z);
            }
        } else {
            #pragma unroll
            for (int j=0;j<4;j++) if(j<m && pos+j*stride<n) {
                U num=wide?((U)x[2*j]<<32) + x[2*j+1]:x[j];
                ((U*)dst)[pos+j*stride]=low+num%width;
            }
        }
    }
}
extern "C" __global__ void equal_keys(U seed,U start,int n,const U* key,long long* idx) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i+1>=n || key[i]!=key[i+1] || (i && key[i-1]==key[i]))return;
    int stop=i+2;
    while(stop<n && key[stop]==key[i])++stop;
    uint4 w;
    for(int j=stop-i,p=0;j>1;--j,++p) {
        if((p&3)==0) w=values(seed,i,start+p/4);
        unsigned raw=(p&3)==0?w.x:(p&3)==1?w.y:(p&3)==2?w.z:w.w;
        int r=i+raw%j;long long save=idx[r];idx[r]=idx[i+j-1];idx[i+j-1]=save;
    }
}
// A column-major vector draw has the same counter for four consecutive
// columns of a lane, or for two columns of wide integers. Read the exact
// words of that layout without storing several entire tables of draws.
__device__ __forceinline__ unsigned draw(U seed,U start,int i,int stride){
    int col=i/stride;
    uint4 t=values(seed,i%stride,start+col/4);
    return (col&3)==0?t.x:(col&3)==1?t.y:(col&3)==2?t.z:t.w;
}
__device__ __forceinline__ float uniform(U seed,U start,int i,int stride){
    float v=u01(draw(seed,start,i,stride));
    return v==1.f?0.f:v;
}
// Single-precision clock protocol of the tensor CUDA generator (2.16).
// Use u near zero and the complementary integer otherwise: neither tail
// loses the last 8 bits of resolution. The cubic series ends where u^3/4
// reaches 2^-26, a quarter of the fp32 half ulp at 1. An exact clock tie
// must select the first level, including the rounding of the logarithm.
__device__ __forceinline__ float unit_clock(unsigned bits){
    float u=u01(bits);
    if(u<0x1p-8f)
        return u*fmaf(u,fmaf(u,1.f/3.f,0.5f),1.f);
    return -__log2f(u01(~bits))*0x1.62e43p-1f;
}
// The release draws a single category with one exponential clock per
// level. A batch instead uses the inverse CDF and one uniform per row.
// Both the winning level and the following counter are observable.
__device__ __forceinline__ int category(U seed,U start,int i,int n,int k,const float* table,int span){
    if(n==1){
        float best=-1.f;
        int index=0;
        for(int j=0;j<k;++j){
            float clock=unit_clock(draw(seed,start,j,span));
            float score=table[j]/clock;
            if(score>best){ best=score; index=j; }
        }
        return index;
    }
    float r=u01(values(seed,i,start).x);
    int a=0,b=k-1;
    while(a<b){int j=a+(b-a)/2;if(table[j]<r)a=j+1;else b=j;}
    while(a && table[a]==table[a-1])--a;
    return a;
}
extern "C" __global__ void categories(U seed,U start,int n,int k,const float* table,long long* index,int span) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i<n)index[i]=category(seed,start,i,n,k,table,span);
}
extern "C" __global__ void propose(const int* row,const int* piece,const unsigned char* bold,
        const int* slots,const unsigned short* weights,const uint2* page,const unsigned char* upper,
        const void* to,const unsigned char* high,const unsigned char* levels,const float* table,
        int* target,long long* best,int n,int k,int m,int s,float probability,
        U seed,U start,int stride,int rounds){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=n)return;
    Edges g={slots,weights,page,upper};
    int a=row[i], b=g.id((long long)a*k+draw(seed,start,i,stride)%k,a);
    start+=rounds;
    if(table){
        Distant d={to,high,nullptr,levels};
        if(uniform(seed,start+1+rounds,i,stride)<probability){
            // The levels are logarithmic in N and fit one vector draw.
            int l=category(seed,start,i,n,m,table,m);
            b=d.forward(((long long)a*m+l)*s+draw(seed,start+1,i,stride)%s);
        }
        start+=1+2*rounds;
    }
    target[i]=b;
    int p=piece[a];
    if(piece[b]!=p && (bold[p] || piece[b]<0)){
        int col=i/stride;
        uint4 z=values(seed,i%stride,start+col/2);
        long long ticket=(col&1?z.w:z.y)&0x7fffffff;
        atomicMax(&best[p],(ticket<<32)+i);
    }
}
extern "C" __global__ void displace(const float2* Y,const float2* center,const float* radius,
        const long long* active,const int* target,long long* best,float2* next,unsigned char* has,
        U seed,U start,int stride,int n,int count){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=count)return;
    long long draw_id=best[i];
    int which=draw_id<0?n-1:(int)(unsigned)draw_id;
    float2 y=Y[target[which]];
    float angle=6.28318530717958647693f*uniform(seed,start,active[i],stride);
    float x=__fadd_rn(y.x,__fmul_rn(radius[i],cosf(angle)));
    float z=__fadd_rn(y.y,__fmul_rn(radius[i],sinf(angle)));
    float on=draw_id>=0?1.f:0.f;
    next[i]=make_float2((x-center[i].x)*on,(z-center[i].y)*on);
    has[i]=(draw_id>=0);
    best[i]=-1;
}
"""


class DeviceGenerator:
    def __init__(self, device, seed):
        self.device = device
        self.seed = U(int(seed))
        self.words = 0

    @property
    def offset(self):
        return U(self.words // 4)

    def _layout(self, n, entries):
        blocks = min((n + 255) // 256, self.device.sm * (self.device.threads // 256))
        stride = blocks * 256
        return stride, (n - 1) // (entries * stride) + 1

    def displacements(self, graph, links, row, piece, bold, active, total_pieces, y, center, radius,
                      table, far_mass, steps, has):
        """Fuse the draws of the movement trial, keeping each generator offset."""
        from .._edge_storage import outgoing

        m, n = len(active), len(row)
        stride, rounds = self._layout(n, 4)
        _, tickets = self._layout(n, 2)
        stride_p, angles = self._layout(total_pieces, 4)
        offsets = rounds + (1 + 2 * rounds if table is not None else 0) + tickets
        target = row.new_empty(n)
        best = active.new_empty(m).fill_(-1)
        distant = (links.to, links.high, links.rev_level) if table is not None else (None,) * 3
        args = (row, piece, bold, *outgoing(graph), *distant, table, target, best,
                n, graph.k, links.levels, links.s, far_mass / (1.0 + far_mass), self.seed)
        for t in range(len(steps)):
            draw = (*args, self.offset, stride, rounds)
            self.device.launch(_DRAWS, "propose", draw, (n + 255) // 256)
            self.words += 4 * offsets
            move = (y, center, radius, active, target, best, steps[t], has[t],
                    self.seed, self.offset, stride_p, n, m)
            self.device.launch(_DRAWS, "displace", move, (m + 255) // 256)
            self.words += 4 * angles

    def sample(self, n, *, low=0, high=None, double=False, clocks=None):
        d = self.device
        kind = 0 if high is not None else (2 if double else 1)
        width = int(high) - int(low) if high is not None else 1
        if not 0 < width < 1 << 64:
            raise ValueError("Invalid random-integer range")
        if clocks is None:
            out = d.allocate(n * (4 if kind == 1 else 8))
        else:
            kind, out = 3, clocks
        if n:
            count = 2 if kind >= 2 or (not kind and width >= (1 << 28)) else 4
            stride, rounds = self._layout(n, count)
            d.launch(
                _DRAWS,
                "sampling",
                (self.seed, self.offset, kind, U(width), U(int(low)), U(n), out),
                stride // 256,
            )
            self.words += 4 * rounds
        return out

    def permute(self, n, order):
        # Match the integer key domain, sort its low bits, then undo the
        # bias of a stable sort even where more than two keys are equal.
        if n < 0 or n >= (1 << 31) - 1:
            raise ValueError("Invalid permutation length")
        bits = min(64, math.ceil(math.log2(n - (6.0 * n * n + 1) / (12 * math.log(0.9)))))
        width = (1 << (32 if bits <= 32 else 64)) - 1
        word = self.sample(n, high=width)
        key, ids = order(word, bits)
        self.device.launch(_DRAWS, "equal_keys", (self.seed, self.offset, n, key, ids), (n + 255) // 256)
        self.words += 4 * ((n + 3) // 4)
        return ids

    def choose(self, n, table, k):
        span, rounds = self._layout(k, 4) if n == 1 else (0, 1)
        out = self.device.allocate(n * 8)
        self.device.launch(
            _DRAWS, "categories", (self.seed, self.offset, n, k, table, out, span), (n + 255) // 256
        )
        self.words += 4 * rounds
        return out


class HostGenerator:
    def __init__(self, seed):
        self.mt = np.random.RandomState(int(seed) & ((1 << 32) - 1))
        self.tail = None

    def word(self, n, wide):
        raw = self.mt.randint(0, 1 << 32, n * (2 if wide else 1), dtype=np.uint32)
        if not wide:
            return raw
        return np.left_shift(raw[::2].astype(np.uint64), 32) | raw[1::2]

    def integers(self, n, low, high):
        width = int(high) - int(low)
        if width <= 0:
            raise ValueError("Invalid random-integer range")
        word = self.word(n, width >= 1 << 28)
        return (word % width).astype(np.int64) + np.int64(low)

    def uniform(self, n, double=False):
        b = 53 if double else 24
        return (self.word(n, double) & ((1 << b) - 1)).astype(np.float64 if double else np.float32) * (
            2.0**-b
        )

    def permutation(self, n, prefix=None):
        if prefix is None:
            prefix = n
        if not 0 <= prefix <= n:
            raise ValueError("Invalid permutation coordinates")
        if n >= ((1 << 32) - 1) // 20:
            take = min(max(0, n - 1), prefix)
            draws = self.word(take, True)
            target = {}
            out = np.empty(prefix, dtype=np.int64)
            for i, x in enumerate(draws):
                j = i + int(x) % (n - i)
                out[i] = target.get(j, j)
                target[j] = target.pop(i, i)
            if prefix > take:
                out[take] = target.get(take, take)
            return out
        take = min(max(0, n - 1), prefix)
        draws = self.word(take, False)
        # A prefix is final after exactly that many swaps; advance the MT
        # state over the rest without constructing the whole permutation.
        for begin in range(take, n - 1, 1 << 20):
            self.word(min(n - 1 - begin, 1 << 20), False)
        from .. import _host
        out = np.empty(prefix, dtype=np.int64)
        if prefix == n and _host.invoke("permute", (draws, out)):
            return out
        target = {}
        for i, x in enumerate(draws):
            j = i + int(x) % (n - i)
            out[i] = target.get(j, j)
            target[j] = target.pop(i, i)
        if prefix > take:
            out[take] = target.get(take, take)
        return out

    def normal(self, n, double=False):
        dtype = np.float64 if double else np.float32
        if n < 16:
            values = []
            if self.tail is not None and n:
                values.append(self.tail)
                self.tail = None
            while len(values) < n:
                x, y = self.uniform(2, True)
                angle = 2 * math.pi * x
                r = math.sqrt(-2.0 * math.log1p(-y))
                values.extend([r * math.cos(angle), r * math.sin(angle)])
            if len(values) > n:
                self.tail = values.pop()
            return np.asarray(values, dtype=dtype)

        def transform(u):
            b = u.reshape(-1, 16)
            r = np.sqrt(-2 * np.log(1.0 - b[:, :8]))
            a = dtype(2 * math.pi) * b[:, 8:]
            b[:, :8] = r * np.cos(a)
            b[:, 8:] = r * np.sin(a)

        v = self.uniform(n, double)
        transform(v[: n // 16 * 16])
        if n % 16:
            v[-16:] = self.uniform(16, double)
            transform(v[-16:])
        return v
