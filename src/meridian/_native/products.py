"""Full-precision matrix operations."""

from __future__ import annotations

import ctypes as ct
import numpy as np
from .driver import DeviceFull, P


_MATH = r"""
// One 64-by-64 output rectangle. Transpose the load, not the input.
// Padding is arithmetic zero. Every output is one ordered dot product.
template <class T,bool direct=false,class Output=T,bool norms_first=false,bool root=false>
__device__ __forceinline__ void product(const T* A, const T* B, const T* bias, Output* C,
        int m, int n, int k, long long ai, long long aj, long long bi, long long bj,
        long long ia, long long ib, T alpha, const T* row=nullptr) {
    __shared__ T sa[16][65], sb[16][65];
    int t=threadIdx.x, x=(t%16), y=t/16;
    int r0=blockIdx.y*64, c0=blockIdx.x*64;
    A+=blockIdx.z*ia; B+=blockIdx.z*ib; C+=(long long)blockIdx.z*m*n;
    T sum[4][4]={};
    for(int b0=0;b0<k;b0+=16) {
        #pragma unroll
        for(int q=t;q<16*64;q+=256) {
            int r=aj==1?q/16:q%64, v=aj==1?q%16:q/64;
            int c=bi==1?q/16:q%64, u=bi==1?q%16:q/64;
            sa[v][r]=(r0+r<m && b0+v<k) ? A[(r0+r)*ai+(b0+v)*aj] : 0;
            sb[u][c]=(c0+c<n && b0+u<k) ? B[(b0+u)*bi+(c0+c)*bj] : 0;
        }
        __syncthreads();
        #pragma unroll
        for(int p=0;p<16;p++) {
            #pragma unroll
            for(int i=0;i<4;i++) {
                T a=sa[p][y+16*i];
                #pragma unroll
                for(int j=0;j<4;j++) {
                    T b=sb[p][x+16*j];
                    if(direct){T u=a-b;sum[i][j]+=u*u;}
                    else sum[i][j]+=a*b;
                }
            }
        }
        __syncthreads();
    }
    #pragma unroll
    for(int i=0;i<4;i++) {
        int r=r0+y+16*i;
        #pragma unroll
        for(int j=0;j<4;j++) {
            int c=c0+x+16*j;
            if (r<m && c<n) {
                // The three consumers add these terms in different orders.
                T z;
                if(norms_first) {
                    float xy=__fmul_rn(alpha,sum[i][j]+0.f);
                    z=__fadd_rn(row[r]+bias[c],xy);
                }else{
                    z=alpha*sum[i][j]+(bias ? bias[c] : 0);
                    if(row)z+=row[r];
                }
                C[(long long)r*n+c]=root ? sqrt(z<0?T(0):z) : z;
            }
        }
    }
}
#define ENTRY(N,T) extern "C" __global__ void N(const T* a,const T* b,const T* x,T* c,int m,int n,int k,long long ai,long long aj,long long bi,long long bj,long long ia,long long ib,T alpha) {product<T>(a,b,x,c,m,n,k,ai,aj,bi,bj,ia,ib,alpha);}
ENTRY(smt,float)
ENTRY(dmt,double)
extern "C" __global__ void center_distance(const double* x, const double* centers,
        const double* x2, const double* c2, float* out, int m, int n, int d) {
    product<double,false,float>(x,centers,c2,out,m,n,d,d,1,1,d,0,0,-2.,x2);
}

extern "C" __global__ void sample_distance(const float* x, const float* centers,
        const float* x2, const float* c2, float* out, int m, int n, int d) {
    product<float,false,float,true>(x,centers,c2,out,m,n,d,d,1,1,d,0,0,-2.f,x2);
}
extern "C" __global__ void target_distance(const float* x, const float* centers,
        const float* x2, const float* c2, float* out, int m, int n, int d) {
    product<float,false,float,false,true>(x,centers,c2,out,m,n,d,d,1,1,d,0,0,-2.f,x2);
}

// A direct Euclidean pair uses one block. Each lane accumulates strided
// coordinates. Reduce each warp before reducing the eight partial sums.
template<class T> __device__ __forceinline__ T total(T x){
    #pragma unroll
    for(int step=16;step;step>>=1)x+=__shfl_down_sync(0xffffffffu,x,step);
    return x;
}
template<class T> __device__ __forceinline__ void distances(const T* A,const T* B,T* out,
        int m,int n,int k,long long ai,long long aj,long long bi,long long bj,
        long long ia,long long ib,long long count){
    __shared__ T partial[8];
    for(long long p=blockIdx.x;p<count;p+=gridDim.x){
        long long coord=p/n,batch=coord/m;
        const T* x=A+batch*ia+(coord%m)*ai;
        const T* y=B+batch*ib+(p%n)*bj;
        T sum=0;
        for(long long s=threadIdx.x;s<k;s+=blockDim.x){T z=x[s*aj]-y[s*bi];sum+=z*z;}
        sum=total(sum);
        if(!(threadIdx.x%32))partial[threadIdx.x/32]=sum;
        __syncthreads();
        if(threadIdx.x<32){
            T answer=total(threadIdx.x<8?partial[threadIdx.x]:T(0));
            if(!threadIdx.x)out[p]=sqrt(answer);
        }
        __syncthreads();
    }
}
#define DIST(name,T) extern "C" __global__ void name(const T* a,const T* b,T* c,int m,int n,int k,long long ai,long long aj,long long bi,long long bj,long long ia,long long ib,long long nout) {distances(a,b,c,m,n,k,ai,aj,bi,bj,ia,ib,nout);}
DIST(sdist,float) DIST(ddist,double)

// The same two-level reduction for short rows. Each group computes
// the (at most two) nonempty warp sums, then adds them as above.
template<class T> __device__ __forceinline__ void short_pairs(const T* A,const T* B,T* out,
        int m,int n,int k,long long ai,long long aj,long long bi,long long bj,
        long long ia,long long ib,long long count,int width){
    int lane=threadIdx.x%width;
    for(long long p=((long long)blockIdx.x*blockDim.x+threadIdx.x)/width;
            p<count;p+=(long long)gridDim.x*blockDim.x/width){
        long long coord=p/n,batch=coord/m;
        const T* x=A+batch*ia+(coord%m)*ai;
        const T* y=B+batch*ib+(p%n)*bj;
        T a=0,b=0;
        if(lane<k){T z=x[lane*aj]-y[lane*bi]; a=z*z;}
        if(lane+32<k){T z=x[(lane+32)*aj]-y[(lane+32)*bi]; b=z*z;}
        unsigned mask=(0xffffffffu>>(32-width))<<((threadIdx.x%32)-lane);
        for(int s=width/2;s;s>>=1){
            a+=__shfl_down_sync(mask,a,s,width);
            if(k>32)b+=__shfl_down_sync(mask,b,s,width);
        }
        if(!lane)out[p]=sqrt(a+b);
    }
}
#define SHORT(name,T) extern "C" __global__ void name(const T* a,const T* b,T* c,int m,int n,int k,long long ai,long long aj,long long bi,long long bj,long long ia,long long ib,long long nout,int w) {short_pairs(a,b,c,m,n,k,ai,aj,bi,bj,ia,ib,nout,w);}
SHORT(short_sdist,float) SHORT(short_ddist,double)


__device__ __forceinline__ void product(int* v, int2 a, int2 b, int2 x) {
    asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
                 "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+r"(v[0]), "+r"(v[1]), "+r"(v[2]), "+r"(v[3])
        : "r"(a.x), "r"(b.x), "r"(a.y), "r"(b.y), "r"(x.x), "r"(x.y));
}
// x = p (a + b/128) + e. Keep signed bytes a,b; p is a power of two.
// Quantization is used only to bound distances. The clipping error of
// either digit is included in rho, the upper bound on the residual norm.
struct Info { float p,n2min,n2max,r,rho,b; };
__device__ __forceinline__ long long address(int i,int t,int s,int w){
    return ((long long)(i/8)*w+t)*32+(i%8)*4+s;
}
extern "C" __global__ void encode(const float* x, int4* code,Info* out,int n,int d,int chunks){
    int i=((long long)blockIdx.x*blockDim.x+threadIdx.x)/4,lane=threadIdx.x%4;
    if(i>=n)return;
    x+=(long long)i*d;
    float top=0.f;
    for(int j=lane;j<d;j+=4)top=fmaxf(top,fabsf(x[j]));
    for(int b=2;b;b>>=1)top=fmaxf(top,__shfl_xor_sync(15u<<(threadIdx.x&28),top,b,4));
    float p=__int_as_float(max(1,(__float_as_int(top)>>23)-6)<<23);
    double mn=0.,mx=0.,loss=0.,tail=0.;
    for(int t=0;t<chunks;t++){
        int4 z;
        #pragma unroll
        for(int h=0;h<2;h++){
            unsigned lo=0,hi=0;
            #pragma unroll
            for(int j=0;j<4;j++){
                int f=t*32+h*16+4*lane+j;
                double v=f<d ? x[f] : 0.;
                double scaled=v/p;
                int a=min(127,max(-127,__double2int_rn(scaled)));
                int b=min(127,max(-127,__double2int_rn((scaled-a)*128.)));
                double rem=v-(a+b/128.)*p, last=b/128.*p;
                mn=__fma_rd(v,v,mn);mx=__fma_ru(v,v,mx);
                loss=__fma_ru(rem,rem,loss);tail=__fma_ru(last,last,tail);
                hi|=(unsigned(a)&255u)<<(8*j);
                lo|=(unsigned(b)&255u)<<(8*j);
            }
            if(h){z.y=hi;z.w=lo;}else{z.x=hi;z.z=lo;}
        }
        code[address(i,t,lane,chunks)]=z;
    }
    unsigned mask=15u<<(threadIdx.x&28);
    for(int b=2;b;b>>=1){
        mn=__dadd_rd(mn,__shfl_xor_sync(mask,mn,b,4));
        mx=__dadd_ru(mx,__shfl_xor_sync(mask,mx,b,4));
        loss=__dadd_ru(loss,__shfl_xor_sync(mask,loss,b,4));
        tail=__dadd_ru(tail,__shfl_xor_sync(mask,tail,b,4));
    }
    if(!lane)out[i]={p,__double2float_rd(mn),__double2float_ru(mx),__double2float_ru(__dsqrt_ru(mx)),
                     __double2float_ru(__dsqrt_ru(loss)),__double2float_ru(__dsqrt_ru(tail))};
}
__device__ __forceinline__ int2 hi(int4 a){return make_int2(a.x,a.y);}
__device__ __forceinline__ int2 lo(int4 a){return make_int2(a.z,a.w);}
__device__ __forceinline__ float2 enclose(const Info& a,const Info& b,int whole,int cross){
    // D = p p' (a.a' + (a.b' + b.a')/128). The product terms here
    // are exact signed integers. Adding the missing b.b' and the two
    // residual vectors costs at most the three Cauchy bounds below.
    float upper=__fmaf_ru(1.f/128,__int2float_ru(cross),__int2float_ru(whole));
    float lower=__fmaf_rd(1.f/128,__int2float_rd(cross),__int2float_rd(whole));
    float err=__fmaf_ru(a.rho,b.r,__fmaf_ru(b.rho,__fadd_ru(a.r,a.rho),__fmul_ru(a.b,b.b)));
    float plus=__fadd_ru(__fmul_ru(__fmul_ru(upper,a.p),b.p),err);
    float minus=__fadd_rd(__fmul_rd(__fmul_rd(lower,a.p),b.p),-err);
    float x=__fmaf_rd(-2.f,plus,__fadd_rd(a.n2min,b.n2min));
    float y=__fmaf_ru(-2.f,minus,__fadd_ru(a.n2max,b.n2max));
    return make_float2(fmaxf(x,0.f),isfinite(y)?y:__int_as_float(0x7f800000));
}
extern "C" __global__ void encoded(const int4* Q,const int4* X,const Info* qa,const Info* xa,
                                  float2* out,int m,int n,int w){
    int lane=threadIdx.x&31,warp=threadIdx.x/32,g=lane/4,s=lane%4;
    int i0=blockIdx.y*64+32*(warp/4),j0=blockIdx.x*128+32*(warp%4);
    if(i0>=m||j0>=n)return;
    int sum[2][4][4]={},cross[2][4][4]={};
    for(int t=0;t<w;t++){
        int4 a[4],b[4];
        #pragma unroll
        for(int h=0;h<4;h++){
            a[h]=Q[address(min(i0+g+8*h,m-1),t,s,w)];
            b[h]=X[address(min(j0+g+8*h,n-1),t,s,w)];
        }
        #pragma unroll
        for(int i=0;i<2;i++){
            #pragma unroll
            for(int j=0;j<4;j++){
                product(sum[i][j],hi(a[2*i]),hi(a[2*i+1]),hi(b[j]));
                product(cross[i][j],hi(a[2*i]),hi(a[2*i+1]),lo(b[j]));
                product(cross[i][j],lo(a[2*i]),lo(a[2*i+1]),hi(b[j]));
            }
        }
    }
    #pragma unroll
    for(int r=0;r<4;r++){
        int i=i0+g+8*r;
        if(i>=m)continue;
        Info a=qa[i];
        #pragma unroll
        for(int k=0;k<8;k++){
            int j=j0+8*(k/2)+2*s+(k%2);
            if(j<n){
                int l=2*(r%2)+(k%2);
                out[(long long)i*n+j]=enclose(a,xa[j],sum[r/2][k/2][l],cross[r/2][k/2][l]);
            }
        }
    }
}
// Shortlist using direct differences, not a subtraction of large norms.
extern "C" __global__ void rough(const float* Q,const float* X,float* D,int m,int n,int d,
                                 const int* retry){
    if(retry && !retry[blockIdx.y])return;
    product<float,true>(Q,X,nullptr,D,m,n,d,d,1,1,d,0,0,1.f);
}

// The k-th smallest of one witness per lane bounds the k-th estimate.
// Keep *all* potentially competitive rows, in as many passes as needed.
// Each exact sum sees the same warp reduction regardless of a spill.
extern "C" __global__ void neighbors(const float* Q,const float* X,const float* estimate,
                                     long long* ids,float* radius,int n,int d,int k,int first,
                                     int* retry,int packed){
    if(!packed && retry && !retry[blockIdx.x/64])return;
    constexpr int threads=256, space=2*threads;
    const int t=threadIdx.x,lane=t%32,warp=t/32;
    const int self=first<0?-1:first+int(blockIdx.x);
    const long long r=blockIdx.x;
    const float* q=Q+r*d;
    const float* row=estimate+(packed?2:1)*r*n;
    __shared__ float witness[threads], limit;
    __shared__ int who[space],used;
    __shared__ double dist[space];
    float best=__int_as_float(0x7f800000);
    for(long long j=t;j<n;j+=threads)if(j!=self)best=fminf(best,row[packed?2*j+1:j]);
    witness[t]=best;
    __syncthreads();
    int before=0;
    #pragma unroll 8
    for(int i=0;i<threads;i++)before+=witness[i]<best || (witness[i]==best && i<t);
    if(before==k-1){
        // In the packed case the witness is an upper bound in real
        // arithmetic. A float ulp on each side exceeds the error of the
        // final warp sum of double squares (d < 2^17); allow equality.
        if(packed)limit=__fmul_ru(best,1.f+0x1p-22f);
        else {
        // g/(1-g) covers the differences, products and ordered sum;
        // two unit roundoffs per operation, including conversion and
        // the much smaller double reduction error. Allow underflow.
        double g=(d+4.)*0x1p-23, b=4.*(d+4.)*0x1p-126;
        limit=(g<0.5 ? __double2float_ru(__ddiv_ru(__dadd_ru(best,b),1.-2.*g)+b)
                     : __int_as_float(0x7f800000));
        }
    }
    long long next=t;
    int keep=0;
    while(true){
        if(!t)used=keep;
        __syncthreads();
        for(;next<n;next+=threads){
            if(next==self || row[packed?2*next:next]>limit)continue;
            int pos=atomicAdd(&used,1);
            if(pos>=space)break;  // this lane resumes here on the next pass
            who[pos]=int(next);
        }
        __syncthreads();
        const int size=min(used,space);
        const bool more=used>space;
        // A wide interval can admit nearly everything. Re-evaluate that
        // whole query tile with direct differences; never truncate a list.
        if(packed && more){
            if(!t)atomicExch(retry+blockIdx.x/64,1);
            return;
        }
        for(int j=keep+warp;j<size;j+=threads/32){
            const float* x=X+(long long)who[j]*d;
            double z=0.;
            for(long long b=lane;b<d;b+=32){double u=double(x[b])-q[b];z+=u*u;}
            double sum=total(z);
            if(lane==0)dist[j]=sum;
        }
        __syncthreads();
        int place[2],id[2];double val[2];
        #pragma unroll
        for(int h=0;h<2;h++){
            int p=t+h*threads;
            place[h]=k;
            if(p<size){
                double z=val[h]=dist[p];int j=id[h]=who[p],rank=0;
                #pragma unroll 8
                for(int u=0;u<size;u++)rank+=dist[u]<z || (dist[u]==z && who[u]<j);
                place[h]=rank;
            }
        }
        __syncthreads();
        #pragma unroll
        for(int h=0;h<2;h++)if(place[h]<k){
            if(more){dist[place[h]]=val[h];who[place[h]]=id[h];}
            else{ids[r*k+place[h]]=id[h];radius[r*k+place[h]]=float(sqrt(val[h]));}
        }
        if(!more)break;
        keep=k;
        __syncthreads();
    }
}


// Direct differences only. A common translation can make both norm
// expansions lose all the significant bits of a nonzero distance.
extern "C" __global__ void cross_distance(const double* x,const double* centers,
                                          double* out,int m,int n,int d){
    product<double,true,double,false,true>(x,centers,nullptr,out,m,n,d,d,1,1,d,0,0,1.);
}
extern "C" __global__ void distortion_kl(const double* dist,const double* y,const double* z,
        const double* mass,double* out,int n,int dim,double iscale,double rscale,double eps){
    int i=blockIdx.x,t=threadIdx.x;
    double kl=0,wt=0;
    for(long long j=t;j<n;j+=blockDim.x){
        double s=0;
        for(int k=0;k<dim;k++){
            double a=y[(long long)i*dim+k]-z[j*dim+k];
            s+=a*a;
        }
        double a=dist[(long long)i*n+j]/iscale,b=sqrt(s)/rscale;
        double p=1./(1.+a*a),q=1./(1.+b*b);
        double loss=p*log((p+eps)/(q+eps))+(1.-p)*log((1.-p+eps)/(1.-q+eps));
        wt+=mass[j]; kl+=loss*mass[j];
    }
    __shared__ double sum[8],norm[8];
    kl=total(kl); wt=total(wt);
    if(t%32==0){sum[t/32]=kl;norm[t/32]=wt;}
    __syncthreads();
    if(t<32){
        kl=total(t<8?sum[t]:0.);wt=total(t<8?norm[t]:0.);
        if(!t)out[i]=kl/fmax(wt,1.e-12);
    }
}

extern "C" __global__ void normalise(float *y, long long size, float factor) {
    long long i=(long long)blockIdx.x*blockDim.x+threadIdx.x;
    if (i<size) y[i]*=factor;
}
"""


def distortion(x, y, state, input_scale, map_scale, *, from_dist):
    """All landmark pairs and their mass-weighted Bernoulli KL, in double."""
    dev = x.gpu
    rows, dim = y.shape
    z, mass = state["Z_ref"], state["m_tilde"]
    n = len(z)
    if len(x) != rows or z.shape != (n, dim) or mass.shape != (n,):
        raise ValueError("Inconsistent map and mass shapes")
    if not rows or not n:
        return y.new_zeros(rows)
    if from_dist:
        if x.shape != (rows, n):
            raise ValueError("Inconsistent distance table")
        dist = x.double().contiguous()
    else:
        d = x.shape[1]
        cent = state["mac_c"]
        if x.shape != (rows, d) or cent.shape != (n, d):
            raise ValueError("Inconsistent landmark features")
        dist = y.new_empty((rows, n), dtype=np.float64)
        args = x.double().contiguous(), cent.double().contiguous(), dist, rows, n, d
        dev.launch(_MATH, "cross_distance", args, ((n + 63) // 64, (rows + 63) // 64))
        del args
    out = dist.new_empty(rows)
    eps = np.finfo(y.dtype).eps
    args = (dist, y.double().contiguous(), z.double().contiguous(), mass.double().contiguous(), out,
            n, dim, ct.c_double(input_scale), ct.c_double(map_scale), ct.c_double(eps))
    dev.launch(_MATH, "distortion_kl", args, rows)
    return out.to(y.dtype)


def _bands(m, n, d):
    # Exact signed accumulation of the two cross products. Choose encoded
    # tiles only if they save traffic: full vs two-byte input rectangles,
    # plus one write and two reads of each estimate and all setup bytes.
    if 2 * 127**2 * d >= 1 << 31:
        return False
    size = ((d + 31) // 32) * 32
    height = (m + 63) // 64
    plain = 4 * d * (n * height + m * ((n + 63) // 64)) + 12 * m * n
    coded = 2 * size * (n * height + m * ((n + 127) // 128)) + 24 * m * n
    return coded + (8 * d + 2 * size + 24) * (m + n) < plain


def _reserve(x, w, width):
    def buffers(n):
        code = x.new_empty(((n + 7) // 8, w, 32, 4), dtype=np.int32)
        return code, x.new_empty((n, 6))

    return buffers(len(x)), buffers(width), x.new_empty(((width + 63) // 64,), dtype=np.int32)


def nearest(X, Q, k, first=-1):
    """Rank by (squared distance in double, reference index), in bounded tiles."""
    n, d = X.shape
    if (
        not X.is_cuda
        or X.gpu is not Q.gpu
        or X.dtype != np.float32
        or Q.dtype != X.dtype
        or Q.ndim != 2
        or Q.shape[1] != d
        or not 0 < d
        or max(n, d) >= 1 << 31
        or not 1 <= k <= min(256, n - (first >= 0))
        or (first >= 0 and first + len(Q) > n)
    ):
        raise ValueError("Invalid direct CUDA search shape or operand")
    x = X.contiguous()
    ids = Q.new_empty((len(Q), k), dtype=np.int64)
    dist = Q.new_empty((len(Q), k))
    coded = Q.is_contiguous() and _bands(len(Q), n, d)
    width = max(1, min(4096, (1 << 26) // (n * (2 if coded else 1))))
    width = min(width, len(Q))
    if not width:
        return ids, dist
    rough = Q.new_empty((width, n, 2 if coded else 1))
    gpu = X.gpu
    w = (d + 31) // 32
    if coded:
        try:
            (xb, xm), (qb, qm), retry = _reserve(x, w, width)
        except DeviceFull:
            coded = False
        if coded:
            gpu.launch(_MATH, "encode", (x, xb, xm, n, d, w), (n + 63) // 64)
    for a in range(0, len(Q), width):
        q = Q[a : a + width].contiguous()
        m = len(q)
        args = q, x, rough, ids[a:], dist[a:], n, d, k, first + a if first >= 0 else -1
        if coded:
            retry.zero_()
            gpu.launch(_MATH, "encode", (q, qb, qm, m, d, w), (m + 63) // 64)
            gpu.launch(
                _MATH, "encoded", (qb, xb, qm, xm, rough, m, n, w), ((n + 127) // 128, (m + 63) // 64, 1)
            )
            gpu.launch(_MATH, "neighbors", (*args, retry, 1), m)
        # Once a packed tile has been consumed, reuse the same buffer as
        # a plain matrix. Its physical row stride is now n, not 2*n.
        mask = retry if coded else None
        gpu.launch(_MATH, "rough", (q, x, rough, m, n, d, mask), ((n + 63) // 64, (m + 63) // 64, 1))
        gpu.launch(_MATH, "neighbors", (*args, mask, 0), m)
    return ids, dist


def center_distances(x, centers, x2, c2, *, kind="center"):
    """Expansion in the caller's original precision and addition order."""
    kernel = {"center": "center_distance", "sample": "sample_distance", "target": "target_distance"}[kind]
    dtype = np.float64 if kind == "center" else np.float32
    m, n, d = len(x), len(centers), x.shape[1]
    if (x.shape != (m,d) or centers.shape != (n,d) or x2.shape != (m,) or c2.shape != (n,)
            or any(a.dtype != dtype or a.gpu is not x.gpu for a in (x, centers, x2, c2))):
        raise ValueError("Invalid center distance layout")
    out = x.new_empty((m, n), dtype=np.float32)
    x, centers = x.contiguous(), centers.contiguous()
    x2, c2 = x2.contiguous(), c2.contiguous()
    # The y grid has 65535 blocks. Never split a dot or a norm reduction.
    step = 64 * 65535
    for first in range(0, m, step):
        height = min(step, m - first)
        args = x[first:], centers, x2[first:], c2, out[first:], height, n, d
        x.gpu.launch(_MATH, kernel, args, ((n+63)//64, (height+63)//64))
    return out


def dot(dev, a, b, shape, strides, dtype, bias=None, alpha=1.0, distances=False, batches=1):
    """M x K by K x N over explicit element strides and batch strides."""
    m, n, k = map(int, shape)
    single = dtype == np.float32
    if not single and dtype != np.float64:
        raise TypeError("Expected float32 or float64")
    if min(m, n, k, batches) < 0 or max(m, n, k) >= 1 << 31:
        raise ValueError("Unsupported matrix extent")
    out = dev.allocate(batches * m * n * (4 if single else 8))
    if not m * n * batches:
        return out
    key = ("s" if single else "d") + ("dist" if distances else "mt")
    ai, aj, bi, bj, ia, ib = (ct.c_longlong(int(x)) for x in strides)
    if distances:
        count = batches * m * n
        args = a, b, out, m, n, k, ai, aj, bi, bj, ia, ib, ct.c_longlong(count)
        groups = count
        if k <= 2 * 32:
            width = min(32, 1 << (max(k, 1) - 1).bit_length())
            groups = (count * width + 255) // 256
            key, args = "short_" + key, (*args, width)
        dev.launch(_MATH, key, args, min(groups, (1 << 31) - 1))
        return out
    # Optional lazy cuBLAS GEMM for wide/large contiguous or transposed products
    # (never opens libcublas on ordinary small-D workloads; falls back cleanly if absent).
    if batches == 1 and bias is None and k > 1024 and m * n * k >= (1 << 24):
        ai_i, aj_i, bi_i, bj_i = map(int, strides[:4])
        a_ok = (aj_i == 1 and (m == 1 or ai_i >= k)) or (ai_i == 1 and (k == 1 or aj_i >= m))
        b_ok = (bj_i == 1 and (k == 1 or bi_i >= n)) or (bi_i == 1 and (n == 1 or bj_i >= k))
        if a_ok and b_ok and dev.planner is None:
            cb = dev.cublas()
            if cb is not None:
                _, handle, sgemm, dgemm, _ = cb
                op_a = 0 if aj_i == 1 else 1
                lda = max(ai_i if aj_i == 1 else aj_i, k if aj_i == 1 else m, 1)
                op_b = 0 if bj_i == 1 else 1
                ldb = max(bi_i if bj_i == 1 else bj_i, n if bj_i == 1 else k, 1)
                c_type = ct.c_float if single else ct.c_double
                c_alpha, c_beta = c_type(alpha), c_type(0.0)
                gemm = sgemm if single else dgemm
                st = gemm(handle, op_b, op_a, n, m, k, ct.byref(c_alpha),
                          b.data_ptr(), ldb, a.data_ptr(), lda, ct.byref(c_beta), out.data_ptr(), max(n, 1))
                if st == 0:
                    return out
    scale = ct.c_float(alpha) if single else ct.c_double(alpha)
    # The y- and z-grid dimensions are each at most 65535. Offset whole
    # batches and groups of rows; never split an individual dot product.
    byte = 4 if single else 8
    for h in range(0, batches, 65535):
        for r in range(0, m, 64 * 65535):
            front = min(64 * 65535, m - r)
            at = P(a.data_ptr() + byte * (h * ia.value + r * ai.value))
            bt = P(b.data_ptr() + byte * h * ib.value)
            dest = P(out.data_ptr() + byte * n * (h * m + r))
            if front < m and batches > 1:
                raise ValueError("Excessive batched matrix height")
            args = at, bt, bias, dest, front, n, k, ai, aj, bi, bj, ia, ib, scale
            dev.launch(_MATH, key, args, ((n + 63) // 64, (front + 63) // 64, min(batches - h, 65535)))
    return out
