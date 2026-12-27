// Exact center-subtracted float32 list search. Pack consecutive candidates
// into SIMD lanes, never parts of one dot product. Each list is visited in
// increasing list id and its points in input order, including at a tie.
#pragma once
#include "packet.hpp"
#include "places.hpp"
#include "pairwise.hpp"

namespace meridian::search {
constexpr int rows=8, lanes=16;

inline float norm(const float* x,int n) {
    return contiguous_sum<float>(n,[&](int j) { return sq(x[j]); });
}

inline void insert(float raw,int q,int p,int k,float* d,int* id) {
    float value=max(raw,0.f);
    if(q==p || !(value<d[k-1])) return;
    int t=k-1;
    while(t>0 && (value<d[t-1] || (value==d[t-1] && p<id[t-1]))) --t;
    // A repeated probe offers the same id at the same distance.
    if(t && id[t-1]==p) return;
    std::memmove(d+t+1,d+t,(k-1-t)*sizeof(float));
    std::memmove(id+t+1,id+t,(k-1-t)*sizeof(int));
    d[t]=value;
    id[t]=p;
}

MERIDIAN_MULTIVERSION static void scan(const float* __restrict__ xs,const float* __restrict__ norms,
        const int* q, int m, const float* __restrict__ bank,int n,int d,int first,
        float* __restrict__ D,int* __restrict__ ids,int k) {
    float edge[rows];
    for(int i=0;i<m;i++) edge[i]=D[I(q[i])*k+k-1];
    for(int j=0;j<n;j+=lanes) {
        const float* z=bank+I(j)*(d+1);
        alignas(64) float sums[rows][lanes]{};
        for(int t=0;t<d;t++) {
            auto y=z+I(t)*lanes;
            #pragma GCC unroll 8
            for(int i=0;i<rows;i++) {
                float u=xs[I(i)*d+t];
                #pragma omp simd
                for(int l=0;l<lanes;l++) sums[i][l]=std::fma(u,y[l],sums[i][l]);
            }
        }
        auto squares=z+I(d)*lanes;
        for(int i=0;i<m;i++) {
            U mask=0;
            #pragma omp simd reduction(|:mask)
            for(int l=0;l<lanes;l++) {
                float s=std::fma(-2.f,sums[i][l],norms[i]+squares[l]);
                sums[i][l]=s;
                mask|=(s<edge[i])?1u<<l:0u;
            }
            if(!mask) continue;
            I p=I(q[i])*k;
            while(mask) {
                int l=std::countr_zero(mask);
                mask&=mask-1;
                if(j+l<n) insert(sums[i][l],q[i],first+j+l,k,D+p,ids+p);
            }
            edge[i]=D[p+k-1];
        }
    }
}

// A signed-byte dot product supplies only a lower bound. Candidate
// distances always come from scan()'s original ordered, float32 FMAs.
#if MERIDIAN_PACKET
namespace bytes {
constexpr int max_code=127, bias=128;
struct Packet { float step,lower; };

struct Enclosure {
    double gamma,eta,ratio,error;
    explicit Enclosure(int d) {
        // Machine epsilon is twice the unit roundoff. The spare factor
        // also covers evaluating these short bounds in binary64.
        constexpr double eps=std::numeric_limits<float>::epsilon();
        const double stages=2.0*d+4;
        gamma=stages*eps/(1-stages*eps);
        eta=stages*double(std::numeric_limits<float>::min())*(1+gamma);
        // Half a quantisation interval per coordinate, plus division
        // rounding (|x_i/h| <= 127/(1-eps)). Balance Young's inequality
        // using the ratio of the worst residual to the largest entry.
        double e=.5+max_code*eps/(1-eps)+eps;
        error=d*e*e;
        ratio=std::sqrt(error)/max_code;
    }
    float lower(float norm,float h) const {
        // A bounds ||x||^2, E bounds ||x-u||^2 for reconstruction u.
        // Expand x.y - u.v = x.(y-v) + y.(x-u) - (x-u).(y-v).
        // Young gives ||u||^2 <= A+t and 2 |x.y - u.v| <= t(x)+t(y).
        // Both rounded distance sums have at most 2d+4 stages and the
        // product h_x*h_y is normal. Charge gamma times each sum of
        // absolute terms plus eta for gradual underflow on either path.
        // L + gamma |L| <= norm - t - gamma(norm + 2A + t) - eta
        // then entails rounded_lower(x,y) <= rounded_distance(x,y).
        double A=(norm+eta)/(1-gamma),E=error*double(h)*h;
        double t=ratio*A+(1+1/ratio)*E;
        double b=norm-t-gamma*(norm+2*A+t)-eta;
        return std::nextafter(float(b/(1+std::copysign(gamma,b))),-INFINITY);
    }
};

struct Panel {
    int d,chunks;
    Enclosure bound;
    std::unique_ptr<U[]> codes,local;
    std::unique_ptr<int[]> correction;
    std::unique_ptr<float[]> step,lower;
    Panel(int dim,int capacity,int workers) : d(dim),chunks(ceil_div(d,4)),bound(d),
        codes(scratch<U>(capacity,chunks)),local(scratch<U>(I(workers)*rows,chunks)),
        correction(scratch<int>(1,capacity)),step(scratch<float>(1,capacity)),lower(scratch<float>(1,capacity)) {}

    U* work() const { return local.get()+I(omp_get_thread_num())*rows*chunks; }
    template<bool biased> Packet encode(const float*,float,U*,int&) const;
    void pack(const float*,float,int) const;
    void test(const float*,const float*,const int*,int,const float*,int,int,float*,int*,int) const;
};

#pragma GCC push_options
#pragma GCC target("avx512f,avx512dq,avx512bw,avx512vl,avx512vnni,fma")
using packet::V;
using packet::Id;
using packet::val;
template<bool biased> inline Packet Panel::encode(const float* x,float norm,U* out,int& shift) const {
    float limit=0;
    #pragma omp simd reduction(max:limit)
    for(int j=0;j<d;j++)limit=max(limit,std::fabs(x[j]));
    float h=limit/max_code;
    // Leave headroom for forming the score and its lower bound. A
    // non-normalisable or extreme row can never prune another row.
    // At the largest permitted d, gamma < 1/60, sqrt(E/A) < 1.02
    // (allowing one rounding of the maximum). Thus each reconstruction
    // has squared norm < 5*safe. Two dot products plus two norms total
    // < 12*safe in magnitude: allow the next binary power for headroom.
    constexpr float safe=std::numeric_limits<float>::max()/16;
    if(!(h>=std::sqrt(std::numeric_limits<float>::min()) && norm>=0 && norm<safe)) {
        std::fill_n(out,chunks,biased?0x80808080u:0u);
        shift=0;
        return {0,-INFINITY};
    }
    Id sum{};
    for(int j=0;j<d;j+=lanes) {
        int width=min(lanes,d-j);
        auto code=_mm512_cvt_roundps_epi32(packet::load(x+j,packet::prefix(width))/val(h),
                                         _MM_FROUND_TO_NEAREST_INT|_MM_FROUND_NO_EXC);
        if constexpr(biased)code=_mm512_add_epi32(code,_mm512_set1_epi32(bias));
        else sum=_mm512_add_epi32(sum,code);
        _mm_mask_storeu_epi32(out+j/4,(1u<<ceil_div(width,4))-1,_mm512_cvtepi32_epi8(code));
    }
    shift=-bias*_mm512_reduce_add_epi32(sum);
    float lo=bound.lower(norm,h);
    return {h,std::abs(lo)<safe?lo:-INFINITY};
}
inline void Panel::pack(const float* x,float norm,int j) const {
    auto tmp=work();
    auto q=encode<false>(x,norm,tmp,correction[j]);
    step[j]=q.step; lower[j]=q.lower;
    for(int b=0;b<chunks;b++) codes[(I(j/lanes)*chunks+b)*lanes+j%lanes]=tmp[b];
}
__attribute__((noinline)) inline void Panel::test(const float* xs,const float* norms,const int* q,
        int m,const float* bank,int n,int first,float* D,int* ids,int k) const {
    auto tmp=work();
    float cut[rows]{};Packet p[rows];
    for(int r=0;r<rows;r++) {
        if(r<m)cut[r]=D[I(q[r])*k+k-1];
        int unused;
        p[r]=encode<true>(xs+I(r)*d,r<m?norms[r]:0,tmp+I(r)*chunks,unused);
    }
    for(int j=0;j<n;j+=lanes) {
        Id offset=_mm512_loadu_si512(correction.get()+j),dot[rows];
        for(int r=0;r<rows;r++)dot[r]=offset;
        const U* tag=codes.get()+I(j)*chunks;
        for(int t=0;t<chunks;t++) {
            Id code=_mm512_loadu_si512(tag+t*lanes);
            #pragma GCC unroll 8
            for(int r=0;r<rows;r++) dot[r]=_mm512_dpbusd_epi32(dot[r],_mm512_set1_epi32(tmp[I(r)*chunks+t]),code);
        }
        V h=_mm512_loadu_ps(step.get()+j),lo=_mm512_loadu_ps(lower.get()+j);
        U live=0;
        #pragma GCC unroll 8
        for(int r=0;r<rows;r++) {
            V s=_mm512_fnmadd_ps(h*val(2*p[r].step),_mm512_cvtepi32_ps(dot[r]),lo+val(p[r].lower));
            live|=(_mm512_mask_cmp_ps_mask(packet::prefix(n-j),s,val(cut[r]),_CMP_NGE_UQ)!=0)<<r;
        }
        live&=(1u<<m)-1;
        while(live) {
            int r=std::countr_zero(live);live&=live-1;
            const float* z=bank+I(j)*(d+1),*x=xs+I(r)*d;
            V u{};
            for(int t=0;t<d;t++)u=_mm512_fmadd_ps(val(x[t]),_mm512_loadu_ps(z+t*lanes),u);
            V d2=_mm512_fnmadd_ps(val(2),u,val(norms[r])+_mm512_loadu_ps(z+d*lanes));
            unsigned mask=_mm512_mask_cmp_ps_mask(packet::prefix(n-j),d2,val(cut[r]),_CMP_LT_OQ);
            if(!mask)continue;
            auto dist=D+I(q[r])*k;auto places=ids+I(q[r])*k;
            alignas(64) float scores[lanes]; _mm512_store_ps(scores,d2);
            while(mask) {
                int l=std::countr_zero(mask);mask&=mask-1;
                insert(scores[l],q[r],first+j+l,k,dist,places);
            }
            cut[r]=dist[k-1];
        }
    }
}
#pragma GCC pop_options
} // namespace bytes
#endif

struct Engine {
#if MERIDIAN_PACKET
    std::unique_ptr<bytes::Panel> screen;
#endif

    int d,k,capacity,workers;
    float* dist;
    int* id;
    std::unique_ptr<float[]> storage,input;
    Engine(const Call& a,int dim,int count,int j): d(dim),k(a[j].cols()),workers(a.threads) {
        require(d>0 && k>0 && d<INT32_MAX && count>=0);
        int n=a[j].rows();
        dist=a[j].dest<float>(n,k); id=a[j+1].dest<int>(n,k);
        // A single panel is at most 8 MiB or one vector of feature rows.
        capacity=lanes*max(1,min(ceil_div(count,lanes),int((1<<21)/(I(lanes)*(d+1)))));
        storage=scratch<float>(capacity,d+1);
        input=scratch<float>(workers,I(rows)*d);
#if MERIDIAN_PACKET
        // Even intermediate unsigned-by-signed dot products must fit
        // in a 32-bit register. Longer rows use the ordinary FMA panel.
        if(d<=INT32_MAX/(255*bytes::max_code) && __builtin_cpu_supports("x86-64-v4") &&
                __builtin_cpu_supports("avx512vnni")) {
            screen=std::make_unique<bytes::Panel>(d,capacity,workers);
        }
#endif
    }
    void merge(const float* x,const int* q,int m,const float* y,int n,int first,
               const float* center=nullptr) const {
        if(m==0 || n==0) return;
        auto bank=storage.get();
        #pragma omp parallel num_threads(workers)
        {
            float* tmp=input.get()+I(omp_get_thread_num())*rows*d;
            for(I start=0;start<n;start+=capacity) {
                int total=int(min(I(n)-start,I(capacity)));
                #pragma omp for schedule(static)
                for(int j=0;j<total;j+=lanes) {
                    float* col=bank+I(j)*(d+1);
                    for(int l=0;l<lanes;l++) {
                        float norm2=INFINITY;
                        if(j+l<total) {
                            auto pt=y+(start+j+l)*d;
                            for(int b=0;b<d;b++) tmp[b]=center ? pt[b]-center[b]:pt[b];
                            norm2=norm(tmp,d);
                        }
                        for(int b=0;b<d;b++) col[I(b)*lanes+l]=(j+l<total)?tmp[b]:0;
                        col[I(d)*lanes+l]=norm2;
#if MERIDIAN_PACKET
                        if(screen)screen->pack(tmp,norm2,j+l);
#endif
                    }
                }
                #pragma omp for schedule(static)
                for(int r=0;r<m;r+=rows) {
                    int used=min(m-r,rows);
                    float norm2[rows];
                    for(int l=0;l<used;l++) {
                        auto pt=x+I(center?q[r+l]:r+l)*d;
                        auto v=tmp+I(l)*d;
                        for(int b=0;b<d;b++) v[b]=center?pt[b]-center[b]:pt[b];
                        norm2[l]=norm(v,d);
                    }
                    if(used<rows) std::fill(tmp+I(used)*d,tmp+I(rows)*d,0.f);
#if MERIDIAN_PACKET
                    if(screen) {
                        bool seed=true;
                        for(int j=0;j<used;j++) seed&=dist[I(q[r+j])*k+k-1]==INFINITY;
                        // With no incumbent there is no useful bound.
                        if(!seed) {
                            screen->test(tmp,norm2,q+r,used,bank,total,first+int(start),dist,id,k);
                            continue;
                        }
                    }
#endif
                    scan(tmp,norm2,q+r,used,bank,total,d,first+int(start),dist,id,k);
                }
            }
        }
    }
};

static void table(const Call& a) {
    int n=a[0].rows(),d=a[0].cols(),m=a[1].rows(),lists=a[2].rows(),width=a[3].cols();
    int first=a.n(0);
    require(first<=INT32_MAX-n && a[5].rows()==m);
    const float *x=a[0].mat<float>(n,d), *q=a[1].mat<float>(m,d), *c=a[2].mat<float>(lists,d);
    auto tab=a[3].mat<Code>(m,width);
    auto end=a[4].read<int>(I(lists)+1);
    require(end[0]==0 && end[lists]==n && std::is_sorted(end,end+lists+1));
    vector<I> p(lists+1);
    vector<int> last(lists,-1);
    for(int i=0;i<m;i++) for(int b=0;b<width;b++) {
        int l=tab[I(i)*width+b];
        require(l<lists);
        if(last[l]!=i) { p[l+1]++; last[l]=i; }
    }
    std::partial_sum(p.begin(),p.end(),p.begin());
    vector<I> at=p;
    std::fill(last.begin(),last.end(),-1);
    auto query=scratch<int>(1,p.back());
    for(int i=0;i<m;i++) for(int b=0;b<width;b++) {
        int l=tab[I(i)*width+b];
        if(last[l]!=i) { query[at[l]++]=i; last[l]=i; }
    }
    int largest=0;
    for(int l=0;l<lists;l++) largest=max(largest,end[l+1]-end[l]);
    Engine e(a,d,largest,5);
    for(int l=0;l<lists;l++) {
        e.merge(q,query.get()+p[l],int(p[l+1]-p[l]), x+I(end[l])*d,end[l+1]-end[l],first+end[l],c+I(l)*d);
    }
}

static void direct(const Call& a) {
    int m=a[0].rows(),d=a[0].cols(),n=a[2].rows(),first=a.n(0);
    require(first<=INT32_MAX-n);
    auto ids=a[1].read<int>(m);
    auto x=a[0].mat<float>(m,d),y=a[2].mat<float>(n,d);
    Engine engine(a,d,n,3);
    engine.merge(x,ids,m,y,n,first);
}

// Stable ascending order, both signs of zero equal and NaNs after +inf.
inline places::Key order(float x,int j) {
    U b=std::bit_cast<U>(x==0?0.f:x);
    U hi=std::isnan(x)?UINT32_MAX:(b>>31?~b:(b|0x80000000u));
    return (places::Key(hi)<<32)|U(j);
}
static void prefix(const Call& a) {
    int n=a[0].rows(),d=a[0].cols(),k=a[1].cols();
    auto x=a[0].mat<float>(n,d); auto out=a[1].dest<float>(n,k); auto ids=a[2].dest<I>(n,k);
    if(!k) return;
    require(k<=d && k<=INT32_MAX/4);
    auto pool=scratch<places::Key>(a.threads,k);
    #pragma omp parallel for schedule(static) num_threads(a.threads)
    for(int i=0;i<n;i++) {
        auto heap=pool.get()+I(omp_get_thread_num())*k;
        std::fill_n(heap,k,~places::Key(0));
        auto v=x+I(i)*d;
        for(int j=0;j<d;j++) {
            auto key=order(v[j],j);
            if(key<heap[0]) places::replace_root(heap,k,key);
        }
        for(int j=k-1;j>=0;j--) {
            U col=U(heap[0]);
            ids[I(i)*k+j]=col; out[I(i)*k+j]=v[col];
            if(j) places::replace_root(heap,j,heap[j]);
        }
    }
}

static bool execute(Name name,const Call& a) {
    if(name=="merge_table") table(a);
    else if(name=="merge_rows") direct(a);
    else if(name=="ordered_prefix") prefix(a);
    else return false;
    return true;
}
} // namespace meridian::search
