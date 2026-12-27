// Cauchy short-range completion and direct sums for samples outside the
// finite mesh. Preserve the mesh's cut, expansion and special self terms.
#pragma once
#include "field.hpp"
#include "packet.hpp"
namespace meridian::direct {

inline int cell(float y,float zero,float inv,int n) {
    float t=(y-zero)*inv;
    return !(t>0)?0:t>=n?n-1:int(t);
}
static void count(const Call& a) {
    int n=a.n(0),nc=a.n(1),extent=num(I(nc)*nc);
    auto y=a[0].xy(n); auto far=a[1].read<Byte>(n);auto box=a[2].read<float>(3);
    auto hist=a[3].write<int>(I(extent)+1),slot=a[4].write<int>(n),id=a[5].write<int>(n);
    float inv=1.f/(a.f(2)*box[2]);
    for(int i=0;i<n;i++) {
        int c=far[i]?extent:cell(y[i].x,box[0],inv,nc)*nc+cell(y[i].y,box[1],inv,nc);
        id[i]=c;slot[i]=hist[c]++;
    }
}
static void reorder(const Call& a) {
    int n=a.n(0),m=a[3].rows();
    auto y=a[0].xy(n);auto id=a[1].read<int>(n),slot=a[2].read<int>(n);
    auto end=a[3].read<int>(m),hist=a[4].read<int>(m);
    auto x=a[5].out_xy(n);auto row=a[6].write<int>(n);
    #pragma omp parallel for num_threads(a.threads) schedule(static)
    for(int i=0;i<n;i++) {
        int c=id[i],p=end[c]-hist[c]+slot[i];
        x[p]=y[i];row[p]=i;
    }
}

template<class T>
#if defined(__GNUC__)
__attribute__((always_inline))
#endif
inline void exp16_inplace(T& t) {
    // Sixth-order expansion of exp(t), squared four times.
    T e=1.f+t*(1.f+t*(.5f+t*(1.f/6.f+t*(1.f/24.f+t*(1.f/120.f+t*(1.f/720.f))))));
    e*=e; e*=e; e*=e; e*=e;
    t=e;
}
inline float exp16(float t) { exp16_inplace(t); return t; }
struct Cells {
    const int* end;
    int nc;
    float x,y,inv,rc2,alpha,down,self;
    Cells(const Buffer& ranges,const Buffer& origin,int n,float reach,float sharp)
            :Cells(origin,n,reach,sharp) {
        end=ranges.opt<int>(I(n)*n);
    }
    Cells(const Buffer& origin,int n,float reach,float sharp):end(nullptr),nc(n) {
        auto box=origin.read<float>(3); x=box[0]; y=box[1];
        float radius=reach*box[2];
        inv=1.f/radius;rc2=sq(radius);alpha=sharp/sq(box[2]);
        down=-alpha/16.f;self=std::exp(-alpha);
    }
    int size() const { return end&&nc?end[I(nc)*nc-1]:0; }
    template<class Fn> inline void ranges(XY at,Fn fn) const {
        int i=cell(at.x,x,inv,nc),j=cell(at.y,y,inv,nc);
        for(int c=max(i-1,0);c<=min(i+1,nc-1);c++) {
            I first=I(c)*nc+max(j-1,0),last=I(c)*nc+min(j+1,nc-1);
            fn(first?end[first-1]:0,end[last]);
        }
    }
};

struct Image {
    XY *g,*gc;
    float *p,*held,*pc;
    const float *q;
    Image(const Call& a,int j,int n) {
        g=a[j].out_xy(n);p=a[j+1].write<float>(n);held=a[j+2].opt_out<float>(n);
        q=a[j+3].opt<float>(n);gc=a[j+4].optional_out_xy(n);pc=a[j+5].opt_out<float>(n);
        require(!q || (gc && pc));
    }
    void clear(int i) const {
        g[i]={0,0};p[i]=0;
        if(held) held[i]=0;
        if(q) { gc[i]={0,0};pc[i]=0; }
    }
};

template<bool charged> MERIDIAN_MULTIVERSION static void pairs(
        const Image& out,const Cells& cells,const int* row,const XY* xy,
        const float* x,const float* z,int begin,int finish,bool alone) {
    for(int p=begin;p<finish;p++) {
        XY v=xy[p];
        float fx=0,fy=0,pot=0,g2=0,gx=0,gy=0,pc=0;
        cells.ranges(v,[&](int lo,int hi) {
            float ux=0,uy=0,s=0,h=0,a=0,b=0,c=0;
            #pragma omp simd reduction(+:ux,uy,s,h,a,b,c)
            for(int j=lo;j<hi;j++) {
                float dx=v.x-x[j],dy=v.y-z[j],dd=sq(dx)+sq(dy),iv=1.f/(1.f+dd);
                float e=dd<cells.rc2?exp16(cells.down*dd)*iv:0.f;
                float w=e*(cells.alpha+iv);
                s+=e;h+=w;ux+=w*dx;uy+=w*dy;
                if constexpr(charged) { c+=out.q[j]*e; a+=out.q[j]*w*dx;b+=out.q[j]*w*dy; }
            }
            fx+=ux;fy+=uy;pot+=s;g2+=h;gx+=a;gy+=b;pc+=c;
        });
        int i=row[p];float w=cells.self;
        if(alone) out.clear(i);
        out.p[i]+=w*(pot-1.f);out.g[i].x-=2*w*fx;out.g[i].y-=2*w*fy;
        if(out.held) out.held[i]+=w*(g2-cells.alpha-1.f);
        if constexpr(charged) {
            out.pc[i]+=w*(pc-out.q[p]);out.gc[i].x-=2*w*gx;out.gc[i].y-=2*w*gy;
        }
    }
}
// A wide masked traversal avoids scalar cleanup for three short ranges
// per point. Keep the same polynomial and charge weights in every lane.
#if MERIDIAN_PACKET
#pragma GCC push_options
#pragma GCC target("avx512f,avx512dq,avx512bw,avx512vl,fma")
namespace wide {
using namespace packet;
using Vec=V;
template<bool charged>
__attribute__((noinline)) static void pairs(
        const Image& out,const Cells& cells,const int* row,const XY* xy,
        const float* x,const float* z,int begin,int finish,bool alone) {
    Vec one=val(1),alpha=val(cells.alpha),down=val(cells.down),rc2=val(cells.rc2);
    for(int p=begin;p<finish;p++) {
        XY v=xy[p];
        int cx=cell(v.x,cells.x,cells.inv,cells.nc),cy=cell(v.y,cells.y,cells.inv,cells.nc);
        Vec vx=val(v.x),vy=val(v.y),s{},h{},fx{},fy{},pc{},gx{},gy{};
        for(int ci=max(cx-1,0);ci<=min(cx+1,cells.nc-1);ci++) {
            I first=I(ci)*cells.nc+max(cy-1,0),last=I(ci)*cells.nc+min(cy+1,cells.nc-1);
            int lo=first?cells.end[first-1]:0,hi=cells.end[last];
            for(I j=lo;j<hi;j+=16) {
                Mask m=prefix(hi-j);
                Vec dx=vx-load(x+j,m),dy=vy-load(z+j,m);
                Vec d=dx*dx+dy*dy;
                __mmask16 use=_mm512_mask_cmp_ps_mask(m,d,rc2,_CMP_LT_OQ);
                Vec iv=one/(one+d);
                Vec e=down*d;
                exp16_inplace(e);
                e=_mm512_maskz_mul_ps(use,e,iv);
                Vec w=e*(alpha+iv);
                s+=e; h+=w;
                fx+=w*dx;fy+=w*dy;
                if constexpr(charged) {
                    Vec q=load(out.q+j,m);
                    Vec a=w*q;
                    pc+=q*e;
                    gx+=a*dx;gy+=a*dy;
                }
            }
        }
        int i=row[p];float w=cells.self;
        if(alone) out.clear(i);
        out.p[i]+=w*(sum(s)-1.f);out.g[i].x-=2*w*sum(fx);out.g[i].y-=2*w*sum(fy);
        if(out.held) out.held[i]+=w*(sum(h)-cells.alpha-1.f);
        if constexpr(charged) {
            out.pc[i]+=w*(sum(pc)-out.q[p]);out.gc[i].x-=2*w*sum(gx);out.gc[i].y-=2*w*sum(gy);
        }
    }
}
inline V expfma(V t) {
    V f=val(1.f/720.f);
    f=_mm512_fmadd_ps(t,f,val(1.f/120.f));f=_mm512_fmadd_ps(t,f,val(1.f/24.f));
    f=_mm512_fmadd_ps(t,f,val(1.f/6.f));f=_mm512_fmadd_ps(t,f,val(.5f));
    f=_mm512_fmadd_ps(t,f,val(1.f));f=_mm512_fmadd_ps(t,f,val(1.f));
    f*=f;f*=f;f*=f;f*=f;return f;
}

// Fused direct completion from raw row order. x strips, then y within x.
struct Stripe {
    const XY *xy; const Byte *far; const float *charge; int *row;
    int n, nx, ny, parts;
    float x0,y0,sx,sy,r;
    float *x,*y,*q;
    int *offs,*order,*h;
};
static void build(const Stripe& b) {
    #pragma omp for schedule(static)
    for(int p=0;p<b.parts;p++) {
        auto h=b.h+I(p)*b.nx;
        std::fill_n(h,b.nx,0);
        for(int i=cut(b.n,p,b.parts);i<cut(b.n,p+1,b.parts);i++) {
            if(b.far[i])continue;
            h[direct::cell(b.xy[i].x,b.x0,b.sx,b.nx)]++;
        }
    }
    #pragma omp single
    {
        int cur=0;
        for(int ci=0;ci<b.nx;ci++) {
            for(int p=0;p<b.parts;p++) {
                auto& at=b.h[I(p)*b.nx+ci]; int snap=at;
                at=cur;cur+=snap;
            }
        }
        b.offs[I(b.nx)*b.ny]=cur;
    }
    #pragma omp for schedule(static)
    for(int p=0;p<b.parts;p++) {
        auto h=b.h+I(p)*b.nx;
        for(int i=cut(b.n,p,b.parts);i<cut(b.n,p+1,b.parts);i++) {
            if(b.far[i])continue;
            b.order[h[direct::cell(b.xy[i].x,b.x0,b.sx,b.nx)]++]=i;
        }
    }
    #pragma omp for schedule(dynamic,1)
    for(int ci=0;ci<b.nx;ci++) {
        auto base=b.offs+I(ci)*b.ny;
        int *ends=b.h+I(b.parts-1)*b.nx;
        int lo=ci?ends[ci-1]:0,hi=ends[ci];
        std::fill_n(base,b.ny,0);
        for(int j=lo;j<hi;j++) {
            int i=b.order[j];
            base[direct::cell(b.xy[i].y,b.y0,b.sy,b.ny)]++;
        }
        int cur=lo;
        for(int l=0;l<b.ny;l++){cur+=base[l];base[l]=cur;}
        for(int j=hi-1;j>=lo;j--) {
            int i=b.order[j];
            int at=--base[direct::cell(b.xy[i].y,b.y0,b.sy,b.ny)];
            b.row[at]=i;
            b.x[at]=b.xy[i].x;b.y[at]=b.xy[i].y;b.q[at]=b.charge[i];
        }
    }
}
// A passing pair has each coordinate strictly less than r apart.
// Project its disk on both axes; rounding each endpoint and then
// mapping it to a cell is monotone. The final d < r*r test, not
// membership in the coarse square, determines the support.
__attribute__((noinline)) static void pair_grad(
        const Stripe& b,const Cells& c,float* pot,float* held,XY* grad_c,float* pot_c,int begin,int end) {
    V one=val(1),alpha=val(c.alpha),down=val(c.down),rc2=val(c.rc2);
    for(int p=begin;p<end;p++) {
        float x=b.x[p],y=b.y[p];
        int left=direct::cell(x-b.r,b.x0,b.sx,b.nx),right=direct::cell(x+b.r,b.x0,b.sx,b.nx);
        int bottom=direct::cell(y-b.r,b.y0,b.sy,b.ny),top=direct::cell(y+b.r,b.y0,b.sy,b.ny);
        V vx=val(x),vy=val(y),qi=val(b.q[p]);
        V s{},h{},fx{},fy{},pc{};
        for(int ci=left;ci<=right;ci++) {
            int lo=b.offs[I(ci)*b.ny+bottom],hi=b.offs[I(ci)*b.ny+top+1];
            for(I j=lo;j<hi;j+=16) {
                Mask m=prefix(hi-j);
                V dx=vx-load(b.x+j,m),dy=vy-load(b.y+j,m);
                V d=dx*dx+dy*dy;
                Mask use=_mm512_mask_cmp_ps_mask(m,d,rc2,_CMP_LT_OQ);
                V iv=one/(one+d);
                V e=_mm512_maskz_mul_ps(use,expfma(down*d),iv);
                V z=e*(alpha+iv),qj=load(b.q+j,m);
                s+=e; h+=z;
                // finish() forms qi * grad + grad_c. Apply the same
                // two-sided weight here without storing two gradients.
                V t=z*(qi+qj);
                pc=_mm512_fmadd_ps(e,qj,pc);
                fx=_mm512_fmadd_ps(t,dx,fx);fy=_mm512_fmadd_ps(t,dy,fy);
            }
        }
        int i=b.row[p];float scale=c.self;
        pot[i]+=scale*(sum(s)-1.f);
        pot_c[i]+=scale*(sum(pc)-b.q[p]);
        grad_c[i].x-=2*scale*sum(fx);grad_c[i].y-=2*scale*sum(fy);
        if(held)held[i]+=scale*(sum(h)-c.alpha-1.f);
    }
}
// A step keeps values only at the original sites. When the cell
// index is needed later at trial positions, the general path retains it.
static void weighted(const Call& a){
    int n=a.n(0),nc=a.n(1);
    // The CPU cutoff spans four mesh cells. Put one mesh column
    // per inner bucket and two rows per strip to group contiguous loads.
    constexpr int q=2,w=4;
    int nx=num(I(nc)*q),ny=num(I(nc)*w);
    auto xy=a[0].xy(n);auto far=a[1].read<Byte>(n);
    Cells c(a[2],nc,a.f(2),a.f(3));
    auto charge=a[3].read<float>(n);auto pot=a[4].write<float>(n);
    auto held=a[5].opt_out<float>(n);auto grad_c=a[6].out_xy(n);auto pot_c=a[7].write<float>(n);
    require(n>0 && nc>0 && I(nc)*nc<=INT32_MAX);
    int blocks=parts(n);
    auto data=scratch<float>(n,3);auto ids=scratch<int>(n,2);
    auto hist=scratch<int>(1,I(nx)*(ny+blocks)+1);
    Stripe b{xy,far,charge,ids.get(),n,nx,ny,blocks,c.x,c.y,c.inv*q,c.inv*w,a.f(2)*a[2].read<float>(3)[2],
             data.get(),data.get()+n,data.get()+I(2)*n,hist.get(),ids.get()+n,hist.get()+I(nx)*ny+1};
    #pragma omp parallel num_threads(a.threads)
    {
        build(b);
        int used=b.offs[I(nx)*ny];
        #pragma omp for schedule(dynamic,1)
        for(I i=0;i<used;i+=256)
            pair_grad(b,c,pot,held,grad_c,pot_c,int(i),int(min(i+256,I(used))));
    }
}
} // wide
#pragma GCC pop_options
#endif

static void near(const Call& a) {
    int n=a.n(0);bool alone=a.n(4)!=0;
    auto xy=a[0].xy(n);auto row=a[2].read<int>(n);
    Cells cells(a[1],a[3],a.n(1),a.f(2),a.f(3));
    Image out(a,4,n);
    int count=cells.size(); require(count>=0 && count<=n);
    auto x=scratch<float>(count,2);auto y=x.get()+count;
    auto call=out.q?pairs<true>:pairs<false>;
#if MERIDIAN_PACKET
    if(__builtin_cpu_supports("x86-64-v4")) call=out.q?wide::pairs<true>:wide::pairs<false>;
#endif
    #pragma omp parallel num_threads(a.threads)
    {
        #pragma omp for schedule(static)
        for(int i=0;i<count;i++) { x[i]=xy[i].x;y[i]=xy[i].y; }
        #pragma omp for schedule(dynamic,1)
        for(I i=0;i<count;i+=256) {
            call(out,cells,row,xy,x.get(),y,int(i),int(min(i+256,I(count))),alone);
        }
    }
}

static void potential(const Call& a) {
    int n=a.n(0),m=a.n(1);
    auto y=a[0].xy(n);
    Cells cells(a[3],a[4],a.n(3),a.f(4),a.f(5));
    int nf=cells.size();
    auto source=a[1].present()?a[1].xy(a[1].rows()):nullptr;
    auto charge=a[2].opt<float>(nf);
    auto phi=a[5].present()?a[5].mat<float>(m,m):nullptr;
    auto out=a[6].write<float>(n);
    bool near=a.n(6) && nf;
    require(!near || (source && a[1].rows()>=nf));
    field::Origin box(a[4],0,0,max(4,m),max(4,m));
    #pragma omp parallel for num_threads(a.threads) schedule(dynamic,256)
    for(int i=0;i<n;i++) {
        XY v=y[i];float p=0;
        if(phi) {
            auto r=box.map(v);
            if(!box.contains(r)) { out[i]=INFINITY;continue; }
            p=box.value(r,phi);
        }
        if(near) {
            float s=0;
            cells.ranges(v,[&](int lo,int hi) {
                float u=0;
                #pragma omp simd reduction(+:u)
                for(int j=lo;j<hi;j++) {
                    float r=sq(v.x-source[j].x)+sq(v.y-source[j].y);
                    float e=r<cells.rc2?exp16(cells.down*r)/(1.f+r):0.f;
                    u+=charge?charge[j]*e:e;
                }
                s+=u;
            });
            p+=cells.self*s;
        }
        out[i]=p;
    }
}

static void fringe(const Call& a) {
    int n=a.n(0),m=a.n(1);
    auto q=a[0].xy(n),s=a[1].xy(m);auto charge=a[2].opt<float>(m);
    auto out=a[3].write<float>(n);
    #pragma omp parallel for num_threads(a.threads) schedule(static)
    for(int i=0;i<n;i++) {
        if(!std::isfinite(out[i])) continue;
        XY v=q[i];float u=0;
        #pragma omp simd reduction(+:u)
        for(int j=0;j<m;j++) u+=(charge?charge[j]:1.f)/(1.f+sq(v.x-s[j].x)+sq(v.y-s[j].y));
        out[i]+=u;
    }
}

// Fringes are evaluated in both directions. The potentially much longer
// interior-to-fringe sum retains the portable double accumulators.
template<bool outside> static void beyond(const Call& a) {
    int n=a.n(0),m=a.n(1);
    auto y=a[0].xy(n);auto far=a[1].read<int>(m);
    auto is_far=outside?a[2].read<Byte>(n):nullptr;
    Image out(a,2+outside,n);
    int rows=outside?m:n,cols=outside?n:m;
    using Sum=std::conditional_t<outside,double,float>;
    #pragma omp parallel for num_threads(a.threads) schedule(static)
    for(int t=0;t<rows;t++) {
        int i=outside?far[t]:t;auto v=y[i];
        Sum fx=0,fy=0,p=0,h=0,gx=0,gy=0,pc=0;
        #pragma omp simd reduction(+:fx,fy,p,h,gx,gy,pc)
        for(int l=0;l<cols;l++) {
            int j=outside?l:far[l];
            float x=v.x-y[j].x,z=v.y-y[j].y;
            float u=(outside?is_far[j]!=0:i==j)?0.f:1.f/(1.f+x*x+z*z);
            p+=u;h+=u*u;fx+=u*u*x;fy+=u*u*z;
            if(out.q) { pc+=out.q[j]*u;gx+=out.q[j]*u*u*x;gy+=out.q[j]*u*u*z; }
        }
        out.p[i]+=float(p);out.g[i].x-=float(2*fx);out.g[i].y-=float(2*fy);
        if(out.held) out.held[i]+=float(h);
        if(out.q) { out.pc[i]+=float(pc);out.gc[i].x-=float(2*gx);out.gc[i].y-=float(2*gy); }
    }
}

static void finish(const Call& a) {
    int n=a.n(0);float own=a.f(1);
    auto far=a[0].read<Byte>(n);Image out(a,1,n);
    auto total=a[9].write<double>(1);
    float scale=out.q?float(a[7].read<double>(1)[0]/max(a[8].read<double>(1)[0],1.e-300)/n):0.f;
    constexpr int blocks=64;
    double partial[blocks]{};
    #pragma omp parallel for num_threads(a.threads) schedule(static)
    for(int p=0;p<blocks;p++) {
        double s=0;int end=cut(n,p+1,blocks);
        for(int i=cut(n,p,blocks);i<end;i++) {
            float self=far[i]?0.f:own;
            out.p[i]-=self;s+=out.p[i];
            if(out.held) out.held[i]=max(out.held[i],0.f);
            if(out.q) {
                out.pc[i]-=out.q[i]*self;
                out.g[i].x=scale*(out.q[i]*out.g[i].x+out.gc[i].x);
                out.g[i].y=scale*(out.q[i]*out.g[i].y+out.gc[i].y);
            }
        }
        partial[p]=s;
    }
    total[0]+=std::accumulate(partial,partial+blocks,0.);
}

static bool execute(Name name,const Call& a) {
#if MERIDIAN_PACKET
    if(name=="weighted_pairs" && __builtin_cpu_supports("x86-64-v4")) {
        wide::weighted(a);
        return true;
    }
#endif
    if(name=="count_cells") count(a);
    else if(name=="sort_cells") reorder(a);
    else if(name=="near_pairs") near(a);
    else if(name=="potential_at") potential(a);
    else if(name=="add_fringe") fringe(a);
    else if(name=="far_on_all") beyond<false>(a);
    else if(name=="all_on_far") beyond<true>(a);
    else if(name=="finish") finish(a);
    else return false;
    return true;
}
} // namespace meridian::direct
