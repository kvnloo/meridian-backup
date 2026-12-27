// Host form of the component-local standardised patch target. Each row
// stores just its own component's columns in the same panel order as the
// portable implementation. No whole distance or rank matrix is required.
#pragma once
#include "array.hpp"
#include "pairwise.hpp"

namespace meridian::targets {
// A source contributes to small patch tables in exactly the original
// order: source tile, incidence column, input row. Center every residual
// before scaling so translations do not lose a small variance.
template<class T> static void moments(const Call& a) {
    int n=a[0].rows(), d=a[0].cols(), k=a[1].cols(), m=a[3].rows(),tile=a.n(0);
    require(tile>0);
    auto x=a[0].mat<T>(n,d);auto ids=a[1].mat<I>(n,k);
    auto w=a[2].mat<double>(n,k),q=a[3].read<double>(m),origin=a[4].mat<double>(m,d);
    auto z=a[5].dest<double>(m,d),variance=a[6].write<double>(m);
    for(I i=0;i<I(n)*k;i++) require(ids[i]>=0 && ids[i]<m);
    std::fill_n(z,I(m)*d,0.);
    std::fill_n(variance,m,0.);
    for(I start=0;start<n;start+=tile) {
        int stop=int(min(start+tile,I(n)));
        for(int j=0;j<k;j++) for(int i=int(start);i<stop;i++) {
            I p=I(i)*k+j, at=ids[p]*d;
            #pragma omp simd
            for(int b=0;b<d;b++) z[at+b]+=w[p]*(double(x[I(i)*d+b])-origin[at+b]);
        }
    }
    for(int i=0;i<m;i++) {
        double mass=q[i]>0?q[i]:1.;
        for(int j=0;j<d;j++) {
            I p=I(i)*d+j;
            z[p]=origin[p]+z[p]/mass;
        }
    }
    for(I start=0;start<n;start+=tile) {
        int stop=int(min(start+tile,I(n)));
        for(int j=0;j<k;j++) for(int i=int(start);i<stop;i++) {
            I p=I(i)*k+j,id=ids[p];
            auto v=contiguous_sum<double>(d,[&](int b) {
                double u=double(x[I(i)*d+b])-z[id*d+b];
                return u*u;
            });
            variance[id]+=w[p]*v;
        }
    }
    for(int i=0;i<m;i++) variance[i]=max(variance[i]/(q[i]>0?q[i]:1.),0.);
}

struct Groups {
    int n,nc;
    const int *row,*first,*member;
    Groups(const Call& a): n(a[0].rows()),nc(a[1].rows()-1),row(a[0].read<int>(n)),
           first(a[1].read<int>(nc+1)),member(a[2].read<int>(a[2].rows())) {
        require(nc>=0 && first[0]==0 && first[nc]==a[2].rows());
    }
};

static void layout(const Call& a) {
    Groups g(a);
    auto base=a[3].write<I>(g.n); auto length=a[4].write<I>(1);
    I total=0;
    for(I start=0;start<g.n;start+=256) {
        int i=int(start),end=int(min(start+256,I(g.n)));
        while(i<end) {
            int c=g.row[i],j=i+1;
            while(j<end && g.row[j]==c) j++;
            require(c<g.nc && total<=((INT64_MAX>>8)-256));
            for(int r=i;r<j;r++) base[r]=((total+r-i)<<8)|(j-i-1);
            if(c>=0) total+=I(j-i)*(g.first[c+1]-g.first[c]);
            i=j;
        }
    }
    length[0]=total;
}

// The two moments of sqrt(distance), or of the interpolated rank. The
// per-column operands round to float before the double sum as on device.
template<bool root> static void stats(const Call& a) {
    Groups g(a);
    int m=a[3].cols(); auto v=a[3].mat<float>(g.n,m), q=a[4].read<float>(m);
    auto acc=a[5].write<double>(I(g.n)*4);
    auto low=a[6].write<float>(g.nc),high=a[7].write<float>(g.nc);
    auto u=a[8].write<double>(g.nc),w=a[9].write<double>(g.nc);
    #pragma omp parallel for schedule(static) num_threads(a.threads)
    for(int i=0;i<g.n;i++) {
        int c=g.row[i]; if(c<0) continue;
        float lo=INFINITY,hi=-INFINITY;
        double s=0,t=0;
        for(int r=g.first[c];r<g.first[c+1];r++) {
            int j=g.member[r]; float x=v[I(i)*m+j];
            lo=min(x,lo); hi=max(x,hi);
            if constexpr(root) { s+=q[j]*std::sqrt(x); t+=q[j]*x; }
            else { s+=q[j]*x; t+=q[j]*x*x; }
        }
        auto p=acc+I(i)*4;
        p[0]=lo; p[1]=hi; p[2]=s; p[3]=t;
    }
    for(int i=0;i<g.n;i++) {
        int c=g.row[i]; if(c<0) continue;
        auto p=acc+I(i)*4;
        low[c]=min(low[c],float(p[0])); high[c]=max(high[c],float(p[1]));
        u[c]+=p[2]; w[c]+=p[3];
    }
}

static void histogram(const Call& a) {
    Groups g(a);
    int m=a[3].cols(),bins=a[5].cols();
    auto u=a[3].mat<float>(g.n,m),q=a[4].read<float>(m);
    auto h=a[5].dest<double>(g.nc,bins);
    for(int i=0;i<g.n;i++) {
        int c=g.row[i]; if(c<0) continue;
        auto counts=h+I(c)*bins;
        for(int r=g.first[c];r<g.first[c+1];r++) {
            int j=g.member[r]; int b=int(max(0.f,min(u[I(i)*m+j],float(bins-1))));
            counts[b]+=q[j];
        }
    }
}

static void blend(const Call& a) {
    Groups g(a);
    int m=a[3].cols(),bins=a[7].cols();
    auto d=a[3].dest<float>(g.n,m); auto u=a[4].mat<float>(g.n,m);
    auto mix=a[5].opt<float>(I(g.n)*m),left=a[6].opt<float>(I(g.n)*m);
    auto below=a[7].mat<float>(g.nc,bins),h=a[8].mat<float>(g.nc,bins);
    auto ir=a[9].read<float>(g.nc),is=a[10].read<float>(g.nc),mu=a[11].read<float>(g.nc);
    float f=a.f(0),b=a.f(1);
    #pragma omp parallel for schedule(static) num_threads(a.threads)
    for(int i=0;i<g.n;i++) {
        int c=g.row[i]; if(c<0) continue;
        for(int r=g.first[c];r<g.first[c+1];r++) {
            I j=I(i)*m+g.member[r];
            float x=u[j]; int bin=int(max(0.f,min(x,float(bins-1))));
            float frac=min(max(x-bin,0.f),1.f);
            I t=I(c)*bins+bin;
            float rank=(below[t]+h[t]*frac-0.5f)*ir[c];
            float root=std::sqrt(d[j])-mu[c];
            d[j]=(left?left[j]:b)*root*is[c]+(mix?mix[j]:f)*rank;
        }
    }
}

static void pack(const Call& a) {
    Groups g(a);
    int m=a[3].cols(); auto v=a[3].mat<float>(g.n,m); auto base=a[4].read<I>(g.n);
    auto low=a[5].read<float>(g.nc),width=a[6].read<float>(g.nc);
    auto out=a[7].write<Byte>(a[7].count());
    #pragma omp parallel for schedule(static) num_threads(a.threads)
    for(int i=0;i<g.n;i++) {
        int c=g.row[i]; if(c<0) continue;
        I start=base[i]>>8, stride=(base[i]&255)+1;
        for(int r=g.first[c];r<g.first[c+1];r++) {
            int j=g.member[r];
            float x=(v[I(i)*m+j]-low[c])/width[c];
            out[start+stride*(r-g.first[c])]=Byte(min(255.f,max(0.f,std::nearbyint(x))));
        }
    }
}

static bool execute(Name name, const Call& a) {
    if(name=="patch_moments") {
        if(a[0].type<float>()) moments<float>(a); else moments<double>(a);
    }
    else if(name=="target_layout") layout(a);
    else if(name=="target_root") stats<true>(a);
    else if(name=="target_stats") stats<false>(a);
    else if(name=="target_histogram") histogram(a);
    else if(name=="target_blend") blend(a);
    else if(name=="target_pack") pack(a);
    else return false;
    return true;
}
} // namespace meridian::targets
