// Deterministic sums and planar solver updates. A floating reduction uses
// the same partitions as the portable path even when workers are changed.
#pragma once
#include "array.hpp"

namespace meridian::anneal {
static void balance(const Call& a) {
    int n=a.n(0);
    auto y=a[0].xy(n),rep=a[1].xy(n),near=a[2].xy(n);
    auto far=a[3].optional_xy(n),order=a[4].optional_xy(n);
    auto totals=a[5].write<double>(7);
    constexpr int blocks=64;
    double part[blocks][7]{};
    #pragma omp parallel for num_threads(a.threads) schedule(static)
    for(int p=0;p<blocks;p++) {
        auto sums=part[p];
        int stop=cut(n,p+1,blocks);
        for(int i=cut(n,p,blocks);i<stop;i++) {
            auto [u,v]=y[i]; auto [x,z]=rep[i];
            sums[0]+=u*x+v*z;
            sums[1]+=u*near[i].x+v*near[i].y;
            if(far) sums[2]+=u*far[i].x+v*far[i].y;
            if(order) sums[3]+=x*order[i].x+z*order[i].y;
            sums[4]+=x*x+z*z;
            sums[5]+=u; sums[6]+=v;
        }
    }
    for(auto& sums:part) for(int j=0;j<7;j++) totals[j]+=sums[j];
}

static void step(const Call& a) {
    int n=a.n(0);
    auto y=a[0].dest<float>(n,2),vel=a[1].dest<float>(n,2),gains=a[2].dest<float>(n,2);
    auto push=a[3].mat<float>(n,2),near=a[4].mat<float>(n,2),near_mass=a[5].read<float>(n);
    auto far=a[6].opt<float>(I(n)*2),far_mass=a[7].opt<float>(n);
    auto order=a[8].opt<float>(I(n)*2),slow=a[9].opt<float>(I(n)*2);
    require(!far || far_mass);
    float wn=a.f(1),wf=a.f(2),wo=a.f(3),ws=a.f(4),limit=a.f(5);
    float lr=a.f(6),momentum=a.f(7),growth=a.f(8),center[2]={a.f(9),a.f(10)};
    #pragma omp parallel for num_threads(a.threads) schedule(static)
    for(int i=0;i<n;i++) {
        float mass=wn*near_mass[i]+(far?wf*far_mass[i]:0.f);
        float calm=min(limit/mass,1.f);
        for(int d=0;d<2;d++) {
            I j=I(i)*2+d;
            float g=push[j]+wn*near[j];
            if(far) g+=wf*far[j];
            if(order) g+=wo*order[j];
            if(slow) g+=ws*slow[j];
            g*=calm;
            float v=vel[j],gain=gains[j];
            gain=g*v<0.f ? gain+0.2f : max(gain*0.8f,0.01f);
            v=momentum*v-lr*gain*g;
            gains[j]=gain;
            vel[j]=growth*v;
            y[j]=growth*(y[j]+v-center[d]);
        }
    }
}

static void moments(const Call& a,bool with_mass) {
    int n=a.n(0),d=a[0].cols(),k=a[1].cols(),m=a[3].rows();
    auto y=a[0].mat<float>(n,d); auto patch=a[1].mat<I>(n,k); auto weight=a[2].mat<float>(n,k);
    int stride=num(I(d)+(with_mass?2:0)), blocks=parts(n);
    auto mom=with_mass?a[3].dest<double>(m,stride):nullptr;
    auto z=with_mass?nullptr:a[3].dest<float>(m,d);
    I size=I(m)*stride;
    auto data=scratch<double>(blocks,size);
    #pragma omp parallel for num_threads(a.threads) schedule(static)
    for(int p=0;p<blocks;p++) {
        auto table=data.get()+I(p)*size;
        std::fill_n(table,size,0.);
        int stop=cut(n,p+1,blocks);
        for(int i=cut(n,p,blocks);i<stop;i++) {
            double norm=0;
            auto row=y+I(i)*d;
            if(with_mass) for(int j=0;j<d;j++) norm+=sq(row[j]);
            for(int t=0;t<k;t++) {
                I at=I(i)*k+t;
                float w=weight[at];
                auto sums=table+patch[at]*stride;
                for(int j=0;j<d;j++) sums[j]+=w*row[j];
                if(with_mass) { sums[d]+=w*norm; sums[d+1]+=w; }
            }
        }
    }
    for(I l=0;l<size;l++) {
        double sum=0;
        for(int p=0;p<blocks;p++) sum+=data[I(p)*size+l];
        if(mom) mom[l]+=sum; else z[l]=float(z[l]+sum);
    }
}

static void finish_moments(const Call& a) {
    int m=a.n(0),d=a.n(1);
    auto mom=a[0].mat<double>(m,I(d)+2); auto inv=a[1].read<float>(m);
    auto z=a[2].dest<float>(m,d),v=a[3].write<float>(m);
    float variance=a.f(2),b2=a.f(3);
    for(int i=0;i<m;i++) {
        auto total=mom+I(i)*(d+2);
        double im=total[d+1]>1e-12?1./total[d+1]:inv[i];
        double norm=0;
        for(int j=0;j<d;j++) {
            double t=total[j]*im;
            z[I(i)*d+j]=float(t); norm+=t*t;
        }
        v[i]=float(max(total[d]*im-norm,0.)*variance+b2);
    }
}

static void spread(const Call& a) {
    int n=a.n(0),k=a.n(1),d=a.n(2);
    auto z=a[0].mat<float>(a[0].rows(),d);
    auto patch=a[1].mat<I>(n,k); auto weight=a[2].mat<float>(n,k);
    auto out=a[3].dest<float>(n,d);
    float old=a.f(3),scale=a.f(4);
    #pragma omp parallel for num_threads(a.threads) schedule(static)
    for(int i=0;i<n;i++) {
        for(int j=0;j<d;j++) {
            float s=0;
            for(int t=0;t<k;t++) { I p=I(i)*k+t; s+=weight[p]*z[patch[p]*d+j]; }
            out[I(i)*d+j]=old*out[I(i)*d+j]+scale*s;
        }
    }
}

static void patch_statistics(const Call& a) {
    int m=a.n(0);
    auto y=a[0].xy(m); auto w=a[1].mat<float>(m,m),b=a[2].mat<float>(m,m);
    auto totals=a[3].write<double>(3);
    auto values=scratch<double>(m,3);
    #pragma omp parallel for num_threads(a.threads) schedule(static)
    for(int i=0;i<m;i++) {
        double sum=0,second=0,mixed=0;
        for(int j=0;j<m;j++) {
            I p=I(i)*m+j;
            float d2=sq(y[i].x-y[j].x)+sq(y[i].y-y[j].y);
            float dist=std::sqrt(std::sqrt(d2+1e-6f)+1e-2f);
            float value=w[p]*dist;
            sum+=value; second+=value*dist; mixed+=value*b[p];
        }
        values[I(i)*3]=sum; values[I(i)*3+1]=second; values[I(i)*3+2]=mixed;
    }
    for(int i=0;i<m;i++) for(int j=0;j<3;j++) totals[j]+=values[I(i)*3+j];
}

static void patch_gradient(const Call& a) {
    int m=a.n(0);
    auto y=a[0].xy(m); auto w=a[1].mat<float>(m,m),b=a[2].mat<float>(m,m);
    auto im=a[3].mat<float>(m,1); auto sums=a[4].read<double>(3);
    auto out=a[5].out_xy(m);
    double sd=std::sqrt(max(sums[1]-sums[0]*sums[0],1e-12));
    float mean=float(sums[0]),slope=float(sums[2]/sd/sd);
    #pragma omp parallel for num_threads(a.threads) schedule(static)
    for(int i=0;i<m;i++) {
        float gx=0,gy=0;
        for(int j=0;j<m;j++) {
            I p=I(i)*m+j;
            float dx=y[i].x-y[j].x,dy=y[i].y-y[j].y;
            float r=std::sqrt(dx*dx+dy*dy+1e-6f),v=std::sqrt(r+1e-2f);
            float scale=-w[p]*(b[p]-slope*(v-mean))/(v*(r+1e-2f));
            gx+=scale*dx; gy+=scale*dy;
        }
        out[i]={gx*im[i],gy*im[i]};
    }
}

static bool execute(Name name,const Call& a) {
    if(name=="balance") balance(a);
    else if(name=="step") step(a);
    else if(name=="bary_mom_smem") moments(a,true);
    else if(name=="bary_reduce_smem" || name=="bary_reduce_nd") moments(a,false);
    else if(name=="bary_mom_fin") finish_moments(a);
    else if(name=="bary_spread_nd") spread(a);
    else if(name=="patch_stats_2d") patch_statistics(a);
    else if(name=="patch_grad_2d") patch_gradient(a);
    else return false;
    return true;
}
} // namespace meridian::anneal
