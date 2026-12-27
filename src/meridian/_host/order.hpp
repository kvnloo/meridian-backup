// Evaluate each row against the centres of its own component. Row panels
// and slots use exactly the compact encoding from targets.hpp.
#pragma once
#include "packet.hpp"

namespace meridian::order {
struct Table {
    const XY* z;
    const float *var,*q;
    const Byte* code;
    const I* base;
    const int *row,*first,*member;
    const float *decode,*fit,*weight;
    Table(const Call& a, int b) {
        int total=a[b].rows(),n=a[b+5].rows(),nc=a[b+8].rows();
        z=a[b].xy(total); var=a[b+1].read<float>(total); q=a[b+2].read<float>(total);
        code=a[b+3].read<Byte>(a[b+3].count()); base=a[b+4].read<I>(n);
        row=a[b+5].read<int>(n); first=a[b+6].read<int>(I(nc)+1);
        member=a[b+7].read<int>(first[nc]);
        decode=a[b+8].mat<float>(nc,2); fit=a[b+9].mat<float>(nc,3);
        weight=a[b+10].read<float>(n);
    }
};

MERIDIAN_MULTIVERSION static void panel(const Table& t,const XY* y,XY* out,float* sums,
        int n,int i,int stop,float b2,float root) {
    float r0=std::sqrt(b2),a0=std::sqrt(r0);
    alignas(64) float w[8][256];
    while(i<stop) {
        int c=t.row[i],count=int(t.base[i]&255)+1;
        const Byte* data=c>=0?t.code+(t.base[i]>>8):nullptr;
        for(int l=0;l<count;l++) { w[0][l]=y[i+l].x; w[1][l]=y[i+l].y; }
        for(int j=2;j<8;j++) std::fill_n(w[j],count,0.f);
        if(c>=0) {
            float low=t.decode[I(c)*2],step=t.decode[I(c)*2+1];
            auto fit=t.fit+I(c)*3;
            float slope=fit[1]/root,mean=(fit[2]+a0)*root-a0;
            for(int p=t.first[c];p<t.first[c+1];p++,data+=count) {
                int j=t.member[p]; auto center=t.z[j];
                float v=t.var[j],mass=t.q[j];
                #pragma omp simd
                for(int l=0;l<count;l++) {
                    float dx=w[0][l]-center.x,dy=w[1][l]-center.y;
                    float e=max(dx*dx+dy*dy+v,0.f);
                    float r=std::sqrt(e+b2),sr=std::sqrt(r);
                    float x=e/((r+r0)*(sr+a0));
                    float goal=low+step*float(data[l]);
                    float g=-.5f*mass*(goal-fit[0]-slope*(x-mean))/(sr*r);
                    w[2][l]+=g*dx; w[3][l]+=g*dy;
                    w[4][l]+=mass*x; w[5][l]+=mass*x*x;
                    w[6][l]+=mass*goal; w[7][l]+=mass*goal*x;
                }
            }
        }
        for(int l=0;l<count;l++) {
            for(int j=0;j<4;j++) sums[I(i+l)*4+j]=w[j+4][l];
            if(c>=0) {
                float mass=t.weight[i+l]/float(n);
                out[i+l].x+=mass*w[2][l]; out[i+l].y+=mass*w[3][l];
            }
        }
        i+=count;
    }
}

#if MERIDIAN_PACKET
#pragma GCC push_options
#pragma GCC target("avx512f,avx512dq,avx512bw,avx512vl,fma")
namespace wide {
using namespace packet;
constexpr int width=16;
inline V codes(const Byte* p,Mask valid) {
    return _mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(_mm_maskz_loadu_epi8(valid,p)));
}
// Keep both force components and all four regression sums in registers
// throughout a panel. Each SIMD lane follows the original centre order.
__attribute__((noinline)) static void panel(const Table& t,const XY* y,XY* out,float* sums,
        int n,int i,int stop,float b2,float root) {
    float r0=std::sqrt(b2),a0=std::sqrt(r0);
    Id index=_mm512_setr_epi32(0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15);
    while(i<stop) {
        int c=t.row[i],count=int(t.base[i]&255)+1;
        if(c<0) {
            std::fill_n(sums+I(i)*4,I(count)*4,0.f);
            i+=count;
            continue;
        }
        const Byte* data=t.code+(t.base[i]>>8);
        V low=val(t.decode[I(c)*2]),step=val(t.decode[I(c)*2+1]);
        auto fit=t.fit+I(c)*3;
        V unit=val(fit[0]),slope=val(fit[1]/root),mean=val((fit[2]+a0)*root-a0);
        for(int start=0;start<count;start+=width) {
            Mask valid=prefix(count-start);
            auto pos=points(y+i+start,index,valid);
            V fx{},fy{},first{},second{},target{},mixed{};
            for(int p=t.first[c];p<t.first[c+1];p++) {
                int j=t.member[p]; auto center=t.z[j];
                V dx=pos.x-val(center.x),dy=pos.y-val(center.y),mass=val(t.q[j]);
                V e=_mm512_max_ps(V{},dx*dx+dy*dy+val(t.var[j]));
                V r=_mm512_sqrt_ps(e+val(b2)),sr=_mm512_sqrt_ps(r);
                V x=e/((r+val(r0))*(sr+val(a0)));
                auto slot=data+I(p-t.first[c])*count+start;
                V goal=low+step*codes(slot,valid);
                V g=val(-.5f)*mass*(goal-unit-slope*(x-mean))/(sr*r);
                fx+=g*dx;fy+=g*dy;
                first+=mass*x;second+=mass*x*x;target+=mass*goal;mixed+=mass*goal*x;
            }
            for(int l=0;l<min(width,count-start);l++) {
                I j=i+start+l;float scale=t.weight[j]/float(n);
                out[j].x+=scale*fx[l];out[j].y+=scale*fy[l];
                sums[4*j]=first[l];sums[4*j+1]=second[l];
                sums[4*j+2]=target[l];sums[4*j+3]=mixed[l];
            }
        }
        i+=count;
    }
}
} // namespace wide
#pragma GCC pop_options
#endif

static void pull(const Call& a) {
    int n=a.n(0); float b2=a.f(1),root=a.f(2);
    Table t(a,1);
    auto y=a[0].xy(n); auto out=a[12].out_xy(n); auto sums=a[13].dest<float>(n,4);
    require(a[6].rows()==n);
    auto fn=panel;
#if MERIDIAN_PACKET
    if(__builtin_cpu_supports("x86-64-v4")) fn=wide::panel;
#endif
    #pragma omp parallel for num_threads(a.threads) schedule(static)
    for(I i=0;i<n;i+=256) fn(t,y,out,sums,n,int(i),int(min(I(n),i+256)),b2,root);
}

// The same original row can have several independent proposals. Group
// their requests by compressed panel, not by proposal number, to visit
// each cache line of target codes once. Within each request, accumulate
// over all centres in the same order as the scalar pass.
struct Batch {
    static constexpr int width=256;
    int count=0;
    int request[width],slot[width];
    alignas(64) float x[width],y[width],u[width],v[width],sum[width];
    void add(int r,int col,XY old,XY updated) {
        request[count]=r; slot[count]=col;
        x[count]=old.x; y[count]=old.y;
        u[count]=updated.x; v[count]=updated.y;
        sum[count]=0.f;
        ++count;
    }
    MERIDIAN_MULTIVERSION void evaluate(const Table& t,int i,const int* row,float* out,float b2,float root) {
        int c=t.row[i];
        auto fit=t.fit+I(c)*3;
        float low=t.decode[I(c)*2]-fit[0],step=t.decode[I(c)*2+1];
        float slope=fit[1]/root,mean=(fit[2]+std::sqrt(std::sqrt(b2)))*root;
        I stride=(t.base[i]&255)+1;
        auto code=t.code+(t.base[i]>>8);
        for(int p=t.first[c];p<t.first[c+1];p++,code+=stride) {
            int j=t.member[p];auto center=t.z[j];float var=t.var[j],mass=t.q[j];
            #pragma omp simd
            for(int r=0;r<count;r++) {
                float dx=x[r]-center.x,dy=y[r]-center.y,du=u[r]-center.x,dv=v[r]-center.y;
                float a=std::sqrt(std::sqrt(max(dx*dx+dy*dy+var,0.f)+b2));
                float b=std::sqrt(std::sqrt(max(du*du+dv*dv+var,0.f)+b2));
                float goal=low+step*float(code[slot[r]]);
                sum[r]-=mass*(b-a)*(goal-.5f*slope*(a+b-2.f*mean));
            }
        }
        for(int j=0;j<count;j++) {
            int r=request[j];
            out[r]+=t.weight[row[r]]*sum[j];
        }
        count=0;
    }
};

static void change(const Call& a) {
    int n=a.n(0),rows=a[8].rows();float b2=a.f(1),root=a.f(2);
    Table t(a,3);
    auto y=a[0].xy(n),next=a[1].xy(n);auto row=a[2].read<int>(n);
    auto out=a[14].write<float>(n);
    vector<int> head(rows,-1);auto link=scratch<int>(n,1);
    for(int r=n-1;r>=0;r--) {
        int i=row[r]; require(i>=0 && i<rows);
        link[r]=head[i];head[i]=r;
    }
    #pragma omp parallel for num_threads(a.threads) schedule(dynamic,1)
    for(I start=0;start<rows;start+=Batch::width) {
        int i=int(start),stop=int(min(start+Batch::width,I(rows)));
        Batch work;
        while(i<stop) {
            int count=(t.base[i]&255)+1;
            if(t.row[i]>=0) {
                for(int col=0;col<count;col++) for(int r=head[i+col];r>=0;r=link[r]) {
                    work.add(r,col,y[r],next[r]);
                    if(work.count==Batch::width) work.evaluate(t,i,row,out,b2,root);
                }
                if(work.count) work.evaluate(t,i,row,out,b2,root);
            }
            i+=count;
        }
    }
}

static void reduce(const Call& a) {
    int n=a.n(0),nc=a.n(1),blocks=parts(n);
    auto sums=a[0].mat<float>(n,4); auto row=a[1].read<int>(n);
    auto total=a[2].dest<double>(nc,4);
    I size=I(nc)*4;
    auto temp=scratch<double>(blocks,size);
    #pragma omp parallel for num_threads(a.threads) schedule(static)
    for(int p=0;p<blocks;p++) {
        auto u=temp.get()+I(p)*size;
        std::fill_n(u,size,0.);
        int end=cut(n,p+1,blocks);
        for(int i=cut(n,p,blocks);i<end;i++) {
            int c=row[i];
            if(c>=0) for(int j=0;j<4;j++) u[I(c)*4+j]+=sums[I(i)*4+j];
        }
    }
    for(int p=0;p<blocks;p++) for(I j=0;j<size;j++) total[j]+=temp[I(p)*size+j];
}

static void regress(const Call& a) {
    int nc=a.n(0);
    auto total=a[0].mat<double>(nc,4),count=a[1].read<double>(nc);
    auto fit=a[2].dest<float>(nc,3);
    for(int c=0;c<nc;c++) {
        auto t=total+I(c)*4; auto f=fit+I(c)*3;
        double x=t[0]/count[c],x2=t[1]/count[c],y=t[2]/count[c],xy=t[3]/count[c];
        double v=x2-x*x;
        f[0]=float(y); f[1]=v<=1e-10*max(x2,1e-24)?0.f:float((xy-x*y)/max(v,1e-30));
        f[2]=float(x);
    }
}

static bool execute(Name name,const Call& a) {
    if(name=="patch_pull") pull(a);
    else if(name=="patch_change") change(a);
    else if(name=="component_sums") reduce(a);
    else if(name=="regress") regress(a);
    else return false;
    return true;
}
} // namespace meridian::order
