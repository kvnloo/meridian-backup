// Placement on a fixed map: exact list ties, weighted feature products
// and the two small regularized chart solves. Each worker owns whole rows.
#pragma once
#include "array.hpp"
namespace meridian::query {

static double squared(const float* x,const float* y,int d) {
    double value=0;
    for(int j=0;j<d;j++) {
        double t=double(x[j])-y[j];
        value+=t*t;
    }
    return value;
}

static void exact(const Call& a) {
    int n=a[0].rows(),d=a[0].cols(),m=a[1].rows();
    int again=a.n(0),w=a.n(1),k=a.n(2);
    require(k>0);
    auto x=a[0].mat<float>(n,d),q=a[1].mat<float>(m,d);
    auto rows=a[2].read<I>(again);auto lists=a[3].mat<Code>(m,w);
    auto end=a[4].read<int>(a[4].rows());auto ids=a[5].dest<I>(m,k);
    auto temp=scratch<double>(a.threads,k);
    #pragma omp parallel for num_threads(a.threads) schedule(dynamic,64)
    for(int r=0;r<again;r++) {
        I i=rows[r];
        auto v=ids+i*k;auto best=temp.get()+I(omp_get_thread_num())*k;
        std::fill_n(v,k,-1);std::fill_n(best,k,INFINITY);
        for(int t=0;t<w;t++) {
            int c=lists[i*w+t];
            for(int j=end[c];j<end[c+1];j++) {
                double dist=squared(q+i*d,x+I(j)*d,d);
                int s=k-1;
                auto earlier=[&](int p){return dist<best[p] || (dist==best[p] && j<v[p]);};
                if(!earlier(s)) continue;
                for(;s && earlier(s-1);s--) {best[s]=best[s-1];v[s]=v[s-1];}
                v[s]=j;best[s]=dist;
            }
        }
    }
}

static void distances(const Call& a) {
    int n=a.n(1),k=a.n(2),d=a.n(3),m=a[0].rows();
    require(a.n(4)==0 && a.n(5)==d && product(m,k)==a.d(0));
    auto x=a[0].mat<float>(m,d),y=a[1].mat<float>(n,d);
    auto ids=a[2].mat<I>(m,k);auto out=a[3].dest<double>(m,k);
    #pragma omp parallel for num_threads(a.threads) schedule(static)
    for(int i=0;i<m;i++) for(int j=0;j<k;j++) {
        I slot=I(i)*k+j,p=ids[slot];
        out[slot]=squared(x+I(i)*d,p<n?y+p*d:x+(p-n)*d,d);
    }
}

static void products(const Call& a) {
    int m=a.n(0),n=a.n(1),k=a.n(2),first=a.n(3),d=a.n(4);
    require(a.n(5)==0 && a.n(6)==d && m<=a[0].rows()-first && k<INT32_MAX);
    auto x=a[0].mat<float>(a[0].rows(),d),y=a[1].mat<float>(n,d);
    auto ids=a[2].mat<I>(m,k);auto weight=a[3].mat<float>(m,k);
    auto scale=a[4].read<float>(m);I pitch=I(k)*(k+1);
    auto out=a[5].write<float>(product(pitch,m));
    // Keep one query and its neighbours in a feature tile, as in the
    // portable executor. The final row holds the common subtraction.
    constexpr int width=256;
    I work=I(k+1)*width;
    auto tile=scratch<float>(a.threads,work);
    #pragma omp parallel for num_threads(a.threads) schedule(static)
    for(int i=0;i<m;i++) {
        auto u=tile.get()+I(omp_get_thread_num())*work;
        auto block=out+I(i)*pitch;
        float factor=2.f/scale[i];
        std::fill_n(block,pitch,0.f);
        for(I b=0;b<d;b+=width) {
            int size=int(min(d-b,I(width)));
            auto shift=u+I(k)*width;
            std::fill_n(shift,size,0.f);
            for(int j=0;j<k;j++) {
                I slot=I(i)*k+j,p=ids[slot];
                auto src=(p<n?y+p*d:x+(p-n)*d)+b;
                auto v=u+I(j)*width;float w=weight[slot];
                for(int c=0;c<size;c++) {
                    v[c]=(.5f*src[c]-.5f*x[I(first+i)*d+b+c])*factor;
                    shift[c]-=w*v[c];
                }
            }
            for(int j=0;j<k;j++) {
                auto v=u+I(j)*width;
                float s=std::sqrt(weight[I(i)*k+j]);
                for(int c=0;c<size;c++) v[c]=s*(v[c]+shift[c]);
                for(int t=0;t<=j+1;t++) {
                    int l=t<=j?t:k;
                    auto z=u+I(l)*width;float sum=0;
                    for(int c=0;c<size;c++) sum+=v[c]*z[c];
                    block[I(j)*(k+1)+l]+=sum;
                }
            }
        }
        for(int j=0;j<k;j++) for(int l=0;l<j;l++) block[I(l)*(k+1)+j]=block[I(j)*(k+1)+l];
    }
}

// Solve (A + ridge I) X = S by in-place Cholesky. Rounding must not
// push a pivot below the ridge. The unused triangle is not read.
static void solve(float* a,float* s,int k,int d,float ridge) {
    for(int j=0;j<k;j++) for(int l=0;l<=j;l++) {
        auto row=a+I(j)*k;auto prev=a+I(l)*k;
        float u=row[l]+(j==l?ridge:0.f);
        for(int t=0;t<l;t++) u-=row[t]*prev[t];
        row[l]=j==l?std::sqrt(max(u,ridge)):u/prev[l];
    }
    for(int j=0;j<k;j++) for(int c=0;c<d;c++) {
        float u=s[I(j)*d+c];
        for(int l=0;l<j;l++) u-=a[I(j)*k+l]*s[I(l)*d+c];
        s[I(j)*d+c]=u/a[I(j)*k+j];
    }
    for(int j=k-1;j>=0;j--) for(int c=0;c<d;c++) {
        float u=s[I(j)*d+c];
        for(int l=j+1;l<k;l++) u-=a[I(l)*k+j]*s[I(l)*d+c];
        s[I(j)*d+c]=u/a[I(j)*k+j];
    }
}
static void chart(const Call& a) {
    int m=a.n(0),k=a.n(1),d=a.n(2);
    require(k>0 && k<INT32_MAX && d>0);
    I pitch=product(k,k+1);
    auto product_table=a[0].read<float>(product(m,pitch));
    auto weight=a[1].mat<float>(m,k),reach=a[2].read<float>(m),near=a[3].read<float>(m);
    auto y=a[4].mat<float>(a[4].rows(),d);auto ids=a[5].mat<I>(m,k);
    auto origin=a[6].mat<float>(m,d),copy=a[7].read<float>(m);
    auto out=a[8].dest<float>(m,d),gram=a[9].opt_out<float>(product(m,I(d)*d));
    I block=product(2*I(k),I(k)+d+1);
    require(block<=INT64_MAX-d);
    auto temp=scratch<float>(a.threads,block+d);
    #pragma omp parallel for num_threads(a.threads) schedule(static)
    for(int i=0;i<m;i++) {
        auto g=temp.get()+I(omp_get_thread_num())*(block+d),h=g+I(k)*k;
        auto v=h+I(k)*k,s=v+I(k)*d,w=s+I(k)*d,root=w+k,mean=root+k;
        auto table=product_table+I(i)*pitch;
        auto q=out+I(i)*d;
        float trace=0,squares=0,spread=0;
        for(int j=0;j<k;j++) {
            float p=weight[I(i)*k+j];
            squares+=p*p;root[j]=std::sqrt(p);
            trace+=table[I(j)*(k+1)+j];
            std::copy_n(table+I(j)*(k+1),j+1,g+I(j)*k);
        }
        for(int c=0;c<d;c++) {
            mean[c]=0;
            for(int j=0;j<k;j++) mean[c]+=sq(root[j])*y[ids[I(i)*k+j]*d+c];
            for(int j=0;j<k;j++) s[I(j)*d+c]=v[I(j)*d+c]=root[j]*(y[ids[I(i)*k+j]*d+c]-mean[c]);
        }
        for(int j=0;j<k;j++) {
            w[j]=0;
            for(int c=0;c<d;c++) w[j]+=(q[c]-mean[c])*v[I(j)*d+c];
            for(int l=0;l<=j;l++) {
                float p=0;
                for(int c=0;c<d;c++) p+=v[I(j)*d+c]*v[I(l)*d+c];
                h[I(j)*k+l]=p;
            }
            spread+=h[I(j)*k+j];
        }
        constexpr float tiny=std::numeric_limits<float>::min();
        if(1e-4f*spread>tiny) solve(h,w,k,1,1e-4f*spread);
        else std::fill_n(w,k,0.f);
        float ridge=trace*squares,own=1.f-copy[i],away=near[i]/reach[i];
        if(!(ridge>tiny) || !std::isfinite(ridge)) {
            for(int c=0;c<d;c++) q[c]=copy[i]*origin[I(i)*d+c]+own*q[c];
            if(gram) std::fill_n(gram+I(i)*d*d,I(d)*d,0.f);
            continue;
        }
        float share=1.f/(1.f+away*away*squares/trace);
        solve(g,s,k,d,ridge);
        for(int c=0;c<d;c++) {
            float step=0;
            for(int j=0;j<k;j++) step+=s[I(j)*d+c]*(table[I(j)*(k+1)+k]+ridge*w[j]);
            q[c]=copy[i]*origin[I(i)*d+c]+own*(q[c]+share*(mean[c]-q[c]+step));
        }
        if(gram) {
            float f=own*share/reach[i];
            for(int c=0;c<d;c++) for(int e=0;e<d;e++) {
                float p=0;
                for(int j=0;j<k;j++) p+=s[I(j)*d+c]*(v[I(j)*d+e]-ridge*s[I(j)*d+e]);
                gram[(I(i)*d+c)*d+e]=f*f*p;
            }
        }
    }
}

// Local-mode ascent uses double precision for the gain comparison. The
// chart correction that follows operates on the original float map.
static void climb(const Call& a) {
    int m=a.n(0),n=a.n(1),k=a.n(2),d=a.n(3),steps=a.n(4),plain=a.n(5);
    int rows=a[0].rows();
    require(k>0 && d>0 && n<=rows);
    auto map=a[0].mat<float>(rows,d),radius=a[1].read<float>(rows);
    auto spacing=a[2].read<float>(rows),listed=a[3].read<float>(rows);
    auto ids=a[4].mat<I>(m,k); auto distance=a[5].mat<float>(m,k);
    auto out=a[6].dest<float>(m,d),origin=a[7].dest<float>(m,d);
    auto copy=a[8].write<float>(m),near=a[9].write<float>(m);
    double half=.5*std::sqrt(a.f(6));
    I fsize=I(3)*k,dsize=I(2)*d+k;
    auto points=scratch<const float*>(a.threads,k);
    auto floats=scratch<float>(a.threads,fsize);
    auto doubles=scratch<double>(a.threads,dsize);
    #pragma omp parallel for num_threads(a.threads) schedule(dynamic,64)
    for(int i=0;i<m;i++) {
        I worker=omp_get_thread_num();
        auto p=points.get()+worker*k;
        auto w=floats.get()+worker*fsize,r=w+k,gap=r+k;
        auto value=doubles.get()+worker*dsize,y=value+k,z=y+d;
        auto dist=distance+I(i)*k;
        bool blind=std::none_of(dist,dist+k,[](float x){return std::isfinite(x);});
        int count=0,first=0;bool known=false;float usual=0;
        for(int b=0;b<k;b++) {
            float e=dist[b];if(!blind && !std::isfinite(e)) continue;
            I id=ids[I(i)*k+b];
            p[count]=map+id*d;
            w[count]=e;r[count]=radius[id];
            gap[count]=std::pow(float(k)/(float(k)+listed[id]),.85f);
            bool fitted=id<n;
            if(!count || e<w[first] || (e==w[first] && (known!=fitted?fitted:p[count][0]<p[first][0]))) {
                first=count;usual=spacing[id];known=fitted;
            }
            count++;
        }
        float least=near[i]=w[first];
        if(blind) copy[i]=0;
        else if(least>0) copy[i]=usual>0?std::exp(-float(k)*(least/usual)*(least/usual)):0.f;
        else copy[i]=1;
        auto start=origin+I(i)*d;
        std::copy_n(p[first],d,start);
        for(int j=0;j<count;j++) {
            float u=blind?1.f:least>0?least/w[j]:float(w[j]==0);
            w[j]=gap[j]*u*u;
        }
        if(count>1) for(int j=0;j<count;j++) {
            int size=0;
            for(int b=0;b<count;b++) if(j!=b) {
                float g=0;for(int c=0;c<d;c++) g+=sq(p[j][c]-p[b][c]);
                gap[size++]=g;
            }
            int at=(count-2)/2;
            std::nth_element(gap,gap+at,gap+size);
            if(gap[at]>std::numeric_limits<float>::min()) r[j]=min(r[j],gap[at]);
        }
        auto norm=[&](const double* t,int j) {
            double sum=0;
            for(int c=0;c<d;c++) {double u=t[c]-p[j][c];sum+=u*u;}
            return max(sum/r[j],1e-30);
        };
        auto kept=[&](const double* t) {
            double s=0;
            for(int j=0;j<count;j++) s+=w[j]*std::erfc(half*std::log(norm(t,j)));
            return s;
        };
        double best=-1,part=1;
        for(int j=0;j<count;j++) {
            std::copy_n(p[j],d,y);
            value[j]=kept(y);best=max(best,value[j]);
        }
        int at=-1;
        for(int j=0;j<count;j++) if(value[j]>=(1.-1e-5)*best && (at<0 || p[j][0]<p[at][0])) at=j;
        if(at<0) {
            std::fill_n(out+I(i)*d,d,std::numeric_limits<float>::quiet_NaN());
            continue;
        }
        std::copy_n(p[at],d,y);
        double current=value[at];
        for(int b=0;b<steps;b++) {
            std::fill_n(z,d,0.);
            double total=0,edge=0;
            for(int j=0;j<count;j++) {
                double u=norm(y,j),l=half*std::log(u),e=w[j]*std::exp(-l*l),g=e/(u*r[j]);
                edge+=e;total+=g;
                for(int c=0;c<d;c++) z[c]+=g*(p[j][c]-y[c]);
            }
            if(!(edge>1e-7*current)) break;
            for(int c=0;c<d;c++) z[c]=y[c]+part*z[c]/total;
            double proposed=kept(z);
            if(proposed>current) {current=proposed;std::swap(y,z);}
            else part*=.5;
        }
        for(int b=0;b<plain;b++) {
            std::fill_n(z,d,0.);
            double total=0;
            for(int j=0;j<count;j++) {
                double u=1/(1+norm(y,j)),g=w[j]*u*u/r[j];
                total+=g;
                for(int c=0;c<d;c++) z[c]+=g*(p[j][c]-y[c]);
            }
            if(total>0 && std::isfinite(total)) for(int c=0;c<d;c++) y[c]+=z[c]/total;
        }
        for(int c=0;c<d;c++) out[I(i)*d+c]=float(plain?y[c]+copy[i]*(start[c]-y[c]):y[c]);
    }
}
static bool execute(Name name,const Call& a) {
    if(name=="row_distances") distances(a);
    else if(name=="nearest_in_lists") exact(a);
    else if(name=="row_products") products(a);
    else if(name=="climb") climb(a);
    else if(name=="chart") chart(a);
    else return false;
    return true;
}
} // namespace meridian::query
