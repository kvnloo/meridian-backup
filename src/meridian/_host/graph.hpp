// Graph construction over complete rows. No concurrent floating additions:
// worker ownership is by source, reductions are in reference order.
#pragma once
#include "array.hpp"

namespace meridian::graph {
// Feature lanes sum squares in a fixed tree. Only independent rows depend
// on the worker count.
MERIDIAN_MULTIVERSION static float distance(const float* x,const float* y,int d) {
    constexpr int width=8;
    float a[width]{};
    int j=0;
    for(;j+width<=d;j+=width) {
        #pragma omp simd
        for(int t=0;t<width;t++) {
            float e=x[j+t]-y[j+t];
            a[t]+=e*e;
        }
    }
    float b=((a[0]+a[1])+(a[2]+a[3]))+((a[4]+a[5])+(a[6]+a[7]));
    for(;j<d;j++) { float e=x[j]-y[j]; b+=e*e; }
    return b;
}

static void update(const Call& a) {
    int n=a[0].rows(),d=a[0].cols(),m=a[1].rows();
    auto x=a[0].mat<float>(n,d), y=a[1].mat<float>(m,d);
    auto nearest=a[2].write<float>(n);
    #pragma omp parallel for num_threads(a.threads) schedule(static)
    for(int i=0;i<n;i++) {
        float best=nearest[i];
        for(int j=0;j<m;j++) best=min(best,distance(x+I(i)*d,y+I(j)*d,d));
        nearest[i]=best;
    }
}

static void accept(const Call& a) {
    int n=a[0].rows(), d=a[0].cols(),m=a[2].rows();
    auto x=a[0].mat<float>(n,d), nearest=a[1].read<float>(n);
    auto propose=a[2].read<I>(m); auto uniform=a[3].read<double>(m);
    auto keep=a[4].write<I>(I(m)+1);
    int count=0;
    double alpha=a.d(0);
    for(int t=0;t<m;t++) {
        I i=propose[t]; float best=nearest[i];
        for(int j=0;j<count;j++) best=min(best,distance(x+i*d,x+keep[j]*d,d));
        if(best==nearest[i] || uniform[t]<std::pow(double(best/nearest[i]),alpha)) keep[count++]=i;
    }
    keep[m]=count;
}

// Two equivalent intersection orders are available. For a short ticket
// interval walk consecutive tickets; for a short list prefix, intersect it
// with the interval by binary search. Both implementations use list rank,
// then ticket, to settle a distance tie, including a repeated data point.
struct Offer { float value; I rank; int id; };
static void partners(const Call& a) {
    int n=a.n(0),d=a.n(1),width=a.n(2),first=a.n(3),teams=a.n(5),s=a.n(6),offset=a.n(7),m=a.n(8),patches=a.n(9);
    float enough=a.f(4);
    auto x=a[0].mat<float>(n,d);
    auto lists=a[1].read<int>(n);
    int count=a[3].rows();
    auto start=a[2].read<int>(I(count)+1), pairs=a[3].mat<int>(count,width);
    auto member=a[4].read<int>(n), ordered=a[5].read<int>(n),ticket=a[6].read<int>(n);
    auto patch=a[7].opt<int>(n);auto stretch=a[8].opt<float>(I(patches)*patches);
    auto to=a[9].dest<int>(n,m);
    require(n>0 && count>0 && teams>0 && s>0 && offset<=m-s && (!stretch || patch));
    vector<int> reversed(n);
    for(int i=0;i<n;i++) reversed[ticket[i]]=i;
    vector<int> prefix(count);
    vector<Byte> inverse(count);
    for(int l=0;l<count;l++) {
        int stop=0; float seen=0;
        while(stop<width && (stop<first || seen<enough)) {
            int j=pairs[I(l)*width+stop++];
            seen+=float(start[j+1]-start[j]);
        }
        prefix[l]=stop;
        // A ticket lookup vs the worst-case search path of a mean list.
        int probes=1+std::bit_width(U(ceil_div(n,count)));
        inverse[l]=ceil_div(n,teams)<=I(stop)*probes;
    }
    auto pool=scratch<Offer>(a.threads,s);
    auto rank=scratch<int>(a.threads,count);
    #pragma omp parallel num_threads(a.threads)
    {
        auto p=pool.get()+I(omp_get_thread_num())*s;
        auto priority=rank.get()+I(omp_get_thread_num())*count;
        std::fill_n(priority,count,-1);
        #pragma omp for schedule(dynamic,1)
        for(int l=0;l<count;l++) {
            int stop=prefix[l];
            auto near=pairs+I(l)*width;
            if(inverse[l]) for(int j=0;j<stop;j++) priority[near[j]]=j;
            for(int r=start[l];r<start[l+1];r++) {
                int i=member[r];
                std::fill_n(p,s,Offer{INFINITY,0,i});
                I team=I(ticket[i])*teams/n;
                int lo=int((team*n+teams-1)/teams),hi=int(((team+1)*n+teams-1)/teams);
                auto visit=[&](int c,int pos) {
                    if(i==c) return;
                    float value=distance(x+I(i)*d,x+I(c)*d,d);
                    if(stretch) value*=stretch[I(patch[i])*patches+patch[c]];
                    I order=I(pos)*n+ticket[c];
                    auto better=[&](int j) {
                        return value<p[j].value || (value==p[j].value && order<p[j].rank);
                    };
                    if(!better(s-1)) return;
                    int at=s-1;
                    while(at && better(at-1)) { p[at]=p[at-1]; --at; }
                    p[at]={value,order,c};
                };
                if(inverse[l]) {
                    for(int t=lo;t<hi;t++) {
                        int c=reversed[t],pos=priority[lists[c]];
                        if(pos>=0) visit(c,pos);
                    }
                } else for(int j=0;j<stop;j++) {
                    int z=near[j],end=start[z+1];
                    auto it=std::lower_bound(ordered+start[z],ordered+end,lo);
                    for(;it!=ordered+end && *it<hi;++it) visit(member[it-ordered],j);
                }
                for(int j=0;j<s;j++) to[I(i)*m+offset+j]=p[j].id;
            }
            if(inverse[l]) for(int j=0;j<stop;j++) priority[near[j]]=-1;
        }
    }
}

// The profile graph has bounded row degree. Reuse a local hash table
// for each row without sorting or making a dense square matrix.
// A worker's lookup table is sparse: only k scores need clearing each
// time. Limiting concurrency by k keeps all tables together no larger
// than one adjacency array. Reverse insertion keeps the first duplicate.
MERIDIAN_MULTIVERSION static void intersect(float* table,int k,int first,int begin,int end,
        const int* nb,const Code* code,float* out) {
    for(int r=begin;r<end;r++) {
        I i=I(r+first)*k;
        for(int l=k-1;l>=0;l--) table[nb[i+l]]=weight(code[i+l]);
        for(int l=0;l<k;l++) {
            I j=I(nb[i+l])*k; float sum=0;
            for(int b=0;b<k;b++) sum=std::fma(table[nb[j+b]],weight(code[j+b]),sum);
            out[I(r)*k+l]=sum;
        }
        for(int l=0;l<k;l++) table[nb[i+l]]=0;
    }
}
static void overlap(const Call& a) {
    int first=a.n(0),n=a.n(1),k=a.n(2),rows=a[0].rows();
    require(first<=rows-n && k>0);
    auto nb=a[0].mat<int>(rows,k); auto code=a[1].mat<Code>(rows,k);
    auto out=a[2].write<float>(I(n)*k);
    if(!n) return;
    int workers=min(k,min(n,a.threads));
    auto pool=scratch<float>(workers,rows);
    #pragma omp parallel num_threads(workers)
    {
        int i=omp_get_thread_num(),nt=omp_get_num_threads();
        auto table=pool.get()+I(i)*rows;
        std::fill_n(table,rows,0.f);
        intersect(table,k,first,cut(n,i,nt),cut(n,i+1,nt),nb,code,out);
    }
}

static void symmetric(const Call& a) {
    int n=a[0].rows(),k=a.n(0);
    auto nb=a[0].mat<int>(n,k); auto code=a[1].mat<Code>(n,k);
    auto w=a[2].dest<Code>(n,k); auto solo=a[3].dest<Byte>(n,k);
    #pragma omp parallel for num_threads(a.threads) schedule(static)
    for(int i=0;i<n;i++) for(int r=0;r<k;r++) {
        I p=I(i)*k+r, j=I(nb[p])*k;
        float x=weight(code[p]);
        auto found=std::find(nb+j,nb+j+k,i);
        solo[p]=found==nb+j+k;
        // The reciprocal square and add are one rounded float operation.
        if(!solo[p]) {
            float reciprocal=float(code[found-nb])*(1.f/65535.f);
            x=std::fma(reciprocal,reciprocal,x);
        }
        w[p]=Code(std::fma(std::sqrt(.5f*x),65535.f,.5f));
    }
}

static void permute(const Call& a) {
    int n=a[1].rows(); auto out=a[1].write<I>(n);
    auto draws=a[0].read<U>(max(0,n-1));
    std::iota(out,out+n,I(0));
    for(int i=0;i<n-1;i++) std::swap(out[i],out[i+draws[i]%(n-i)]);
}

// Reverse adjacency is stored only for missing directions of near edges,
// and for all far links. Preserve source order within every reverse list.
static void offsets(const Call& a) {
    int n=a[0].rows(), k=a[0].cols();
    I size=I(n)*k;
    auto to=a[0].mat<int>(n,k); auto keep=a[1].opt<Byte>(size);
    auto ptr=a[2].write<I>(I(n)+1);
    std::fill_n(ptr,I(n)+1,0);
    for(I i=0;i<size;i++) if(!keep || keep[i]) ptr[to[i]+1]++;
    std::partial_sum(ptr,ptr+n+1,ptr);
}

static void transpose(const Call& a) {
    int n=a[0].rows(), k=a[0].cols(), per=a.n(0);
    I size=I(n)*k;
    auto to=a[0].mat<int>(n,k); auto keep=a[1].opt<Byte>(size);
    auto ptr=a[2].read<I>(I(n)+1); auto out=a[3].write<int>(ptr[n]);
    vector<I> next(ptr,ptr+n);
    if(keep) {
        auto code=a[4].read<Code>(size), lookup=a[5].read<Code>(65536);
        auto w=a[6].write<Code>(ptr[n]);
        for(int i=0;i<n;i++) for(int j=0;j<k;j++) {
            I p=I(i)*k+j;
            if(keep[p]) {
                I at=next[to[p]]++;
                out[at]=i;
                w[at]=lookup[code[p]];
            }
        }
    } else {
        require(per>0 && k<=I(per)*256);
        auto level=a[6].write<Byte>(ptr[n]);
        for(int i=0;i<n;i++) for(int j=0;j<k;j++) {
            I at=next[to[I(i)*k+j]]++;
            out[at]=i;
            level[at]=j/per;
        }
    }
}

static void patch_weights(const Call& a) {
    int n=a[0].rows(), k=a[0].cols(), m=a[4].rows();
    auto to=a[0].mat<int>(n,k); auto code=a[1].mat<Code>(n,k);
    auto group=a[2].read<I>(n); auto val=a[3].read<float>(65536);
    auto out=a[4].dest<double>(m,m);
    for(int i=0;i<n;i++) {
        auto row=out+group[i]*m;
        for(int j=0;j<k;j++) {
            I p=I(i)*k+j;
            row[group[to[p]]]+=val[code[p]];
        }
    }
}

static void row_weight(const Call& a) {
    int n=a[0].rows(), k=a[0].cols();
    auto w=a[0].mat<Code>(n,k); auto ptr=a[1].read<I>(I(n)+1);
    auto rev=a[2].read<Code>(ptr[n]); auto val=a[3].read<float>(65536);
    auto out=a[4].write<double>(n);
    #pragma omp parallel for schedule(static) num_threads(a.threads)
    for(int i=0;i<n;i++) {
        double total=0;
        for(int j=0;j<k;j++) total+=val[w[I(i)*k+j]];
        for(I b=ptr[i];b<ptr[i+1];b++) total+=val[rev[b]];
        out[i]=total;
    }
}

static bool execute(Name op,const Call& a) {
    if(op=="update_nearest") update(a);
    else if(op=="accept_centers") accept(a);
    else if(op=="team_mates") partners(a);
    else if(op=="shared_neighbours") overlap(a);
    else if(op=="symmetrise") symmetric(a);
    else if(op=="permute") permute(a);
    else if(op=="offsets") offsets(a);
    else if(op=="transpose") transpose(a);
    else if(op=="patch_weights") patch_weights(a);
    else if(op=="row_weight") row_weight(a);
    else return false;
    return true;
}
} // namespace meridian::graph
