// Nearest map positions. The lower bound is the squared distance to the
// exact coordinate box of each interval in the stable Morton order. The
// same sequence of float operations is used for a point and for a box.
#pragma once
#include "array.hpp"
#include "prefix64.hpp"
namespace meridian::places {

using Key=std::uint64_t;
constexpr int leaf=16; // one 64-byte packet of distances
inline Key key(float d, U p) { return (Key(std::bit_cast<U>(d))<<32) | p; }
inline Key spread2(Key x) {
    x=(x | (x<<16))&0x0000ffff0000ffffULL;
    x=(x | (x<<8)) &0x00ff00ff00ff00ffULL;
    x=(x | (x<<4)) &0x0f0f0f0f0f0f0f0fULL;
    x=(x | (x<<2)) &0x3333333333333333ULL;
    return (x | (x<<1))&0x5555555555555555ULL;
}
inline Key spread3(Key x) {
    x=(x | (x<<32))&0x001f00000000ffffULL;
    x=(x | (x<<16))&0x001f0000ff0000ffULL;
    x=(x | (x<<8)) &0x100f00f00f00f00fULL;
    x=(x | (x<<4)) &0x10c30c30c30c30c3ULL;
    return (x | (x<<2))&0x1249249249249249ULL;
}

template<int dim> static void codes(const Call& a) {
    int n=a[0].rows(),depth=a.n(0);
    double span=a.d(1);
    require(depth>=1 && depth<=20 && span>0 && std::isfinite(span));
    const float *x=a[0].mat<float>(n,dim),*low=a[1].read<float>(dim);
    auto out=a[2].write<I>(n);
    int width=1<<depth;
    #pragma omp parallel for num_threads(a.threads) schedule(static)
    for(int i=0;i<n;i++) {
        Key k=0;
        for(int d=0;d<dim;d++) {
            double at=double(x[I(i)*dim+d]-low[d])/span*width;
            Key t=Key(max(0.,min(at,double(width-1))));
            k|=(dim==2?spread2(t):spread3(t))<<d;
        }
        out[i]=I(k);
    }
}

template<int dim> struct Box {
    float low[dim],high[dim];
    void set(const float* points, int n) {
        for(int d=0;d<dim;d++) {
            float a=INFINITY,b=-INFINITY;
            for(int p=0;p<n;p++) {
                float x=points[p*dim+d];
                a=min(a,x); b=max(b,x);
            }
            low[d]=a; high[d]=b;
        }
    }
    void combine(const Box& a,const Box& b) {
        for(int d=0;d<dim;d++) {
            low[d]=min(a.low[d],b.low[d]);
            high[d]=max(a.high[d],b.high[d]);
        }
    }
    float gap(const float* x) const {
        float d2=0;
        for(int d=0;d<dim;d++) {
            float t=max(0.f,max(low[d]-x[d],x[d]-high[d]));
            d2+=t*t;
        }
        return d2;
    }
};

template<int dim> struct Branch {
    Box<dim> box;
    int start,end,left,right;
    Key lower(const float* x) const { return key(box.gap(x),start); }
};

template<int dim> inline int construct(vector<Branch<dim>>& tree,const I* code,const float* pts,int start,int end) {
    int id=num(tree.size());
    tree.emplace_back();
    tree[id].start=start; tree[id].end=end;
    if(end-start<=leaf) {
        tree[id].box.set(pts+I(start)*dim,end-start);
        tree[id].left=tree[id].right=-1;
        return id;
    }
    int mid=start+(end-start)/2;
    I diff=code[start]^code[end-1];
    // Never cut an interval across two different prefixes: a bounding
    // box spanning unrelated spatial cells can cover most of the map.
    if(diff) {
        I divide=I(std::bit_floor(Key(diff)));
        I right=(code[end-1]/divide)*divide;
        mid=int(std::lower_bound(code+start,code+end,right)-code);
    }
    int l=construct(tree,code,pts,start,mid), r=construct(tree,code,pts,mid,end);
    tree[id].left=l; tree[id].right=r;
    tree[id].box.combine(tree[l].box,tree[r].box);
    return id;
}

// Nonnegative distances in the high word, stable index in the low word.
// The heap has four children per node to shorten its dependent update path.
inline void replace_root(Key* heap,int n,Key a) {
    int i=0,j=1;
    while(j+3<n) {
        int x=heap[j]<heap[j+1]?j+1:j, y=heap[j+2]<heap[j+3]?j+3:j+2;
        j=heap[x]<heap[y]?y:x;
        if (a>=heap[j]) { heap[i]=a; return; }
        heap[i]=heap[j]; i=j; j=4*i+1;
    }
    if(j<n) {
        int p=j;
        for(int q=j+1;q<min(j+4,n);q++) if(heap[p]<heap[q]) p=q;
        if(a<heap[p]) { heap[i]=heap[p]; i=p; }
    }
    heap[i]=a;
}

template<int dim>
MERIDIAN_MULTIVERSION static void search(const float* __restrict__ q, const float* __restrict__ pts,
        const I* order, const Branch<dim>* tree, int k, const int* ranks, int cols,
        int* __restrict__ out, int begin, int end, Key* heap) {
    struct Visit { U node; Key min_key; };
    // Every split consumes one differing Morton bit or, for identical
    // codes, one bit of the row count. A descent stacks one sibling per split.
    Visit todo[std::numeric_limits<Key>::digits+std::numeric_limits<U>::digits+1];
    for(int i=begin;i<end;i++) {
        auto x=(q?q:pts)+I(i)*dim;
        std::fill_n(heap,k,~Key(0));
        int top=1;
        todo[0]={0,0};
        while(top) {
            auto [node,lower]=todo[--top];
            if(lower>=heap[0]) continue;
            while(tree[node].left>=0) {
                U left=tree[node].left, right=tree[node].right;
                Key lo=tree[left].lower(x),hi=tree[right].lower(x);
                if(hi<lo) { std::swap(left,right); std::swap(lo,hi); }
                if(hi<heap[0]) todo[top++]={right,hi};
                node=left; lower=lo;
                if(lower>=heap[0]) break;
            }
            if(lower>=heap[0]) continue;
            int start=tree[node].start,count=tree[node].end-start;
            float d[leaf];
            #pragma omp simd
            for(int l=0;l<count;l++) {
                float s=0;
                for(int j=0;j<dim;j++) {
                    float v=x[j]-pts[I(start+l)*dim+j];
                    s+=v*v;
                }
                d[l]=s;
            }
            for(int l=0;l<count;l++) {
                int p=start+l;
                Key a=key(d[l],p);
                if((q || p!=i) && a<heap[0]) replace_root(heap,k,a);
            }
        }
        auto row=out+I(q?i:order[i])*cols;
        int dest=cols-1;
        for(int j=k-1;dest>=0 && j>=0;j--) {
            while(dest>=0 && ranks[dest]==j) row[dest--]=int(order[U(heap[0])]);
            if(j) replace_root(heap,j,heap[j]);
        }
    }
}

#if MERIDIAN_PACKET
// Share the traversal among one packet of reference queries in a leaf.
// Per-point distances are still computed before selection. A loose bound
// may admit a long list: fall back to the ordered heap, never drop a site.
using prefix64::vp;
using prefix64::Z;
template<int dim> inline Key lower(const Box<dim>& a,const Branch<dim>& b){
    float d2=0;
    for(int j=0;j<dim;j++){
        float t=max(0.f,max(a.low[j]-b.box.high[j],b.box.low[j]-a.high[j]));d2+=t*t;
    }
    return key(d2,b.start);
}
template<int dim> inline Key upper(const Box<dim>& a,const float* x,int p){
    float d2=0;
    for(int j=0;j<dim;j++){
        float t=max(x[j]-a.low[j],a.high[j]-x[j]);d2+=t*t;
    }
    return key(d2,p);
}
#pragma GCC push_options
#pragma GCC target("avx512f,avx512dq,avx512bw,avx512vl")
template<int dim> static inline int values(const float* __restrict__ x,int i,const float* __restrict__ y,const int* id,int n,Key* __restrict__ out, Key cut){
    int used=0;
    Z edge=_mm512_set1_epi64(cut),self=_mm512_set1_epi64(i);
    for(int j=0;j<n;j+=vp){
        __mmask8 live=(1u<<min(n-j,vp))-1;
        __m256 s{};
        for(int d=0;d<dim;d++){
            __m256 diff=_mm256_set1_ps(x[d])-_mm256_loadu_ps(y+I(j)*dim+vp*d);
            s+=diff*diff;
        }
        Z p=_mm512_cvtepu32_epi64(_mm256_loadu_si256((const __m256i*)(id+j)));
        Z a=_mm512_or_si512(_mm512_slli_epi64(_mm512_cvtepu32_epi64(_mm256_castps_si256(s)),32),p);
        live&=_mm512_cmpneq_epi64_mask(p,self)&_mm512_cmp_epu64_mask(a,edge,_MM_CMPINT_LE);
        _mm512_mask_compressstoreu_epi64(out+used,live,a);used+=std::popcount(unsigned(live));
    }
    return used;
}
#pragma GCC pop_options

template<int dim> struct Block {
    const float* pts;
    const Branch<dim>* tree;
    const I* order;
    const int* ranks;
    int* out;
    int k,cols;
    struct Node{ U node;Key lower; };
    // heap[0] is an upper bound on the k-th neighbour distance of every
    // point in the query box. Each site contributes its worst distance
    // over the box. Keep k+1 because at most one of those sites is self.
    // A reference box whose *minimum* key is already worse cannot help.
    int gather(const Box<dim>& ref,Key* heap, int* id,float* y,int bound)const{
        std::fill_n(heap,k+1,~Key(0));
        Node todo[std::numeric_limits<Key>::digits+std::numeric_limits<U>::digits+1]={{0,0}};
        int top=1,n=0;
        while(top){
            auto [cur,cost]=todo[--top];
            if(cost>=heap[0]) continue;
            while(tree[cur].left>=0){
                U l=tree[cur].left,r=tree[cur].right;
                Key a=lower(ref,tree[l]),b=lower(ref,tree[r]);
                if(b<a){std::swap(a,b);std::swap(l,r);}
                if(b<heap[0])todo[top++]={r,b};
                cur=l;cost=a;
                if(a>=heap[0])break;
            }
            if(cost>=heap[0])continue;
            for(int j=tree[cur].start;j<tree[cur].end;j++){
                auto p=pts+I(j)*dim;
                Key a=upper(ref,p,j);
                if(a<heap[0])replace_root(heap,k+1,a);
                if(key(ref.gap(p),j)<=heap[0]){
                    if(n>=bound)return 0;
                    id[n]=j;
                    for(int c=0;c<dim;c++) y[(n/vp)*vp*dim+c*vp+n%vp]=p[c];
                    n++;
                }
            }
        }return n;
    }
    void run(int begin,int end,Key* heap,Key* list,Key* work,int* id,float* y,int bound)const{
        Box<dim> box;box.set(pts+I(begin)*dim,end-begin);
        int n=gather(box,heap,id,y,bound);
        if(!n){
            places::search<dim>(nullptr,pts,order,tree,k,ranks,cols,out,begin,end,heap);return;
        }
        for(int i=begin;i<end;i++){
            const float* p=pts+I(i)*dim;
            int m=values<dim>(p,i,y,id,n,list,heap[0]);
            if(m<k) {
                search<dim>(nullptr,pts,order,tree,k,ranks,cols,out,i,i+1,heap);
                continue;
            }
            prefix64::top(list,work,m,k);
            auto pos=out+order[i]*cols;
            for(int b=0;b<cols;b++)pos[b]=int(order[U(list[ranks[b]])]);
        }
    }
};

template<int dim>
static void by_leaf(const float* pts,const vector<Branch<dim>>& boxes,const I* order,
        const int* ranks,int* out,int k,int cols,int n,int threads,Key* heaps){
    // Allow one full list of candidates per member of a leaf. Scratch is
    // independent of map size at fixed k, with one vector of tail padding.
    int bound=int(min(I(n),I(leaf)*(k+1)));
    I sites=I(bound)+vp,words=I(bound)+64;
    auto ids=scratch<int>(threads,sites);
    auto coordinates=scratch<float>(threads,dim*sites);
    auto keys=scratch<Key>(threads,2*words);
    Block<dim> b{pts,boxes.data(),order,ranks,out,k,cols};
    #pragma omp parallel num_threads(threads)
    {
        I t=omp_get_thread_num();
        auto list=keys.get()+t*2*words;
        auto heap=heaps+t*(k+1);
        auto id=ids.get()+t*sites;
        auto data=coordinates.get()+t*dim*sites;
        std::fill_n(id,sites,0);
        std::fill_n(data,sites*dim,0.f);
        #pragma omp for schedule(dynamic,64)
        for(size_t j=0;j<boxes.size();j++){
            auto& ref=boxes[j];
            if(ref.left<0) for(int i=ref.start;i<ref.end;i+=vp){
                b.run(i,i+min(vp,ref.end-i),heap,list,list+words,id,data,bound);
            }
        }
    }
}
#endif

template<int dim> static void nearest(const Call& a) {
    int m=a.n(0), n=a.n(1), k=a.n(3), cols=a.n(4);
    bool own=!a[0].present();
    require(a.n(2)==dim && k>0 && k<=n-int(own) && k<=INT32_MAX/4 && (!own || m==n));
    const float* q=own?nullptr:a[0].mat<float>(m,dim);
    auto points=a[1].mat<float>(n,dim);
    auto order=a[3].read<I>(n);
    auto ranks=a[5].read<int>(cols);
    int* out=a[7].dest<int>(m,cols);
    if(!cols || !m) return;
    require(ranks[0]>=0 && ranks[cols-1]<k && std::is_sorted(ranks,ranks+cols));
    auto code=a[2].read<I>(n);
    vector<Branch<dim>> boxes;
    boxes.reserve(I(4)*n/leaf+1);
    require(code[0]>=0 && std::is_sorted(code,code+n));
    construct(boxes,code,points,0,n);
    auto work=scratch<Key>(a.threads,k+1);
#if MERIDIAN_PACKET
    if(own && __builtin_cpu_supports("x86-64-v4")) {
        by_leaf(points,boxes,order,ranks,out,k,cols,n,a.threads,work.get());
        return;
    }
#endif
    #pragma omp parallel for num_threads(a.threads) schedule(dynamic,1)
    for(int i=0;i<m;i+=256) search(q,points,order,boxes.data(),k,ranks,cols,out,i,i+min(256,m-i),work.get()+I(omp_get_thread_num())*k);
}

static bool execute(Name name,const Call& a) {
    if(name=="morton") {
        if(a[0].cols()==2) codes<2>(a); else if(a[0].cols()==3) codes<3>(a); else return false;
    } else if(name=="nearest_in_tree") {
        if(a.n(2)==2) nearest<2>(a); else if(a.n(2)==3) nearest<3>(a); else return false;
    } else return false;
    return true;
}
} // namespace meridian::places
