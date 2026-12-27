#pragma once
// Lexicographic selection on (nonnegative float distance, row position).
// No floating-point comparison in this step: sorting the combined words
// also makes boundary ties independent of the order in which boxes arrived.
#include "packet.hpp"
#if MERIDIAN_PACKET
namespace meridian::prefix64 {
using Key=std::uint64_t;
#pragma GCC push_options
#pragma GCC target("avx512f,avx512dq,avx512bw,avx512vl")
using Z=__m512i;
constexpr int vp=8; // one register of unsigned 64-bit keys
inline Z less(Z a,Z b){return _mm512_min_epu64(a,b);}
inline Z more(Z a,Z b){return _mm512_max_epu64(a,b);}
template<int n> inline __attribute__((always_inline)) Z flip(Z a){
    if constexpr(n==1)return _mm512_shuffle_epi32(a,_MM_PERM_BADC);
    if constexpr(n==2)return _mm512_shuffle_i64x2(a,a,_MM_SHUFFLE(2,3,0,1));
    if constexpr(n==3)return _mm512_permutex_epi64(a,_MM_SHUFFLE(0,1,2,3));
    if constexpr(n==4)return _mm512_shuffle_i64x2(a,a,_MM_SHUFFLE(1,0,3,2));
    if constexpr(n==7)return _mm512_permutexvar_epi64(_mm512_set_epi64(0,1,2,3,4,5,6,7),a);
}
template<int n,int pattern> inline __attribute__((always_inline)) void stage(Z& a){
    auto b=flip<n>(a);
    a=_mm512_mask_blend_epi64(pattern,less(a,b),more(a,b));
}
inline __attribute__((always_inline)) void join(Z& v){stage<4,0xf0>(v);stage<2,0xcc>(v);stage<1,0xaa>(v);}
inline __attribute__((always_inline)) void sort8(Z& v){stage<1,0xaa>(v);stage<3,0xcc>(v); stage<1,0xaa>(v);stage<7,0xf0>(v);join(v);}
template<int n> inline __attribute__((always_inline)) void combine(Z* a){
    if constexpr(n==1){join(a[0]);}
    else {
        #pragma GCC unroll 8
        for(int i=0;i<n/2;i++) {Z x=a[i],y=a[i+n/2];a[i]=less(x,y);a[i+n/2]=more(x,y);}
        combine<n/2>(a);combine<n/2>(a+n/2);
    }
}
// Sort power-of-two groups of vectors with a bitonic merge. Padding keys
// are larger than all real points, including those at infinite distance.
template<int n> inline __attribute__((always_inline)) void sequence(Z* a){
    if constexpr(n==1)sort8(a[0]);
    else {
        sequence<n/2>(a);sequence<n/2>(a+n/2);
        #pragma GCC unroll 8
        for(int i=0;i<n/2;i++) {
            Z x=a[i],y=flip<7>(a[n-1-i]); a[i]=less(x,y);a[n-1-i]=flip<7>(more(x,y));
        }
        combine<n/2>(a);combine<n/2>(a+n/2);
    }
}
template<int n> inline __attribute__((always_inline)) void sorter(Key* k,int size){
    Z a[n];
    #pragma GCC unroll 16
    for(int i=0;i<n;i++) {
        int count=std::max(0,std::min(size-vp*i,vp));
        __mmask8 mask=(1u<<count)-1;
        a[i]=_mm512_mask_loadu_epi64(_mm512_set1_epi64(-1),mask,k+vp*i);
    }
    sequence<n>(a);
    #pragma GCC unroll 16
    for(int i=0;i<n;i++) {
        int count=std::max(0,std::min(size-vp*i,vp));
        _mm512_mask_storeu_epi64(k+vp*i,(1u<<count)-1,a[i]);
    }
}
static inline int partition(Key* src,Key* dest,int n,Key pivot){
    Z b=_mm512_set1_epi64(pivot);
    int i=0,j=n;
    for(int s=0;s<n;s+=vp){
        int width=min(vp,n-s);__mmask8 mask=(1u<<width)-1;
        Z u=_mm512_maskz_loadu_epi64(mask,src+s);
        __mmask8 lo=_mm512_mask_cmp_epu64_mask(mask,u,b,_MM_CMPINT_LT);
        int count=std::popcount(unsigned(lo));j-=width-count;
        _mm512_mask_compressstoreu_epi64(dest+i,lo,u);
        _mm512_mask_compressstoreu_epi64(dest+j,mask&~lo,u);
        i+=count;
    }return i;
}
// Only the lowest k values are required. A split writes to the other
// buffer; the two recursive calls only visit disjoint intervals. Revert
// to the comparison sort if adversarial order exhausts the depth bound.
// Both arrays include 64 extra words for the masked final vector.
static void top(Key* src,Key* work,int n,int k,unsigned depth=0){
    if(n<=8){sorter<1>(src,n);return;}
    if(n<=16){sorter<2>(src,n);return;}
    if(n<=32){sorter<4>(src,n);return;}
    if(n<=64){sorter<8>(src,n);return;}
    if(depth>2u*std::bit_width(U(n))) {std::partial_sort(src,src+k,src+n);return;}
    Key a=src[n/2],b=src[0],c=src[n-1],p=max(min(a,b),min(max(a,b),c));
    int low=partition(src,work,n,p);
    if(low==0||low==n){std::partial_sort(src,src+k,src+n);return;}
    int used=min(low,k);
    top(work,src,low,used,depth+1);
    if(k>low)top(work+low,src+low,n-low,k-low,depth+1);
    std::copy_n(work,k,src);
}
#pragma GCC pop_options
} // namespace meridian::prefix64
#endif
