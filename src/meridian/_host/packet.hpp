// Interleaved planar gathers. Coordinates are kept as adjacent float32s,
// so one 64-bit gather reads both and cannot access a neighbouring point.
#pragma once
#include "array.hpp"
#if defined(__GNUC__) && !defined(__clang__) && defined(__x86_64__)
#define MERIDIAN_PACKET 1
#include <immintrin.h>
#pragma GCC push_options
#pragma GCC target("avx512f,avx512dq,avx512bw,avx512vl,fma")
namespace meridian::packet {
using V=__m512;
using Id=__m512i;
using Mask=__mmask16;
struct Points { V x,y; };
inline Mask prefix(I n) { return n<16?(1u<<n)-1:65535; }
inline V val(float x) { return _mm512_set1_ps(x); }
inline V load(const float* p,Mask m) { return _mm512_maskz_loadu_ps(m,p); }
inline float sum(V v) {
    alignas(64) float q[16];
    _mm512_store_ps(q,v);
    for(int k=8;k;k/=2) for(int i=0;i<k;i++) q[i]+=q[i+k];
    return q[0];
}
template<int scale> inline Points pair(const void* y,Id id,Mask m) {
    const Id even=_mm512_setr_epi32(0,2,4,6,8,10,12,14,16,18,20,22,24,26,28,30);
    const Id odd=_mm512_setr_epi32(1,3,5,7,9,11,13,15,17,19,21,23,25,27,29,31);
    Id a=_mm512_mask_i32gather_epi64(Id{},m&255,_mm512_castsi512_si256(id),y,scale);
    Id b=_mm512_mask_i32gather_epi64(Id{},m>>8,_mm512_extracti64x4_epi64(id,1),y,scale);
    return {_mm512_castsi512_ps(_mm512_permutex2var_epi32(a,even,b)),
            _mm512_castsi512_ps(_mm512_permutex2var_epi32(a,odd,b))};
}
inline Points points(const XY* y,Id id,Mask m) {
    return pair<sizeof(XY)>(y,id,m);
}
} // namespace meridian::packet
#pragma GCC pop_options
#else
#define MERIDIAN_PACKET 0
#endif
