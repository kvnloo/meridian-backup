// Ordered sum along a contiguous feature axis. NumPy partitions the
// axis into 128-value blocks, halves on a multiple of eight, and adds the
// scalar tail last. Map the values in place instead of materializing a tile.
#pragma once
#include "array.hpp"
namespace meridian {
template<class T,class Fn> inline T contiguous_sum(int n,const Fn& value,int first=0) {
    if(n>128) {
        int m=n/2; m-=m%8;
        return contiguous_sum<T>(m,value,first)+contiguous_sum<T>(n-m,value,first+m);
    }
    if(n<8) {
        T s=0;
        for(int j=0;j<n;j++) s+=value(first+j);
        return s;
    }
    T a[8];
    for(int j=0;j<8;j++) a[j]=value(first+j);
    int k=8;
    for(;k+7<n;k+=8) for(int j=0;j<8;j++) a[j]+=value(first+k+j);
    T s=((a[0]+a[1])+(a[2]+a[3]))+((a[4]+a[5])+(a[6]+a[7]));
    for(;k<n;k++) s+=value(first+k);
    return s;
}
} // namespace meridian
