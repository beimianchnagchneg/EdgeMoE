#pragma once
#include <stdint.h>
#if defined(__CUDACC__)
#define EDGE111_HD __host__ __device__ __forceinline__
#else
#define EDGE111_HD inline
#endif
namespace edge_v111 {
// A 32-bit word covers four adjacent nibble bytes in one group pair.
EDGE111_HD unsigned pair_id(unsigned lane) { return lane >> 3; }
EDGE111_HD unsigned byte_in_pair(unsigned lane, unsigned j) { return (lane & 7u)*4u+j; }
EDGE111_HD unsigned activation_index(unsigned lane,unsigned j,unsigned high) {
    return pair_id(lane)*64u+high*32u+byte_in_pair(lane,j);
}
// Transpose each 256-element activation tile to [high][byte][lane].
EDGE111_HD unsigned shared_index(unsigned k) {
    const unsigned v=k&255u, p=v>>6, high=(v>>5)&1u, byte=v&31u;
    return (k&~255u)+high*128u+(byte&3u)*32u+p*8u+(byte>>2);
}
struct Pair { unsigned scale, min; }; // two 6-bit values packed in separate bytes
// s0/s1/s2 are little-endian words containing scales[0:4], [4:8], [8:12].
EDGE111_HD Pair decode_pair(uint32_t s0,uint32_t s1,uint32_t s2,unsigned p) {
    const unsigned shift=(p&1u)*16u;
    const unsigned a=s0>>shift, b=s1>>shift, c=s2>>shift;
    if (p<2) return {a&0x3f3fu,b&0x3f3fu};
    return {((a>>2)&0x3030u)|(c&0x0f0fu),
            ((b>>2)&0x3030u)|((c>>4)&0x0f0fu)};
}
}
#undef EDGE111_HD
