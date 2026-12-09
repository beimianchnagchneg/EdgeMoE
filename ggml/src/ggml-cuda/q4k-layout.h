#pragma once
#include <stdint.h>
#if defined(__CUDACC__)
#define EDGE_V11_HD __host__ __device__ __forceinline__
#else
#define EDGE_V11_HD inline
#endif
namespace edge_v11 {
// Q4_K: 256 values, 8 groups of 32, 6-bit scales/mins, 128 nibble bytes.
EDGE_V11_HD unsigned scale6(const uint8_t* s, unsigned g) {
    return g < 4 ? s[g] & 63u : (s[g+4] & 15u) | ((s[g-4] >> 6) << 4);
}
EDGE_V11_HD unsigned min6(const uint8_t* s, unsigned g) {
    return g < 4 ? s[g+4] & 63u : (s[g+4] >> 4) | ((s[g] >> 6) << 4);
}
EDGE_V11_HD unsigned quant4(const uint8_t* q, unsigned g, unsigned lane) {
    return (q[(g/2)*32+lane] >> ((g&1)*4)) & 15u;
}
}
#undef EDGE_V11_HD
