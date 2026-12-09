#pragma once
#include "q4k-layout.h"
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <stddef.h>
#include <stdint.h>

namespace edge_v11 {
struct alignas(2) Block {
    __half d, dmin;
    uint8_t scales[12];
    uint8_t qs[128];
};
static_assert(sizeof(Block)==144 && offsetof(Block,scales)==4 && offsetof(Block,qs)==16,
              "unexpected Q4_K layout");

// A warp computes one output row, a block handles several rows of one expert.
// FP16 input/weight values are expanded to FP32 registers for exact half-product
// and FP32 FMA accumulation. No Q8 activation, no full dequantized weight tensor.
template<int K, int M, int WARPS, bool HALF_OPERANDS>
__global__ void fused_q4k_gemv(const char* weights, const float* x,
    const int32_t* ids, float* y, size_t wrow, size_t wslot,
    size_t xexpert, size_t yexpert, size_t idstride, int slots) {
    const unsigned lane = threadIdx.x & 31;
    const unsigned warp = threadIdx.x >> 5;
    const unsigned e = blockIdx.y;
    const int slot = *reinterpret_cast<const int32_t*>(reinterpret_cast<const char*>(ids)+e*idstride);
    // Same slot for all threads; trap rather than silently reading a bad slot.
    if (slot < 0 || slot >= slots) { asm volatile("trap;"); return; }
    const float* xe = reinterpret_cast<const float*>(reinterpret_cast<const char*>(x)+e*xexpert);
    // Store pre-rounded activation once per CTA, reuse over WARPS output rows.
    __shared__ float ax[K];
    for (unsigned k=threadIdx.x; k<K; k+=32*WARPS) {
        const float v=xe[k];
        ax[k]=HALF_OPERANDS ? __half2float(__float2half_rn(v)) : v;
    }
    __syncthreads();
    const unsigned row = blockIdx.x*WARPS+warp;
    if (row>=M) return;
    const Block* w = reinterpret_cast<const Block*>(weights+size_t(slot)*wslot+row*wrow);
    float acc0=0.f, acc1=0.f;
    #pragma unroll 1
    for (unsigned b=0;b<K/256;++b) {
        const Block& z=w[b];
        const float d=__half2float(z.d), dm=__half2float(z.dmin);
        #pragma unroll
        for (unsigned p=0;p<4;++p) {
            const unsigned g=p*2;
            const unsigned q=z.qs[p*32+lane];
            const float d0=d*scale6(z.scales,g), m0=dm*min6(z.scales,g);
            const float d1=d*scale6(z.scales,g+1), m1=dm*min6(z.scales,g+1);
            float w0=__fsub_rn(__fmul_rn(d0,float(q&15)),m0);
            float w1=__fsub_rn(__fmul_rn(d1,float(q>>4)),m1);
            if (HALF_OPERANDS) {
                w0=__half2float(__float2half_rn(w0));
                w1=__half2float(__float2half_rn(w1));
            }
            acc0=__fmaf_rn(w0,ax[b*256+g*32+lane],acc0);
            acc1=__fmaf_rn(w1,ax[b*256+(g+1)*32+lane],acc1);
        }
    }
    float acc=acc0+acc1;
    #pragma unroll
    for (int delta=16;delta;delta>>=1) acc+=__shfl_down_sync(0xffffffffu,acc,delta);
    if (lane==0) reinterpret_cast<float*>(reinterpret_cast<char*>(y)+e*yexpert)[row]=acc;
}

template<int WARPS, bool HALF_OPERANDS>
inline cudaError_t launch(cudaStream_t stream, int k,int m, int slots,int experts,
    const void* weights,const float* x,const int32_t* ids,float* y,
    size_t wrow,size_t wslot,size_t xexpert,size_t yexpert,size_t idstride) {
    const dim3 grid((m+WARPS-1)/WARPS,experts), threads(32*WARPS);
    if (k==2048 && m==512) {
        fused_q4k_gemv<2048,512,WARPS,HALF_OPERANDS><<<grid,threads,0,stream>>>(
            static_cast<const char*>(weights),x,ids,y,wrow,wslot,xexpert,yexpert,idstride,slots);
    } else if (k==512 && m==2048) {
        fused_q4k_gemv<512,2048,WARPS,HALF_OPERANDS><<<grid,threads,0,stream>>>(
            static_cast<const char*>(weights),x,ids,y,wrow,wslot,xexpert,yexpert,idstride,slots);
    } else return cudaErrorInvalidValue;
    return cudaGetLastError();
}
}
