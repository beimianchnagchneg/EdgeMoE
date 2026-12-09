#pragma once
#include "edge-w4a16.cuh"
#include "q4k-vector-layout.h"

namespace edge_v111 {
// Explicit naturally aligned global loads. Q4_K block stride=144, qs offset=16.
// The launch wrapper rejects non-aligned weight bases/strides. NVIDIA is LE.
__device__ __forceinline__ uint32_t load32(const void* p) {
    uint32_t v;
    asm volatile("ld.global.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
    return v;
}
__device__ __forceinline__ uint4 load_header(const void* p) {
    uint4 v;
    asm volatile("ld.global.v4.u32 {%0, %1, %2, %3}, [%4];"
        : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p) : "memory");
    return v;
}
// Variant 1: contiguous 32-bit nibble load, two scales per lane rather than eight.
// Variant 2: additionally packed 16-byte header and four independent accumulators.
// Both preserve V11 W4A16 per-weight rounding and FP32 FMA, but change reduction order.
template<int K,int M,int WARPS,int VARIANT>
__global__ void fused_q4k_gemv_vec(const char* weights,const float* x,
    const int32_t* ids,float* y,size_t wrow,size_t wslot,
    size_t xexpert,size_t yexpert,size_t idstride,int slots) {
    static_assert(VARIANT==1 || VARIANT==2,"invalid vector variant");
    const unsigned lane=threadIdx.x&31u, warp=threadIdx.x>>5, e=blockIdx.y;
    const int slot=*reinterpret_cast<const int32_t*>(reinterpret_cast<const char*>(ids)+e*idstride);
    if(slot<0 || slot>=slots){asm volatile("trap;");return;}
    const float* xe=reinterpret_cast<const float*>(reinterpret_cast<const char*>(x)+e*xexpert);
    __shared__ float ax[K];
    for(unsigned k=threadIdx.x;k<K;k+=32*WARPS)
        ax[shared_index(k)]=__half2float(__float2half_rn(xe[k]));
    __syncthreads();
    const unsigned row=blockIdx.x*WARPS+warp;
    if(row>=M)return;
    const auto* w=reinterpret_cast<const edge_v11::Block*>(weights+size_t(slot)*wslot+row*wrow);
    const unsigned p=pair_id(lane), g=p*2u;
    float a0=0.f,a1=0.f,a2=0.f,a3=0.f;
    #pragma unroll 1
    for(unsigned b=0;b<K/256;++b){
        const auto& z=w[b];
        const uint32_t packed=load32(z.qs+4u*lane);
        float d,dm; unsigned s0,s1,m0,m1;
        if constexpr(VARIANT==2){
            const uint4 h=load_header(&z);
            d=__half2float(__ushort_as_half(static_cast<unsigned short>(h.x)));
            dm=__half2float(__ushort_as_half(static_cast<unsigned short>(h.x>>16)));
            const Pair pair=decode_pair(h.y,h.z,h.w,p);
            s0=pair.scale&63u;s1=(pair.scale>>8)&63u;
            m0=pair.min&63u;m1=(pair.min>>8)&63u;
        }else{
            d=__half2float(z.d);dm=__half2float(z.dmin);
            s0=edge_v11::scale6(z.scales,g);s1=edge_v11::scale6(z.scales,g+1);
            m0=edge_v11::min6(z.scales,g);m1=edge_v11::min6(z.scales,g+1);
        }
        const float ds0=__fmul_rn(d,float(s0)), ds1=__fmul_rn(d,float(s1));
        const float ms0=__fmul_rn(dm,float(m0)), ms1=__fmul_rn(dm,float(m1));
        #pragma unroll
        for(unsigned j=0;j<4;++j){
            const unsigned q=(packed>>(8u*j))&255u;
            const float w0=__half2float(__float2half_rn(__fsub_rn(__fmul_rn(ds0,float(q&15u)),ms0)));
            const float w1=__half2float(__float2half_rn(__fsub_rn(__fmul_rn(ds1,float(q>>4)),ms1)));
            // Contiguous lanes in shared memory, avoiding 4-way read bank conflicts.
            const float x0=ax[b*256+j*32+lane], x1=ax[b*256+128+j*32+lane];
            if constexpr(VARIANT==2){
                if(j&1u){a2=__fmaf_rn(w0,x0,a2);a3=__fmaf_rn(w1,x1,a3);}
                else {a0=__fmaf_rn(w0,x0,a0);a1=__fmaf_rn(w1,x1,a1);}
            }else{a0=__fmaf_rn(w0,x0,a0);a1=__fmaf_rn(w1,x1,a1);}
        }
    }
    float acc=VARIANT==2?(a0+a2)+(a1+a3):a0+a1;
    #pragma unroll
    for(int delta=16;delta;delta>>=1)acc+=__shfl_down_sync(0xffffffffu,acc,delta);
    if(lane==0)reinterpret_cast<float*>(reinterpret_cast<char*>(y)+e*yexpert)[row]=acc;
}

template<int WARPS,int VARIANT>
inline cudaError_t launch(cudaStream_t stream,int k,int m,int slots,int experts,
    const void* weights,const float* x,const int32_t* ids,float* y,
    size_t wrow,size_t wslot,size_t xexpert,size_t yexpert,size_t idstride){
    if(!weights || (reinterpret_cast<uintptr_t>(weights)&15u) || (wrow&15u) || (wslot&15u))
        return cudaErrorInvalidValue;
    const dim3 grid((m+WARPS-1)/WARPS,experts),threads(32*WARPS);
    if(k==2048 && m==512){
        fused_q4k_gemv_vec<2048,512,WARPS,VARIANT><<<grid,threads,0,stream>>>(
            static_cast<const char*>(weights),x,ids,y,wrow,wslot,xexpert,yexpert,idstride,slots);
    }else if(k==512 && m==2048){
        fused_q4k_gemv_vec<512,2048,WARPS,VARIANT><<<grid,threads,0,stream>>>(
            static_cast<const char*>(weights),x,ids,y,wrow,wslot,xexpert,yexpert,idstride,slots);
    }else return cudaErrorInvalidValue;
    return cudaGetLastError();
}
}
