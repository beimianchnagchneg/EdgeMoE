#pragma once
#include "edge-w4a16-vector.cuh"
#include <mma.h>
#include <string.h>
#include <type_traits>
namespace edge_v12_cuda {
constexpr int W=4, R=16*W, KT=64, N=16;
constexpr int MAX_TOKENS=128, MAX_GROUPS=256;
// Compact slot groups on the GPU; indices are route positions (token*8+rank).
struct GroupPlan { int groups, slot[MAX_GROUPS], count[MAX_GROUPS], routes[MAX_GROUPS][MAX_TOKENS]; };
// Wave 0 processes the original full route set. Waves 1/2 keep route positions
// unchanged and may use -1 to exclude all occurrences of a whole expert.
template<int Wave>
__global__ void make_plan(const int32_t* ids, int tokens, int slots, GroupPlan* plan) {
    extern __shared__ int map[];
    const int tid = threadIdx.x;
    for (int slot = tid; slot < slots; slot += blockDim.x) map[slot] = 0x7fffffff;
    for (int g = tid; g < MAX_GROUPS; g += blockDim.x) plan->count[g] = 0;
    if (!tid) plan->groups = 0;
    __syncthreads();

    for (int i = tid; i < tokens * 8; i += blockDim.x) {
        const int slot = ids[i];
        if constexpr (Wave != 0) { if (slot == -1) continue; }
        if (slot < 0 || slot >= slots) { asm volatile("trap;"); return; }
        atomicMin(map + slot, i);
    }
    __syncthreads();
    for (int i = tid; i < tokens * 8; i += blockDim.x) {
        const int slot = ids[i];
        if constexpr (Wave != 0) { if (slot == -1) continue; }
        if (atomicCAS(map + slot, i, -1) == i) {
            const int g = atomicAdd(&plan->groups, 1);
            if (g >= MAX_GROUPS) { asm volatile("trap;"); return; }
            plan->slot[g] = slot;
            atomicExch(map + slot, -2 - g);
        }
    }
    __syncthreads();
    for (int i = tid; i < tokens * 8; i += blockDim.x) {
        const int slot = ids[i];
        if constexpr (Wave != 0) { if (slot == -1) continue; }
        const int g = -2 - map[slot];
        if (g < 0 || g >= MAX_GROUPS) { asm volatile("trap;"); return; }
        const int k = atomicAdd(&plan->count[g], 1);
        if (k >= MAX_TOKENS) { asm volatile("trap;"); return; }
        plan->routes[g][k] = i;
    }
}
// The quantized K=64 panels and the final accumulator writeback have disjoint
// lifetimes. Reusing the writeback area keeps the shared-memory footprint of A.
union __align__(32) GroupScratch {
    float result[W][16 * N];
    unsigned char packed[2][W][16][KT / 2];
};
static_assert(sizeof(GroupScratch) == sizeof(float) * W * 16 * N);
static_assert(sizeof(edge_v11::Block) == 144 && KT == 64);

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
__device__ __forceinline__ void stage_weight_panel(GroupScratch &scratch,
        const char *weights, size_t row_stride, int row0, int warp, int lane, int kk) {
    // Two adjacent lanes copy the complete 32-byte nibble payload of one row.
    const int row = lane >> 1;
    const int half_row = (lane & 1) * 16;
    const int panel = kk / KT;
    const auto *blocks = reinterpret_cast<const edge_v11::Block *>(
        weights + size_t(row0 + row) * row_stride);
    const auto *src = blocks[kk / 256].qs + (panel & 3) * (KT / 2) + half_row;
    auto *dst = scratch.packed[panel & 1][warp][row] + half_row;
    if (((reinterpret_cast<uintptr_t>(weights) | row_stride) & 15u) == 0) {
        const unsigned dst_shared = static_cast<unsigned>(__cvta_generic_to_shared(dst));
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16;"
                     :: "r"(dst_shared), "l"(src) : "memory");
    } else {
        memcpy(dst, src, 16);
    }
    asm volatile("cp.async.commit_group;" ::: "memory");
}
#endif
// One CTA handles 64 rows for one group, reusing the expert for up to 128 routes.
// Each 16-column tile is independently accumulated; route order is restored on write.
template<int K,int M,bool HYBRID,bool NARROW_DOWN=false>
__global__ void grouped_variant(const char* weights,const float* x,const GroupPlan* plan,float* y,int xe,
    size_t wr,size_t ws,bool direct_down=false) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    using namespace nvcuda;
    const int tid=threadIdx.x,lane=tid&31,warp=tid>>5;
    const int group=blockIdx.y;
    if(group>=plan->groups)return;
    const int slot=plan->slot[group], total=plan->count[group];
    const int* group_routes=plan->routes[group];
    __shared__ __align__(32) __half a[W][16*72], b[N*72];
    __shared__ GroupScratch scratch;
    const int row0=blockIdx.x*R+warp*16;
    const auto* base=weights+size_t(slot)*ws;
    if constexpr(HYBRID){if(total==1){
        const int p=group_routes[0], t=p/8, j=p%8;
        const float* v=x+(size_t(t)*xe+(xe==1?0:j))*K;
        float* out=y+size_t(p)*M;
        // One warp per row, scalar reference-style W4A16; no full dequant buffer.
        for(int r=0;r<16;++r){const auto* w=reinterpret_cast<const edge_v11::Block*>(base+size_t(row0+r)*wr);float s0=0,s1=0;
            for(int k=0;k<K/256;++k){const auto& z=w[k];const float d=__half2float(z.d),dm=__half2float(z.dmin);
                #pragma unroll
                for(int g=0;g<8;g+=2){unsigned q=z.qs[(g/2)*32+lane];
                    float ds0=d*edge_v11::scale6(z.scales,g),ds1=d*edge_v11::scale6(z.scales,g+1);
                    float ms0=dm*edge_v11::min6(z.scales,g),ms1=dm*edge_v11::min6(z.scales,g+1);
                    float w0=__half2float(__float2half_rn(__fsub_rn(__fmul_rn(ds0,float(q&15)),ms0)));
                    float w1=__half2float(__float2half_rn(__fsub_rn(__fmul_rn(ds1,float(q>>4)),ms1)));
                    s0=__fmaf_rn(w0,__half2float(__float2half_rn(v[k*256+g*32+lane])),s0);
                    s1=__fmaf_rn(w1,__half2float(__float2half_rn(v[k*256+(g+1)*32+lane])),s1);
                }}float sum=s0+s1;for(int d=16;d;d>>=1)sum+=__shfl_down_sync(0xffffffffu,sum,d);
            if(lane==0)out[row0+r]=(direct_down && sum==0.f)?0.f:sum;
        }return;}}
    auto tensor_path = [&](auto width) {
    constexpr int TileN = decltype(width)::value;
    constexpr int TileM = 256 / TileN;
    constexpr int ComputeWarps = R / TileM;
    for(int tile=0;tile<total;tile+=TileN){
    const int count=min(TileN,total-tile);
    const int* routes=group_routes+tile;
    wmma::fragment<wmma::accumulator,TileM,TileN,16,float> acc;
    if (warp < ComputeWarps) wmma::fill_fragment(acc,0.f);
    // Lane r and lane r+16 share a Q4_K row header and own its low/high 32-weight subgroups.
    // Keep the packed header in registers for the four 64-wide K tiles of each block.
    static_assert(KT == 64 && sizeof(edge_v11::Block) % 16 == 0, "Q4_K header layout");
    const auto* header_row = reinterpret_cast<const edge_v11::Block*>(
        base + size_t(row0 + (lane & 15)) * wr);
    uint4 header{};
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    stage_weight_panel(scratch, base, wr, row0, warp, lane, 0);
#endif
    for(int kk=0;kk<K;kk+=KT){
        const unsigned pair_index = (kk % 256) / KT;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
        // Only this warp reads its copy. Wait for the current buffer, then let
        // the copy into the other buffer overlap dequantization and WMMA below.
        asm volatile("cp.async.wait_group 0;" ::: "memory");
        __syncwarp();
        if (kk + KT < K)
            stage_weight_panel(scratch, base, wr, row0, warp, lane, kk + KT);
#endif
        if (pair_index == 0) {
            const auto* block = header_row + kk / 256;
            if ((reinterpret_cast<uintptr_t>(block) & 15u) == 0) {
                header = edge_v111::load_header(block);
            } else {
                memcpy(&header, block, sizeof(header));
            }
        }
        const auto coefficients = edge_v111::decode_pair(header.y, header.z, header.w, pair_index);
        const unsigned shift = lane < 16 ? 0 : 8;
        const float d = __half2float(__ushort_as_half(static_cast<unsigned short>(header.x)));
        const float dm = __half2float(__ushort_as_half(static_cast<unsigned short>(header.x >> 16)));
        const float row_scale = d * float((coefficients.scale >> shift) & 63u);
        const float row_min = dm * float((coefficients.min >> shift) & 63u);
        // Stage rounded FP16 activation columns (column-major); pad unused columns.
        for(int i=tid;i<TileN*KT;i+=32*W){int col=i/KT,k=i%KT;
            float v=0;if(col<count){int p=routes[col],t=p/8,j=p%8;v=x[(size_t(t)*xe+(xe==1?0:j))*K+kk+k];}b[col*72+k]=__float2half_rn(v);}
        // Each warp loads a weight tile row-by-row, reusing both nibbles of each byte.
        for(int r=0;r<16;++r){
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
            const unsigned q = scratch.packed[(kk / KT) & 1][warp][r][lane];
#else
            const auto* w=reinterpret_cast<const edge_v11::Block*>(base+size_t(row0+r)*wr);
            const unsigned q = w[kk/256].qs[pair_index * 32 + lane];
#endif
            const float ds0 = __shfl_sync(0xffffffffu, row_scale, r);
            const float ds1 = __shfl_sync(0xffffffffu, row_scale, r + 16);
            const float ms0 = __shfl_sync(0xffffffffu, row_min, r);
            const float ms1 = __shfl_sync(0xffffffffu, row_min, r + 16);
            a[warp][r*72+lane]=__float2half_rn(__fsub_rn(__fmul_rn(ds0,float(q&15)),ms0));
            a[warp][r*72+32+lane]=__float2half_rn(__fsub_rn(__fmul_rn(ds1,float(q>>4)),ms1));}
        __syncthreads();
        if (warp < ComputeWarps) {
            #pragma unroll
            for(int k=0;k<KT;k+=16){
                wmma::fragment<wmma::matrix_a,TileM,TileN,16,__half,wmma::row_major> af;
                wmma::fragment<wmma::matrix_b,TileM,TileN,16,__half,wmma::col_major> bf;
                wmma::load_matrix_sync(af,a[warp*(TileM/16)]+k,72);
                wmma::load_matrix_sync(bf,b+k,72);
                wmma::mma_sync(acc,af,bf,acc);
            }
        }
        __syncthreads();
    }
    if (warp < ComputeWarps) {
        wmma::store_matrix_sync(scratch.result[warp],acc,TileN,wmma::mem_row_major);
        __syncwarp();
        const int output0=blockIdx.x*R+warp*TileM;
        for(int i=lane;i<TileM*TileN;i+=32){
            int col=i%TileN,r=i/TileN;
            if(col<count) {
                float v=scratch.result[warp][i];
                y[size_t(routes[col])*M+output0+r]=(direct_down && v==0.f)?0.f:v;
            }
        }
    }
    __syncthreads();
    }
    };
    if constexpr (NARROW_DOWN) {
        if (total > 1 && total <= 8) {
            tensor_path(std::integral_constant<int,8>{});
            return;
        }
    }
    tensor_path(std::integral_constant<int,16>{});

#else
    asm volatile("trap;");
#endif
}
template<int K,int M,bool HYBRID>
__global__ void grouped(const char* weights,const float* x,const GroupPlan* plan,float* y,int xe,
    size_t wr,size_t ws) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    using namespace nvcuda;
    const int tid=threadIdx.x,lane=tid&31,warp=tid>>5;
    const int group=blockIdx.y;
    if(group>=plan->groups)return;
    const int slot=plan->slot[group], total=plan->count[group];
    const int* group_routes=plan->routes[group];
    __shared__ __align__(32) __half a[W][16*72], b[N*72];
    __shared__ GroupScratch scratch;
    const int row0=blockIdx.x*R+warp*16;
    const auto* base=weights+size_t(slot)*ws;
    if constexpr(HYBRID){if(total==1){
        const int p=group_routes[0], t=p/8, j=p%8;
        const float* v=x+(size_t(t)*xe+(xe==1?0:j))*K;
        float* out=y+size_t(p)*M;
        // One warp per row, scalar reference-style W4A16; no full dequant buffer.
        for(int r=0;r<16;++r){const auto* w=reinterpret_cast<const edge_v11::Block*>(base+size_t(row0+r)*wr);float s0=0,s1=0;
            for(int k=0;k<K/256;++k){const auto& z=w[k];const float d=__half2float(z.d),dm=__half2float(z.dmin);
                #pragma unroll
                for(int g=0;g<8;g+=2){unsigned q=z.qs[(g/2)*32+lane];
                    float ds0=d*edge_v11::scale6(z.scales,g),ds1=d*edge_v11::scale6(z.scales,g+1);
                    float ms0=dm*edge_v11::min6(z.scales,g),ms1=dm*edge_v11::min6(z.scales,g+1);
                    float w0=__half2float(__float2half_rn(__fsub_rn(__fmul_rn(ds0,float(q&15)),ms0)));
                    float w1=__half2float(__float2half_rn(__fsub_rn(__fmul_rn(ds1,float(q>>4)),ms1)));
                    s0=__fmaf_rn(w0,__half2float(__float2half_rn(v[k*256+g*32+lane])),s0);
                    s1=__fmaf_rn(w1,__half2float(__float2half_rn(v[k*256+(g+1)*32+lane])),s1);
                }}float sum=s0+s1;for(int d=16;d;d>>=1)sum+=__shfl_down_sync(0xffffffffu,sum,d);
            if(lane==0)out[row0+r]=sum;
        }return;}}
    for(int tile=0;tile<total;tile+=N){
    const int count=min(N,total-tile);
    const int* routes=group_routes+tile;
    wmma::fragment<wmma::accumulator,16,16,16,float> acc;wmma::fill_fragment(acc,0.f);
    // Lane r and lane r+16 share a Q4_K row header and own its low/high 32-weight subgroups.
    // Keep the packed header in registers for the four 64-wide K tiles of each block.
    static_assert(KT == 64 && sizeof(edge_v11::Block) % 16 == 0, "Q4_K header layout");
    const auto* header_row = reinterpret_cast<const edge_v11::Block*>(
        base + size_t(row0 + (lane & 15)) * wr);
    uint4 header{};
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    stage_weight_panel(scratch, base, wr, row0, warp, lane, 0);
#endif
    for(int kk=0;kk<K;kk+=KT){
        const unsigned pair_index = (kk % 256) / KT;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
        // Only this warp reads its copy. Wait for the current buffer, then let
        // the copy into the other buffer overlap dequantization and WMMA below.
        asm volatile("cp.async.wait_group 0;" ::: "memory");
        __syncwarp();
        if (kk + KT < K)
            stage_weight_panel(scratch, base, wr, row0, warp, lane, kk + KT);
#endif
        if (pair_index == 0) {
            const auto* block = header_row + kk / 256;
            if ((reinterpret_cast<uintptr_t>(block) & 15u) == 0) {
                header = edge_v111::load_header(block);
            } else {
                memcpy(&header, block, sizeof(header));
            }
        }
        const auto coefficients = edge_v111::decode_pair(header.y, header.z, header.w, pair_index);
        const unsigned shift = lane < 16 ? 0 : 8;
        const float d = __half2float(__ushort_as_half(static_cast<unsigned short>(header.x)));
        const float dm = __half2float(__ushort_as_half(static_cast<unsigned short>(header.x >> 16)));
        const float row_scale = d * float((coefficients.scale >> shift) & 63u);
        const float row_min = dm * float((coefficients.min >> shift) & 63u);
        // Stage rounded FP16 activation columns (column-major); pad unused columns.
        for(int i=tid;i<N*KT;i+=32*W){int col=i/KT,k=i%KT;
            float v=0;if(col<count){int p=routes[col],t=p/8,j=p%8;v=x[(size_t(t)*xe+(xe==1?0:j))*K+kk+k];}b[col*72+k]=__float2half_rn(v);}
        // Each warp loads a weight tile row-by-row, reusing both nibbles of each byte.
        for(int r=0;r<16;++r){
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
            const unsigned q = scratch.packed[(kk / KT) & 1][warp][r][lane];
#else
            const auto* w=reinterpret_cast<const edge_v11::Block*>(base+size_t(row0+r)*wr);
            const unsigned q = w[kk/256].qs[pair_index * 32 + lane];
#endif
            const float ds0 = __shfl_sync(0xffffffffu, row_scale, r);
            const float ds1 = __shfl_sync(0xffffffffu, row_scale, r + 16);
            const float ms0 = __shfl_sync(0xffffffffu, row_min, r);
            const float ms1 = __shfl_sync(0xffffffffu, row_min, r + 16);
            a[warp][r*72+lane]=__float2half_rn(__fsub_rn(__fmul_rn(ds0,float(q&15)),ms0));
            a[warp][r*72+32+lane]=__float2half_rn(__fsub_rn(__fmul_rn(ds1,float(q>>4)),ms1));}
        __syncthreads();
        #pragma unroll
        for(int k=0;k<KT;k+=16){wmma::fragment<wmma::matrix_a,16,16,16,__half,wmma::row_major> af;
            wmma::fragment<wmma::matrix_b,16,16,16,__half,wmma::col_major> bf;
            wmma::load_matrix_sync(af,a[warp]+k,72);wmma::load_matrix_sync(bf,b+k,72);wmma::mma_sync(acc,af,bf,acc);}
        __syncthreads();
    }
    wmma::store_matrix_sync(scratch.result[warp],acc,N,wmma::mem_row_major);__syncwarp();
    for(int i=lane;i<16*N;i+=32){int col=i%N,r=i/N;if(col<count)y[size_t(routes[col])*M+row0+r]=scratch.result[warp][i];}
    __syncthreads();
    }
#else
    asm volatile("trap;");
#endif
}
inline cudaError_t launch(cudaStream_t stream,int k,int m,int slots,int tokens,int xe,const void* w,const float* x,const int32_t* ids,float* y,size_t wr,size_t ws,bool hybrid,GroupPlan* plan,int wave=0,bool narrow_down=false,bool sparse=false,bool first_down=false){
    if(tokens<2||tokens>MAX_TOKENS||(xe!=1&&xe!=8)||!w||!x||!ids||!y||!plan||slots<1||slots>10240)return cudaErrorInvalidValue;
    const size_t map_bytes = size_t(slots) * sizeof(int);
    if (wave == 0) {
        make_plan<0><<<1,256,map_bytes,stream>>>(ids,tokens,slots,plan);
    } else {
        if (wave != 1 && wave != 2) return cudaErrorInvalidValue;
        // The caller uses full-size, contiguous ggml outputs. Inactive route
        // rows must have defined values throughout SiLU, multiply and merge.
        if (!sparse || first_down) {
            // The one initialized scalar is the existing CPU lookup dependency.
            const size_t bytes = sparse ? sizeof(*y) : size_t(tokens)*8*m*sizeof(*y);
            const auto clear = cudaMemsetAsync(y, 0, bytes, stream);
            if (clear != cudaSuccess) return clear;
        }
        if (wave == 1)
            make_plan<1><<<1,256,map_bytes,stream>>>(ids,tokens,slots,plan);
        else
            make_plan<2><<<1,256,map_bytes,stream>>>(ids,tokens,slots,plan);
    }
    cudaError_t err=cudaGetLastError();if(err!=cudaSuccess)return err;
    dim3 grid(m/R,MAX_GROUPS),block(W*32);
#define EDGE_V12_GO(K,M) if(hybrid)grouped<K,M,true><<<grid,block,0,stream>>>(static_cast<const char*>(w),x,plan,y,xe,wr,ws);else grouped<K,M,false><<<grid,block,0,stream>>>(static_cast<const char*>(w),x,plan,y,xe,wr,ws)
    if(k==2048&&m==512){EDGE_V12_GO(2048,512);}
    else if(k==512&&m==2048){
        if (narrow_down) {
            grouped_variant<512,2048,true,true><<<grid,block,0,stream>>>(static_cast<const char*>(w),x,plan,y,xe,wr,ws);
        } else if (sparse) {
            grouped_variant<512,2048,true><<<grid,block,0,stream>>>(static_cast<const char*>(w),x,plan,y,xe,wr,ws,true);
        } else { EDGE_V12_GO(512,2048); }
    } else return cudaErrorInvalidValue;
#undef EDGE_V12_GO
    return cudaGetLastError();
}
}
