// Only evaluate activation rows owned by this wave. Other rows will never be
// sampled by the grouped down projection.
template<bool IsSilu>
static __global__ void edge_sparse_activation(
        const float * a, const float * b, const int32_t * slots, float * out, int rows) {
    const int i = int(blockIdx.x * blockDim.x + threadIdx.x);
    if (i >= rows * 512 || slots[i / 512] < 0) return;
    if constexpr (IsSilu) out[i] = ggml_cuda_op_silu_single(a[i]);
    else out[i] = a[i] * b[i];
}

static bool edge_try_sparse_activation(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    if (!std::strstr(dst->name, "_sparse")) return false;
    const bool silu = std::strstr(dst->name, "_silu_sparse") != nullptr;
    const bool product = std::strstr(dst->name, "_z_sparse") != nullptr;
    if (!silu && !product) return false;
    GGML_ASSERT(silu ? dst->op == GGML_OP_UNARY : dst->op == GGML_OP_MUL);
    const ggml_tensor * a = dst->src[0];
    const ggml_tensor * b = silu ? nullptr : dst->src[1];
    const ggml_tensor * ids = dst->src[silu ? 1 : 2];
    GGML_ASSERT(dst->type == GGML_TYPE_F32 && dst->ne[0] == 512 &&
                ggml_is_contiguous(dst) && a->type == GGML_TYPE_F32 && ggml_is_contiguous(a) &&
                ids->type == GGML_TYPE_I32 && ggml_is_contiguous(ids) &&
                ggml_nelements(dst) == 512 * ggml_nelements(ids) &&
                (!b || (b->type == GGML_TYPE_F32 && ggml_is_contiguous(b))));
    const int rows = ggml_nelements(ids);
    const int threads = 256;
    const int blocks = (rows * 512 + threads - 1) / threads;
    if (silu) {
        edge_sparse_activation<true><<<blocks, threads, 0, ctx.stream()>>>(
            static_cast<const float *>(a->data), nullptr, static_cast<const int32_t *>(ids->data),
            static_cast<float *>(dst->data), rows);
    } else {
        edge_sparse_activation<false><<<blocks, threads, 0, ctx.stream()>>>(
            static_cast<const float *>(a->data), static_cast<const float *>(b->data),
            static_cast<const int32_t *>(ids->data), static_cast<float *>(dst->data), rows);
    }
    CUDA_CHECK(cudaGetLastError());
    return true;
}
