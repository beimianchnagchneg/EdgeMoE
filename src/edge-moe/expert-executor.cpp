#include "expert-executor.h"

#include "ggml.h"
#include "ggml-alloc.h"

#include <algorithm>
#include <chrono>
#include <memory>
#include <stdexcept>

namespace edge_moe {

using Clock = std::chrono::steady_clock;

static double elapsed_ms(Clock::time_point start) {
    return std::chrono::duration<double, std::milli>(
        Clock::now() - start
    ).count();
}

ExpertExecutor::ExpertExecutor(
    ExpertCache& cache,
    ggml_backend_t backend
) : cache_(cache), backend_(backend) {

    if (!backend_) {
        throw std::invalid_argument("Invalid backend");
    }
}

ExpertResult ExpertExecutor::forward(
    int layer,
    const std::vector<int>& expert_ids,
    const std::vector<float>& hidden
) {
    constexpr int HIDDEN = 2048;
    constexpr int INTERMEDIATE = 512;

    if (hidden.size() != HIDDEN ||
        expert_ids.empty() ||
        expert_ids.size() > 8) {

        throw std::invalid_argument("Invalid input");
    }

    ExpertResult result;

    // 1. 创建物理 Slot 顺序
    std::vector<int> slots = expert_ids;

    std::sort(slots.begin(), slots.end());

    if (std::adjacent_find(slots.begin(), slots.end())
        != slots.end()) {

        throw std::invalid_argument(
            "Duplicate expert IDs"
        );
    }

    const int64_t k = slots.size();

    // 2. Expert ID -> Slot ID
    for (int id : expert_ids) {

        auto it = std::lower_bound(
            slots.begin(), slots.end(), id
        );

        result.slot_ids.push_back(
            static_cast<int32_t>(it - slots.begin())
        );
    }

    // 3. 创建 ggml Context
    ggml_init_params params{};

    params.mem_size = 2 * 1024 * 1024;
    params.mem_buffer = nullptr;
    params.no_alloc = true;

    std::unique_ptr<
        ggml_context,
        decltype(&ggml_free)
    > ctx(ggml_init(params), ggml_free);

    if (!ctx) {
        throw std::runtime_error("ggml_init failed");
    }

    auto* c = ctx.get();

    // 4. 创建紧凑专家权重 Tensor
    auto* gate = ggml_new_tensor_3d(
        c, GGML_TYPE_Q4_K,
        HIDDEN, INTERMEDIATE, k
    );

    auto* up = ggml_new_tensor_3d(
        c, GGML_TYPE_Q4_K,
        HIDDEN, INTERMEDIATE, k
    );

    auto* down = ggml_new_tensor_3d(
        c, GGML_TYPE_Q4_K,
        INTERMEDIATE, HIDDEN, k
    );

    ggml_set_name(gate, "edge_gate");
    ggml_set_name(up, "edge_up");
    ggml_set_name(down, "edge_down");

    // 5. 输入 Hidden State
    auto* x = ggml_new_tensor_3d(
        c, GGML_TYPE_F32,
        HIDDEN, 1, 1
    );

    // 6. Slot ID Tensor
    auto* ids = ggml_new_tensor_2d(
        c, GGML_TYPE_I32, k, 1
    );

    // 7. 构建 SwiGLU FFN 计算图
    auto* g = ggml_mul_mat_id(
        c, gate, x, ids
    );

    auto* u = ggml_mul_mat_id(
        c, up, x, ids
    );

    auto* act = ggml_silu(c, g);

    auto* intermediate = ggml_mul(
        c, act, u
    );

    auto* output = ggml_mul_mat_id(
        c, down, intermediate, ids
    );

    ggml_set_name(output, "edge_expert_output");

    auto* graph = ggml_new_graph_custom(
        c, 128, false
    );

    ggml_build_forward_expand(graph, output);

    // 8. 分配 Backend Buffer
    std::unique_ptr<
        ggml_backend_buffer,
        decltype(&ggml_backend_buffer_free)
    > buffer(
        ggml_backend_alloc_ctx_tensors(c, backend_),
        ggml_backend_buffer_free
    );

    if (!buffer) {
        throw std::runtime_error(
            "Backend buffer allocation failed"
        );
    }

    result.buffer_bytes =
        ggml_backend_buffer_get_size(buffer.get());

    // 9. 加载专家，并复制到对应 GPU Slot
    for (int64_t slot = 0; slot < k; ++slot) {

        auto start = Clock::now();

        auto expert = cache_.get(
            layer, slots[slot]
        );

        result.load_ms += elapsed_ms(start);

        const uint8_t* data = expert->data();

        start = Clock::now();

        // Gate
        ggml_backend_tensor_set(
            gate,
            data,
            slot * gate->nb[2],
            MATRIX_BYTES
        );

        // Up
        ggml_backend_tensor_set(
            up,
            data + MATRIX_BYTES,
            slot * up->nb[2],
            MATRIX_BYTES
        );

        // Down
        ggml_backend_tensor_set(
            down,
            data + 2 * MATRIX_BYTES,
            slot * down->nb[2],
            MATRIX_BYTES
        );

        result.upload_ms += elapsed_ms(start);
    }

    // 10. 写入输入数据
    ggml_backend_tensor_set(
        x,
        hidden.data(),
        0,
        hidden.size() * sizeof(float)
    );

    ggml_backend_tensor_set(
        ids,
        result.slot_ids.data(),
        0,
        k * sizeof(int32_t)
    );

    // 11. 执行计算图
    auto start = Clock::now();

    auto status = ggml_backend_graph_compute(
        backend_, graph
    );

    ggml_backend_synchronize(backend_);

    result.compute_ms = elapsed_ms(start);

    if (status != GGML_STATUS_SUCCESS) {
        throw std::runtime_error(
            "Expert graph execution failed"
        );
    }

    // 12. 获取每个专家的输出
    result.output.resize(HIDDEN * k);

    start = Clock::now();

    ggml_backend_tensor_get(
        output,
        result.output.data(),
        0,
        result.output.size() * sizeof(float)
    );

    result.download_ms = elapsed_ms(start);

    return result;
}

} // namespace edge_moe