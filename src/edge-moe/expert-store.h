#pragma once

#include <cstdint>
#include <cstddef>
#include <array>
#include <string>

namespace edge_moe {

constexpr int NUM_LAYERS = 40;
constexpr int NUM_EXPERTS = 256;

constexpr size_t MATRIX_BYTES = 576 * 1024;
constexpr size_t EXPERT_BYTES = MATRIX_BYTES * 3;

// 单个专家矩阵的文件索引
struct TensorIndex {
    uint64_t offset = 0;
    size_t stride = 0;
};

// 一层的三个路由专家张量
struct LayerIndex {
    TensorIndex gate;
    TensorIndex up;
    TensorIndex down;
};

class ExpertStore {
public:
    explicit ExpertStore(const std::string& model_path);

    ~ExpertStore();

    ExpertStore(const ExpertStore&) = delete;
    ExpertStore& operator=(const ExpertStore&) = delete;

    // 加载一个完整专家到连续内存
    void load_expert(
        int layer,
        int expert,
        void* buffer,
        size_t capacity
    ) const;

    // 加载一个专家的三个矩阵到独立的内存块
    void load_expert_split(
        int layer,
        int expert,
        void* gate,
        void* up,
        void* down,
        size_t matrix_capacity
    ) const;

    const LayerIndex& layer_index(int layer) const;

    size_t expert_size() const {
        return EXPERT_BYTES;
    }

private:
    int fd_ = -1;

    std::array<LayerIndex, NUM_LAYERS> layers_;

    void read_exact(
        uint64_t offset,
        void* buffer,
        size_t bytes
    ) const;
};

} // namespace edge_moe