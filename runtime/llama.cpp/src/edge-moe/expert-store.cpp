#include "expert-store.h"

#include "ggml.h"
#include "gguf.h"

#include <fcntl.h>
#include <unistd.h>
#include <sys/stat.h>

#include <cerrno>
#include <memory>
#include <stdexcept>
#include <system_error>

namespace edge_moe {

ExpertStore::ExpertStore(const std::string& model_path) {

    // 只解析 Tensor 元数据，不分配权重内存
    ggml_context* raw_ctx = nullptr;

    gguf_init_params params{};
    params.no_alloc = true;
    params.ctx = &raw_ctx;

    auto* raw_meta = gguf_init_from_file(
        model_path.c_str(), params
    );

    std::unique_ptr<ggml_context, decltype(&ggml_free)>
        ctx(raw_ctx, ggml_free);

    std::unique_ptr<gguf_context, decltype(&gguf_free)>
        meta(raw_meta, gguf_free);

    if (!meta || !ctx) {
        throw std::runtime_error("GGUF parse failed");
    }

    const uint64_t data_offset =
        gguf_get_data_offset(meta.get());

    fd_ = ::open(model_path.c_str(), O_RDONLY);

    if (fd_ < 0) {
        throw std::system_error(
            errno, std::generic_category(), "open"
        );
    }

    try {
        struct stat st{};

        if (fstat(fd_, &st) != 0) {
            throw std::system_error(
                errno, std::generic_category(), "fstat"
            );
        }

        const uint64_t file_size = st.st_size;

        // 构建单个专家 Tensor 的索引
        auto make_index = [&](const std::string& name,
                              int64_t ne0,
                              int64_t ne1) {

            int64_t id = gguf_find_tensor(
                meta.get(), name.c_str()
            );

            ggml_tensor* t = ggml_get_tensor(
                ctx.get(), name.c_str()
            );

            if (id < 0 || !t) {
                throw std::runtime_error(
                    "Missing tensor: " + name
                );
            }

            if (t->type != GGML_TYPE_Q4_K) {
                throw std::runtime_error(
                    "Not Q4_K: " + name
                );
            }

            if (t->ne[0] != ne0 ||
                t->ne[1] != ne1 ||
                t->ne[2] != NUM_EXPERTS ||
                t->ne[3] != 1) {

                throw std::runtime_error(
                    "Invalid shape: " + name
                );
            }

            if (!ggml_is_contiguous(t)) {
                throw std::runtime_error(
                    "Non-contiguous tensor: " + name
                );
            }

            TensorIndex index;

            index.offset =
                data_offset +
                gguf_get_tensor_offset(meta.get(), id);

            // 第三个维度是 Expert ID
            index.stride = t->nb[2];

            const size_t bytes = ggml_nbytes(t);

            if (index.stride != MATRIX_BYTES ||
                bytes != MATRIX_BYTES * NUM_EXPERTS) {

                throw std::runtime_error(
                    "Invalid expert size: " + name
                );
            }

            if (index.offset > file_size ||
                bytes > file_size - index.offset) {

                throw std::runtime_error(
                    "Invalid file offset: " + name
                );
            }

            return index;
        };

        // 仅索引主模型的 0~39 层
        for (int l = 0; l < NUM_LAYERS; ++l) {

            std::string prefix =
                "blk." + std::to_string(l) + ".ffn_";

            layers_[l].gate = make_index(
                prefix + "gate_exps.weight", 2048, 512
            );

            layers_[l].up = make_index(
                prefix + "up_exps.weight", 2048, 512
            );

            layers_[l].down = make_index(
                prefix + "down_exps.weight", 512, 2048
            );
        }

    } catch (...) {
        ::close(fd_);
        fd_ = -1;
        throw;
    }
}

void ExpertStore::load_expert_split(
    int layer,
    int expert,
    void* gate,
    void* up,
    void* down,
    size_t matrix_capacity
) const {
    const auto& idx = layer_index(layer);

    if (expert < 0 || expert >= NUM_EXPERTS)
        throw std::out_of_range("Invalid expert ID");

    if (!gate || !up || !down ||
        matrix_capacity < MATRIX_BYTES)
        throw std::invalid_argument("Invalid slot buffers");

    read_exact(
        idx.gate.offset + expert * idx.gate.stride,
        gate, MATRIX_BYTES
    );

    read_exact(
        idx.up.offset + expert * idx.up.stride,
        up, MATRIX_BYTES
    );

    read_exact(
        idx.down.offset + expert * idx.down.stride,
        down, MATRIX_BYTES
    );
}

ExpertStore::~ExpertStore() {

    if (fd_ >= 0) {
        ::close(fd_);
    }
}

const LayerIndex&
ExpertStore::layer_index(int layer) const {

    if (layer < 0 || layer >= NUM_LAYERS) {
        throw std::out_of_range("Invalid layer ID");
    }

    return layers_[layer];
}

void ExpertStore::read_exact(
    uint64_t offset,
    void* buffer,
    size_t bytes
) const {

    auto* dst = static_cast<uint8_t*>(buffer);

    size_t done = 0;

    while (done < bytes) {

        ssize_t n = pread(
            fd_,
            dst + done,
            bytes - done,
            static_cast<off_t>(offset + done)
        );

        if (n < 0) {

            if (errno == EINTR) {
                continue;
            }

            throw std::system_error(
                errno, std::generic_category(), "pread"
            );
        }

        if (n == 0) {
            throw std::runtime_error("Unexpected EOF");
        }

        done += static_cast<size_t>(n);
    }
}

void ExpertStore::load_expert(
    int layer,
    int expert,
    void* buffer,
    size_t capacity
) const {

    const auto& idx = layer_index(layer);

    if (expert < 0 || expert >= NUM_EXPERTS) {
        throw std::out_of_range("Invalid expert ID");
    }

    if (!buffer || capacity < EXPERT_BYTES) {
        throw std::runtime_error("Buffer too small");
    }

    auto* dst = static_cast<uint8_t*>(buffer);

    // Gate
    read_exact(
        idx.gate.offset + expert * idx.gate.stride,
        dst,
        MATRIX_BYTES
    );

    // Up
    read_exact(
        idx.up.offset + expert * idx.up.stride,
        dst + MATRIX_BYTES,
        MATRIX_BYTES
    );

    // Down
    read_exact(
        idx.down.offset + expert * idx.down.stride,
        dst + 2 * MATRIX_BYTES,
        MATRIX_BYTES
    );
}

} // namespace edge_moe