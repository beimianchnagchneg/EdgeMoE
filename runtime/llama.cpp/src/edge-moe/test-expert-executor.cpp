#include "expert-executor.h"

#include <iostream>
#include <cmath>
#include <memory>
#include <random>
#include <stdexcept>

using namespace edge_moe;

int main(int argc, char** argv) {

    if (argc != 2) {
        std::cerr << "Usage: " << argv[0]
                  << " model.gguf\n";
        return 1;
    }

    ggml_backend_load_all();

    try {
        std::unique_ptr<
            ggml_backend,
            decltype(&ggml_backend_free)
        > backend(
            ggml_backend_init_by_name("CUDA0", nullptr),
            ggml_backend_free
        );

        if (!backend) {
            throw std::runtime_error(
                "CUDA backend unavailable"
            );
        }

        ExpertStore store(argv[1]);

        // 测试阶段只使用 256 MiB 专家缓存
        ExpertCache cache(
            store, 256ULL * 1024 * 1024
        );

        ExpertExecutor executor(
            cache, backend.get()
        );

        std::vector<int> ids = {
            125, 32, 78, 201,
            15, 99, 56, 240
        };

        // 固定随机种子，保证可复现
        std::mt19937 rng(42);

        std::normal_distribution<float>
            dist(0.0f, 0.1f);

        std::vector<float> hidden(2048);

        for (auto& x : hidden) {
            x = dist(rng);
        }

        // 执行 Top-8 专家计算
        auto result = executor.forward(
            0, ids, hidden
        );

        std::cout << "\nExpert IDs: ";

        for (auto id : ids) {
            std::cout << id << " ";
        }

        std::cout << "\nSlot IDs: ";

        for (auto id : result.slot_ids) {
            std::cout << id << " ";
        }

        std::cout << "\nOutput elements: "
                  << result.output.size();

        std::cout << "\nBuffer size: "
                  << result.buffer_bytes / 1048576.0
                  << " MiB";

        std::cout << "\nLoad time: "
                  << result.load_ms << " ms";

        std::cout << "\nUpload time: "
                  << result.upload_ms << " ms";

        std::cout << "\nCompute time: "
                  << result.compute_ms << " ms";

        std::cout << "\nDownload time: "
                  << result.download_ms << " ms\n";

        // 对照实验：每个专家单独执行
        for (size_t i = 0; i < ids.size(); ++i) {

            auto ref = executor.forward(
                0, {ids[i]}, hidden
            );

            double diff2 = 0;
            double ref2 = 0;

            for (int j = 0; j < 2048; ++j) {

                float a = result.output[i * 2048 + j];
                float b = ref.output[j];

                if (!std::isfinite(a) ||
                    !std::isfinite(b)) {

                    throw std::runtime_error(
                        "Invalid output"
                    );
                }

                double d = double(a) - double(b);

                diff2 += d * d;
                ref2 += double(b) * b;
            }

            double error = std::sqrt(
                diff2 / (ref2 + 1e-20)
            );

            std::cout << "Expert " << ids[i]
                      << " relative L2 error: "
                      << error << '\n';

            if (error > 0.02) {
                throw std::runtime_error(
                    "Expert output mismatch"
                );
            }
        }

        std::cout << "\nAll executor tests passed\n";

    } catch (const std::exception& e) {

        std::cerr << "Error: " << e.what() << '\n';

        return 1;
    }

    return 0;
}