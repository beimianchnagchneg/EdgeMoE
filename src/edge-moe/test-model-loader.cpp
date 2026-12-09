#include "llama.h"
#include "ggml-backend.h"

#include "expert-store.h"
#include "expert-cache.h"

#include <iostream>
#include <cstdlib>
#include <memory>
#include <chrono>
#include <stdexcept>

using namespace edge_moe;

int main(int argc, char ** argv) {

    if (argc != 2) {
        std::cerr << "Usage: " << argv[0]
                  << " model.gguf\n";
        return 1;
    }

    // 开启 EdgeMoE 实验加载模式
    setenv("EDGE_MOE", "1", 1);

    ggml_backend_load_all();
    llama_backend_init();

    int result = 0;

    try {
        // 1. 初始化专家存储
        ExpertStore store(argv[1]);

        // 2. 初始化专家缓存
        ExpertCache cache(
            store,
            8ULL * 1024 * 1024 * 1024
        );

        // 3. 配置 llama.cpp Model Loader
        auto params = llama_model_default_params();

        params.n_gpu_layers = 99;

        params.load_mode = LLAMA_LOAD_MODE_NONE;
        params.load_mtp = false;

        params.check_tensors = false;

        auto start =
            std::chrono::steady_clock::now();

        // 4. 只加载非路由专家权重
        std::unique_ptr<
            llama_model,
            decltype(&llama_model_free)
        > model(
            llama_model_load_from_file(
                argv[1], params
            ),
            llama_model_free
        );

        if (!model) {
            throw std::runtime_error(
                "Model loading failed"
            );
        }

        auto end =
            std::chrono::steady_clock::now();

        double seconds =
            std::chrono::duration<double>(
                end - start
            ).count();

        std::cout << "\n===== EdgeMoE Loader =====\n";

        std::cout << "Model loaded successfully\n";

        std::cout << "Load time: "
                  << seconds << " s\n";

        std::cout << "Cache capacity: "
                  << cache.capacity()
                  << " experts\n";

        // 5. 验证模型加载后仍能获取 SSD 专家
        auto expert = cache.get(0, 125);

        std::cout << "Expert bytes: "
                  << expert->size() << '\n';

        std::cout << "Cache used bytes: "
                  << cache.used_bytes() << '\n';

        std::cout << "All loader tests passed\n";

    } catch (const std::exception & e) {

        std::cerr << "Error: "
                  << e.what() << '\n';

        result = 1;
    }

    llama_backend_free();

    return result;
}