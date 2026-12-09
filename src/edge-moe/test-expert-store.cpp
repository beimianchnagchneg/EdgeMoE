#include "expert-store.h"

#include <iostream>
#include <vector>
#include <chrono>
#include <fstream>

using namespace edge_moe;

int main(int argc, char** argv) {

    if (argc < 4) {
        std::cerr
            << "Usage: " << argv[0]
            << " model.gguf layer expert\n";

        return 1;
    }

    try {
        int layer = std::stoi(argv[2]);
        int expert = std::stoi(argv[3]);

        ExpertStore store(argv[1]);

        std::vector<uint8_t> buffer(
            store.expert_size()
        );

        const auto& idx = store.layer_index(layer);

        std::cout << "Layer: " << layer << '\n';
        std::cout << "Expert: " << expert << '\n';

        std::cout << "Gate offset: "
                  << idx.gate.offset
                     + expert * idx.gate.stride << '\n';

        std::cout << "Up offset: "
                  << idx.up.offset
                     + expert * idx.up.stride << '\n';

        std::cout << "Down offset: "
                  << idx.down.offset
                     + expert * idx.down.stride << '\n';

        auto start = std::chrono::steady_clock::now();

        store.load_expert(
            layer,
            expert,
            buffer.data(),
            buffer.size()
        );

        auto end = std::chrono::steady_clock::now();

        double ms =
            std::chrono::duration<double, std::milli>(
                end - start
            ).count();

        std::cout << "Expert bytes: "
                  << buffer.size() << '\n';

        std::cout << "Read latency: "
                  << ms << " ms\n";

        if (ms > 0) {
            std::cout << "Read bandwidth: "
                      << buffer.size() / ms / 1000.0
                      << " MB/s\n";
        }

        // 保存用于后续正确性验证
        std::ofstream out(
            "expert_dump.bin", std::ios::binary
        );

        out.write(
            reinterpret_cast<const char*>(buffer.data()),
            buffer.size()
        );

        if (!out) {
            throw std::runtime_error("Dump failed");
        }

        std::cout << "Saved: expert_dump.bin\n";

    } catch (const std::exception& e) {

        std::cerr << "Error: " << e.what() << '\n';
        return 1;
    }

    return 0;
}