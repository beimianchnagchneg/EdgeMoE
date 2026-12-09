#include "expert-cache.h"

#include <iostream>
#include <stdexcept>

using namespace edge_moe;

void check(bool condition, const char* message) {
    if (!condition) {
        throw std::runtime_error(message);
    }
    std::cout << "PASS: " << message << '\n';
}

int main(int argc, char** argv) {

    if (argc != 2) {
        std::cerr << "Usage: " << argv[0]
                  << " model.gguf\n";
        return 1;
    }

    try {
        ExpertStore store(argv[1]);

        // 只允许缓存两个专家
        ExpertCache cache(
            store,
            2 * EXPERT_BYTES
        );

        auto a = cache.get(0, 0);

        check(
            cache.size() == 1,
            "First expert loaded"
        );

        // 验证权重正确性
        ExpertBuffer expected(EXPERT_BYTES);

        store.load_expert(
            0, 0,
            expected.data(),
            expected.size()
        );

        check(*a == expected, "Expert data correct");

        // 再次访问，应当命中
        auto a2 = cache.get(0, 0);

        check(
            a.get() == a2.get(),
            "Cache hit returns same buffer"
        );

        a2.reset();

        // 加载第二个专家
        auto b = cache.get(0, 1);

        check(
            cache.size() == 2,
            "Cache is full"
        );

        // 释放 Expert 1 的外部引用
        b.reset();

        // Expert 0 仍然被 a 持有
        auto c = cache.get(0, 2);

        check(
            cache.contains(0, 0),
            "Pinned expert protected"
        );

        check(
            !cache.contains(0, 1),
            "Unused expert evicted"
        );

        check(
            cache.contains(0, 2),
            "New expert loaded"
        );

        check(
            cache.used_bytes() == 2 * EXPERT_BYTES,
            "Cache capacity respected"
        );

        auto stats = cache.stats();

        std::cout << "\nHits: "
                  << stats.hits << '\n';

        std::cout << "Misses: "
                  << stats.misses << '\n';

        std::cout << "Evictions: "
                  << stats.evictions << '\n';

        std::cout << "Hit rate: "
                  << stats.hit_rate() * 100
                  << "%\n";

        std::cout << "Bytes read: "
                  << stats.bytes_read << '\n';

        std::cout << "\nAll tests passed\n";

    } catch (const std::exception& e) {
        std::cerr << "Error: " << e.what() << '\n';
        return 1;
    }

    return 0;
}