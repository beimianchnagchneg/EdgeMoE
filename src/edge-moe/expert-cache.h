#pragma once

#include "expert-store.h"

#include <memory>
#include <vector>
#include <list>
#include <unordered_map>

namespace edge_moe {

using ExpertBuffer = std::vector<uint8_t>;
using ExpertHandle = std::shared_ptr<const ExpertBuffer>;

struct CacheStats {
    uint64_t hits = 0;
    uint64_t misses = 0;
    uint64_t evictions = 0;
    uint64_t bytes_read = 0;

    double hit_rate() const {
        auto total = hits + misses;
        return total ? double(hits) / total : 0.0;
    }
};

class ExpertCache {
public:
    ExpertCache(
        const ExpertStore& store,
        size_t capacity_bytes
    );

    // 获取专家，自动处理缓存命中和缺失
    ExpertHandle get(int layer, int expert);

    // 判断专家是否已经存在
    bool contains(int layer, int expert) const;

    size_t size() const {
        return cache_.size();
    }

    size_t capacity() const {
        return capacity_;
    }

    size_t used_bytes() const {
        return cache_.size() * EXPERT_BYTES;
    }

    CacheStats stats() const {
        return stats_;
    }

private:
    struct Entry {
        ExpertHandle data;
        std::list<uint32_t>::iterator lru_pos;
    };

    const ExpertStore& store_;
    size_t capacity_;

    std::unordered_map<uint32_t, Entry> cache_;
    std::list<uint32_t> lru_;

    CacheStats stats_;

    static uint32_t make_key(int layer, int expert);

    void touch(Entry& entry);

    bool evict_one();
};

} // namespace edge_moe