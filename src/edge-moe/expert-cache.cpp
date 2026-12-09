#include "expert-cache.h"

#include <stdexcept>
#include <iterator>

namespace edge_moe {

ExpertCache::ExpertCache(
    const ExpertStore& store,
    size_t capacity_bytes
) : store_(store),
    capacity_(capacity_bytes / EXPERT_BYTES) {

    if (capacity_ == 0) {
        throw std::invalid_argument(
            "Cache capacity too small"
        );
    }
}

uint32_t ExpertCache::make_key(
    int layer, int expert
) {
    if (layer < 0 || layer >= NUM_LAYERS ||
        expert < 0 || expert >= NUM_EXPERTS) {

        throw std::out_of_range(
            "Invalid layer or expert ID"
        );
    }

    return layer * NUM_EXPERTS + expert;
}

bool ExpertCache::contains(
    int layer, int expert
) const {
    return cache_.find(make_key(layer, expert))
           != cache_.end();
}

void ExpertCache::touch(Entry& entry) {

    // 将最近访问的专家移动到队首
    lru_.splice(
        lru_.begin(),
        lru_,
        entry.lru_pos
    );

    entry.lru_pos = lru_.begin();
}

bool ExpertCache::evict_one() {

    // 从最久未使用的专家开始查找
    for (auto it = lru_.rbegin();
         it != lru_.rend(); ++it) {

        auto found = cache_.find(*it);

        // 有外部引用，说明专家正在使用
        if (found->second.data.use_count() > 1) {
            continue;
        }

        lru_.erase(std::prev(it.base()));
        cache_.erase(found);

        ++stats_.evictions;

        return true;
    }

    // 所有专家都在使用，不能淘汰
    return false;
}

ExpertHandle ExpertCache::get(
    int layer, int expert
) {
    const uint32_t key = make_key(layer, expert);

    auto it = cache_.find(key);

    // Cache Hit
    if (it != cache_.end()) {

        ++stats_.hits;

        touch(it->second);

        return it->second.data;
    }

    // Cache Miss
    ++stats_.misses;

    if (cache_.size() >= capacity_) {

        if (!evict_one()) {
            throw std::runtime_error(
                "All cache entries are pinned"
            );
        }
    }

    // 分配压缩权重缓冲区
    auto buffer =
        std::make_shared<ExpertBuffer>(
            EXPERT_BYTES
        );

    // 从 SSD 加载专家
    store_.load_expert(
        layer,
        expert,
        buffer->data(),
        buffer->size()
    );

    stats_.bytes_read += EXPERT_BYTES;

    // 插入 LRU 队首
    lru_.push_front(key);

    try {
        cache_.emplace(
            key,
            Entry{buffer, lru_.begin()}
        );
    } catch (...) {
        lru_.pop_front();
        throw;
    }

    return buffer;
}

} // namespace edge_moe