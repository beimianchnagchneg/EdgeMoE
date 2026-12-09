#pragma once
#include "expert-store.h"
#include "expert-pack.h"
#include "prefetch-stats.h"
#include "ggml.h"
#include "ggml-backend.h"
#include <array>
#include <memory>
#include <vector>
#include <cstdint>

namespace edge_moe {
struct PoolStats {
    uint64_t hits=0, misses=0, evictions=0, bytes_read=0;
};

// Single-threaded. Store must outlive cache; cache must outlive all leases.
class ExpertCacheV2 {
public:
    class Lease {
    public:
        Lease(const Lease&) = delete;
        Lease& operator=(const Lease&) = delete;
        Lease(Lease&& other) noexcept;
        Lease& operator=(Lease&&) = delete;
        ~Lease();
        int32_t slot() const noexcept { return slot_; }
    private:
        friend class ExpertCacheV2;
        Lease(ExpertCacheV2* owner, int32_t slot) : owner_(owner), slot_(slot) {}
        ExpertCacheV2* owner_;
        int32_t slot_;
    };

    ExpertCacheV2(const ExpertStore& store, size_t bytes, int device=0);
    ~ExpertCacheV2();
    ExpertCacheV2(const ExpertCacheV2&) = delete;
    ExpertCacheV2& operator=(const ExpertCacheV2&) = delete;
    Lease acquire(int layer, int expert);
    std::vector<Lease> acquire_batch(int layer, const std::vector<int>& experts);
    // Read-only cache query. Does not update LRU, pins, or statistics.
    bool contains(int layer, int expert) const noexcept {
        return layer>=0 && layer<NUM_LAYERS && expert>=0 && expert<NUM_EXPERTS &&
               mapping_[layer*NUM_EXPERTS+expert]>=0;
    }
    void enable_prefetch(unsigned budget);
    void set_prefetch_limit(unsigned limit);
    void enter_prefill_retention();
    void leave_prefill_retention();
    bool prefill_retention_active() const noexcept { return retention_active_; }
    void release_prefill_layer(int layer);
    void retain_prefill_layer(int layer, const std::vector<int>& ranked_ids);
    void prefetch_async(int layer, const std::vector<int>& ranked_ids);
    void poll_prefetch();
    void finish_prefetch_step();
    PrefetchStats prefetch_stats() const noexcept { return prefetch_stats_; }
    IOProfile io_profile() const noexcept {
        auto s=io_profile_;
        if(packed_) {s.demand=packed_->demand_profile();s.prefetch=packed_->prefetch_profile();}
        return s;
    }
    unsigned prefetch_budget() const noexcept {return prefetch_budget_;}
    size_t capacity() const noexcept { return slots_.size(); }
    size_t pool_bytes() const noexcept { return pool_bytes_; }
    PoolStats stats() const noexcept { return stats_; }
    ggml_tensor* gate() const noexcept { return gate_; }
    ggml_tensor* up() const noexcept { return up_; }
    ggml_tensor* down() const noexcept { return down_; }
private:
    struct Slot { int key=-1; unsigned pins=0; uint64_t last=0; bool speculative=false; bool retained=false; uint64_t launched_step=0; };
    struct Pending { int key=-1; int32_t slot=-1; };
    std::array<Pending,8> pending_{};
    PrefetchStats prefetch_stats_{};
    IOProfile io_profile_{};
    unsigned prefetch_budget_=0;
    unsigned active_prefetch_limit_=0;
    static constexpr size_t layer_quota=54;
    bool retention_active_=false;
    size_t retained_count_=0, retained_peak_=0;
    uint64_t retention_updates_=0;
    std::array<std::vector<int32_t>,NUM_LAYERS> retained_slots_;
    // Logical slot roles survive invalidate(); promotions exchange roles, never bytes.
    std::vector<uint8_t> spec_role_;
    bool is_spec_slot(size_t i) const noexcept {return !spec_role_.empty() && spec_role_[i];}
    int32_t demand_victim() const noexcept;
    void promote_slot(int32_t i);
    uint64_t step_=0;
    bool reap_one(bool wait);
    int32_t pending_slot(int key) const noexcept;
    void invalidate(int32_t slot);
    void release(int32_t slot) noexcept;
    const ExpertStore& store_;
    std::unique_ptr<PackedExpertStore> packed_;
    unsigned batch_qd_=0;
    std::array<int32_t, NUM_LAYERS * NUM_EXPERTS> mapping_{};
    std::vector<Slot> slots_;
    uint64_t tick_=0;
    PoolStats stats_{};
    size_t pool_bytes_=0;
    size_t matrix_pool_bytes_=0;
    uint8_t* host_=nullptr;
    ggml_tensor *gate_=nullptr, *up_=nullptr, *down_=nullptr;
    std::unique_ptr<ggml_context, decltype(&ggml_free)> ctx_{nullptr, ggml_free};
    std::unique_ptr<ggml_backend_buffer, decltype(&ggml_backend_buffer_free)> buffer_{nullptr, ggml_backend_buffer_free};
};
} // namespace edge_moe
