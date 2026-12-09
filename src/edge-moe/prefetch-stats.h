#pragma once
#include <cstdint>
namespace edge_moe {
struct PrefetchStats {
    uint64_t candidates=0, submitted=0, completed=0, failed=0;
    uint64_t ready_hits=0, late_hits=0, reused_later=0, unused_evictions=0;
    uint64_t skipped_busy=0, skipped_budget=0, skipped_capacity=0, evictions=0;
    double submit_ms=0, wait_ms=0, drain_ms=0;
    uint64_t promotions=0, promotion_evictions=0, prefetch_demand_evictions=0;
    PrefetchStats operator-(const PrefetchStats& b) const {
        return {candidates-b.candidates,submitted-b.submitted,completed-b.completed,failed-b.failed,
            ready_hits-b.ready_hits,late_hits-b.late_hits,reused_later-b.reused_later,unused_evictions-b.unused_evictions,
            skipped_busy-b.skipped_busy,skipped_budget-b.skipped_budget,skipped_capacity-b.skipped_capacity,evictions-b.evictions,
            submit_ms-b.submit_ms,wait_ms-b.wait_ms,drain_ms-b.drain_ms,
            promotions-b.promotions,promotion_evictions-b.promotion_evictions,
            prefetch_demand_evictions-b.prefetch_demand_evictions};
    }
};
}
