#pragma once
#include <cstdint>
namespace edge_moe {
// Cumulative wall-clock measurements; wait is host time, not physical SSD service time.
struct RingProfile {
    double prepare_us=0, submit_us=0, wait_us=0, queue_us=0;
    uint64_t requests=0, slow_waits=0;
    RingProfile operator-(const RingProfile& b) const {
        return {prepare_us-b.prepare_us,submit_us-b.submit_us,wait_us-b.wait_us,queue_us-b.queue_us,requests-b.requests,slow_waits-b.slow_waits};
    }
};
struct IOProfile {
    RingProfile demand{}, prefetch{};
    double filter_us=0, reserve_us=0, enqueue_us=0, poll_us=0;
    IOProfile operator-(const IOProfile& b) const {
        return {demand-b.demand,prefetch-b.prefetch,filter_us-b.filter_us,reserve_us-b.reserve_us,enqueue_us-b.enqueue_us,poll_us-b.poll_us};
    }
};
}
