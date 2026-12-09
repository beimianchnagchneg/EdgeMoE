#pragma once
#include <cstddef>
#include <cstdint>
#include <memory>
#include <vector>
#include "io-profile.h"
namespace edge_moe {
struct ExpertReadRequest {
    int layer, expert;
    void *gate, *up, *down;
};
// 0 = original synchronous path; 1..8 = io_uring waves.
unsigned parse_expert_qd(const char* value);
// A separate ring with one outstanding batch. The caller owns the metadata.
struct ExpertCompletion { unsigned index; int result; };
class AsyncExpertRing {
public:
    explicit AsyncExpertRing(unsigned qd);
    ~AsyncExpertRing();
    AsyncExpertRing(const AsyncExpertRing&) = delete;
    AsyncExpertRing& operator=(const AsyncExpertRing&) = delete;
    void submit(int fd, const std::vector<ExpertReadRequest>& req, size_t ma, size_t oa);
    bool reap(ExpertCompletion& out, bool wait);
    unsigned pending() const noexcept;
    RingProfile profile() const noexcept;
private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};
// Main thread owns slots/cache metadata. Worker alone submits and reaps its ring.
// pending() counts queued/submitted/unconsumed completions, not just kernel SQEs.
class PrefetchWorker {
public:
    explicit PrefetchWorker(unsigned qd);
    ~PrefetchWorker();
    PrefetchWorker(const PrefetchWorker&)=delete;
    PrefetchWorker& operator=(const PrefetchWorker&)=delete;
    void submit(int fd,const std::vector<ExpertReadRequest>& req,size_t ma,size_t oa);
    bool reap(ExpertCompletion& out,bool wait);
    unsigned pending() const noexcept;
    RingProfile profile() const noexcept;
private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};
class ExpertReadRing {
public:
    explicit ExpertReadRing(unsigned qd);
    ~ExpertReadRing();
    ExpertReadRing(const ExpertReadRing&) = delete;
    ExpertReadRing& operator=(const ExpertReadRing&) = delete;
    // Single caller. All destination buffers must be disjoint and stay alive
    // until this returns. All requests are validated before submission.
    void read(int fd, const std::vector<ExpertReadRequest>& req,
              size_t mem_align, size_t off_align);
    RingProfile profile() const noexcept;
private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};
}
