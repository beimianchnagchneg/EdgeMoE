#pragma once
#include "expert-store.h"
#include "expert-uring.h"
#include <cstdint>
#include <string>
#include <memory>
#include <cstdlib>

namespace edge_moe {
// Fixed v1 format. Synchronous, single-threaded reader.
enum class PackIO { Buffered, Direct, DirectBounce };
PackIO parse_pack_io(const char* name);
const char* pack_io_name(PackIO mode);
struct FreeAligned { void operator()(uint8_t* p) const noexcept { std::free(p); } };
using AlignedBytes = std::unique_ptr<uint8_t, FreeAligned>;
AlignedBytes allocate_aligned(size_t bytes, size_t alignment);
class PackedExpertStore {
public:
    static constexpr uint64_t header_bytes = 4096;
    static constexpr uint64_t count = uint64_t(NUM_LAYERS)*NUM_EXPERTS;
    static constexpr uint64_t file_bytes = header_bytes + count*EXPERT_BYTES;
    explicit PackedExpertStore(const std::string& path, PackIO mode=PackIO::Buffered);
    PackIO mode() const { return mode_; }
    size_t memory_alignment() const { return mem_align_; }
    size_t offset_alignment() const { return off_align_; }
    ~PackedExpertStore();
    PackedExpertStore(const PackedExpertStore&) = delete;
    PackedExpertStore& operator=(const PackedExpertStore&) = delete;
    static uint64_t offset(int layer, int expert);
    void load_split(int layer, int expert, void* gate, void* up, void* down, size_t capacity) const;
    void verify(const ExpertStore& source, bool full) const;
    void enable_batch(unsigned qd);
    void load_batch(const std::vector<ExpertReadRequest>& requests);
    void enable_prefetch(unsigned qd);
    void submit_prefetch(const std::vector<ExpertReadRequest>& requests);
    bool reap_prefetch(ExpertCompletion& c, bool wait);
    unsigned pending_prefetch() const noexcept { return worker_?worker_->pending():(async_?async_->pending():0); }
    RingProfile demand_profile() const noexcept {return ring_?ring_->profile():RingProfile{};}
    RingProfile prefetch_profile() const noexcept {return worker_?worker_->profile():(async_?async_->profile():RingProfile{});}
private:
    int fd_ = -1;
    PackIO mode_;
    size_t mem_align_ = 4096, off_align_ = 4096;
    // Only allocated for explicit DirectBounce mode. Not thread-safe.
    AlignedBytes bounce_;
    std::unique_ptr<ExpertReadRing> ring_;
    std::unique_ptr<AsyncExpertRing> async_;
    std::unique_ptr<PrefetchWorker> worker_;
};
void create_expert_pack(const ExpertStore& source, const std::string& path);
}
