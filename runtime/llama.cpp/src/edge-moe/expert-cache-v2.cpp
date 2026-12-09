#include "expert-cache-v2.h"
#include "ggml-cuda.h"
#include <algorithm>
#include <cstdlib>
#include <cstdio>
#include <cstring>
#include <vector>
#include <cassert>
#include <limits>
#include <stdexcept>
#include <chrono>
#include <cerrno>

namespace edge_moe {
ExpertCacheV2::ExpertCacheV2(const ExpertStore& store, size_t bytes, int device)
    : store_(store) {
    const auto io = parse_pack_io(std::getenv("EDGE_MOE_IO"));
    batch_qd_=parse_expert_qd(std::getenv("EDGE_MOE_QD"));
    if(batch_qd_ && io!=PackIO::Direct)
        throw std::invalid_argument("EDGE_MOE_QD > 0 requires EDGE_MOE_IO=direct");
    const char* pack_path = std::getenv("EDGE_MOE_PACK");
    if (io != PackIO::Buffered && (!pack_path || !*pack_path))
        throw std::invalid_argument("Direct I/O requires EDGE_MOE_PACK");
    if (const char* path = std::getenv("EDGE_MOE_PACK")) {
        if (*path) {
            packed_.reset(new PackedExpertStore(path, io));
            packed_->verify(store_, false);
            std::fprintf(stderr, "[EdgeMoE] Expert-major pack: %s (sample verification passed)\n", path);
        }
    }
    size_t n = std::min(bytes / EXPERT_BYTES,
                        size_t(NUM_LAYERS * NUM_EXPERTS));
    if (n < 8) throw std::invalid_argument("Need at least 8 expert slots");
    slots_.resize(n);
    mapping_.fill(-1);
    ctx_.reset(ggml_init({1024*1024, nullptr, true}));
    if (!ctx_) throw std::runtime_error("Weight metadata allocation failed");
    gate_=ggml_new_tensor_3d(ctx_.get(), GGML_TYPE_Q4_K, 2048,512,n);
    up_=ggml_new_tensor_3d(ctx_.get(), GGML_TYPE_Q4_K, 2048,512,n);
    down_=ggml_new_tensor_3d(ctx_.get(), GGML_TYPE_Q4_K, 512,2048,n);
    ggml_set_name(gate_, "edge_pool_gate");
    ggml_set_name(up_, "edge_pool_up");
    ggml_set_name(down_, "edge_pool_down");
    matrix_pool_bytes_=n*MATRIX_BYTES;
    pool_bytes_=3*matrix_pool_bytes_;
    auto buft=ggml_backend_cuda_buffer_type(device);
    if (!buft) throw std::runtime_error("CUDA buffer type missing");
    for (auto* t : {gate_,up_,down_}) {
        if (t->nb[2]!=MATRIX_BYTES || ggml_nbytes(t)!=matrix_pool_bytes_ ||
            ggml_backend_buft_get_alloc_size(buft,t)!=matrix_pool_bytes_) {
            throw std::runtime_error("Unexpected Q4_K stride or backend padding");
        }
    }
    const size_t alignment=ggml_backend_buft_get_alignment(buft);
    if (!alignment || matrix_pool_bytes_%alignment)
        throw std::runtime_error("Invalid pool alignment");
    void* host=nullptr;
    buffer_.reset(ggml_backend_cuda_edge_mapped_buffer(device,pool_bytes_,&host));
    if (!buffer_ || !host) throw std::runtime_error("Mapped pool allocation failed");
    host_=static_cast<uint8_t*>(host);
    auto* dev=static_cast<uint8_t*>(ggml_backend_buffer_get_base(buffer_.get()));
    if (!dev || reinterpret_cast<uintptr_t>(dev)%alignment)
        throw std::runtime_error("Invalid CUDA base address");
    ggml_backend_buffer_set_usage(buffer_.get(),GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
    if (ggml_backend_tensor_alloc(buffer_.get(),gate_,dev)!=GGML_STATUS_SUCCESS ||
        ggml_backend_tensor_alloc(buffer_.get(),up_,dev+matrix_pool_bytes_)!=GGML_STATUS_SUCCESS ||
        ggml_backend_tensor_alloc(buffer_.get(),down_,dev+2*matrix_pool_bytes_)!=GGML_STATUS_SUCCESS)
        throw std::runtime_error("Pool tensor binding failed");
    if (packed_) {
        if(batch_qd_) packed_->enable_batch(batch_qd_);
        std::fprintf(stderr, "[EdgeMoE] expert batch QD=%u (%s)\n",batch_qd_,batch_qd_?"io_uring READV":"synchronous");
        std::fprintf(stderr, "[EdgeMoE] effective requested pack mode=%s\n", pack_io_name(io));
        if (io != PackIO::Buffered) {
            // Check the actual mapped CUDA host destinations, not merely malloc.
            // Slot 0 is still invalid in the metadata; this is outside timed decode.
            const size_t a = packed_->memory_alignment();
            if (io == PackIO::Direct &&
                (reinterpret_cast<uintptr_t>(host_) % a || MATRIX_BYTES % a || matrix_pool_bytes_ % a))
                throw std::runtime_error("Mapped CUDA pool is not direct-I/O aligned; try direct-bounce");
            std::vector<uint8_t> expected(EXPERT_BYTES);
            store_.load_expert(0, 0, expected.data(), expected.size());
            if(batch_qd_) {
                // Probe real CUDA mapped destinations using two distinct slots.
                std::vector<ExpertReadRequest> probe;
                for(int e=0;e<2;++e) {
                    const size_t off=size_t(e)*MATRIX_BYTES;
                    probe.push_back({0,e,host_+off,host_+matrix_pool_bytes_+off,host_+2*matrix_pool_bytes_+off});
                }
                packed_->load_batch(probe);
                std::vector<uint8_t> second(EXPERT_BYTES);
                store_.load_expert(0,1,second.data(),second.size());
                for(size_t m=0;m<3;++m)
                    if(std::memcmp(second.data()+m*MATRIX_BYTES,host_+m*matrix_pool_bytes_+MATRIX_BYTES,MATRIX_BYTES))
                        throw std::runtime_error("io_uring mapped pool probe slot 1 mismatch");
                std::fprintf(stderr,"[EdgeMoE] io_uring mapped slot 1 probe byte-identical\n");
            } else {
                packed_->load_split(0, 0, host_, host_+matrix_pool_bytes_,
                                    host_+2*matrix_pool_bytes_, MATRIX_BYTES);
            }
            if (std::memcmp(expected.data(),host_,MATRIX_BYTES) ||
                std::memcmp(expected.data()+MATRIX_BYTES,host_+matrix_pool_bytes_,MATRIX_BYTES) ||
                std::memcmp(expected.data()+2*MATRIX_BYTES,host_+2*matrix_pool_bytes_,MATRIX_BYTES))
                throw std::runtime_error("Mapped pool direct read byte check failed");
            std::fprintf(stderr, "[EdgeMoE] mapped pool probe byte-identical (mode=%s)\n", pack_io_name(io));
        }
    }
}

namespace {
using PrefetchClock=std::chrono::steady_clock;
double elapsed_ms(PrefetchClock::time_point t) {
    return std::chrono::duration<double,std::milli>(PrefetchClock::now()-t).count();
}
}
ExpertCacheV2::~ExpertCacheV2() {
    // Drain before mapped GPU/CPU buffer members are destroyed, even on exception.
    if(packed_) while(packed_->pending_prefetch()) {
        try {reap_one(true);} catch(...) {std::fprintf(stderr,"[EdgeMoE] prefetch teardown read failure\n");}
    }
}
void ExpertCacheV2::enable_prefetch(unsigned budget) {
    // The speculative reader has its own ring and one pending slot per queued expert.
    if(!budget || budget>pending_.size() || !batch_qd_ || !packed_ || prefetch_budget_)
        throw std::invalid_argument("Prefetch requires a budget of 1..8 and an initialized direct demand ring");
    if(capacity()<size_t(NUM_LAYERS*8+budget))
        throw std::invalid_argument("Prefetch requires 320 + budget cache slots");
    // Reserve a logical quota, not a second allocation. Enable only on an empty cache.
    size_t quota=0;
    if(const char* v=std::getenv("EDGE_MOE_SPEC_SLOTS")) {
        if(!*v || std::strspn(v,"0123456789")!=std::strlen(v))
            throw std::invalid_argument("EDGE_MOE_SPEC_SLOTS must be a nonnegative integer");
        errno=0; char* end=nullptr;
        const auto n=std::strtoull(v,&end,10);
        if(errno || *end || n>capacity()) throw std::invalid_argument("invalid EDGE_MOE_SPEC_SLOTS");
        quota=size_t(n);
    }
    if(quota) {
        if(quota<budget || capacity()-quota<size_t(NUM_LAYERS*8))
            throw std::invalid_argument("Speculative quota must be >= budget and leave >=320 demand slots");
        if(stats_.hits || stats_.misses || stats_.evictions || stats_.bytes_read)
            throw std::logic_error("Speculative quota requires empty cache at startup");
        spec_role_.assign(capacity(),0);
        std::fill(spec_role_.end()-quota,spec_role_.end(),uint8_t(1));
    }
    std::fprintf(stderr,"[EdgeMoE SPEC] isolated_slots=%zu demand_slots=%zu total_slots=%zu\n",quota,capacity()-quota,capacity());
    // One outstanding wave at most; do not queue extra speculative work.
    prefetch_budget_=budget;
    active_prefetch_limit_=budget;
    packed_->enable_prefetch(prefetch_budget_);
}
void ExpertCacheV2::set_prefetch_limit(unsigned limit) {
    if(limit>prefetch_budget_)
        throw std::invalid_argument("Prefetch limit exceeds configured queue capacity");
    if(packed_ && packed_->pending_prefetch())
        throw std::logic_error("Changing prefetch limit with outstanding reads");
    active_prefetch_limit_=limit;
}

void ExpertCacheV2::enter_prefill_retention() {
    if(retention_active_ || retained_count_)
        throw std::logic_error("Prefill retention already active");
    // With an isolated prefetch quota, in-flight reads occupy only that
    // quota. Otherwise reserve enough ordinary slots for all outstanding reads.
    const size_t reserved=spec_role_.empty()
        ? prefetch_budget_ : size_t(std::count(spec_role_.begin(),spec_role_.end(),uint8_t(1)));
    if(capacity()<reserved+(NUM_LAYERS-1)*layer_quota+NUM_EXPERTS)
        throw std::invalid_argument("Prefill retention requires 2362 ordinary expert slots plus prefetch reserve");
    for(auto& layer:retained_slots_) layer.reserve(layer_quota);
    retention_updates_=0;
    retained_peak_=0;
    retention_active_=true;
}

void ExpertCacheV2::release_prefill_layer(int layer) {
    auto& retained=retained_slots_.at(layer);
    for(int32_t i:retained) {
        auto& slot=slots_.at(i);
        if(!slot.retained || slot.key<0 || slot.key/NUM_EXPERTS!=layer || is_spec_slot(i))
            throw std::logic_error("Inconsistent retained expert slot");
        slot.retained=false;
    }
    if(retained.size()>retained_count_) throw std::logic_error("Inconsistent protected slot count");
    retained_count_-=retained.size();
    retained.clear();
}

void ExpertCacheV2::retain_prefill_layer(int layer, const std::vector<int>& ranked_ids) {
    auto& retained=retained_slots_.at(layer);
    if(!retention_active_ || !retained.empty())
        throw std::logic_error("Unexpected layer retention state");
    const size_t count=std::min(ranked_ids.size(),size_t(layer_quota));
    for(size_t j=0;j<count;++j) {
        const int expert=ranked_ids[j];
        if(expert<0 || expert>=NUM_EXPERTS) throw std::out_of_range("Invalid retained expert ID");
        const int key=layer*NUM_EXPERTS+expert;
        const int32_t i=mapping_[key];
        if(i<0) throw std::logic_error("Retained expert is not resident");
        auto& slot=slots_.at(i);
        if(slot.key!=key || !slot.pins || slot.retained || slot.speculative || is_spec_slot(i))
            throw std::logic_error("Retained expert must occupy a leased demand slot");
        slot.retained=true;
        retained.push_back(i);
    }
    retained_count_+=count;
    retained_peak_=std::max(retained_peak_,retained_count_);
    ++retention_updates_;
}

void ExpertCacheV2::leave_prefill_retention() {
    if(!retention_active_) return;
    const size_t before=retained_count_;
    for(int layer=0;layer<NUM_LAYERS;++layer) release_prefill_layer(layer);
    if(retained_count_ || std::any_of(slots_.begin(),slots_.end(),[](const Slot& s){return s.retained;}))
        throw std::logic_error("Retained slots remain after prefill");
    retention_active_=false;
    std::fprintf(stderr,"[EdgeMoE retention] quota=%zu layer_updates=%llu peak=%zu before_release=%zu after_release=%zu\n",
                 size_t(layer_quota),static_cast<unsigned long long>(retention_updates_),
                 retained_peak_,before,retained_count_);
}
int32_t ExpertCacheV2::pending_slot(int key) const noexcept {
    for(const auto& p:pending_) if(p.key==key) return p.slot;
    return -1;
}
void ExpertCacheV2::invalidate(int32_t i) {
    auto& s=slots_[i]; assert(!s.pins && !s.retained);
    if(s.key>=0) {
        if(s.speculative) ++prefetch_stats_.unused_evictions;
        mapping_[s.key]=-1; ++stats_.evictions;
    }
    s=Slot{};
}
int32_t ExpertCacheV2::demand_victim() const noexcept {
    int32_t i=-1; uint64_t oldest=std::numeric_limits<uint64_t>::max();
    for(size_t k=0;k<slots_.size();++k) {
        const auto& s=slots_[k];
        if(s.pins || s.retained || is_spec_slot(k)) continue;
        if(s.key<0) return int32_t(k);
        if(s.last<oldest) {oldest=s.last;i=int32_t(k);}
    }
    return i;
}
void ExpertCacheV2::promote_slot(int32_t i) {
    if(!is_spec_slot(i)) return;
    assert(slots_[i].pins && slots_[i].speculative && slots_[i].key>=0);
    // Real demand now justifies replacing a normal LRU entry. All batch hits
    // and newly loaded misses are pinned; in-flight speculative slots excluded.
    const auto victim=demand_victim();
    if(victim<0) throw std::logic_error("no demand slot available for speculative promotion");
    if(slots_[victim].key>=0) ++prefetch_stats_.promotion_evictions;
    invalidate(victim);
    spec_role_[victim]=1;
    spec_role_[i]=0;
    ++prefetch_stats_.promotions;
}
bool ExpertCacheV2::reap_one(bool wait) {
    ExpertCompletion c{};
    if(!packed_ || !packed_->reap_prefetch(c,wait)) return false;
    auto& p=pending_.at(c.index);
    if(p.key<0 || p.slot<0) std::abort();
    auto& s=slots_[p.slot];
    if(s.key>=0 || !s.pins || mapping_[p.key]>=0) std::abort();
    if(c.result!=int(EXPERT_BYTES)) {
        --s.pins; p=Pending{}; ++prefetch_stats_.failed;
        throw std::runtime_error("prefetch READV failed or short read: "+std::to_string(c.result));
    }
    s.key=p.key; s.last=spec_role_.empty()?0:++tick_; s.speculative=true; s.launched_step=step_;
    mapping_[p.key]=p.slot; --s.pins; p=Pending{};
    ++prefetch_stats_.completed;
    stats_.bytes_read+=EXPERT_BYTES;
    return true;
}
void ExpertCacheV2::poll_prefetch() {
    if(prefetch_budget_) {auto t=PrefetchClock::now(); while(reap_one(false)) {} io_profile_.poll_us+=1000*elapsed_ms(t);}
}
void ExpertCacheV2::finish_prefetch_step() {
    if(!prefetch_budget_) return;
    auto t=PrefetchClock::now();
    while(packed_->pending_prefetch()) reap_one(true);
    prefetch_stats_.drain_ms+=elapsed_ms(t); ++step_;
}
void ExpertCacheV2::prefetch_async(int layer,const std::vector<int>& ranked_ids) {
    if(!active_prefetch_limit_) return;
    if(layer<0 || layer>=NUM_LAYERS || ranked_ids.size()>8) throw std::invalid_argument("invalid prefetch layer/count");
    for(size_t j=0;j<ranked_ids.size();++j) if(ranked_ids[j]<0 || ranked_ids[j]>=NUM_EXPERTS ||
        std::find(ranked_ids.begin(),ranked_ids.begin()+j,ranked_ids[j])!=ranked_ids.begin()+j)
        throw std::invalid_argument("invalid/duplicate prefetch ID");
    auto t=PrefetchClock::now();
    poll_prefetch();
    auto filter_start=PrefetchClock::now();
    std::vector<int> candidates; candidates.reserve(8);
    for(int e:ranked_ids) if(!contains(layer,e) && pending_slot(layer*NUM_EXPERTS+e)<0) candidates.push_back(e);
    prefetch_stats_.candidates+=candidates.size();
    io_profile_.filter_us+=1000*elapsed_ms(filter_start);
    if(candidates.empty()) return;
    if(packed_->pending_prefetch()) {prefetch_stats_.skipped_busy+=candidates.size();return;}
    auto reserve_start=PrefetchClock::now();
    std::vector<ExpertReadRequest> reads; reads.reserve(8);
    for(int e:candidates) {
        if(reads.size()>=active_prefetch_limit_) {++prefetch_stats_.skipped_budget;continue;}
        int32_t i=-1; uint64_t oldest=std::numeric_limits<uint64_t>::max();
        for(size_t j=0;j<slots_.size();++j) {
            const auto& s=slots_[j];
            if(s.pins || s.retained || (!spec_role_.empty() && !is_spec_slot(j))) continue;
            // Never evict a resident member of this same predicted set.
            if(s.key>=0 && s.key/NUM_EXPERTS==layer &&
               std::find(ranked_ids.begin(),ranked_ids.end(),s.key%NUM_EXPERTS)!=ranked_ids.end()) continue;
            if(s.key<0) {i=int32_t(j);break;}
            if(s.last<oldest) {oldest=s.last;i=int32_t(j);}
        }
        if(i<0) {++prefetch_stats_.skipped_capacity;continue;}
        if(slots_[i].key>=0) {
            ++prefetch_stats_.evictions;
            if(!slots_[i].speculative) ++prefetch_stats_.prefetch_demand_evictions;
        }
        invalidate(i); slots_[i].pins=1;
        pending_[reads.size()]={layer*NUM_EXPERTS+e,i};
        const size_t off=size_t(i)*MATRIX_BYTES;
        reads.push_back({layer,e,host_+off,host_+matrix_pool_bytes_+off,host_+2*matrix_pool_bytes_+off});
    }
    io_profile_.reserve_us+=1000*elapsed_ms(reserve_start);
    if(!reads.empty()) {
        auto enqueue_start=PrefetchClock::now();
        try {packed_->submit_prefetch(reads);} catch(...) {
            // submit() can throw only before SQEs enter kernel; otherwise it fails closed.
            for(auto& p:pending_) if(p.key>=0) {slots_[p.slot]=Slot{}; p=Pending{};}
            throw;
        }
        io_profile_.enqueue_us+=1000*elapsed_ms(enqueue_start);
        prefetch_stats_.submitted+=reads.size();
    }
    prefetch_stats_.submit_ms+=elapsed_ms(t);
}
ExpertCacheV2::Lease::Lease(Lease&& other) noexcept
    : owner_(other.owner_),slot_(other.slot_) { other.owner_=nullptr; }
ExpertCacheV2::Lease::~Lease() { if(owner_) owner_->release(slot_); }
void ExpertCacheV2::release(int32_t i) noexcept {
    assert(slots_[i].pins>0);
    --slots_[i].pins;
}

ExpertCacheV2::Lease ExpertCacheV2::acquire(int layer,int expert) {
    if(!spec_role_.empty()) {
        auto leases=acquire_batch(layer,{expert});
        return std::move(leases.front());
    }
    if(layer<0 || layer>=NUM_LAYERS || expert<0 || expert>=NUM_EXPERTS)
        throw std::out_of_range("Invalid layer/expert");
    const int key=layer*NUM_EXPERTS+expert;
    int32_t i=mapping_[key];
    if(i>=0) {
        ++stats_.hits;
    } else {
        ++stats_.misses;
        // Free slot first, otherwise oldest unpinned entry.
        uint64_t oldest=std::numeric_limits<uint64_t>::max();
        for(size_t j=0;j<slots_.size();++j) {
            const auto& s=slots_[j];
            if(s.pins || s.retained) continue;
            if(s.key<0) { i=static_cast<int32_t>(j); break; }
            if(s.last<oldest) { oldest=s.last; i=static_cast<int32_t>(j); }
        }
        if(i<0) throw std::runtime_error("All cache slots pinned");
        auto& s=slots_[i];
        if(s.key>=0) {
            mapping_[s.key]=-1;
            ++stats_.evictions;
        }
        s=Slot{}; // keep invalid until all three reads succeed
        const size_t offset=size_t(i)*MATRIX_BYTES;
        if (packed_) {
            packed_->load_split(layer,expert,
                host_+offset,
                host_+matrix_pool_bytes_+offset,
                host_+2*matrix_pool_bytes_+offset,
                MATRIX_BYTES);
        } else {
            store_.load_expert_split(layer,expert,
                host_+offset,
                host_+matrix_pool_bytes_+offset,
                host_+2*matrix_pool_bytes_+offset,
                MATRIX_BYTES);
        }
        stats_.bytes_read+=EXPERT_BYTES;
        s.key=key;
        mapping_[key]=i;
    }
    auto& s=slots_[i];
    s.last=++tick_;
    ++s.pins;
    return Lease(this,i);
}
// Called by the single-threaded V4 lookup callback. All existing hits are
// pinned before selecting victims, so a miss cannot evict a later hit.
std::vector<ExpertCacheV2::Lease> ExpertCacheV2::acquire_batch(
        int layer, const std::vector<int>& experts) {
    if(layer<0 || layer>=NUM_LAYERS || experts.empty() || experts.size()>8)
        throw std::invalid_argument("Invalid expert batch");
    for(size_t j=0;j<experts.size();++j) {
        if(experts[j]<0 || experts[j]>=NUM_EXPERTS ||
           std::find(experts.begin(),experts.begin()+j,experts[j])!=experts.begin()+j)
            throw std::invalid_argument("Invalid/duplicate expert ID");
    }
    std::vector<Lease> result; result.reserve(experts.size());
    if(!batch_qd_) {
        for(int e:experts) result.emplace_back(acquire(layer,e));
        return result;
    }
    poll_prefetch();
    std::vector<Lease> pins; pins.reserve(experts.size());
    std::vector<ExpertReadRequest> reads; reads.reserve(experts.size());
    std::array<size_t,8> positions{};
    std::array<int32_t,8> indices{}; indices.fill(-1);
    std::array<bool,8> late{};
    size_t hits=0;
    // Preflight capacity before changing cache metadata.
    size_t available=0, needed=0;
    for(size_t j=0;j<experts.size();++j) {
        indices[j]=mapping_[layer*NUM_EXPERTS+experts[j]];
        if(indices[j]<0) {
            indices[j]=pending_slot(layer*NUM_EXPERTS+experts[j]);
            late[j]=indices[j]>=0;
        }
        // A confirmed speculative hit also needs a normal-slot role to swap.
        if(indices[j]<0 || is_spec_slot(indices[j])) ++needed;
    }
    for(size_t i=0;needed && i<slots_.size() && available<needed;++i) {
        if(!slots_[i].pins && !slots_[i].retained && !is_spec_slot(i) && std::find(indices.begin(),indices.begin()+experts.size(),int32_t(i))==indices.begin()+experts.size()) ++available;
    }
    if(available<needed) throw std::runtime_error("Not enough unpinned cache slots for batch");
    for(size_t j=0;j<experts.size();++j) {
        int32_t i=indices[j];
        if(i<0) continue;
        ++slots_[i].pins;
        positions[j]=pins.size(); pins.emplace_back(Lease(this,i)); ++hits;
    }
    for(size_t j=0;j<experts.size();++j) {
        if(indices[j]>=0) continue;
        int32_t i=demand_victim();
        if(i<0) throw std::runtime_error("All cache slots pinned");
        auto& s=slots_[i];
        invalidate(i); s.pins=1; // INVALID until all READVs complete successfully
        indices[j]=i;
        positions[j]=pins.size(); pins.emplace_back(Lease(this,i));
        const size_t off=size_t(i)*MATRIX_BYTES;
        reads.push_back({layer,experts[j],host_+off,
            host_+matrix_pool_bytes_+off,host_+2*matrix_pool_bytes_+off});
    }
    // On exception, pins release via RAII; newly reserved slots stay invalid.
    // Victims already invalidated cannot be restored after an overwrite.
    // Submit real unpredicted misses first; already submitted speculation cannot
    // be preempted, but no additional speculative wave is launched here.
    if(!reads.empty()) packed_->load_batch(reads);
    if(prefetch_budget_) {
        auto t=PrefetchClock::now();
        for(size_t j=0;j<experts.size();++j) if(late[j]) {
            while(mapping_[layer*NUM_EXPERTS+experts[j]]<0) {
                if(!reap_one(true)) throw std::runtime_error("lost in-flight demand expert");
            }
        }
        if(std::any_of(late.begin(),late.end(),[](bool x){return x;})) prefetch_stats_.wait_ms+=elapsed_ms(t);
    }
    for(size_t j=0;j<experts.size();++j) {
        int32_t i=indices[j]; auto& s=slots_[i];
        const int key=layer*NUM_EXPERTS+experts[j];
        if(s.key<0) {s.key=key; mapping_[key]=i;}
        if(s.key!=key || mapping_[key]!=i) throw std::runtime_error("invalid demand slot mapping");
        if(s.speculative) {
            promote_slot(i);
            if(s.launched_step==step_) {
                if(late[j]) ++prefetch_stats_.late_hits; else ++prefetch_stats_.ready_hits;
            } else ++prefetch_stats_.reused_later;
            s.speculative=false;
        }
        s.last=++tick_;
        result.emplace_back(std::move(pins[positions[j]]));
    }
    stats_.hits+=hits; stats_.misses+=reads.size();
    stats_.bytes_read+=reads.size()*EXPERT_BYTES;
    return result;
}

} // namespace edge_moe
