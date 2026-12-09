#include "edge-moe-bridge.h"
#include "v12-plan.h"
#include "expert-executor-v2.h"
#include <array>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <cstdlib>
#include <chrono>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <vector>
#include <fstream>
#include <future>
#include <sstream>

namespace edge_moe {
namespace {
using Backend = std::unique_ptr<ggml_backend, decltype(&ggml_backend_free)>;
Backend make_backend() {
    Backend b(ggml_backend_init_by_name("CUDA0", nullptr), ggml_backend_free);
    if (!b) throw std::runtime_error("EdgeMoE: CUDA0 unavailable");
    return b;
}
unsigned parse_les_k(const char * value) {
    if(!value || !std::strcmp(value,"0")) return 0;
    if(value[0]>='1' && value[0]<='8' && value[1]=='\0') return unsigned(value[0]-'0');
    throw std::invalid_argument("EDGE_MOE_LES_K must be 0..8");
}
unsigned prefetch_budget(const char * name, unsigned fallback) {
    const char * value = std::getenv(name);
    if (!value) return fallback;
    if (value[0] >= '0' && value[0] <= '8' && value[1] == '\0')
        return unsigned(value[0] - '0');
    throw std::invalid_argument(std::string(name) + " must be 0..8");
}
#include "startup-preload.inc"
enum class WaveMode { off, parallel, serial };
constexpr size_t missing_group_count = 4;
struct MissingGroup {
    size_t end = 0;
    std::promise<void> published;
    std::future<void> available = published.get_future();
};

struct MissingGroups {
    // Group 0 is reserved for cache hits; disk-read groups use IDs 1..4.
    std::array<uint8_t, NUM_EXPERTS> by_id{};
    std::array<MissingGroup, missing_group_count - 1> early;
};

struct ExpertWave {
    int layer;
    int n;
    std::vector<int> ordered;
    size_t ready = 0;
    std::vector<int32_t> route_ids;
    std::vector<int32_t> next_ids;
    std::array<int32_t, NUM_EXPERTS> by_id;
    std::array<bool, NUM_EXPERTS> early{};
    edge_v12::Plan plan;
    std::unique_ptr<MissingGroups> missing;
    std::future<void> done;  // Destroy/join before any captured state.
};

struct Runtime;
struct LayerState { Runtime * runtime = nullptr; int layer = -1; };
struct Runtime {
    ExpertStore store;
    Backend backend;
    ExpertCacheV2 cache;
    std::unique_ptr<ExpertExecutorV2> executor;
    bool lookup_mode;
    // Pin all slots used by the current single-token graph until its GPU work finishes.
    std::vector<ExpertCacheV2::Lease> step_leases;
    bool step_open = false;
    unsigned les_k=0;
    unsigned prefill_budget = 0, decode_budget = 0;
    bool phase_budget_configured = false;
    bool retain_prefill = false;
    std::array<LesPrediction, NUM_LAYERS> predictions{}; // indexed by TARGET layer
    unsigned les_pairs_step=0;
    int v12_batch=1, step_tokens=0, v12_next_layer=0;
    ggml_backend_t v12_gpu=nullptr;
    std::array<std::array<LesPrediction,edge_v12::max_batch>, NUM_LAYERS> batch_predictions{};
    std::array<bool, NUM_LAYERS> seen{};
    std::array<LayerState, NUM_LAYERS> layers{};
    std::mutex lock;
    BridgeStats stats{};
    StartupPreloadStats preload{};
    WaveMode wave_mode = WaveMode::off;
    int wave_min = 128;
    uint64_t wave_layers = 0, wave_hits = 0, wave_misses = 0;
    double wave_join_ms = 0;
    std::unique_ptr<ExpertWave> wave; // Its future joins before cache and locks are destroyed.

    Runtime(const char * path, size_t bytes, bool lookup)
        : store(path),
          backend(lookup ? Backend(nullptr, ggml_backend_free) : make_backend()),
          cache(store, bytes, 0), lookup_mode(lookup) {
        if (lookup_mode) {
            if (cache.capacity() < size_t(NUM_LAYERS * 8))
                throw std::invalid_argument("V4 needs >=320 slots (540 MiB); use 1024 MiB or more");
            step_leases.reserve(NUM_LAYERS * 8);
        } else {
            executor = std::make_unique<ExpertExecutorV2>(cache, backend.get());
        }
        for (int i=0; i<NUM_LAYERS; ++i) layers[i] = {this, i};
        stats.pool_bytes = cache.pool_bytes();
        stats.slots = cache.capacity();
        les_k=parse_les_k(std::getenv("EDGE_MOE_LES_K"));
        stats.les_k=les_k;
        const unsigned fallback = prefetch_budget("EDGE_MOE_PREFETCH_BUDGET", 0);
        prefill_budget = prefetch_budget("EDGE_MOE_PREFILL_BUDGET", fallback);
        decode_budget = prefetch_budget("EDGE_MOE_DECODE_BUDGET", fallback);
        const unsigned budget = std::max(prefill_budget, decode_budget);
        phase_budget_configured = std::getenv("EDGE_MOE_PREFILL_BUDGET") || std::getenv("EDGE_MOE_DECODE_BUDGET");
        if (const char * retain = std::getenv("EDGE_MOE_PREFILL_RETAIN")) {
            if (std::strcmp(retain, "0") && std::strcmp(retain, "1"))
                throw std::invalid_argument("EDGE_MOE_PREFILL_RETAIN must be 0 or 1");
            retain_prefill = !std::strcmp(retain, "1");
            if (retain_prefill && !lookup_mode)
                throw std::invalid_argument("Prefill retention requires V4 lookup");
        }
        if(budget) {
            if(!les_k || budget>les_k || !lookup_mode) throw std::invalid_argument("prefetch budget requires LES and budget <= LES_K");
            cache.enable_prefetch(budget);
            stats.prefetch_budget=cache.prefetch_budget();
        }
        v12_batch=edge_v12::batch_size(std::getenv("EDGE_MOE_V12_BATCH"));
        if(v12_batch>1){
            if(!lookup_mode || !parse_expert_qd(std::getenv("EDGE_MOE_QD")))throw std::invalid_argument("V12 requires V4 and direct QD>0");
            size_t reserve=stats.prefetch_budget;
            if(stats.prefetch_budget)if(const char* q=std::getenv("EDGE_MOE_SPEC_SLOTS"))reserve=std::max(reserve,size_t(std::strtoull(q,nullptr,10)));
            if(cache.capacity()<std::max(size_t(NUM_LAYERS)*8+reserve,size_t(NUM_EXPERTS)+reserve+1))throw std::invalid_argument("V12 cache too small for a full expert layer and decode pin bound");
            step_leases.reserve(std::max(size_t(NUM_LAYERS)*8,size_t(NUM_EXPERTS)));
            std::fprintf(stderr,"[EdgeMoE V12] chunk=%d prefill_pin_bound=%zu slots\n",v12_batch,size_t(NUM_EXPERTS));
        }
        if (const char * path = std::getenv("EDGE_MOE_PRELOAD_FILE")) {
            if (!lookup_mode || !parse_expert_qd(std::getenv("EDGE_MOE_QD")))
                throw std::invalid_argument("Startup preload requires V4 and direct QD>0");
            preload = preload_from_manifest(cache, path);
        }
        if (const char* mode = std::getenv("EDGE_MOE_READY_FIRST")) {
            if (std::strcmp(mode, "1") == 0) wave_mode = WaveMode::parallel;
            else if (std::strcmp(mode, "serial") == 0) wave_mode = WaveMode::serial;
            else if (std::strcmp(mode, "0") != 0) throw std::invalid_argument("Invalid ready-first mode");
        }
        if (const char* s = std::getenv("EDGE_MOE_READY_FIRST_MIN_TOKENS")) {
            char* end = nullptr;
            const long n = std::strtol(s, &end, 10);
            if (!*s || *end || n < 2 || n > edge_v12::max_batch)
                throw std::invalid_argument("Ready-first minimum must be in 2..128");
            wave_min = static_cast<int>(n);
        }
        if (wave_mode != WaveMode::off && (!lookup_mode || v12_batch < wave_min))
            throw std::invalid_argument("Ready-first needs V12 prefill lookup");
        if(les_k) std::fprintf(stderr,"[EdgeMoE LES] next-router Top-%u, effective prefetch budget=%u (0=observation only)\n",les_k,stats.prefetch_budget);
    }
};
std::unique_ptr<Runtime> runtime;
// Called by ggml's CPU backend only, after scheduler resolves inputs.
// Never let an exception escape across the ggml C callback/thread boundary.
void routed_compute(ggml_tensor * dst, int ith, int /*nth*/, void * opaque) {
    if (ith != 0) return;
    auto & ls = *static_cast<LayerState *>(opaque);
    auto & r = *ls.runtime;
    std::lock_guard<std::mutex> guard(r.lock);
    auto host_data = [](const ggml_tensor * t) {
        if (!t || !t->data) return false;
        auto * b = t->buffer;
        if (!b && t->view_src) b = t->view_src->buffer;
        return b && ggml_backend_buffer_is_host(b);
    };
    // Never dereference an unverified device pointer on CPU.
    GGML_ASSERT(host_data(dst));
    auto zero = [&] { std::memset(dst->data, 0, ggml_nbytes(dst)); };
    if (r.stats.failed) { zero(); return; }
    try {
        const auto * x = dst->src[0];
        const auto * ids = dst->src[1];
        if (!host_data(x) || !host_data(ids) ||
            x->type != GGML_TYPE_F32 || ids->type != GGML_TYPE_I32 ||
            x->ne[0] != 2048 || ids->ne[0] != 8 ||
            x->ne[1] != ids->ne[1] || dst->ne[2] != x->ne[1] ||
            !ggml_is_contiguous(x) || !ggml_is_contiguous(ids) ||
            !ggml_is_contiguous(dst)) {
            throw std::runtime_error("EdgeMoE: unexpected callback tensor layout");
        }
        const auto * xp = static_cast<const uint8_t *>(x->data);
        const auto * ip = static_cast<const uint8_t *>(ids->data);
        auto * op = static_cast<uint8_t *>(dst->data);
        std::vector<float> hidden(2048);
        std::vector<int> experts(8);
        // Supports a larger reservation shape; actual first test feeds one token.
        for (int64_t t=0; t<x->ne[1]; ++t) {
            std::memcpy(hidden.data(), xp + t*x->nb[1], 2048*sizeof(float));
            for (int j=0; j<8; ++j) {
                int32_t id;
                std::memcpy(&id, ip + t*ids->nb[1] + j*ids->nb[0], sizeof(id));
                experts[j] = id;
            }
            auto out = r.executor->forward(ls.layer, experts, hidden);
            if (out.output.size() != 2048*8 ||
                !std::all_of(out.output.begin(), out.output.end(), [](float v){return std::isfinite(v);})) {
                throw std::runtime_error("EdgeMoE: invalid expert output");
            }
            // preserve real Router order, not physical slot order
            std::memcpy(op + t*dst->nb[2], out.output.data(), out.output.size()*sizeof(float));
            ++r.stats.calls;
            r.stats.load_ms += out.load_ms;
            r.stats.upload_ms += out.upload_ms;
            r.stats.compute_ms += out.compute_ms;
            r.stats.download_ms += out.download_ms;
        }
    } catch (const std::exception & e) {
        r.stats.failed = true;
        std::fprintf(stderr, "[EdgeMoE] layer %d: %s\n", ls.layer, e.what());
        zero();
    } catch (...) {
        r.stats.failed = true;
        std::fprintf(stderr, "[EdgeMoE] layer %d: unknown execution error\n", ls.layer);
        zero();
    }
}
// CPU callback: only reads 8 real expert IDs and returns 8 cache slot IDs.
// No hidden state, output activation, CUDA graph launch or nested GPU sync here.
void edge_v4_lookup(ggml_tensor * dst, int ith, int /*nth*/, void * opaque) {
    if (ith != 0) return;
    auto & ls = *static_cast<LayerState *>(opaque);
    auto & r = *ls.runtime;
    std::lock_guard<std::mutex> guard(r.lock);
    auto host_data = [](const ggml_tensor * t) {
        if (!t || !t->data) return false;
        auto * b = t->buffer;
        if (!b && t->view_src) b = t->view_src->buffer;
        return b && ggml_backend_buffer_is_host(b);
    };
    try {
        const auto * ids = dst->src[0];
        if (!r.lookup_mode || !r.step_open || r.stats.failed || r.seen[ls.layer] ||
            !host_data(ids) || !host_data(dst) ||
            ids->type != GGML_TYPE_I32 || dst->type != GGML_TYPE_I32 ||
            ids->ne[0] != 8 || ids->ne[1] != 1 || ids->ne[2] != 1 || ids->ne[3] != 1 ||
            dst->ne[0] != 8 || ggml_nelements(dst) != 8 ||
            !ggml_is_contiguous(ids) || !ggml_is_contiguous(dst)) {
            throw std::runtime_error("V4 lookup requires one open single-token step and contiguous I32 top8 IDs");
        }
        if(r.step_tokens && r.step_tokens!=1)throw std::runtime_error("V12 mixed microbatch in one step");
        r.step_tokens=1;
        std::array<int32_t, 8> expert_ids{}, slots{};
        std::memcpy(expert_ids.data(), ids->data, sizeof(expert_ids));
        r.cache.poll_prefetch();
        // With prefetch enabled these misses are the observed post-prefetch cache state,
        // not a counterfactual no-prefetch baseline.
        if(r.les_k) {
            les_validate(expert_ids.data(),8);
            if(ls.layer>0) {
                const auto& pred=r.predictions[ls.layer];
                if(pred.count!=r.les_k) throw std::runtime_error("LES missing previous-layer prediction");
                unsigned miss_mask=0;
                for(unsigned j=0;j<8;++j)
                    if(!r.cache.contains(ls.layer,expert_ids[j])) miss_mask|=1u<<j;
                les_observe(r.stats.les,pred,expert_ids,miss_mask);
                ++r.les_pairs_step;
            }
        }
        auto start = std::chrono::steady_clock::now();
        const std::vector<int> batch(expert_ids.begin(),expert_ids.end());
        if (r.cache.prefill_retention_active())
            r.cache.release_prefill_layer(ls.layer);
        auto leases=r.cache.acquire_batch(ls.layer,batch);
        for(size_t j=0;j<leases.size();++j) {
            slots[j]=leases[j].slot();
            r.step_leases.emplace_back(std::move(leases[j]));
        }
        if (r.cache.prefill_retention_active())
            r.cache.retain_prefill_layer(ls.layer, batch);
        r.stats.load_ms += std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - start).count();
        // After current demand loads: snapshot candidates at the future prefetch launch point.
        // Only IDs cross the CPU boundary; never access the next-layer weights here.
        if(r.les_k && ls.layer+1<NUM_LAYERS) {
            const auto* pred=dst->src[1];
            if(!host_data(pred) || pred->type!=GGML_TYPE_I32 ||
               pred->ne[0]!=r.les_k || ggml_nelements(pred)!=r.les_k ||
               !ggml_is_contiguous(pred)) throw std::runtime_error("LES invalid prediction tensor");
            auto& next=r.predictions[ls.layer+1];
            if(next.count) throw std::runtime_error("LES duplicate prediction");
            next.count=r.les_k;
            std::memcpy(next.ids.data(),pred->data,next.count*sizeof(int32_t));
            les_validate(next.ids.data(),next.count);
            for(unsigned j=0;j<next.count;++j)
                if(!r.cache.contains(ls.layer+1,next.ids[j])) next.missing_mask|=1u<<j;
            if(r.stats.prefetch_budget) {
                const std::vector<int> ranked(next.ids.begin(),next.ids.begin()+next.count);
                r.cache.prefetch_async(ls.layer+1,ranked);
            }
        }
        r.stats.v12_routes+=8;r.stats.v12_unique+=8;
        std::memcpy(dst->data, slots.data(), sizeof(slots));
        r.seen[ls.layer] = true;
        ++r.stats.calls;
    } catch (const std::exception & e) {
        r.stats.failed = true;
        std::fprintf(stderr, "[EdgeMoE V4] layer %d: %s\n", ls.layer, e.what());
        // Fail closed: never launch a GPU matmul with invalid/unfilled slots.
        std::abort();
    } catch (...) {
        r.stats.failed = true;
        std::fprintf(stderr, "[EdgeMoE V4] unknown lookup failure\n");
        std::abort();
    }
}

using WaveClock = std::chrono::steady_clock;
double wave_ms(WaveClock::time_point start) {
    return std::chrono::duration<double, std::milli>(WaveClock::now() - start).count();
}

bool wave_host_tensor(const ggml_tensor* t) {
    if (!t || !t->data) return false;
    auto* buffer = t->buffer;
    if (!buffer && t->view_src) buffer = t->view_src->buffer;
    return buffer && ggml_backend_buffer_is_host(buffer);
}

// Keep the original eight-entry boundaries, including the boundary between the
// two waves, so disk requests keep the prior demand order and batch sizes.
void acquire_wave(Runtime& r, ExpertWave& w, size_t begin, size_t end) {
    for (size_t i = begin; i < end;) {
        const size_t next = std::min(end, i + (8 - i % 8));
        const std::vector<int> ids(w.ordered.begin()+i, w.ordered.begin()+next);
        auto leases = r.cache.acquire_batch(w.layer, ids);
        if (leases.size() != ids.size()) throw std::runtime_error("Incomplete ready-first lease set");
        for (size_t j=0; j<leases.size(); ++j) {
            w.by_id[ids[j]] = leases[j].slot();
            r.step_leases.emplace_back(std::move(leases[j]));
        }
        i = next;
    }
}

void fill_wave_slots(const ExpertWave& w, size_t group, ggml_tensor* dst) {
    if (ggml_nelements(dst) != w.n*8 || dst->type != GGML_TYPE_I32 || !wave_host_tensor(dst))
        throw std::runtime_error("Invalid ready-first wave slot destination");
    auto* out = static_cast<int32_t*>(dst->data);
    for (size_t j=0; j<w.route_ids.size(); ++j) {
        const int id = w.route_ids[j];
        const size_t owner = w.missing ? w.missing->by_id[id] : (w.early[id] ? 0 : missing_group_count);
        // Other groups can still be loading. Read only slots published for this group.
        if (owner == group && w.by_id[id] < 0)
            throw std::runtime_error("Ready-first expert has no completed lease");
        out[j] = owner == group ? w.by_id[id] : -1;
    }
}

void prepare_missing_groups(ExpertWave& w) {
    w.missing = std::make_unique<MissingGroups>();
    const size_t count = w.ordered.size();
    const size_t first_boundary = (w.ready / 8 + 1) * 8;
    size_t begin = w.ready;
    for (size_t group = 1; group < missing_group_count; ++group) {
        const size_t available = first_boundary < count ? (count - 1 - first_boundary) / 8 + 1 : 0;
        const size_t lower = (begin / 8 + 1) * 8;
        size_t end = count;
        if (lower < count) {
            if (available < missing_group_count - 1) {
                end = lower;
            } else {
                // Round cumulative quartiles to existing I/O boundaries, with
                // space left for every subsequent group.
                const size_t upper = (count - 1) / 8 * 8 - 8 * (missing_group_count - 1 - group);
                const size_t target = w.ready + (count - w.ready) * group / missing_group_count;
                end = std::clamp((target + 4) / 8 * 8, lower, upper);
            }
        }
        w.missing->early[group - 1].end = end;
        for (size_t i = begin; i < end; ++i) w.missing->by_id[w.ordered[i]] = group;
        begin = end;
    }
    for (size_t i = begin; i < count; ++i) w.missing->by_id[w.ordered[i]] = missing_group_count;
}

void finish_wave_reads(Runtime& r, ExpertWave& w) {
    const auto start = WaveClock::now();
    size_t begin = w.ready;
    if (w.missing) {
        for (auto& group : w.missing->early) {
            try {
                acquire_wave(r, w, begin, group.end);
            } catch (...) {
                group.published.set_exception(std::current_exception());
                throw;
            }
            begin = group.end;
            group.published.set_value();
        }
    }
    acquire_wave(r, w, begin, w.ordered.size());
    if (r.cache.prefill_retention_active()) {
        std::stable_sort(w.plan.unique.begin(), w.plan.unique.end(),
                         [&](int a, int b){ return w.plan.count[a] > w.plan.count[b]; });
        r.cache.retain_prefill_layer(w.layer, w.plan.unique);
    }
    r.stats.load_ms += wave_ms(start);
    if (!w.next_ids.empty()) {
        const unsigned k = r.les_k;
        const auto* pp = w.next_ids.data();
        for (int t=0; t<w.n; ++t) {
            auto& next = r.batch_predictions[w.layer+1][t];
            next.count = k;
            std::copy_n(pp + t*k, k, next.ids.begin());
            les_validate(next.ids.data(), k);
            for (unsigned j=0; j<k; ++j) {
                if (!r.cache.contains(w.layer+1, next.ids[j])) next.missing_mask |= 1u << j;
            }
        }
        if (r.stats.prefetch_budget) {
            auto ranked = edge_v12::rank_predictions(pp, w.n, k, [&](int e){return r.cache.contains(w.layer+1,e);});
            if (!ranked.empty()) r.cache.prefetch_async(w.layer+1, ranked);
        }
    }
    r.stats.v12_routes += w.n*8;
    r.stats.v12_unique += w.plan.unique.size();
    r.stats.v12_peak_pins = std::max(r.stats.v12_peak_pins, uint64_t(r.step_leases.size()));
    r.seen[w.layer] = true;
    ++r.stats.calls;
}

void start_wave(Runtime& r, int layer, int n, const int32_t* ids, edge_v12::Plan plan,
                ggml_tensor* dst, WaveClock::time_point prepare_start) {
    if (r.wave) throw std::logic_error("Previous wave not joined");
    r.wave = std::make_unique<ExpertWave>();
    auto& w = *r.wave;
    w.layer = layer;
    w.n = n;
    w.route_ids.assign(ids, ids+n*8);
    w.plan = std::move(plan);
    w.ordered = w.plan.unique;
    w.by_id.fill(-1);
    for (int id: w.ordered) w.early[id] = r.cache.contains(layer, id);
    auto boundary = std::stable_partition(w.ordered.begin(), w.ordered.end(), [&](int e){return w.early[e];});
    w.ready = size_t(boundary - w.ordered.begin());
    if (std::strstr(dst->name, "edge_rf_ready_lookup_first-"))
        prepare_missing_groups(w);
    if (r.les_k && layer+1 < NUM_LAYERS) {
        const auto* pred = dst->src[1];
        const int k = int(r.les_k);
        if (!wave_host_tensor(pred) || pred->type!=GGML_TYPE_I32 || pred->ne[0]!=k ||
            pred->ne[1]!=n || ggml_nelements(pred)!=n*k || !ggml_is_contiguous(pred))
            throw std::runtime_error("Invalid ready-first prediction tensor");
        const auto* pp = static_cast<const int32_t*>(pred->data);
        w.next_ids.assign(pp, pp+n*k);
    }
    acquire_wave(r, w, 0, w.ready);
    fill_wave_slots(w, 0, dst);
    r.stats.load_ms += wave_ms(prepare_start);
    ++r.wave_layers;
    r.wave_hits += w.ready;
    r.wave_misses += w.ordered.size() - w.ready;
    if (r.wave_mode == WaveMode::serial || w.ready == w.ordered.size()) {
        finish_wave_reads(r, w);
    } else {
        w.done = std::async(std::launch::async, [&r, &w] {
            std::lock_guard<std::mutex> guard(r.lock);
            finish_wave_reads(r, w);
        });
    }
}

template<size_t Group>
void intermediate_missing_wave_lookup(ggml_tensor* dst, int ith, int, void* opaque) {
    if (ith != 0) return;
    auto& ls = *static_cast<LayerState*>(opaque);
    auto& r = *ls.runtime;
    const auto start = WaveClock::now();
    try {
        // The CPU graph owns r.wave until its final callback. The worker holds
        // r.lock while reading the suffix, so use only the prefix future here.
        if (!r.wave || r.wave->layer != ls.layer || !r.wave->missing ||
            !wave_host_tensor(dst->src[0]) || ggml_nelements(dst->src[0]) != 1)
            throw std::logic_error("Invalid first missing wave dependency");
        auto& w = *r.wave;
        w.missing->early[Group - 1].available.get();
        r.wave_join_ms += wave_ms(start);
        fill_wave_slots(w, Group, dst);
    } catch (const std::exception& ex) {
        std::fprintf(stderr, "[EdgeMoE missing group %zu] layer %d: %s\n", Group, ls.layer, ex.what());
        std::abort();
    } catch (...) { std::abort(); }
}

void finish_wave_lookup(ggml_tensor* dst, int ith, int, void* opaque) {
    if (ith != 0) return;
    auto& ls = *static_cast<LayerState*>(opaque);
    auto& r = *ls.runtime;
    const auto start = WaveClock::now();
    try {
        std::unique_lock<std::mutex> lock(r.lock);
        if (!r.step_open || !r.wave || r.wave->layer!=ls.layer)
            throw std::logic_error("Invalid ready-first graph ordering");
        auto& w = *r.wave;
        // Scheduler resolves this single-F32 GPU view before entering the CPU op.
        if (!wave_host_tensor(dst->src[0]) || ggml_nelements(dst->src[0]) != 1)
            throw std::runtime_error("Missing ready-wave completion dependency");
        if (w.done.valid()) {
            lock.unlock();
            w.done.get();
            lock.lock();
        }
        if (!r.seen[ls.layer]) throw std::runtime_error("Demand worker did not finish");
        r.wave_join_ms += wave_ms(start);
        fill_wave_slots(w, missing_group_count, dst);
        r.wave.reset();
    } catch (const std::exception& ex) {
        std::fprintf(stderr, "[EdgeMoE ready-first] layer %d: %s\n", ls.layer, ex.what());
        std::abort();
    } catch (...) { std::abort(); }
}

#include "v12-lookup.inc"
}
void bridge_start(const char * path, size_t bytes) {
    if (runtime) throw std::runtime_error("EdgeMoE: runtime already started");
    if (!path || !*path) throw std::invalid_argument("Missing model path");
    const char * mode = std::getenv("EDGE_MOE_V4");
    const bool lookup = mode && std::strcmp(mode, "1") == 0;
    if (!lookup && parse_expert_qd(std::getenv("EDGE_MOE_QD")))
        throw std::invalid_argument("V7 requires EDGE_MOE_V4=1");
    const auto k=parse_les_k(std::getenv("EDGE_MOE_LES_K"));
    if(k && (!lookup || !parse_expert_qd(std::getenv("EDGE_MOE_QD"))))
        throw std::invalid_argument("LES requires V4 and V7 QD>0");
    if (lookup && bytes < size_t(NUM_LAYERS * 8) * EXPERT_BYTES)
        throw std::invalid_argument("V4 needs >=540 MiB cache (320 slots)");
    runtime = std::make_unique<Runtime>(path, bytes, lookup);
}
void bridge_stop() noexcept { runtime.reset(); }
void bridge_set_phase(BridgePhase phase) {
    if (!runtime || (!runtime->phase_budget_configured && !runtime->retain_prefill)) return;
    std::lock_guard<std::mutex> guard(runtime->lock);
    if (runtime->step_open || !runtime->step_leases.empty() || runtime->stats.failed)
        throw std::logic_error("Phase transition requires a successfully finished, synchronized step");
    const bool prefill = phase == BridgePhase::prefill;
    const unsigned budget = prefill ? runtime->prefill_budget : runtime->decode_budget;
    if (runtime->phase_budget_configured) runtime->cache.set_prefetch_limit(budget);
    if (runtime->retain_prefill) {
        if (prefill) runtime->cache.enter_prefill_retention();
        else runtime->cache.leave_prefill_retention();
    }
    std::fprintf(stderr, "[EdgeMoE phase] phase=%s prefetch_budget=%u capacity_budget=%u retain=%u\n",
                 prefill ? "prefill" : "decode", budget, runtime->stats.prefetch_budget,
                 unsigned(runtime->cache.prefill_retention_active()));
}
bool bridge_active() noexcept { return bool(runtime); }
bool first_stream_graph(int64_t nt) noexcept {
    return runtime && nt == 128 && runtime->wave_mode == WaveMode::parallel &&
           nt >= runtime->wave_min && runtime->stats.calls == 0;
}
bool bridge_lookup_active() noexcept { return runtime && runtime->lookup_mode; }
unsigned bridge_les_k() noexcept { return runtime ? runtime->les_k : 0; }
void bridge_begin_step() {
    if (!bridge_lookup_active()) return;
    std::lock_guard<std::mutex> guard(runtime->lock);
    if (runtime->step_open || !runtime->step_leases.empty() || runtime->stats.failed)
        throw std::runtime_error("V4 previous step not finished or runtime failed");
    runtime->seen.fill(false);
    runtime->predictions.fill(LesPrediction{});
    runtime->les_pairs_step=0;
    runtime->step_tokens=0;
    runtime->v12_next_layer=0;
    runtime->batch_predictions={};
    if (runtime->wave) throw std::logic_error("Previous ready-first wave still active");
    runtime->wave_layers = runtime->wave_hits = runtime->wave_misses = 0;
    runtime->wave_join_ms = 0;
    runtime->step_open = true;
}
void bridge_finish_step() {
    if (!bridge_lookup_active()) return;
    std::lock_guard<std::mutex> guard(runtime->lock);
    if (!runtime->step_open) throw std::runtime_error("V4 no open step");
    // Main llama context must already be synchronized, not the V2 private backend.
    if(runtime->les_k && runtime->les_pairs_step!=unsigned(runtime->step_tokens*(NUM_LAYERS-1)))
        throw std::runtime_error("LES expected 39 evaluated next-layer predictions");
    if (runtime->wave) throw std::logic_error("Unjoined ready-first wave at step completion");
    if (runtime->wave_layers) {
        std::fprintf(stderr, "[EdgeMoE ready-first] n=%d layers=%llu ready=%llu missing=%llu join_ms=%.3f mode=%s\n",
                     runtime->step_tokens, (unsigned long long) runtime->wave_layers,
                     (unsigned long long) runtime->wave_hits, (unsigned long long) runtime->wave_misses,
                     runtime->wave_join_ms, runtime->wave_mode == WaveMode::serial ? "serial" : "parallel");
    }
    runtime->cache.finish_prefetch_step();
    runtime->step_leases.clear();
    runtime->step_open = false;
}
BridgeStats bridge_stats() {
    if (!runtime) throw std::runtime_error("EdgeMoE: runtime not started");
    std::lock_guard<std::mutex> guard(runtime->lock);
    auto s = runtime->stats;
    auto c = runtime->cache.stats();
    const auto & startup = runtime->preload.pool;
    s.hits = c.hits - startup.hits;
    s.misses = c.misses - startup.misses;
    s.evictions = c.evictions - startup.evictions;
    s.bytes_read = c.bytes_read - startup.bytes_read;
    s.prefetch=runtime->cache.prefetch_stats();
    s.io=runtime->cache.io_profile() - runtime->preload.io;
    return s;
}
ggml_tensor * build_routed_node(ggml_context * ctx, ggml_tensor * x, ggml_tensor * ids, int layer) {
    if (!runtime || layer<0 || layer>=NUM_LAYERS || !x || !ids ||
        x->type!=GGML_TYPE_F32 || ids->type!=GGML_TYPE_I32 ||
        x->ne[0]!=2048 || x->ne[2]!=1 || x->ne[3]!=1 ||
        ids->ne[0]!=8 || ids->ne[1]!=x->ne[1] || ids->ne[2]!=1 || ids->ne[3]!=1) {
        throw std::runtime_error("EdgeMoE: unsupported graph or runtime not initialized");
    }
    ggml_tensor * args[] = {ggml_cont(ctx,x), ggml_cont(ctx,ids)};
    return ggml_custom_4d(ctx, GGML_TYPE_F32, 2048, 8, x->ne[1], 1,
                          args, 2, routed_compute, 1, &runtime->layers[layer]);
}

ggml_tensor * build_routed_gpu(ggml_context * ctx, ggml_backend_sched_t sched,
                               ggml_backend_t cpu, ggml_tensor * x,
                               ggml_tensor * ids, int layer, ggml_tensor * next_logits) {
    if (!bridge_lookup_active() || !sched || !cpu || !x || !ids ||
        layer < 0 || layer >= NUM_LAYERS ||
        x->type != GGML_TYPE_F32 || x->ne[0] != 2048 ||
        x->ne[1] < 1 || x->ne[1] > runtime->v12_batch || x->ne[2] != 1 || x->ne[3] != 1 ||
        ids->type != GGML_TYPE_I32 || ids->ne[0] != 8 ||
        ids->ne[1] != x->ne[1] || ids->ne[2] != 1 || ids->ne[3] != 1) {
        throw std::runtime_error("V4 supports only Qwen35MoE batch=ubatch=1, F32 hidden and I32 top8 IDs");
    }
    const int64_t nt=x->ne[1];
    auto * gate = runtime->cache.gate();
    auto * up   = runtime->cache.up();
    auto * down = runtime->cache.down();
    auto buft = ggml_backend_buffer_get_type(gate->buffer);
    ggml_backend_t gpu = nullptr;
    for (int i = 0; i < ggml_backend_sched_get_n_backends(sched); ++i) {
        auto b = ggml_backend_sched_get_backend(sched, i);
        // Use the main scheduler's CUDA backend, not a second CUDA stream/context.
        if (b != cpu && ggml_backend_get_default_buffer_type(b) == buft) {
            gpu = b; break;
        }
    }
    if (!gpu) throw std::runtime_error("V4 main CUDA backend for expert pool not found");
    if(nt>1){
        if(runtime->v12_gpu && runtime->v12_gpu!=gpu)throw std::runtime_error("V12 GPU changed");
        runtime->v12_gpu=gpu;
    }
    const bool split_waves = runtime->wave_mode != WaveMode::off && nt >= runtime->wave_min;
    const bool stream_first = first_stream_graph(nt);
    auto on_gpu = [&](ggml_tensor * t, const char * tag) {
        char name[64]; std::snprintf(name, sizeof(name),
                std::strncmp(tag,"rf_",3)==0 ? "edge_%s-%d" : "edge_v4_%s-%d", tag, layer);
        ggml_set_name(t, name);
        if (!ggml_backend_supports_op(gpu, t)) {
            std::fprintf(stderr, "[EdgeMoE V4] CUDA unsupported op: %s\n", name);
            std::abort();
        }
        ggml_backend_sched_set_tensor_backend(sched, t, gpu);
        return t;
    };
    // Both real and predicted IDs are graph dependencies of the CPU lookup.
    // Hidden/logits remain on the main CUDA backend. No extra standalone graph.
    auto * ids_cont = on_gpu(ggml_cont(ctx, ids), "router_ids");
    const unsigned k=runtime->les_k;
    const bool expect_pred=k && layer+1<NUM_LAYERS;
    if(expect_pred != bool(next_logits)) throw std::runtime_error("LES prediction graph missing/unexpected");
    ggml_tensor * pred_ids=nullptr;
    if(next_logits) {
        if(next_logits->ne[0]!=NUM_EXPERTS || ggml_nelements(next_logits)!=NUM_EXPERTS*nt)
            throw std::runtime_error("LES invalid next router shape");
        on_gpu(next_logits,"les_next_logits");
        // argsort_top_k can return a view; pin its producer as well as the contiguous output.
        auto * top=ggml_argsort_top_k(ctx,next_logits,k);
        if(top->view_src) on_gpu(top->view_src,"les_sort");
        else on_gpu(top,"les_sort");
        pred_ids=on_gpu(ggml_cont(ctx,top),"les_next_ids");
    }
    ggml_tensor * args[] = {ids_cont,pred_ids};
    auto * slots = ggml_custom_4d(ctx, GGML_TYPE_I32, 8, nt, 1, 1,
                                 args, pred_ids?2:1, nt==1?edge_v4_lookup:edge_v12_lookup, 1, &runtime->layers[layer]);
    char name[64]; std::snprintf(name, sizeof(name), stream_first ? "edge_rf_ready_lookup_first-%d" : split_waves ? "edge_rf_ready_lookup-%d" : "edge_v4_lookup-%d", layer);
    ggml_set_name(slots, name);
    ggml_backend_sched_set_tensor_backend(sched, slots, cpu);
    // Main graph owns the activation buffers. Weight tensors are preallocated in V2 cache.
    auto * xc = ggml_is_contiguous(x) ? x : on_gpu(ggml_cont(ctx, x), "hidden_cont");
    auto * x3 = ggml_reshape_3d(ctx, xc, 2048, 1, nt);
    if (split_waves) {
        auto project = [&](ggml_tensor* active, const char* prefix, ggml_tensor* previous) {
            auto mark = [&](ggml_tensor* value, const char* stage) {
                char tag[48];
                std::snprintf(tag, sizeof(tag), "%s_%s", prefix, stage);
                return on_gpu(value, tag);
            };
            auto* g = mark(ggml_mul_mat_id(ctx, gate, x3, active), "gate_sparse");
            auto* u = mark(ggml_mul_mat_id(ctx, up, x3, active), "up_sparse");
            auto* a = ggml_silu(ctx, g);
            a->src[1] = active;
            mark(a, "silu_sparse");
            auto* z = ggml_mul(ctx, a, u);
            z->src[2] = active;
            mark(z, "z_sparse");
            if (!previous) {
                return mark(ggml_mul_mat_id(ctx, down, z, active), "down_sparse");
            }
            // Give every wave an ordered graph node, backed by the same result
            // allocation. Only the positions selected by active are written.
            auto* dst = ggml_view_tensor(ctx, previous);
            dst->op = GGML_OP_MUL_MAT_ID;
            dst->src[0] = down;
            dst->src[1] = z;
            dst->src[2] = active;
            dst->src[3] = previous;
            return mark(dst, "down_sparse");
        };
        const ggml_custom_op_t group_callbacks[] = {
            intermediate_missing_wave_lookup<1>,
            intermediate_missing_wave_lookup<2>,
            intermediate_missing_wave_lookup<3>,
            finish_wave_lookup,
        };
        static_assert(sizeof(group_callbacks) / sizeof(group_callbacks[0]) == missing_group_count);
        auto join_missing = [&](ggml_tensor* completed, size_t group) {
            // Cross to CPU with one value as a dependency on the previous projection.
            auto* dep = on_gpu(ggml_view_1d(ctx, completed, 1, 0), "rf_ready_finished");
            ggml_tensor* args[] = {dep};
            auto* result = ggml_custom_4d(ctx, GGML_TYPE_I32, 8, nt, 1, 1, args, 1,
                                         group_callbacks[group - 1], 1, &runtime->layers[layer]);
            char wait_name[64];
            if (group == missing_group_count)
                std::snprintf(wait_name, sizeof(wait_name), "edge_rf_miss_lookup-%d", layer);
            else
                std::snprintf(wait_name, sizeof(wait_name), "edge_rf_miss_lookup_part%zu-%d", group, layer);
            ggml_set_name(result, wait_name);
            ggml_backend_sched_set_tensor_backend(sched, result, cpu);
            return result;
        };
        auto* prior = project(slots, "rf_ready", nullptr);
        if (stream_first) {
            for (size_t group = 1; group < missing_group_count; ++group) {
                char tag[24];
                std::snprintf(tag, sizeof(tag), "rf_miss_part%zu", group);
                auto* group_slots = join_missing(prior, group);
                prior = project(group_slots, tag, prior);
            }
        }
        auto* miss_slots = join_missing(prior, missing_group_count);
        return project(miss_slots, "rf_miss", prior);
    }
    auto * g = on_gpu(ggml_mul_mat_id(ctx, gate, x3, slots), "gate");
    auto * u = on_gpu(ggml_mul_mat_id(ctx, up, x3, slots), "up");
    auto * a = on_gpu(ggml_silu(ctx, g), "silu");
    auto * z = on_gpu(ggml_mul(ctx, a, u), "swiglu");
    return on_gpu(ggml_mul_mat_id(ctx, down, z, slots), "down");
}
}
