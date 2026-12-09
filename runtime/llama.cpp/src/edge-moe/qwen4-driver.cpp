#include "edge-moe-bridge.h"
#include "v12-plan.h"
#include "ggml-backend.h"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <iomanip>
#include <fstream>
#include <iostream>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

using namespace edge_moe;
using Clock = std::chrono::steady_clock;
static double ms(Clock::time_point t) {
    return std::chrono::duration<double,std::milli>(Clock::now()-t).count();
}
struct RuntimeGuard { ~RuntimeGuard() { bridge_stop(); } };
static std::string piece(const llama_vocab * v, llama_token t) {
    std::vector<char> b(256);
    int n=llama_token_to_piece(v,t,b.data(),int(b.size()),0,false);
    if(n<0) { b.resize(-n); n=llama_token_to_piece(v,t,b.data(),int(b.size()),0,false); }
    if(n<0) throw std::runtime_error("token_to_piece failed");
    return std::string(b.data(),n);
}
static void print_les(const char* phase, const LesCounters& s) {
    auto pct=[](uint64_t a,uint64_t b){return b?100.0*a/b:0.0;};
    std::cout << "[LES " << phase << "] pairs=" << s.pairs
              << " predicted=" << s.predicted << " actual=" << s.actual << " correct=" << s.correct
              << " precision_pct=" << pct(s.correct,s.predicted)
              << " recall_pct=" << pct(s.correct,s.actual)
              << " filtered_candidates=" << s.candidates
              << " candidate_correct=" << s.candidate_correct << " candidate_wrong=" << s.candidate_wrong
              << " candidate_precision_pct=" << pct(s.candidate_correct,s.candidates)
              << " target_misses=" << s.target_misses << " useful=" << s.useful
              << " miss_coverage_pct=" << pct(s.useful,s.target_misses)
              << " resident_then_evicted=" << s.resident_evicted
              << " wrong_candidate_MiB=" << s.candidate_wrong*1.6875 << '\n';
}
static void print_prefetch(const char* phase, const PrefetchStats& s) {
    const auto demand=s.ready_hits+s.late_hits+s.reused_later;
    std::cout << "[PREFETCH " << phase << "] candidates=" << s.candidates << " submitted=" << s.submitted
              << " completed=" << s.completed << " failed=" << s.failed
              << " ready_hits=" << s.ready_hits << " late_hits=" << s.late_hits
              << " reused_later=" << s.reused_later << " unused_evictions=" << s.unused_evictions
              << " skipped_busy=" << s.skipped_busy << " skipped_budget=" << s.skipped_budget
              << " skipped_capacity=" << s.skipped_capacity << " prefetch_evictions=" << s.evictions
              << " prefetch_MiB=" << s.completed*1.6875 << " demand_uses=" << demand
              << " promotions=" << s.promotions << " promotion_evictions=" << s.promotion_evictions
              << " prefetch_demand_evictions=" << s.prefetch_demand_evictions
              << " submit_ms=" << s.submit_ms << " wait_ms=" << s.wait_ms << " drain_ms=" << s.drain_ms << '\n';
}
static void print_io(const char* phase,const IOProfile& p,double sync_ms) {
    std::cout << "[IOPROFILE " << phase << "]"
        << " demand_prepare_ms=" << p.demand.prepare_us/1000
        << " demand_submit_ms=" << p.demand.submit_us/1000
        << " demand_wait_ms=" << p.demand.wait_us/1000
        << " demand_requests=" << p.demand.requests << " demand_slow_waits=" << p.demand.slow_waits
        << " prefetch_prepare_ms=" << p.prefetch.prepare_us/1000
        << " prefetch_submit_ms=" << p.prefetch.submit_us/1000
        << " prefetch_ring_wait_ms=" << p.prefetch.wait_us/1000
        << " worker_queue_ms=" << p.prefetch.queue_us/1000
        << " prefetch_requests=" << p.prefetch.requests << " prefetch_slow_waits=" << p.prefetch.slow_waits
        << " cache_filter_ms=" << p.filter_us/1000 << " slot_reserve_ms=" << p.reserve_us/1000
        << " caller_enqueue_ms=" << p.enqueue_us/1000 << " poll_ms=" << p.poll_us/1000
        << " final_gpu_sync_ms=" << sync_ms << '\n';
}
int main(int argc,char **argv) {
    if(argc<2 || argc>4) {
        std::cerr<<"Usage: "<<argv[0]<<" model.gguf [cache_MiB=256] [new_tokens=8] < prompt-on-stdin\n";
        return 1;
    }
    setenv("EDGE_MOE","1",1);
    // Default this test to V4; EDGE_MOE_V4=0 retains the exact V3 path.
    if (!std::getenv("EDGE_MOE_V4")) setenv("EDGE_MOE_V4","1",1);
    ggml_backend_load_all();
    llama_backend_init();
    int rc=0;
    try {
        const auto mib=argc>2?std::stoull(argv[2]):256;
        const int n_gen=argc>3?std::stoi(argv[3]):8;
        std::string prompt;
        if(mib<14 || mib>8192 || n_gen<1 || n_gen>128)
            throw std::invalid_argument("Use cache 14..8192 MiB, new_tokens 1..128, nonempty prompt");
        auto mp=llama_model_default_params();
        mp.n_gpu_layers=99;
        mp.load_mode=LLAMA_LOAD_MODE_NONE;
        // Orin shares system RAM. Map the PLE table from SSD even on a backend
        // where AUTO disables mmap; only the selected embedding rows are used.
        mp.lazy_mode=LLAMA_LAZY_MODE_ON;
        mp.load_mtp=false;
        mp.check_tensors=false;
        std::unique_ptr<llama_model,decltype(&llama_model_free)> model(
            llama_model_load_from_file(argv[1],mp),llama_model_free);
        if(!model) throw std::runtime_error("model load failed");
        bridge_start(argv[1],size_t(mib)*1024*1024);
        RuntimeGuard guard; // context (declared next) dies before the bridge
        auto cp=llama_context_default_params();
        const int microbatch=edge_v12::batch_size(std::getenv("EDGE_MOE_V12_BATCH"));
        const int context=4096;
        cp.n_ctx=context; cp.n_batch=microbatch; cp.n_ubatch=microbatch; cp.n_seq_max=1;
        cp.n_threads=4; cp.n_threads_batch=4;
        cp.moe_cache_size=0;
        std::unique_ptr<llama_context,decltype(&llama_free)> ctx(
            llama_init_from_model(model.get(),cp),llama_free);
        if(!ctx) throw std::runtime_error("context initialization failed");
        auto * vocab=llama_model_get_vocab(model.get());
        std::vector<llama_token> replay;
        if (const char * path = std::getenv("EDGE_MOE_TEACHER_IDS")) {
            std::ifstream file(path);
            if (!file) throw std::runtime_error("cannot open teacher token IDs");
            replay.resize(n_gen);
            for (auto & token : replay) {
                if (!(file >> token) || token < 0 || token >= llama_vocab_n_tokens(vocab))
                    throw std::runtime_error("missing or invalid teacher token ID");
            }
        }
        std::ofstream logits_dump;
        if (const char * path = std::getenv("EDGE_MOE_LOGITS")) {
            logits_dump.open(path, std::ios::binary | std::ios::trunc);
            if (!logits_dump) throw std::runtime_error("cannot open logits dump");
        }
        std::cout << "Mode=" << (bridge_lookup_active()?"V4 native CUDA FFN":"V3 CPU bridge") << '\n';
        std::cout.flush();
        if (!std::getline(std::cin, prompt) || prompt.empty()) throw std::runtime_error("expected one nonempty prompt line on stdin");
        const int nt=llama_tokenize(vocab,prompt.data(),int(prompt.size()),nullptr,0,true,false);
        if(nt>=0) throw std::runtime_error("cannot size prompt tokens");
        std::vector<llama_token> toks(-nt);
        const int got=llama_tokenize(vocab,prompt.data(),int(prompt.size()),toks.data(),int(toks.size()),true,false);
        if(got<=0 || got+n_gen>context) throw std::runtime_error("invalid prompt size");
        toks.resize(got);
        double sync_total=0;
        auto decode_batch=[&](llama_token* tokens,int count) {
            if(count<1||count>microbatch)throw std::runtime_error("V12 invalid driver batch");
            const llama_token token=tokens[count-1];
            const auto before=bridge_stats();
            auto t=Clock::now();
            auto batch=llama_batch_get_one(tokens,count);
            // Prevent last-layer output-token pruning: every routed layer sees
            // the whole chunk, even on graph builders that prune non-logit rows.
            std::vector<int8_t> all_logits(count,1);
            batch.logits=all_logits.data();
            bridge_begin_step();
            const int status=llama_decode(ctx.get(),batch);
            auto sync_start=Clock::now();
            llama_synchronize(ctx.get());
            sync_total+=ms(sync_start);
            bridge_finish_step();
            const double elapsed=ms(t);
            const auto after=bridge_stats();
            if(status!=0 || after.failed || after.calls-before.calls!=40 ||
               (after.hits-before.hits)+(after.misses-before.misses)!=after.v12_unique-before.v12_unique ||
               after.v12_routes-before.v12_routes!=uint64_t(320*count))
                throw std::runtime_error("decode failed or expected 40 layers / 320 expert requests not observed");
            const auto h=after.hits-before.hits, m=after.misses-before.misses;
            std::cout<<"[decode] token="<<token<<" batch="<<count<<" unique="<<after.v12_unique-before.v12_unique<<" layers="<<after.calls-before.calls
                     <<" hit="<<h<<" miss="<<m<<" read_MiB="<<(after.bytes_read-before.bytes_read)/1048576.0
                     <<" load_ms="<<after.load_ms-before.load_ms;
            if (bridge_lookup_active()) std::cout << " expert_compute_ms=NA";
            else std::cout << " expert_compute_ms=" << after.compute_ms-before.compute_ms;
            std::cout<<" total_ms="<<elapsed<<'\n';
            if (logits_dump.is_open()) {
                const int32_t tok = token;
                const uint32_t n = uint32_t(llama_vocab_n_tokens(vocab));
                const float * logits = llama_get_logits_ith(ctx.get(), -1);
                if (!logits || !n) throw std::runtime_error("missing logits for dump");
                logits_dump.write(reinterpret_cast<const char *>(&tok), sizeof(tok));
                logits_dump.write(reinterpret_cast<const char *>(&n), sizeof(n));
                logits_dump.write(reinterpret_cast<const char *>(logits), size_t(n)*sizeof(float));
                if (!logits_dump) throw std::runtime_error("logits dump write failed");
            }
            return elapsed;
        };
        auto decode_one=[&](llama_token token){return decode_batch(&token,1);};
        std::cout<<std::fixed<<std::setprecision(3);
        const auto init=bridge_stats();
        std::cout<<"Pool bytes="<<init.pool_bytes<<" slots="<<init.slots<<"\n";
        double prefill=0, decode=0;
        bridge_set_phase(BridgePhase::prefill);
        for(size_t pos=0;pos<toks.size();){
            const int n=int(std::min<size_t>(microbatch,toks.size()-pos));
            prefill+=decode_batch(toks.data()+pos,n);pos+=n;
        }
        bridge_set_phase(BridgePhase::decode);
        const auto prefill_stats=bridge_stats();
        std::cout<<"[V12 prefill] batch="<<microbatch<<" routes="<<prefill_stats.v12_routes-init.v12_routes
            <<" unique="<<prefill_stats.v12_unique-init.v12_unique
            <<" demand_MiB="<<(prefill_stats.misses-init.misses)*1.6875
            <<" prefetch_MiB="<<(prefill_stats.prefetch.completed-init.prefetch.completed)*1.6875
            <<" total_MiB="<<(prefill_stats.bytes_read-init.bytes_read)/1048576.0
            <<" peak_pins="<<prefill_stats.v12_peak_pins<<" layer_fence_ms="<<prefill_stats.v12_fence_ms-init.v12_fence_ms<<'\n';
        const auto prefill_sync=sync_total;
        const auto les_prefill=prefill_stats.les;
        std::string output;
        int generated=0, decode_steps=0;
        for(int i=0;i<n_gen;++i) {
            const float * logits=llama_get_logits_ith(ctx.get(),-1);
            const int n=llama_vocab_n_tokens(vocab);
            if(!logits || n<=0 || !std::all_of(logits,logits+n,[](float x){return std::isfinite(x);}))
                throw std::runtime_error("nonfinite or missing logits");
            auto next=llama_token(std::max_element(logits,logits+n)-logits);
            if(replay.empty() && llama_vocab_is_eog(vocab,next)) break;
            const llama_token input = replay.empty() ? next : replay[i];
            output+=piece(vocab,input); ++generated;
            std::cout<<"[sample] id="<<next<<"\n";
            if (!replay.empty())
                std::cout << "[replay] step=" << i+1 << " input=" << input << " argmax=" << next << '\n';
            if(!replay.empty() || i+1<n_gen) {decode+=decode_one(input); ++decode_steps;}
        }
        if(generated==0) throw std::runtime_error("no non-EOG token generated");
        auto s=bridge_stats();
        std::cout<<"\nPrompt: "<<prompt<<(replay.empty()?"\nGenerated: ":"\nReplayed: ")<<output<<"\n";
        std::cout<<"Prefill tokens="<<got<<" ms="<<prefill<<" tok/s="<<1000*got/prefill<<"\n";
        std::cout<<"Generated tokens="<<generated<<" decode steps="<<decode_steps<<" ms="<<decode<<"\n";
        if(decode_steps && decode>0) std::cout<<"Decode tok/s="<<1000*decode_steps/decode<<"\n";
        std::cout<<"Cache hits="<<s.hits<<" misses="<<s.misses<<" evictions="<<s.evictions
                 <<" read_MiB="<<s.bytes_read/1048576.0<<"\n";
        print_io("prefill",prefill_stats.io-init.io,prefill_sync);
        print_io("decode",s.io-prefill_stats.io,sync_total-prefill_sync);
        print_io("total",s.io-init.io,sync_total);
        if(s.prefetch_budget) {
            std::cout << "[PREFETCH] LES target_misses/miss_coverage refer to observed post-prefetch state, not baseline\n";
            print_prefetch("prefill",prefill_stats.prefetch);
            print_prefetch("decode",s.prefetch-prefill_stats.prefetch);
            print_prefetch("total",s.prefetch);
            const auto dp=s.prefetch-prefill_stats.prefetch;
            const auto dm=s.misses-prefill_stats.misses;
            std::cout << "[PREFETCH decode IO] demand_MiB=" << dm*1.6875
                      << " prefetch_MiB=" << dp.completed*1.6875
                      << " total_MiB=" << (dm+dp.completed)*1.6875 << '\n';
        }
        if(s.les_k) {
            print_les("prefill",les_prefill);
            print_les("decode",s.les-les_prefill);
            print_les("total",s.les);
        }
        std::cout<<"PASS: end-to-end execution (not reference-logit validation)\n";
    } catch(const std::exception & e) {std::cerr<<"FAIL: "<<e.what()<<'\n'; rc=1;}
    llama_backend_free();
    return rc;
}
