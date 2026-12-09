// Batched V12 lookup. Release previous-layer leases only after main GPU synchronization.
void edge_v12_lookup(ggml_tensor * dst, int ith, int /*nth*/, void * opaque) {
    if(ith!=0)return;
    auto& ls=*static_cast<LayerState*>(opaque); auto& r=*ls.runtime;
    std::lock_guard<std::mutex> guard(r.lock);
    auto host=[](const ggml_tensor* t){if(!t||!t->data)return false;auto* b=t->buffer;if(!b&&t->view_src)b=t->view_src->buffer;return b&&ggml_backend_buffer_is_host(b);};
    try {
        const auto* ids=dst->src[0];
        const int n=ids?int(ids->ne[1]):0;
        if(!r.lookup_mode||!r.step_open||r.stats.failed||r.seen[ls.layer]||n<2||n>r.v12_batch||
           !host(ids)||!host(dst)||ids->type!=GGML_TYPE_I32||dst->type!=GGML_TYPE_I32||
           ids->ne[0]!=8||ggml_nelements(ids)!=8*n||dst->ne[0]!=8||dst->ne[1]!=n||ggml_nelements(dst)!=8*n||
           !ggml_is_contiguous(ids)||!ggml_is_contiguous(dst))throw std::runtime_error("V12 invalid lookup shape/state");
        if(r.step_tokens && r.step_tokens!=n)throw std::runtime_error("V12 multiple microbatches in one step");
        r.step_tokens=n;
        // The next-layer router depends on the prior layer FFN. Explicitly fence
        // the main GPU before making old slots evictable; preserve single-token V11.1.
        if(!r.v12_gpu || ls.layer!=r.v12_next_layer)throw std::runtime_error("V12 GPU/layer order mismatch");
        if(ls.layer>0){
            auto fence=std::chrono::steady_clock::now();
            ggml_backend_synchronize(r.v12_gpu);
            r.stats.v12_fence_ms+=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-fence).count();
            r.step_leases.clear();
        }
        ++r.v12_next_layer;
        auto start=std::chrono::steady_clock::now();
        const auto* ip=static_cast<const int32_t*>(ids->data);
        auto plan=edge_v12::plan(ip,n);
        static const bool calibrate_first_batch = [] {
            const char * value = std::getenv("EDGE_MOE_CALIBRATE_FIRST_BATCH");
            return value && std::strcmp(value, "1") == 0;
        }();
        if (calibrate_first_batch && r.stats.calls < NUM_LAYERS) {
            // Reuse actual top-8 counts before the ready-first path moves the plan.
            std::ostringstream counts;
            for (unsigned count : plan.count) {
                counts << ' ' << count;
            }
            std::fprintf(stderr, "[EdgeMoE first-batch counts] %d %d%s\n", ls.layer, n, counts.str().c_str());
        }
        const bool retain=r.cache.prefill_retention_active();
        if(retain) r.cache.release_prefill_layer(ls.layer);
        r.cache.poll_prefetch();
        if(r.les_k && ls.layer>0) for(int t=0;t<n;++t){
            std::array<int32_t,8> actual{};std::copy_n(ip+t*8,8,actual.begin());
            const auto& pred=r.batch_predictions[ls.layer][t];
            if(pred.count!=r.les_k)throw std::runtime_error("V12 missing LES prediction");
            unsigned mask=0;for(unsigned j=0;j<8;++j)if(!r.cache.contains(ls.layer,actual[j]))mask|=1u<<j;
            les_observe(r.stats.les,pred,actual,mask);++r.les_pairs_step;
        }
        // Acquire all ready hits first, then misses. Existing <=8 READV batch API
        // is reused in chunks; earlier chunks remain pinned, preventing eviction.
        if (r.wave_mode != WaveMode::off && n>=r.wave_min) {
            start_wave(r, ls.layer, n, ip, std::move(plan), dst, start);
            return;
        }
        auto order=plan.unique;
        std::stable_partition(order.begin(),order.end(),[&](int e){return r.cache.contains(ls.layer,e);});
        std::array<int32_t,256> by_id;by_id.fill(-1);
        for(size_t i=0;i<order.size();i+=8){
            const size_t end=std::min(order.size(),i+8);
            const std::vector<int> chunk(order.begin()+i,order.begin()+end);
            auto leases=r.cache.acquire_batch(ls.layer,chunk);
            if(leases.size()!=chunk.size())throw std::runtime_error("V12 missing cache lease");
            for(size_t j=0;j<chunk.size();++j){by_id[chunk[j]]=leases[j].slot();r.step_leases.emplace_back(std::move(leases[j]));}
        }
        auto* op=static_cast<int32_t*>(dst->data);
        for(int j=0;j<n*8;++j){op[j]=by_id[ip[j]];if(op[j]<0)throw std::runtime_error("V12 unfilled slot");}
        if(retain) {
            // Equal counts keep the router's first-appearance order. Mark the
            // already leased demand slots in place; the GPU fence owns the leases.
            std::stable_sort(plan.unique.begin(),plan.unique.end(),[&](int a,int b){
                return plan.count[a]>plan.count[b];
            });
            r.cache.retain_prefill_layer(ls.layer,plan.unique);
        }
        r.stats.load_ms+=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-start).count();
        if(r.les_k && ls.layer+1<NUM_LAYERS){
            const auto* pred=dst->src[1]; const unsigned k=r.les_k;
            if(!host(pred)||pred->type!=GGML_TYPE_I32||pred->ne[0]!=k||pred->ne[1]!=n||ggml_nelements(pred)!=k*n||!ggml_is_contiguous(pred))throw std::runtime_error("V12 invalid LES tensor");
            const auto* pp=static_cast<const int32_t*>(pred->data);
            for(int t=0;t<n;++t){auto& next=r.batch_predictions[ls.layer+1][t];next.count=k;std::copy_n(pp+t*k,k,next.ids.begin());les_validate(next.ids.data(),k);
                for(unsigned j=0;j<k;++j)if(!r.cache.contains(ls.layer+1,next.ids[j]))next.missing_mask|=1u<<j;}
            if(r.stats.prefetch_budget){auto ranked=edge_v12::rank_predictions(pp,n,k,[&](int e){return r.cache.contains(ls.layer+1,e);});if(!ranked.empty())r.cache.prefetch_async(ls.layer+1,ranked);}
        }
        r.stats.v12_routes+=n*8;r.stats.v12_unique+=plan.unique.size();
        r.stats.v12_peak_pins=std::max(r.stats.v12_peak_pins,uint64_t(r.step_leases.size()));
        r.seen[ls.layer]=true;++r.stats.calls;
    }catch(const std::exception& e){r.stats.failed=true;std::fprintf(stderr,"[EdgeMoE V12] layer %d: %s\n",ls.layer,e.what());std::abort();}
    catch(...){r.stats.failed=true;std::abort();}
}
