#include "expert-executor-v2.h"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <iostream>
#include <random>
#include <stdexcept>

using namespace edge_moe;
static void check(bool ok,const char* msg) { if(!ok) throw std::runtime_error(msg); }
static double error(const std::vector<float>& a,const std::vector<float>& b) {
    check(a.size()==b.size(),"Output size mismatch");
    double d2=0,b2=0;
    for(size_t i=0;i<a.size();++i) {
        check(std::isfinite(a[i])&&std::isfinite(b[i]),"Nonfinite output");
        double d=double(a[i])-b[i]; d2+=d*d; b2+=double(b[i])*b[i];
    }
    return std::sqrt(d2/(b2+1e-20));
}
static double median(std::vector<double> a) {
    std::sort(a.begin(),a.end());
    return (a[(a.size()-1)/2]+a[a.size()/2])/2;
}
int main(int argc,char** argv) {
    if(argc!=2) { std::cerr<<"Usage: "<<argv[0]<<" model.gguf\n"; return 1; }
    ggml_backend_load_all();
    try {
        std::unique_ptr<ggml_backend,decltype(&ggml_backend_free)> backend(
            ggml_backend_init_by_name("CUDA0",nullptr),ggml_backend_free);
        check(bool(backend),"CUDA0 unavailable");
        ExpertStore store(argv[1]);
        ExpertCache old_cache(store,64ULL*1024*1024);
        ExpertExecutor old_exec(old_cache,backend.get());
        std::vector<int> ids={125,32,78,201,15,99,56,240};
        auto reversed=ids; std::reverse(reversed.begin(),reversed.end());
        std::mt19937 rng(42);
        std::normal_distribution<float> dist(0,0.1f);
        std::vector<float> x(2048); for(auto& v:x) v=dist(rng);
        // Small pool forces eviction on switching layers.
        {
            ExpertCacheV2 pool(store,12*EXPERT_BYTES);
            ExpertExecutorV2 exec(pool,backend.get());
            auto compare=[&](int layer,const std::vector<int>& route) {
                auto a=old_exec.forward(layer,route,x);
                auto b=exec.forward(layer,route,x);
                double e=error(b.output,a.output);
                std::cout<<"Layer "<<layer<<" relative L2: "<<e<<" slots:";
                for(auto s:b.slot_ids) std::cout<<' '<<s;
                std::cout<<'\n'; check(e<=0.02,"V1/V2 mismatch");
            };
            compare(0,ids);
            auto before=pool.stats();
            compare(0,reversed);
            auto after=pool.stats();
            check(after.hits-before.hits==8 && after.bytes_read==before.bytes_read,"Cache hit read SSD");
            compare(1,ids);
            check(pool.stats().evictions>0,"Eviction not exercised");
            compare(0,ids);
            // Explicitly pin 12 unique entries then demand another.
            {
                std::vector<ExpertCacheV2::Lease> pinned;
                pinned.reserve(12);
                for(int i=0;i<12;++i) pinned.emplace_back(pool.acquire(2,i));
                bool blocked=false;
                try { auto extra=pool.acquire(2,12); }
                catch(const std::runtime_error&) { blocked=true; }
                check(blocked,"Pinned slots were not protected");
            }
            auto released=pool.acquire(2,12);
            std::cout<<"PASS: cross-layer mapping, cache hits, eviction and pin protection\n";
        }
        ExpertCacheV2 pool(store,256ULL*1024*1024);
        ExpertExecutorV2 exec(pool,backend.get());
        std::cout<<"Pool bytes: "<<pool.pool_bytes()<<", slots: "<<pool.capacity()<<'\n';
        for(int i=0;i<5;++i) { old_exec.forward(0,ids,x); exec.forward(0,ids,x); }
        auto bench=[&](auto& executor,const char* label) {
            std::vector<double> load,upload,compute,download,total;
            for(int i=0;i<20;++i) {
                auto t=std::chrono::steady_clock::now();
                auto r=executor.forward(0,ids,x);
                total.push_back(std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-t).count());
                load.push_back(r.load_ms); upload.push_back(r.upload_ms);
                compute.push_back(r.compute_ms); download.push_back(r.download_ms);
            }
            std::cout<<label<<" warm median ms: load="<<median(load)<<" upload="<<median(upload)
                     <<" compute="<<median(compute)<<" download="<<median(download)
                     <<" total="<<median(total)<<'\n';
        };
        bench(old_exec,"V1"); bench(exec,"V2");
        std::cout<<"All V2 tests passed\n";
    } catch(const std::exception& e) { std::cerr<<"Error: "<<e.what()<<'\n'; return 1; }
    return 0;
}
