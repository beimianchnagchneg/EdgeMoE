#include "expert-pack.h"
#include <algorithm>
#include <chrono>
#include <iomanip>
#include <iostream>
#include <memory>
#include <numeric>
#include <random>
#include <stdexcept>
#include <vector>
using namespace edge_moe;
using Clock=std::chrono::steady_clock;
int main(int argc,char** argv) {
    try {
        if(argc<4) throw std::invalid_argument("Usage: edge-moe-pack create|verify|sample MODEL PACK; edge-moe-pack bench-gguf|bench-pack|bench-direct|bench-direct-bounce MODEL PACK [count=512] [seed=42]");
        std::string mode=argv[1];
        ExpertStore source(argv[2]);
        if(mode=="create" && argc==4) {
            create_expert_pack(source,argv[3]);
            std::cout<<"PASS: created "<<PackedExpertStore::file_bytes<<" bytes; sampled verification passed\n";
        } else if((mode=="verify" || mode=="sample") && argc==4) {
            PackedExpertStore pack(argv[3],parse_pack_io(std::getenv("EDGE_MOE_IO"))); pack.verify(source,mode=="verify");
            std::cout<<"PASS: "<<(mode=="verify"?"all experts":"sampled experts")<<" byte-identical\n";
        } else if((mode=="bench-gguf" || mode=="bench-pack" || mode=="bench-direct" || mode=="bench-direct-bounce") && argc<=6) {
            int n=argc>=5?std::stoi(argv[4]):512;
            unsigned seed=argc==6?static_cast<unsigned>(std::stoul(argv[5])):42;
            if(n<=0 || uint64_t(n)>PackedExpertStore::count) throw std::invalid_argument("Invalid benchmark count");
            std::vector<int> keys(PackedExpertStore::count); std::iota(keys.begin(),keys.end(),0);
            std::mt19937 rng(seed); std::shuffle(keys.begin(),keys.end(),rng);
            std::vector<double> times; times.reserve(n);
            std::unique_ptr<PackedExpertStore> pack;
            // Don't sample source here: verification is separate from timed benchmark.
            if(mode!="bench-gguf") pack.reset(new PackedExpertStore(argv[3],mode=="bench-direct"?PackIO::Direct:mode=="bench-direct-bounce"?PackIO::DirectBounce:PackIO::Buffered));
            size_t align=pack?std::max(size_t(4096),pack->memory_alignment()):4096;
            auto a=allocate_aligned(MATRIX_BYTES,align),b=allocate_aligned(MATRIX_BYTES,align),c=allocate_aligned(MATRIX_BYTES,align);
            uint64_t checksum=0;
            for(int i=0;i<n;++i) {
                int l=keys[i]/NUM_EXPERTS,e=keys[i]%NUM_EXPERTS;
                auto t=Clock::now();
                if(pack) pack->load_split(l,e,a.get(),b.get(),c.get(),MATRIX_BYTES);
                else source.load_expert_split(l,e,a.get(),b.get(),c.get(),MATRIX_BYTES);
                times.push_back(std::chrono::duration<double,std::milli>(Clock::now()-t).count());
                checksum+=uint64_t(a.get()[0])+b.get()[0]+c.get()[0];
            }
            double total=std::accumulate(times.begin(),times.end(),0.0);
            std::sort(times.begin(),times.end());
            double p50=(times[(n-1)/2]+times[n/2])/2;
            size_t p95=(95ULL*n+99)/100-1;
            std::cout<<std::fixed<<std::setprecision(3)<<mode<<" count="<<n<<" seed="<<seed
                     <<" mean_ms="<<total/n<<" p50_ms="<<p50<<" p95_ms="<<times[p95]
                     <<" MiB/s="<<(double(n)*EXPERT_BYTES/1048576.0)/(total/1000.0)
                     <<" checksum="<<checksum<<'\n';
        } else throw std::invalid_argument("Invalid mode/arguments");
    } catch(const std::exception& e) { std::cerr<<"FAIL: "<<e.what()<<'\n'; return 1; }
    return 0;
}
