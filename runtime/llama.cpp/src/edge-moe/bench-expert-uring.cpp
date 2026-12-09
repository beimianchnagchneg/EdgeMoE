#include "expert-pack.h"
#include <algorithm>
#include <array>
#include <chrono>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <random>
#include <stdexcept>
#include <vector>
using namespace edge_moe;
using Clock=std::chrono::steady_clock;
int main(int argc,char** argv) {
    try {
        if(argc!=6) throw std::invalid_argument("Usage: bench-expert-uring MODEL PACK QD(0..8) COUNT(multiple of 8) SEED");
        unsigned qd=parse_expert_qd(argv[3]);
        int count=std::stoi(argv[4]); unsigned seed=std::stoul(argv[5]);
        if(count<8 || count%8 || uint64_t(count)>PackedExpertStore::count) throw std::invalid_argument("Invalid count");
        ExpertStore source(argv[1]);
        PackedExpertStore pack(argv[2],PackIO::Direct);
        if(qd) pack.enable_batch(qd);
        size_t align=std::max(size_t(4096),pack.memory_alignment());
        std::array<AlignedBytes,24> mem;
        for(auto& p:mem) p=allocate_aligned(MATRIX_BYTES,align);
        std::vector<int> keys(PackedExpertStore::count);std::iota(keys.begin(),keys.end(),0);
        std::mt19937 rng(seed);std::shuffle(keys.begin(),keys.end(),rng);
        std::vector<ExpertReadRequest> req;req.reserve(8);
        std::vector<double> times;times.reserve(count/8);
        auto run=[&]() {
            if(qd) pack.load_batch(req);
            else for(const auto& r:req) pack.load_split(r.layer,r.expert,r.gate,r.up,r.down,MATRIX_BYTES);
        };
        auto set_batch=[&](int base) {
            req.clear();for(int j=0;j<8;++j) {
                int k=keys[base+j]; req.push_back({k/NUM_EXPERTS,k%NUM_EXPERTS,mem[j*3].get(),mem[j*3+1].get(),mem[j*3+2].get()});
            }
        };
        // Untimed correctness probe uses exact byte comparison, not checksum.
        set_batch(0);run();std::vector<uint8_t> ref(EXPERT_BYTES);
        for(int j=0;j<8;++j) {
            source.load_expert(req[j].layer,req[j].expert,ref.data(),ref.size());
            for(int m=0;m<3;++m) if(std::memcmp(ref.data()+m*MATRIX_BYTES,mem[j*3+m].get(),MATRIX_BYTES))
                throw std::runtime_error("Batch byte mismatch");
        }
        uint64_t checksum=0;
        for(int base=0;base<count;base+=8) {
            set_batch(base);auto start=Clock::now();run();
            times.push_back(std::chrono::duration<double,std::milli>(Clock::now()-start).count());
            for(auto& p:mem) checksum+=p.get()[0];
        }
        double total=std::accumulate(times.begin(),times.end(),0.0);std::sort(times.begin(),times.end());
        size_t n=times.size();
        std::cout<<std::fixed<<std::setprecision(3)<<"qd="<<qd<<" count="<<count<<" seed="<<seed
            <<" batch_mean_ms="<<total/n<<" batch_p50_ms="<<(times[(n-1)/2]+times[n/2])/2
            <<" batch_p95_ms="<<times[(95*n+99)/100-1]<<" MiB/s="<<(double(count)*EXPERT_BYTES/1048576.0)/(total/1000)
            <<" checksum="<<checksum<<" probe=byte-identical\n";
    } catch(const std::exception& e){std::cerr<<"FAIL: "<<e.what()<<'\n';return 1;}return 0;
}
