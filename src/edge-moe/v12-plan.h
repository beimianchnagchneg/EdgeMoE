#pragma once
#include <array>
#include <vector>
#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <stdexcept>
namespace edge_v12 {
constexpr int max_batch=128, top=8, experts=256;
inline int batch_size(const char* p) {
    if (!p) return 1;
    if (p[0]=='1' && !p[1]) return 1;
    if (p[0]=='1' && p[1]=='2' && p[2]=='8' && !p[3]) return 128;
    throw std::invalid_argument("EDGE_MOE_V12_BATCH must be 1 or 128");
}
struct Plan {
    std::vector<int> unique;
    std::array<int,top*max_batch> index{};
    std::array<unsigned,experts> count{};
};
inline Plan plan(const int32_t* ids,int n) {
    if(!ids||n<1||n>max_batch) throw std::invalid_argument("invalid V12 microbatch");
    Plan p; std::array<int,experts> idx; idx.fill(-1);
    for(int t=0;t<n;++t) for(int j=0;j<top;++j) {
        int e=ids[t*top+j];
        if(e<0||e>=experts||std::find(ids+t*top,ids+t*top+j,e)!=ids+t*top+j)
            throw std::invalid_argument("bad or duplicate per-token router ID");
        if(idx[e]<0){idx[e]=int(p.unique.size());p.unique.push_back(e);}
        p.index[t*top+j]=idx[e]; ++p.count[e];
    }
    return p;
}
// Vote by frequency first, then aggregate router rank, then deterministic ID.
// The caller filters ready candidates first; only missing candidates are voted.
template<class Resident> inline std::vector<int> rank_predictions(const int32_t* ids,int n,int k,Resident resident) {
    if(!ids||n<1||n>max_batch||k<1||k>8)throw std::invalid_argument("invalid V12 prediction shape");
    std::array<int,experts> count{}, score{};
    for(int t=0;t<n;++t) for(int j=0;j<k;++j){int e=ids[t*k+j];
        if(e<0||e>=experts||std::find(ids+t*k,ids+t*k+j,e)!=ids+t*k+j)throw std::invalid_argument("invalid prediction ID");
        if(!resident(e)){++count[e];score[e]+=k-j;}}
    std::vector<int> out;for(int e=0;e<experts;++e)if(count[e])out.push_back(e);
    std::sort(out.begin(),out.end(),[&](int a,int b){if(count[a]!=count[b])return count[a]>count[b];if(score[a]!=score[b])return score[a]>score[b];return a<b;});
    if(out.size()>8)out.resize(8);
    return out;
}
}
