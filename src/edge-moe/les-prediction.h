#pragma once
#include <array>
#include <algorithm>
#include <cstdint>
#include <stdexcept>

namespace edge_moe {
// Pure CPU bookkeeping. No cache mutations or I/O.
struct LesCounters {
    uint64_t pairs=0, actual=0, predicted=0, correct=0;
    uint64_t candidates=0, candidate_correct=0, candidate_wrong=0;
    uint64_t target_misses=0, useful=0, resident_evicted=0;
    LesCounters operator-(const LesCounters& b) const {
        return {pairs-b.pairs,actual-b.actual,predicted-b.predicted,correct-b.correct,
                candidates-b.candidates,candidate_correct-b.candidate_correct,candidate_wrong-b.candidate_wrong,
                target_misses-b.target_misses,useful-b.useful,resident_evicted-b.resident_evicted};
    }
};
struct LesPrediction {
    std::array<int32_t,8> ids{};
    unsigned count=0, missing_mask=0;
};
inline void les_validate(const int32_t* ids, unsigned n) {
    if (!ids || n<1 || n>8) throw std::invalid_argument("LES invalid ID count");
    for(unsigned i=0;i<n;++i) {
        if(ids[i]<0 || ids[i]>=256 || std::find(ids,ids+i,ids[i])!=ids+i)
            throw std::invalid_argument("LES invalid or duplicate expert ID");
    }
}
inline void les_observe(LesCounters& s, const LesPrediction& p,
                        const std::array<int32_t,8>& actual, unsigned miss_mask) {
    les_validate(p.ids.data(),p.count); les_validate(actual.data(),8);
    ++s.pairs; s.actual+=8; s.predicted+=p.count;
    for(unsigned j=0;j<8;++j) if(miss_mask&(1u<<j)) ++s.target_misses;
    for(unsigned j=0;j<p.count;++j) {
        const auto it=std::find(actual.begin(),actual.end(),p.ids[j]);
        const bool correct=it!=actual.end();
        const bool candidate=(p.missing_mask&(1u<<j))!=0;
        if(correct) ++s.correct;
        if(candidate) {
            ++s.candidates;
            if(correct) ++s.candidate_correct; else ++s.candidate_wrong;
        }
        if(correct && (miss_mask&(1u<<unsigned(it-actual.begin())))) {
            if(candidate) ++s.useful; else ++s.resident_evicted;
        }
    }
}
}
