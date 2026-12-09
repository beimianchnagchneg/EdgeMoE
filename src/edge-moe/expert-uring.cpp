#include "expert-uring.h"
#include "expert-pack.h"
#include <liburing.h>
#include <sys/uio.h>
#include <array>
#include <algorithm>
#include <cerrno>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <system_error>
#include <limits>
#include <utility>
#include <string>
#include <chrono>
#include <thread>
#include <mutex>
#include <condition_variable>
namespace edge_moe {
namespace {
using IOClock=std::chrono::steady_clock;
double us(IOClock::time_point t) {return std::chrono::duration<double,std::micro>(IOClock::now()-t).count();}
// Disabled by default: diagnostic logging and timed waits may affect timing.
unsigned slow_ms() {
    static const unsigned v=[] {const char* s=std::getenv("EDGE_MOE_SLOW_IO_MS");
        if(!s) return 0u; char* end=nullptr; auto n=std::strtoul(s,&end,10);
        return *end || n>60000 ? 0u : unsigned(n); }();
    return v;
}
int wait_profile(io_uring* ring,io_uring_cqe** cqe,RingProfile& p,const char* name,unsigned pending) {
    auto t=IOClock::now(); int rc; unsigned threshold=slow_ms();
    do {
        if(threshold) {
            __kernel_timespec ts{}; ts.tv_sec=threshold/1000; ts.tv_nsec=(threshold%1000)*1000000LL;
            rc=io_uring_wait_cqe_timeout(ring,cqe,&ts);
            if(rc==-ETIME) std::fprintf(stderr,"[SLOW_IO] ring=%s pending=%u wait_ms=%.3f (still in flight)\n",name,pending,us(t)/1000);
        } else rc=io_uring_wait_cqe(ring,cqe);
    } while(rc==-EINTR || (threshold && rc==-ETIME));
    auto elapsed=us(t); p.wait_us+=elapsed;
    if(threshold && elapsed>=threshold*1000.0) ++p.slow_waits;
    return rc;
}
}

unsigned parse_expert_qd(const char* s) {
    if (!s || std::strcmp(s,"0")==0) return 0;
    if (s[0]>='1' && s[0]<='8' && s[1]=='\0') return unsigned(s[0]-'0');
    throw std::invalid_argument("EDGE_MOE_QD must be 0..8");
}
struct ExpertReadRing::Impl {
    io_uring ring{};
    unsigned qd;
    RingProfile profile{};
    explicit Impl(unsigned n):qd(n) {
        if(n<1 || n>8) throw std::invalid_argument("io_uring QD must be 1..8");
        int rc=io_uring_queue_init(n,&ring,0);
        if(rc<0) throw std::system_error(-rc,std::generic_category(),"io_uring_queue_init (no fallback)");
    }
    ~Impl(){io_uring_queue_exit(&ring);}
};
ExpertReadRing::ExpertReadRing(unsigned qd):impl_(new Impl(qd)){}
ExpertReadRing::~ExpertReadRing()=default;
RingProfile ExpertReadRing::profile() const noexcept {return impl_->profile;}
namespace {
// If submission/completion bookkeeping becomes uncertain, do not unwind and
// free buffers that the kernel could still be writing. Stop the process.
[[noreturn]] void fatal(const char* where,int rc) {
    std::fprintf(stderr,"[EdgeMoE] fatal io_uring %s rc=%d; in-flight state uncertain\n",where,rc);
    std::abort();
}
}
void ExpertReadRing::read(int fd,const std::vector<ExpertReadRequest>& req,
                          size_t ma,size_t oa) {
    if(fd<0 || !ma || !oa || req.size()>8) throw std::invalid_argument("Invalid expert read batch");
    if(req.empty()) return;
    auto prep=IOClock::now(); auto& prof=impl_->profile;
    std::array<std::array<iovec,3>,8> vec{};
    std::array<uint64_t,8> off{};
    std::array<std::pair<uintptr_t,uintptr_t>,24> spans{};
    size_t ns=0;
    for(size_t i=0;i<req.size();++i) {
        const auto& r=req[i];
        off[i]=PackedExpertStore::offset(r.layer,r.expert);
        if(off[i]%oa || MATRIX_BYTES%oa) throw std::invalid_argument("Unaligned batch offset/length");
        vec[i]={{{r.gate,MATRIX_BYTES},{r.up,MATRIX_BYTES},{r.down,MATRIX_BYTES}}};
        for(const auto& v:vec[i]) {
            auto p=reinterpret_cast<uintptr_t>(v.iov_base);
            if(!p || p%ma || p>std::numeric_limits<uintptr_t>::max()-MATRIX_BYTES)
                throw std::invalid_argument("Unaligned/invalid batch destination");
            for(size_t k=0;k<ns;++k)
                if(p<spans[k].second && spans[k].first<p+MATRIX_BYTES)
                    throw std::invalid_argument("Overlapping batch destinations");
            spans[ns++]={p,p+MATRIX_BYTES};
        }
    }
    prof.prepare_us+=us(prep);
    auto& ring=impl_->ring;
    for(size_t base=0;base<req.size();) {
        const unsigned n=static_cast<unsigned>(std::min<size_t>(impl_->qd,req.size()-base));
        prep=IOClock::now();
        for(unsigned j=0;j<n;++j) {
            auto* sqe=io_uring_get_sqe(&ring);
            if(!sqe) fatal("get_sqe",0);
            io_uring_prep_readv(sqe,fd,vec[base+j].data(),3,off[base+j]);
            io_uring_sqe_set_data64(sqe,base+j+1);
        }
        prof.prepare_us+=us(prep);
        auto submit_start=IOClock::now();
        unsigned sent=0;
        while(sent<n) {
            int rc=io_uring_submit(&ring);
            if(rc==-EINTR) continue;
            if(rc<=0 || unsigned(rc)>n-sent) fatal("submit",rc);
            sent+=unsigned(rc);
        }
        prof.submit_us+=us(submit_start); prof.requests+=n;
        unsigned seen=0;
        int first_bad=0; size_t bad_index=0;
        bool failed=false;
        for(unsigned j=0;j<n;++j) {
            io_uring_cqe* cqe=nullptr;
            int rc;
            rc=wait_profile(&ring,&cqe,prof,"demand",n-j);
            if(rc<0 || !cqe) fatal("wait_cqe",rc);
            uint64_t tag=io_uring_cqe_get_data64(cqe);
            int res=cqe->res;
            io_uring_cqe_seen(&ring,cqe);
            if(tag<=base || tag>base+n || (seen & (1u<<(tag-base-1)))) fatal("completion tag",0);
            seen|=1u<<(tag-base-1);
            if(res!=int(EXPERT_BYTES) && !failed) { failed=true; first_bad=res; bad_index=tag-1; }
        }
        // Drain the entire wave even if one request failed. No short-read
        // fallback: the caller invalidates all reserved slots for this batch.
        if(failed) {
            const auto& r=req[bad_index];
            std::string where="io_uring READV layer="+std::to_string(r.layer)+" expert="+std::to_string(r.expert);
            if(first_bad<0) throw std::system_error(-first_bad,std::generic_category(),where);
            throw std::runtime_error(where+" short read: "+std::to_string(first_bad));
        }
        base+=n;
    }
}
// iovec memory must survive submission until completion, unlike the stack-local
// vectors of the synchronous read(). No kernel request refers to a local variable.
struct AsyncExpertRing::Impl {
    io_uring ring{};
    unsigned qd, count=0, mask=0;
    RingProfile profile{};
    std::array<std::array<iovec,3>,8> vec{};
    explicit Impl(unsigned n):qd(n) {
        if(n<1 || n>8) throw std::invalid_argument("prefetch QD must be 1..8");
        int rc=io_uring_queue_init(n,&ring,0);
        if(rc<0) throw std::system_error(-rc,std::generic_category(),"prefetch io_uring_queue_init");
    }
    ~Impl(){io_uring_queue_exit(&ring);}
};
AsyncExpertRing::AsyncExpertRing(unsigned qd):impl_(new Impl(qd)){}
AsyncExpertRing::~AsyncExpertRing(){
    ExpertCompletion c{};
    while(pending()) reap(c,true); // ensure no kernel writes outlive iovecs
}
unsigned AsyncExpertRing::pending() const noexcept {return impl_->count;}
RingProfile AsyncExpertRing::profile() const noexcept {return impl_->profile;}
void AsyncExpertRing::submit(int fd,const std::vector<ExpertReadRequest>& req,size_t ma,size_t oa) {
    auto& p=*impl_;
    if(p.count || fd<0 || !ma || !oa || req.empty() || req.size()>p.qd)
        throw std::invalid_argument("Invalid async expert batch");
    auto prep=IOClock::now();
    std::array<uint64_t,8> offsets{};
    std::array<std::pair<uintptr_t,uintptr_t>,24> spans{};
    size_t ns=0;
    for(size_t i=0;i<req.size();++i) {
        const auto& r=req[i]; offsets[i]=PackedExpertStore::offset(r.layer,r.expert);
        if(offsets[i]%oa || MATRIX_BYTES%oa) throw std::invalid_argument("Unaligned prefetch offset/length");
        p.vec[i]={{{r.gate,MATRIX_BYTES},{r.up,MATRIX_BYTES},{r.down,MATRIX_BYTES}}};
        for(const auto& v:p.vec[i]) {
            auto a=reinterpret_cast<uintptr_t>(v.iov_base);
            if(!a || a%ma || a>std::numeric_limits<uintptr_t>::max()-MATRIX_BYTES)
                throw std::invalid_argument("Invalid prefetch destination");
            for(size_t k=0;k<ns;++k)
                if(a<spans[k].second && spans[k].first<a+MATRIX_BYTES)
                    throw std::invalid_argument("Overlapping prefetch destinations");
            spans[ns++]={a,a+MATRIX_BYTES};
        }
    }
    p.mask=(1u<<req.size())-1; p.count=unsigned(req.size());
    for(unsigned i=0;i<p.count;++i) {
        auto* sqe=io_uring_get_sqe(&p.ring);
        if(!sqe) fatal("prefetch get_sqe",0);
        io_uring_prep_readv(sqe,fd,p.vec[i].data(),3,offsets[i]);
        io_uring_sqe_set_data64(sqe,i+1);
    }
    p.profile.prepare_us+=us(prep);
    auto submit_start=IOClock::now();
    unsigned sent=0;
    while(sent<p.count) {
        int rc=io_uring_submit(&p.ring);
        if(rc==-EINTR) continue;
        if(rc<=0 || unsigned(rc)>p.count-sent) fatal("prefetch submit",rc);
        sent+=unsigned(rc);
    }
    p.profile.submit_us+=us(submit_start); p.profile.requests+=p.count;
    // Intentionally no wait_cqe here.
}
bool AsyncExpertRing::reap(ExpertCompletion& out,bool wait) {
    auto& p=*impl_; if(!p.count) return false;
    io_uring_cqe* cqe=nullptr; int rc;
    if(wait) rc=wait_profile(&p.ring,&cqe,p.profile,"prefetch",p.count);
    else do {rc=io_uring_peek_cqe(&p.ring,&cqe);} while(rc==-EINTR);
    if(!wait && rc==-EAGAIN) return false;
    if(rc<0 || !cqe) fatal("prefetch reap",rc);
    auto tag=io_uring_cqe_get_data64(cqe); int result=cqe->res;
    io_uring_cqe_seen(&p.ring,cqe);
    if(tag<1 || tag>8 || !(p.mask&(1u<<(tag-1)))) fatal("prefetch completion tag",0);
    p.mask&=~(1u<<(tag-1)); --p.count;
    out={unsigned(tag-1),result}; return true;
}
// One wave only, fixed completion storage. No worker-side cache access.
struct PrefetchWorker::Impl {
    AsyncExpertRing ring;
    const unsigned qd;
    mutable std::mutex mutex;
    std::condition_variable cv;
    std::vector<ExpertReadRequest> req;
    std::array<ExpertCompletion,8> done{};
    unsigned produced=0, consumed=0, outstanding=0;
    int fd=-1; size_t ma=0,oa=0;
    bool job=false, stop=false;
    IOClock::time_point queued{};
    double queue_total=0;
    RingProfile published{};
    std::thread thread;
    explicit Impl(unsigned n):ring(n),qd(n) {
        req.reserve(n);
        thread=std::thread([this]{run();});
    }
    ~Impl() {
        // Outer destructor drains all completions first. Never release a mapped
        // buffer or close the fd until the worker is joined.
        {std::lock_guard<std::mutex> lk(mutex);stop=true;}
        cv.notify_all(); if(thread.joinable()) thread.join();
    }
    void publish(ExpertCompletion c) {
        {std::lock_guard<std::mutex> lk(mutex);
            if(produced>=qd) std::abort();
            done[produced++]=c;
            published=ring.profile(); published.queue_us=queue_total;
        }
        cv.notify_all();
    }
    void run() noexcept {
        for(;;) {
            {
                std::unique_lock<std::mutex> lk(mutex);
                cv.wait(lk,[this]{return job||stop;});
                if(stop && !job) return;
                job=false;queue_total+=us(queued);
            }
            // No lock held across submission or I/O. Main may run demand ring.
            try {ring.submit(fd,req,ma,oa);}
            catch(...) {
                // AsyncExpertRing throws only during pre-submit validation;
                // uncertain in-flight bookkeeping aborts inside the ring.
                // Save count before publishing last completion (main may enqueue next wave).
                const unsigned n=unsigned(req.size());
                for(unsigned i=0;i<n;++i) publish({i,-EINVAL});
                continue;
            }
            while(ring.pending()) {
                ExpertCompletion c{};
                if(!ring.reap(c,true)) std::abort();
                publish(c);
            }
        }
    }
};
PrefetchWorker::PrefetchWorker(unsigned qd):impl_(new Impl(qd)){}
PrefetchWorker::~PrefetchWorker(){ExpertCompletion c{};while(pending()) reap(c,true);}
unsigned PrefetchWorker::pending() const noexcept {
    std::lock_guard<std::mutex> lk(impl_->mutex);return impl_->outstanding;
}
RingProfile PrefetchWorker::profile() const noexcept {
    std::lock_guard<std::mutex> lk(impl_->mutex);return impl_->published;
}
void PrefetchWorker::submit(int fd,const std::vector<ExpertReadRequest>& req,size_t ma,size_t oa) {
    auto& p=*impl_;
    {std::lock_guard<std::mutex> lk(p.mutex);
        if(p.outstanding || p.job || fd<0 || !ma || !oa || req.empty() || req.size()>p.qd)
            throw std::invalid_argument("invalid worker batch");
        p.req.assign(req.begin(),req.end());p.fd=fd;p.ma=ma;p.oa=oa;
        p.produced=p.consumed=0;p.outstanding=unsigned(req.size());p.queued=IOClock::now();p.job=true;
    }
    p.cv.notify_one();
}
bool PrefetchWorker::reap(ExpertCompletion& out,bool wait) {
    auto& p=*impl_;std::unique_lock<std::mutex> lk(p.mutex);
    if(!p.outstanding) return false;
    if(wait) p.cv.wait(lk,[&p]{return p.produced>p.consumed;});
    if(p.produced==p.consumed) return false;
    out=p.done[p.consumed++];--p.outstanding;return true;
}
}
