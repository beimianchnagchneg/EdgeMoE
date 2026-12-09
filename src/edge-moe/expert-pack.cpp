#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif
#include "expert-pack.h"
#include <array>
#include <algorithm>
#include <cerrno>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <stdexcept>
#include <system_error>
#include <sys/stat.h>
#include <sys/uio.h>
#include <unistd.h>
#include <vector>

namespace edge_moe {
namespace {
static_assert(sizeof(off_t) >= 8, "64-bit file offsets required");
static_assert(EXPERT_BYTES == 3*MATRIX_BYTES, "Unexpected expert size");
static_assert(MATRIX_BYTES % 4096 == 0, "Unexpected Q4_K alignment");
using Header = std::array<uint8_t, PackedExpertStore::header_bytes>;
void fail(const char* what) { throw std::system_error(errno, std::generic_category(), what); }
void put64(Header& h, size_t off, uint64_t v) {
    for (size_t i=0;i<8;++i) h[off+i]=uint8_t(v>>(8*i));
}
Header header() {
    Header h{};
    std::memcpy(h.data(), "EDGEMOE1", 8);
    put64(h,8,1); // format version
    put64(h,16,PackedExpertStore::header_bytes);
    put64(h,24,NUM_LAYERS); put64(h,32,NUM_EXPERTS);
    put64(h,40,MATRIX_BYTES); put64(h,48,EXPERT_BYTES);
    put64(h,56,2048); put64(h,64,512);
    // format v1 specifies Q4_K; order Gate / Up / Down
    std::memcpy(h.data()+72,"Q4_K:GUD",8);
    return h;
}
// preadv may return fewer bytes than requested, including within an iovec.
void read_vectors(int fd, uint64_t offset, iovec* v, int n,
                  size_t mem_align=1, size_t off_align=1) {
    while(n) {
        if(offset%off_align) throw std::runtime_error("Unaligned file offset (possibly short direct read)");
        for(int j=0;j<n;++j) {
            if(reinterpret_cast<uintptr_t>(v[j].iov_base)%mem_align || v[j].iov_len%off_align)
                throw std::runtime_error("Unaligned I/O buffer/length (possibly short direct read)");
        }
        ssize_t r=::preadv(fd,v,n,static_cast<off_t>(offset));
        if(r<0) { if(errno==EINTR) continue; fail("preadv expert pack"); }
        if(r==0) throw std::runtime_error("Unexpected EOF in expert pack");
        size_t done=static_cast<size_t>(r); offset+=done;
        while(n && done>=v->iov_len) { done-=v->iov_len; ++v; --n; }
        if(n && done) {
            v->iov_base=static_cast<uint8_t*>(v->iov_base)+done;
            v->iov_len-=done;
        }
        if(!n && done) throw std::runtime_error("Unexpected preadv length");
    }
}
void write_exact(int fd,const void* ptr,size_t n) {
    auto* p=static_cast<const uint8_t*>(ptr);
    while(n) {
        ssize_t r=::write(fd,p,n);
        if(r<0) { if(errno==EINTR) continue; fail("write expert pack"); }
        if(!r) throw std::runtime_error("Zero-byte pack write");
        p+=r; n-=static_cast<size_t>(r);
    }
}
}
PackIO parse_pack_io(const char* name) {
    if(!name || std::strcmp(name,"buffered")==0) return PackIO::Buffered;
    if(std::strcmp(name,"direct")==0) return PackIO::Direct;
    if(std::strcmp(name,"direct-bounce")==0) return PackIO::DirectBounce;
    throw std::invalid_argument("EDGE_MOE_IO must be buffered, direct or direct-bounce");
}
const char* pack_io_name(PackIO m) {
    switch(m) { case PackIO::Buffered:return "buffered"; case PackIO::Direct:return "direct"; case PackIO::DirectBounce:return "direct-bounce"; }
    return "unknown";
}
AlignedBytes allocate_aligned(size_t bytes,size_t align) {
    align=std::max(align,sizeof(void*));
    if(align & (align-1)) throw std::runtime_error("Non-power-of-two memory alignment");
    void* p=nullptr;
    int rc=::posix_memalign(&p,align,bytes);
    if(rc) throw std::system_error(rc,std::generic_category(),"posix_memalign");
    return AlignedBytes(static_cast<uint8_t*>(p));
}
PackedExpertStore::PackedExpertStore(const std::string& path, PackIO mode) : mode_(mode) {
    fd_=::open(path.c_str(),O_RDONLY|O_CLOEXEC);
    if(fd_<0) fail("open expert pack");
    try {
        struct stat st{};
        if(::fstat(fd_,&st)<0) fail("fstat expert pack");
        if(!S_ISREG(st.st_mode) || st.st_size<0 || uint64_t(st.st_size)!=file_bytes)
            throw std::runtime_error("Expert pack size mismatch");
        Header h{}; iovec v{h.data(),h.size()}; read_vectors(fd_,0,&v,1);
        if(h!=header()) throw std::runtime_error("Expert pack header/layout mismatch");
        if(mode_!=PackIO::Buffered) {
            int direct=::open(path.c_str(),O_RDONLY|O_CLOEXEC|O_DIRECT);
            if(direct<0) fail("open expert pack O_DIRECT");
            struct stat ds{};
            if(::fstat(direct,&ds)<0) { int e=errno; ::close(direct); errno=e; fail("fstat direct pack"); }
            if(ds.st_dev!=st.st_dev || ds.st_ino!=st.st_ino || ds.st_size!=st.st_size) {
                ::close(direct); throw std::runtime_error("Pack changed while opening O_DIRECT");
            }
            ::close(fd_); fd_=direct;
            bool known=false;
#ifdef STATX_DIOALIGN
            struct statx sx{};
            if(::statx(fd_,"",AT_EMPTY_PATH,STATX_DIOALIGN,&sx)==0 && (sx.stx_mask&STATX_DIOALIGN)) {
                if(!sx.stx_dio_mem_align || !sx.stx_dio_offset_align)
                    throw std::runtime_error("Filesystem reports direct I/O unsupported");
                mem_align_=sx.stx_dio_mem_align; off_align_=sx.stx_dio_offset_align; known=true;
            }
#endif
            if(header_bytes%off_align_ || MATRIX_BYTES%off_align_)
                throw std::runtime_error("Existing pack layout does not meet direct file offset alignment");
            if(mode_==PackIO::DirectBounce) bounce_=allocate_aligned(EXPERT_BYTES,mem_align_);
            std::fprintf(stderr,"[EdgeMoE] pack io=%s mem_align=%zu offset_align=%zu (%s)\n",
                         pack_io_name(mode_),mem_align_,off_align_,known?"statx":"4096 fallback; validated by reads");
        }
    } catch(...) { ::close(fd_); fd_=-1; throw; }
}
PackedExpertStore::~PackedExpertStore() { worker_.reset(); async_.reset(); if(fd_>=0) ::close(fd_); }
uint64_t PackedExpertStore::offset(int layer,int expert) {
    if(layer<0 || layer>=NUM_LAYERS || expert<0 || expert>=NUM_EXPERTS)
        throw std::out_of_range("Invalid packed expert ID");
    return header_bytes+(uint64_t(layer)*NUM_EXPERTS+expert)*EXPERT_BYTES;
}
void PackedExpertStore::load_split(int layer,int expert,void* gate,void* up,void* down,size_t cap) const {
    if(!gate || !up || !down || cap<MATRIX_BYTES) throw std::invalid_argument("Invalid pack slot buffers");
    const auto off=offset(layer,expert);
    if(mode_==PackIO::DirectBounce) {
        iovec v{bounce_.get(),EXPERT_BYTES};
        read_vectors(fd_,off,&v,1,mem_align_,off_align_);
        std::memcpy(gate,bounce_.get(),MATRIX_BYTES);
        std::memcpy(up,bounce_.get()+MATRIX_BYTES,MATRIX_BYTES);
        std::memcpy(down,bounce_.get()+2*MATRIX_BYTES,MATRIX_BYTES);
    } else {
        iovec v[3]={{gate,MATRIX_BYTES},{up,MATRIX_BYTES},{down,MATRIX_BYTES}};
        try {
            read_vectors(fd_,off,v,3,mode_==PackIO::Direct?mem_align_:1,mode_==PackIO::Direct?off_align_:1);
        } catch(const std::exception& e) {
            if(mode_==PackIO::Direct)
                throw std::runtime_error(std::string("Direct expert read failed (no fallback; try explicit direct-bounce): ")+e.what());
            throw;
        }
    }
}
void PackedExpertStore::enable_batch(unsigned qd) {
    if(mode_ != PackIO::Direct || ring_) throw std::invalid_argument("io_uring requires direct mode and a new ring");
    ring_.reset(new ExpertReadRing(qd));
}
void PackedExpertStore::load_batch(const std::vector<ExpertReadRequest>& requests) {
    if(!ring_) throw std::logic_error("io_uring not enabled");
    ring_->read(fd_,requests,mem_align_,off_align_);
}
void PackedExpertStore::enable_prefetch(unsigned qd) {
    if(mode_!=PackIO::Direct || !ring_ || async_ || worker_) throw std::invalid_argument("prefetch requires direct + demand ring");
    const char* w=std::getenv("EDGE_MOE_PREFETCH_WORKER");
    if(w && std::strcmp(w,"0") && std::strcmp(w,"1")) throw std::invalid_argument("EDGE_MOE_PREFETCH_WORKER must be 0 or 1");
    if(w && !std::strcmp(w,"1")) worker_.reset(new PrefetchWorker(qd));
    else async_.reset(new AsyncExpertRing(qd));
    std::fprintf(stderr,"[EdgeMoE] prefetch submit mode=%s\n",worker_?"worker":"inline");
}
void PackedExpertStore::submit_prefetch(const std::vector<ExpertReadRequest>& req) {
    if(worker_) worker_->submit(fd_,req,mem_align_,off_align_);
    else if(async_) async_->submit(fd_,req,mem_align_,off_align_);
    else throw std::logic_error("prefetch ring not initialized");
}
bool PackedExpertStore::reap_prefetch(ExpertCompletion& c,bool wait) {
    return worker_?worker_->reap(c,wait):(async_ && async_->reap(c,wait));
}
void PackedExpertStore::verify(const ExpertStore& source,bool full) const {
    std::vector<uint8_t> a(EXPERT_BYTES);
    auto g=allocate_aligned(MATRIX_BYTES,mem_align_), u=allocate_aligned(MATRIX_BYTES,mem_align_), d=allocate_aligned(MATRIX_BYTES,mem_align_);
    auto one=[&](int l,int e) {
        source.load_expert(l,e,a.data(),a.size());
        load_split(l,e,g.get(),u.get(),d.get(),MATRIX_BYTES);
        if(std::memcmp(a.data(),g.get(),MATRIX_BYTES) || std::memcmp(a.data()+MATRIX_BYTES,u.get(),MATRIX_BYTES) || std::memcmp(a.data()+2*MATRIX_BYTES,d.get(),MATRIX_BYTES)) throw std::runtime_error("Expert pack bytes differ at layer="+std::to_string(l)+" expert="+std::to_string(e));
    };
    if(full) {
        for(int l=0;l<NUM_LAYERS;++l) {
            for(int e=0;e<NUM_EXPERTS;++e) one(l,e);
            std::fprintf(stderr,"verified layer %d/%d\n",l+1,NUM_LAYERS);
        }
    } else {
        one(0,0); one(0,125%NUM_EXPERTS); one(NUM_LAYERS/2,NUM_EXPERTS/2);
        one(NUM_LAYERS-1,0); one(NUM_LAYERS-1,NUM_EXPERTS-1);
    }
}
void create_expert_pack(const ExpertStore& source,const std::string& path) {
    // Do not overwrite any existing path, including the source model.
    struct stat st{};
    if(::lstat(path.c_str(),&st)==0) throw std::runtime_error("Output already exists: "+path);
    if(errno!=ENOENT) fail("lstat output");
    std::string pattern=path+".tmp.XXXXXX";
    std::vector<char> tmp(pattern.begin(),pattern.end()); tmp.push_back(0);
    int fd=::mkstemp(tmp.data());
    if(fd<0) fail("create temporary pack");
    try {
        const auto h=header(); write_exact(fd,h.data(),h.size());
        std::vector<uint8_t> record(EXPERT_BYTES);
        for(int l=0;l<NUM_LAYERS;++l) {
            for(int e=0;e<NUM_EXPERTS;++e) {
                source.load_expert(l,e,record.data(),record.size());
                write_exact(fd,record.data(),record.size());
            }
            std::fprintf(stderr,"packed layer %d/%d\n",l+1,NUM_LAYERS);
        }
        if(::fsync(fd)<0) fail("fsync pack");
        int close_rc=::close(fd); fd=-1;
        if(close_rc<0) fail("close pack");
        { PackedExpertStore check(tmp.data()); check.verify(source,false); }
        // Publish only a complete file; link refuses to replace an existing path.
        if(::link(tmp.data(),path.c_str())<0) fail("publish pack");
        if(::unlink(tmp.data())<0) std::perror("unlink temporary pack (output already published)");
    } catch(...) { if(fd>=0) ::close(fd); ::unlink(tmp.data()); throw; }
}
}
