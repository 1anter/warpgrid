#pragma once

#include <algorithm>
#include <cerrno>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <new>
#include <stdexcept>
#include <string>
#include <vector>
#include <fcntl.h>
#include <sys/types.h>
#include <sys/stat.h>
#include <unistd.h>

#ifdef __linux__
#include <sys/syscall.h>
#include <sys/mman.h>
#include <linux/io_uring.h>

#ifndef __NR_io_uring_setup
#define __NR_io_uring_setup 425
#endif
#ifndef __NR_io_uring_enter
#define __NR_io_uring_enter 426
#endif
#endif

#if !defined(WARPGRID_NO_CUDA) && !defined(WARPGRID_METAL) && !defined(WARPGRID_ROCM)
#include <cuda_runtime.h>
#endif

namespace ink {

struct ReadReq {
    int fd = -1;
    uint64_t offset = 0;
    void* dst = nullptr;
    size_t nbytes = 0;
};

// 4096-byte aligned RAII buffer with optional CUDA host pinned registration
class AlignedPinnedBuffer {
    void* ptr_ = nullptr;
    size_t size_ = 0;
    size_t capacity_ = 0;
    bool is_pinned_ = false;

public:
    AlignedPinnedBuffer() = default;

    explicit AlignedPinnedBuffer(size_t bytes, bool pin_if_cuda = true) {
        allocate(bytes, pin_if_cuda);
    }

    ~AlignedPinnedBuffer() {
        release();
    }

    AlignedPinnedBuffer(const AlignedPinnedBuffer&) = delete;
    AlignedPinnedBuffer& operator=(const AlignedPinnedBuffer&) = delete;

    AlignedPinnedBuffer(AlignedPinnedBuffer&& other) noexcept
        : ptr_(other.ptr_), size_(other.size_), capacity_(other.capacity_), is_pinned_(other.is_pinned_) {
        other.ptr_ = nullptr;
        other.size_ = 0;
        other.capacity_ = 0;
        other.is_pinned_ = false;
    }

    AlignedPinnedBuffer& operator=(AlignedPinnedBuffer&& other) noexcept {
        if (this != &other) {
            release();
            ptr_ = other.ptr_;
            size_ = other.size_;
            capacity_ = other.capacity_;
            is_pinned_ = other.is_pinned_;
            other.ptr_ = nullptr;
            other.size_ = 0;
            other.capacity_ = 0;
            other.is_pinned_ = false;
        }
        return *this;
    }

    void allocate(size_t bytes, bool pin_if_cuda = true) {
        release();
        if (bytes == 0) return;

        // 4096-byte aligned allocation for O_DIRECT compatibility
        size_t aligned_bytes = ((bytes + 4095ULL) / 4096ULL) * 4096ULL;
        void* p = nullptr;
        int ret = ::posix_memalign(&p, 4096, aligned_bytes);
        if (ret != 0 || !p) {
            throw std::bad_alloc();
        }
        ptr_ = p;
        size_ = bytes;
        capacity_ = aligned_bytes;

#if !defined(WARPGRID_NO_CUDA) && !defined(WARPGRID_METAL) && !defined(WARPGRID_ROCM)
        if (pin_if_cuda) {
            cudaError_t err = cudaHostRegister(ptr_, capacity_, cudaHostRegisterDefault);
            if (err == cudaSuccess) {
                is_pinned_ = true;
            } else {
                cudaGetLastError(); // clear error state
                is_pinned_ = false;
            }
        }
#else
        (void)pin_if_cuda;
#endif
    }

    void release() {
        if (ptr_) {
#if !defined(WARPGRID_NO_CUDA) && !defined(WARPGRID_METAL) && !defined(WARPGRID_ROCM)
            if (is_pinned_) {
                cudaHostUnregister(ptr_);
                is_pinned_ = false;
            }
#endif
            std::free(ptr_);
            ptr_ = nullptr;
        }
        size_ = 0;
        capacity_ = 0;
        is_pinned_ = false;
    }

    void* data() { return ptr_; }
    const void* data() const { return ptr_; }
    size_t size() const { return size_; }
    size_t capacity() const { return capacity_; }
    bool is_pinned() const { return is_pinned_; }
};

// Asynchronous / batched block reader with raw syscall io_uring and pread fallback
class AsyncBlockReader {
    int ring_fd_ = -1;
    uint32_t queue_depth_ = 32;
    std::string effective_io_path_ = "pread_fallback";
    std::string fallback_reason_;

#ifdef __linux__
    uint32_t sq_entries_ = 0;
    size_t sq_ring_sz_ = 0;
    size_t cq_ring_sz_ = 0;
    size_t sqes_sz_ = 0;

    void* sq_ptr_ = nullptr;
    void* cq_ptr_ = nullptr;
    struct io_uring_sqe* sqes_ = nullptr;

    uint32_t* sq_khead_ = nullptr;
    uint32_t* sq_ktail_ = nullptr;
    uint32_t* sq_kring_mask_ = nullptr;
    uint32_t* sq_karray_ = nullptr;

    uint32_t* cq_khead_ = nullptr;
    uint32_t* cq_ktail_ = nullptr;
    uint32_t* cq_kring_mask_ = nullptr;
    struct io_uring_cqe* cq_cqes_ = nullptr;
#endif

    void cleanup_ring() {
#ifdef __linux__
        if (sqes_ && sqes_ != MAP_FAILED && sqes_sz_ > 0) {
            ::munmap(sqes_, sqes_sz_);
        }
        sqes_ = nullptr;
        sqes_sz_ = 0;
        if (cq_ptr_ && cq_ptr_ != MAP_FAILED && cq_ptr_ != sq_ptr_ && cq_ring_sz_ > 0) {
            ::munmap(cq_ptr_, cq_ring_sz_);
        }
        cq_ptr_ = nullptr;
        cq_ring_sz_ = 0;
        if (sq_ptr_ && sq_ptr_ != MAP_FAILED && sq_ring_sz_ > 0) {
            ::munmap(sq_ptr_, sq_ring_sz_);
        }
        sq_ptr_ = nullptr;
        sq_ring_sz_ = 0;
        sq_entries_ = 0;
        if (ring_fd_ >= 0) {
            ::close(ring_fd_);
            ring_fd_ = -1;
        }
#endif
    }

public:
    explicit AsyncBlockReader(uint32_t queue_depth = 32, bool allow_io_uring = true)
        : queue_depth_(queue_depth > 0 ? queue_depth : 32) {
#ifdef __linux__
        if (!allow_io_uring) {
            effective_io_path_ = "pread_fallback";
            fallback_reason_ = "io_uring_disabled_by_config";
            return;
        }

        struct io_uring_params p{};
        int sfd = static_cast<int>(::syscall(__NR_io_uring_setup, queue_depth_, &p));
        if (sfd < 0) {
            effective_io_path_ = "pread_fallback";
            fallback_reason_ = "io_uring_setup_failed: " + std::string(::strerror(errno));
            return;
        }
        ring_fd_ = sfd;

        sq_ring_sz_ = p.sq_off.array + p.sq_entries * sizeof(uint32_t);
        cq_ring_sz_ = p.cq_off.cqes + p.cq_entries * sizeof(struct io_uring_cqe);
        if (p.features & IORING_FEAT_SINGLE_MMAP) {
            if (cq_ring_sz_ > sq_ring_sz_) sq_ring_sz_ = cq_ring_sz_;
            cq_ring_sz_ = sq_ring_sz_;
        }

        sq_ptr_ = ::mmap(nullptr, sq_ring_sz_, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_POPULATE, ring_fd_, IORING_OFF_SQ_RING);
        if (sq_ptr_ == MAP_FAILED) {
            cleanup_ring();
            effective_io_path_ = "pread_fallback";
            fallback_reason_ = "mmap_sq_ring_failed";
            return;
        }

        if (p.features & IORING_FEAT_SINGLE_MMAP) {
            cq_ptr_ = sq_ptr_;
        } else {
            cq_ptr_ = ::mmap(nullptr, cq_ring_sz_, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_POPULATE, ring_fd_, IORING_OFF_CQ_RING);
            if (cq_ptr_ == MAP_FAILED) {
                cleanup_ring();
                effective_io_path_ = "pread_fallback";
                fallback_reason_ = "mmap_cq_ring_failed";
                return;
            }
        }

        sqes_sz_ = p.sq_entries * sizeof(struct io_uring_sqe);
        sqes_ = static_cast<struct io_uring_sqe*>(::mmap(nullptr, sqes_sz_, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_POPULATE, ring_fd_, IORING_OFF_SQES));
        if (sqes_ == MAP_FAILED) {
            cleanup_ring();
            effective_io_path_ = "pread_fallback";
            fallback_reason_ = "mmap_sqes_failed";
            return;
        }

        sq_khead_ = reinterpret_cast<uint32_t*>(static_cast<char*>(sq_ptr_) + p.sq_off.head);
        sq_ktail_ = reinterpret_cast<uint32_t*>(static_cast<char*>(sq_ptr_) + p.sq_off.tail);
        sq_kring_mask_ = reinterpret_cast<uint32_t*>(static_cast<char*>(sq_ptr_) + p.sq_off.ring_mask);
        sq_karray_ = reinterpret_cast<uint32_t*>(static_cast<char*>(sq_ptr_) + p.sq_off.array);

        cq_khead_ = reinterpret_cast<uint32_t*>(static_cast<char*>(cq_ptr_) + p.cq_off.head);
        cq_ktail_ = reinterpret_cast<uint32_t*>(static_cast<char*>(cq_ptr_) + p.cq_off.tail);
        cq_kring_mask_ = reinterpret_cast<uint32_t*>(static_cast<char*>(cq_ptr_) + p.cq_off.ring_mask);
        cq_cqes_ = reinterpret_cast<struct io_uring_cqe*>(static_cast<char*>(cq_ptr_) + p.cq_off.cqes);

        sq_entries_ = p.sq_entries > 0 ? p.sq_entries : queue_depth_;
        effective_io_path_ = "io_uring";
        fallback_reason_.clear();
#else
        (void)allow_io_uring;
        effective_io_path_ = "pread_fallback";
        fallback_reason_ = "non_linux_platform";
#endif
    }

    ~AsyncBlockReader() {
        cleanup_ring();
    }

    AsyncBlockReader(const AsyncBlockReader&) = delete;
    AsyncBlockReader& operator=(const AsyncBlockReader&) = delete;

    AsyncBlockReader(AsyncBlockReader&& other) noexcept
        : ring_fd_(other.ring_fd_), queue_depth_(other.queue_depth_),
          effective_io_path_(std::move(other.effective_io_path_)),
          fallback_reason_(std::move(other.fallback_reason_)) {
#ifdef __linux__
        sq_entries_ = other.sq_entries_;
        sq_ring_sz_ = other.sq_ring_sz_;
        cq_ring_sz_ = other.cq_ring_sz_;
        sqes_sz_ = other.sqes_sz_;
        sq_ptr_ = other.sq_ptr_;
        cq_ptr_ = other.cq_ptr_;
        sqes_ = other.sqes_;
        sq_khead_ = other.sq_khead_;
        sq_ktail_ = other.sq_ktail_;
        sq_kring_mask_ = other.sq_kring_mask_;
        sq_karray_ = other.sq_karray_;
        cq_khead_ = other.cq_khead_;
        cq_ktail_ = other.cq_ktail_;
        cq_kring_mask_ = other.cq_kring_mask_;
        cq_cqes_ = other.cq_cqes_;

        other.ring_fd_ = -1;
        other.sq_ptr_ = nullptr;
        other.cq_ptr_ = nullptr;
        other.sqes_ = nullptr;
        other.sq_ring_sz_ = 0;
        other.cq_ring_sz_ = 0;
        other.sqes_sz_ = 0;
#endif
    }

    AsyncBlockReader& operator=(AsyncBlockReader&& other) noexcept {
        if (this != &other) {
            cleanup_ring();
            ring_fd_ = other.ring_fd_;
            queue_depth_ = other.queue_depth_;
            effective_io_path_ = std::move(other.effective_io_path_);
            fallback_reason_ = std::move(other.fallback_reason_);
#ifdef __linux__
            sq_entries_ = other.sq_entries_;
            sq_ring_sz_ = other.sq_ring_sz_;
            cq_ring_sz_ = other.cq_ring_sz_;
            sqes_sz_ = other.sqes_sz_;
            sq_ptr_ = other.sq_ptr_;
            cq_ptr_ = other.cq_ptr_;
            sqes_ = other.sqes_;
            sq_khead_ = other.sq_khead_;
            sq_ktail_ = other.sq_ktail_;
            sq_kring_mask_ = other.sq_kring_mask_;
            sq_karray_ = other.sq_karray_;
            cq_khead_ = other.cq_khead_;
            cq_ktail_ = other.cq_ktail_;
            cq_kring_mask_ = other.cq_kring_mask_;
            cq_cqes_ = other.cq_cqes_;

            other.ring_fd_ = -1;
            other.sq_ptr_ = nullptr;
            other.cq_ptr_ = nullptr;
            other.sqes_ = nullptr;
            other.sq_ring_sz_ = 0;
            other.cq_ring_sz_ = 0;
            other.sqes_sz_ = 0;
#endif
        }
        return *this;
    }

    static void pread_exact(int fd, uint64_t offset, void* dst, size_t nbytes) {
        uint8_t* p = static_cast<uint8_t*>(dst);
        size_t total = 0;
        while (total < nbytes) {
            ssize_t r = ::pread(fd, p + total, nbytes - total, static_cast<off_t>(offset + total));
            if (r < 0) {
                if (errno == EINTR) continue;
                throw std::runtime_error("pread failed: " + std::string(::strerror(errno)));
            }
            if (r == 0) {
                throw std::runtime_error("pread unexpected EOF");
            }
            total += static_cast<size_t>(r);
        }
    }

    void read_batch(const std::vector<ReadReq>& reqs) {
        if (reqs.empty()) return;

#ifdef __linux__
        if (ring_fd_ >= 0) {
            size_t total_reqs = reqs.size();
            size_t req_idx = 0;

            uint32_t max_chunk = (sq_entries_ > 0) ? sq_entries_ : queue_depth_;
            while (req_idx < total_reqs) {
                uint32_t chunk = static_cast<uint32_t>(std::min(static_cast<size_t>(max_chunk), total_reqs - req_idx));
                uint32_t tail = __atomic_load_n(sq_ktail_, __ATOMIC_ACQUIRE);
                uint32_t mask = *sq_kring_mask_;

                for (uint32_t i = 0; i < chunk; ++i) {
                    const auto& req = reqs[req_idx + i];
                    uint32_t index = (tail + i) & mask;
                    struct io_uring_sqe* sqe = &sqes_[index];
                    std::memset(sqe, 0, sizeof(*sqe));
                    sqe->opcode = IORING_OP_READ;
                    sqe->fd = req.fd;
                    sqe->off = req.offset;
                    sqe->addr = reinterpret_cast<uint64_t>(req.dst);
                    sqe->len = static_cast<uint32_t>(req.nbytes);
                    sqe->user_data = static_cast<uint64_t>(req_idx + i);
                    sq_karray_[index] = index;
                }

                __atomic_store_n(sq_ktail_, tail + chunk, __ATOMIC_RELEASE);

                uint32_t to_submit = chunk;
                uint32_t reaped = 0;
                std::vector<uint8_t> done_mask(chunk, 0);
                while (reaped < chunk) {
                    uint32_t min_complete = chunk - reaped;
                    int ret = static_cast<int>(::syscall(
                        __NR_io_uring_enter, ring_fd_, to_submit, min_complete, IORING_ENTER_GETEVENTS, nullptr));
                    if (ret < 0) {
                        int saved_errno = errno;
                        if (saved_errno == EINTR || saved_errno == EAGAIN) continue;
                        // Close ring so pending SQEs/CQEs cannot corrupt subsequent read_batch calls
                        cleanup_ring();
                        effective_io_path_ = "pread_fallback";
                        fallback_reason_ = "io_uring_enter_failed: " + std::string(::strerror(saved_errno));
                        for (uint32_t i = 0; i < chunk; ++i) {
                            if (!done_mask[i]) {
                                const auto& req = reqs[req_idx + i];
                                pread_exact(req.fd, req.offset, req.dst, req.nbytes);
                            }
                        }
                        for (size_t k = req_idx + chunk; k < total_reqs; ++k) {
                            pread_exact(reqs[k].fd, reqs[k].offset, reqs[k].dst, reqs[k].nbytes);
                        }
                        return;
                    }
                    uint32_t submitted = static_cast<uint32_t>(ret);
                    to_submit = (submitted >= to_submit) ? 0u : (to_submit - submitted);

                    uint32_t head = __atomic_load_n(cq_khead_, __ATOMIC_ACQUIRE);
                    uint32_t cq_tail = __atomic_load_n(cq_ktail_, __ATOMIC_ACQUIRE);

                    try {
                        while (head != cq_tail && reaped < chunk) {
                            uint32_t c_idx = head & (*cq_kring_mask_);
                            struct io_uring_cqe* cqe = &cq_cqes_[c_idx];
                            uint64_t udata = cqe->user_data;
                            int32_t res = cqe->res;

                            if (udata >= req_idx && udata < req_idx + chunk) {
                                done_mask[udata - req_idx] = 1;
                            }
                            head++;
                            reaped++;
                            if (udata < total_reqs) {
                                const auto& req = reqs[udata];
                                if (res < 0) {
                                    pread_exact(req.fd, req.offset, req.dst, req.nbytes);
                                } else if (static_cast<size_t>(res) < req.nbytes) {
                                    size_t done = static_cast<size_t>(res);
                                    pread_exact(req.fd, req.offset + done, static_cast<uint8_t*>(req.dst) + done, req.nbytes - done);
                                }
                            }
                        }
                        __atomic_store_n(cq_khead_, head, __ATOMIC_RELEASE);
                    } catch (...) {
                        __atomic_store_n(cq_khead_, head, __ATOMIC_RELEASE);
                        cleanup_ring();
                        effective_io_path_ = "pread_fallback";
                        fallback_reason_ = "io_uring_cqe_fallback_failed";
                        throw;
                    }
                }
                req_idx += chunk;
            }
            return;
        }
#endif

        // Pread fallback path
        for (const auto& req : reqs) {
            pread_exact(req.fd, req.offset, req.dst, req.nbytes);
        }
    }

    // Opt-in 4 KiB aligned O_DIRECT-safe reader handling arbitrary offset/length & non-4K EOF via bounce slice
    void read_direct_aligned(int fd, uint64_t offset, void* dst, size_t nbytes, AlignedPinnedBuffer& bounce) {
        if (nbytes == 0) return;
        uint64_t aligned_start = (offset / 4096ULL) * 4096ULL;
        uint64_t end = offset + nbytes;
        uint64_t aligned_end = ((end + 4095ULL) / 4096ULL) * 4096ULL;
        size_t aligned_bytes = static_cast<size_t>(aligned_end - aligned_start);
        size_t head_skip = static_cast<size_t>(offset - aligned_start);
        size_t min_needed = head_skip + nbytes;

        if (bounce.capacity() < aligned_bytes) {
            bounce.allocate(aligned_bytes, false);
        }

        uint8_t* bp = static_cast<uint8_t*>(bounce.data());
        size_t total = 0;
        while (total < min_needed) {
            size_t rem_aligned = ((aligned_bytes - total + 4095ULL) / 4096ULL) * 4096ULL;
            if (total + rem_aligned > bounce.capacity()) {
                rem_aligned = bounce.capacity() - total;
            }
            ssize_t r = ::pread(fd, bp + total, rem_aligned, static_cast<off_t>(aligned_start + total));
            if (r < 0) {
                if (errno == EINTR) continue;
                throw std::runtime_error("read_direct_aligned pread failed: " + std::string(::strerror(errno)));
            }
            if (r == 0) {
                throw std::runtime_error("read_direct_aligned unexpected EOF");
            }
            total += static_cast<size_t>(r);
        }

        std::memcpy(dst, bp + head_skip, nbytes);
    }

    const std::string& effective_io_path() const { return effective_io_path_; }
    const std::string& fallback_reason() const { return fallback_reason_; }
    bool has_io_uring() const { return ring_fd_ >= 0; }
    uint32_t queue_depth() const { return queue_depth_; }
};

} // namespace ink
