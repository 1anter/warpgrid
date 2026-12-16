#pragma once

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <limits>
#include <new>
#include <stdexcept>
#include <string>
#include <vector>
#ifdef _WIN32
#include <malloc.h>
#include "win32_compat.hpp"
#else
#include <fcntl.h>
#include <sys/types.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

#include "expert_offload.hpp"

#ifdef __linux__
#include <sys/syscall.h>
#include <sys/mman.h>
#include <sys/uio.h>
#include <linux/io_uring.h>

#ifndef __NR_io_uring_setup
#define __NR_io_uring_setup 425
#endif
#ifndef __NR_io_uring_enter
#define __NR_io_uring_enter 426
#endif
#ifndef __NR_io_uring_register
#define __NR_io_uring_register 427
#endif
#ifndef IORING_REGISTER_BUFFERS
#define IORING_REGISTER_BUFFERS 0
#endif
#ifndef IORING_UNREGISTER_BUFFERS
#define IORING_UNREGISTER_BUFFERS 1
#endif
#ifndef IORING_OP_READ_FIXED
#define IORING_OP_READ_FIXED 4
#endif
#endif

#if !defined(WARPGRID_NO_CUDA) && !defined(WARPGRID_METAL) && !defined(WARPGRID_ROCM)
#include <cuda_runtime.h>
#endif

namespace ink {

// Portable fixed-buffer descriptor (never exposes POSIX struct iovec outside Linux).
struct FixedBufferSpan {
    void* data = nullptr;
    size_t len = 0;
};

struct AsyncCompletion {
    uint64_t user_data = 0;
    int32_t res = 0;
};

// 4096-byte aligned RAII buffer with optional CUDA host pinned registration
class AlignedPinnedBuffer {
    void* ptr_ = nullptr;
    size_t size_ = 0;
    size_t capacity_ = 0;
    bool is_pinned_ = false;
    void* dev_ptr_ = nullptr;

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
        : ptr_(other.ptr_), size_(other.size_), capacity_(other.capacity_), is_pinned_(other.is_pinned_), dev_ptr_(other.dev_ptr_) {
        other.ptr_ = nullptr;
        other.size_ = 0;
        other.capacity_ = 0;
        other.is_pinned_ = false;
        other.dev_ptr_ = nullptr;
    }

    AlignedPinnedBuffer& operator=(AlignedPinnedBuffer&& other) noexcept {
        if (this != &other) {
            release();
            ptr_ = other.ptr_;
            size_ = other.size_;
            capacity_ = other.capacity_;
            is_pinned_ = other.is_pinned_;
            dev_ptr_ = other.dev_ptr_;
            other.ptr_ = nullptr;
            other.size_ = 0;
            other.capacity_ = 0;
            other.is_pinned_ = false;
            other.dev_ptr_ = nullptr;
        }
        return *this;
    }

    void allocate(size_t bytes, bool pin_if_cuda = true, bool mapped_if_cuda = false) {
        release();
        if (bytes == 0) return;

        // 4096-byte aligned allocation for O_DIRECT compatibility
        size_t aligned_bytes = ((bytes + 4095ULL) / 4096ULL) * 4096ULL;
        void* p = nullptr;
#ifdef _WIN32
        p = _aligned_malloc(aligned_bytes, 4096);
        if (!p) {
            throw std::bad_alloc();
        }
#else
        int ret = ::posix_memalign(&p, 4096, aligned_bytes);
        if (ret != 0 || !p) {
            throw std::bad_alloc();
        }
#endif
        ptr_ = p;
        size_ = bytes;
        capacity_ = aligned_bytes;

#if !defined(WARPGRID_NO_CUDA) && !defined(WARPGRID_METAL) && !defined(WARPGRID_ROCM)
        if (pin_if_cuda) {
            unsigned int flags = mapped_if_cuda ? cudaHostRegisterMapped : cudaHostRegisterDefault;
            cudaError_t err = cudaHostRegister(ptr_, capacity_, flags);
            if (err != cudaSuccess && mapped_if_cuda) {
                cudaGetLastError();
                err = cudaHostRegister(ptr_, capacity_, cudaHostRegisterDefault);
                mapped_if_cuda = false;
            }
            if (err == cudaSuccess) {
                is_pinned_ = true;
                if (mapped_if_cuda) {
                    void* dp = nullptr;
                    if (cudaHostGetDevicePointer(&dp, ptr_, 0) == cudaSuccess && dp != nullptr) {
                        dev_ptr_ = dp;
                    } else {
                        cudaGetLastError();
                        dev_ptr_ = nullptr;
                    }
                }
            } else {
                cudaGetLastError();
                is_pinned_ = false;
            }
        }
#else
        (void)pin_if_cuda;
        (void)mapped_if_cuda;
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
#ifdef _WIN32
            _aligned_free(ptr_);
#else
            std::free(ptr_);
#endif
            ptr_ = nullptr;
        }
        size_ = 0;
        capacity_ = 0;
        is_pinned_ = false;
        dev_ptr_ = nullptr;
    }

    void* data() { return ptr_; }
    const void* data() const { return ptr_; }
    void* device_ptr() { return dev_ptr_; }
    const void* device_ptr() const { return dev_ptr_; }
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
    bool fixed_buffers_registered_ = false;
    std::string fixed_buffers_reason_;
    std::vector<FixedBufferSpan> registered_spans_;
    uint32_t async_inflight_ = 0;
    std::deque<AsyncCompletion> fallback_completions_;

    struct PendingAsyncOp {
        uint64_t user_data = 0;
        ExpertFileRange req{};
    };
    std::vector<PendingAsyncOp> pending_async_;

#ifdef __linux__
    std::function<int(int, unsigned, unsigned, unsigned)> enter_hook_for_test_;
#endif

    bool is_valid_fixed_slice(int buf_index, const void* dst, size_t nbytes) const noexcept {
        if (!fixed_buffers_registered_ || buf_index < 0 ||
            static_cast<size_t>(buf_index) >= registered_spans_.size() || !dst) {
            return false;
        }
        const auto& sp = registered_spans_[static_cast<size_t>(buf_index)];
        const uintptr_t base = reinterpret_cast<uintptr_t>(sp.data);
        const uintptr_t end = base + sp.len;
        const uintptr_t p = reinterpret_cast<uintptr_t>(dst);
        if (p < base || p > end) return false;
        return nbytes <= static_cast<size_t>(end - p);
    }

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

    int io_uring_enter_call(unsigned to_submit, unsigned min_complete, unsigned flags) {
        if (enter_hook_for_test_) {
            return enter_hook_for_test_(ring_fd_, to_submit, min_complete, flags);
        }
        return static_cast<int>(::syscall(
            __NR_io_uring_enter, ring_fd_, to_submit, min_complete, flags, nullptr));
    }

    static int32_t pread_remaining_async(int fd, uint64_t offset, uint8_t* dst,
                                         size_t expected, size_t done,
                                         bool allow_short_on_pipe_einval) noexcept {
        while (done < expected) {
            const ssize_t n = ::pread(fd, dst + done, expected - done,
                                      static_cast<off_t>(offset + done));
            if (n > 0) {
                done += static_cast<size_t>(n);
                continue;
            }
            if (n == 0) {
                break; // EOF before expected
            }
            const int err = errno;
            if (err == EINTR) continue;
            if (allow_short_on_pipe_einval && done > 0 && (err == ESPIPE || err == EINVAL)) {
                break;
            }
            return -((err > 0) ? err : EIO);
        }
        return static_cast<int32_t>(
            std::min<size_t>(done, static_cast<size_t>(std::numeric_limits<int32_t>::max())));
    }

    AsyncCompletion complete_pending_async(uint64_t user_data, int32_t res, bool allow_fallback) {
        ExpertFileRange req{};
        bool found = false;
        for (auto it = pending_async_.begin(); it != pending_async_.end(); ++it) {
            if (it->user_data == user_data) {
                req = it->req;
                pending_async_.erase(it);
                found = true;
                break;
            }
        }
        if (!found || !allow_fallback) {
            return AsyncCompletion{user_data, res};
        }
        const size_t expected = req.size;
        if (res > 0 && static_cast<size_t>(res) == expected) {
            return AsyncCompletion{user_data, res};
        }
        // Short completion (0 < res < expected): complete remaining tail via fallback_fd (or req.fd).
        if (res > 0 && static_cast<size_t>(res) < expected) {
            const bool has_fb = (req.fallback_fd >= 0);
            const int fb_fd = has_fb ? req.fallback_fd : req.fd;
            const int32_t final_res = pread_remaining_async(
                fb_fd, req.offset, req.dst, expected, static_cast<size_t>(res), !has_fb);
            return AsyncCompletion{user_data, final_res};
        }
        // O_DIRECT -EINVAL or unsupported/transient async error with buffered fallback_fd (expert_offload.hpp:74).
        if (req.fallback_fd >= 0 &&
            (res == -EINVAL || res == -EOPNOTSUPP || res == -ENOSYS || res == -EPERM || res == -EAGAIN)) {
            const int32_t final_res = pread_remaining_async(
                req.fallback_fd, req.offset, req.dst, expected, 0u, false);
            return AsyncCompletion{user_data, final_res};
        }
        return AsyncCompletion{user_data, res};
    }

    size_t reap_ready_cqes(std::vector<AsyncCompletion>* out, bool preserve) {
        if (ring_fd_ < 0 || !cq_khead_ || !cq_ktail_ || !cq_kring_mask_ || !cq_cqes_) {
            return 0;
        }
        size_t reaped = 0;
        uint32_t head = __atomic_load_n(cq_khead_, __ATOMIC_ACQUIRE);
        uint32_t tail = __atomic_load_n(cq_ktail_, __ATOMIC_ACQUIRE);
        while (head != tail) {
            uint32_t c_idx = head & (*cq_kring_mask_);
            struct io_uring_cqe* cqe = &cq_cqes_[c_idx];
            const uint64_t udata = cqe->user_data;
            const int32_t res = cqe->res;
            ++head;
            ++reaped;
            if (async_inflight_ > 0) --async_inflight_;
            AsyncCompletion comp = complete_pending_async(udata, res, preserve);
            if (preserve) {
                if (out) out->push_back(comp);
                else fallback_completions_.push_back(comp);
            }
        }
        __atomic_store_n(cq_khead_, head, __ATOMIC_RELEASE);
        return reaped;
    }
#endif

    void cleanup_ring(bool preserve_completions = false, int failure_errno = EIO) {
#ifdef __linux__
        int drain_errno = 0;
        if (ring_fd_ >= 0 && async_inflight_ > 0) {
            // Drain pending async CQEs before tearing down ring/buffers (prevents kernel DMA UAF).
            // When preserve_completions==true, move drained completions into fallback_completions_
            // (never discard them) and synthesize error completions for any uncompleted inflight ops.
            (void)reap_ready_cqes(nullptr, preserve_completions);
            int retries = 0;
            int zero_progress = 0;
            while (async_inflight_ > 0) {
                const int ret = io_uring_enter_call(0u, 1u, IORING_ENTER_GETEVENTS);
                if (ret < 0) {
                    const int err = errno;
                    if (err == EINTR) continue;
                    if (err == EAGAIN || err == EBUSY) {
                        if (++retries <= 8) continue;
                    }
                    drain_errno = (err > 0) ? err : EIO;
                    break;
                }
                retries = 0;
                const size_t got = reap_ready_cqes(nullptr, preserve_completions);
                if (got == 0) {
                    if (++zero_progress > 8) {
                        drain_errno = EIO;
                        break;
                    }
                } else {
                    zero_progress = 0;
                }
            }
        }
        if (preserve_completions && !pending_async_.empty()) {
            const int err_code = (drain_errno > 0) ? drain_errno : ((failure_errno > 0) ? failure_errno : EIO);
            const int32_t err_res = -static_cast<int32_t>(err_code);
            for (const auto& op : pending_async_) {
                fallback_completions_.push_back(AsyncCompletion{op.user_data, err_res});
            }
        }
        pending_async_.clear();
        async_inflight_ = 0;
        if (ring_fd_ >= 0 && fixed_buffers_registered_) {
            (void)::syscall(__NR_io_uring_register, ring_fd_, IORING_UNREGISTER_BUFFERS, nullptr, 0);
            fixed_buffers_registered_ = false;
            registered_spans_.clear();
        }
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
#else
        (void)preserve_completions;
        (void)failure_errno;
        pending_async_.clear();
        async_inflight_ = 0;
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
        pending_async_.reserve(sq_entries_);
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
          fallback_reason_(std::move(other.fallback_reason_)),
          fixed_buffers_registered_(other.fixed_buffers_registered_),
          fixed_buffers_reason_(std::move(other.fixed_buffers_reason_)),
          registered_spans_(std::move(other.registered_spans_)),
          async_inflight_(other.async_inflight_),
          fallback_completions_(std::move(other.fallback_completions_)),
          pending_async_(std::move(other.pending_async_)) {
        other.fixed_buffers_registered_ = false;
        other.async_inflight_ = 0;
        other.pending_async_.clear();
#ifdef __linux__
        enter_hook_for_test_ = std::move(other.enter_hook_for_test_);
        other.enter_hook_for_test_ = nullptr;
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
            fixed_buffers_registered_ = other.fixed_buffers_registered_;
            fixed_buffers_reason_ = std::move(other.fixed_buffers_reason_);
            registered_spans_ = std::move(other.registered_spans_);
            async_inflight_ = other.async_inflight_;
            fallback_completions_ = std::move(other.fallback_completions_);
            pending_async_ = std::move(other.pending_async_);
            other.fixed_buffers_registered_ = false;
            other.async_inflight_ = 0;
            other.pending_async_.clear();
#ifdef __linux__
            enter_hook_for_test_ = std::move(other.enter_hook_for_test_);
            other.enter_hook_for_test_ = nullptr;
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

    // SPEC-16B: Register a small immutable staging arena (<= 4 MiB recommended under default 8 MiB RLIMIT_MEMLOCK)
    // for zero-repinning IORING_OP_READ_FIXED submissions. Decoupled from cudaHostRegister.
    bool register_fixed_buffers(const std::vector<FixedBufferSpan>& spans) {
        unregister_fixed_buffers();
        if (spans.empty()) {
            fixed_buffers_reason_ = "empty_spans";
            return false;
        }
#ifdef __linux__
        if (ring_fd_ < 0) {
            fixed_buffers_reason_ = "io_uring_unavailable";
            return false;
        }
        constexpr size_t kMaxIov = 1024;
        if (spans.size() > kMaxIov) {
            fixed_buffers_reason_ = "exceeds_uio_maxiov";
            return false;
        }
        std::vector<struct iovec> iovs(spans.size());
        for (size_t i = 0; i < spans.size(); ++i) {
            if (!spans[i].data || spans[i].len == 0) {
                fixed_buffers_reason_ = "invalid_span";
                return false;
            }
            iovs[i].iov_base = spans[i].data;
            iovs[i].iov_len = spans[i].len;
        }
        int ret = static_cast<int>(::syscall(
            __NR_io_uring_register, ring_fd_, IORING_REGISTER_BUFFERS,
            iovs.data(), static_cast<unsigned int>(iovs.size())));
        if (ret < 0) {
            fixed_buffers_reason_ = "io_uring_register_failed: " + std::string(::strerror(errno));
            return false;
        }
        registered_spans_ = spans;
        fixed_buffers_registered_ = true;
        fixed_buffers_reason_.clear();
        return true;
#else
        (void)spans;
        fixed_buffers_reason_ = "non_linux_platform";
        return false;
#endif
    }

    void unregister_fixed_buffers() {
#ifdef __linux__
        if (ring_fd_ >= 0 && fixed_buffers_registered_) {
            (void)::syscall(__NR_io_uring_register, ring_fd_, IORING_UNREGISTER_BUFFERS, nullptr, 0);
        }
#endif
        fixed_buffers_registered_ = false;
        registered_spans_.clear();
    }

    // SPEC-16B: Non-blocking single-piece submission over shared ink::ExpertFileRange
    // (for PieceIoCoordinator priority scheduling). Returns true if submitted (in-flight or
    // queued for completion), false if ring is currently full.
    bool submit_expert_range_async(const ExpertFileRange& req, uint64_t user_data) {
        if (req.fd < 0 || !req.dst || req.size == 0 ||
            req.offset > uint64_t(INT64_MAX) || req.size - 1 > uint64_t(INT64_MAX) - req.offset) {
            throw std::out_of_range("Invalid async expert file range");
        }
#ifdef __linux__
        constexpr size_t kMaxSingleIoBytes = 0x7ffff000ULL; // Linux MAX_RW_COUNT
        if (ring_fd_ >= 0 && req.size <= kMaxSingleIoBytes) {
            uint32_t head = __atomic_load_n(sq_khead_, __ATOMIC_ACQUIRE);
            uint32_t tail = __atomic_load_n(sq_ktail_, __ATOMIC_ACQUIRE);
            // Guard both SQ capacity and CQ capacity via async_inflight_ (fixes H1/M2)
            if ((tail - head) >= sq_entries_ || async_inflight_ >= sq_entries_) {
                return false;
            }
            uint32_t mask = *sq_kring_mask_;
            uint32_t index = tail & mask;
            struct io_uring_sqe* sqe = &sqes_[index];
            std::memset(sqe, 0, sizeof(*sqe));
            if (is_valid_fixed_slice(req.buf_index, req.dst, req.size)) {
                sqe->opcode = IORING_OP_READ_FIXED;
                sqe->buf_index = static_cast<uint16_t>(req.buf_index);
            } else {
                sqe->opcode = IORING_OP_READ;
            }
            sqe->fd = req.fd;
            sqe->off = req.offset;
            sqe->addr = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(req.dst));
            sqe->len = static_cast<uint32_t>(req.size);
            sqe->user_data = user_data;
            sq_karray_[index] = index;

            __atomic_store_n(sq_ktail_, tail + 1, __ATOMIC_RELEASE);
            int last_errno = EIO;
            for (int tries = 0; tries < 8; ++tries) {
                int ret = io_uring_enter_call(1u, 0u, 0u);
                if (ret > 0) {
                    ++async_inflight_;
                    pending_async_.push_back(PendingAsyncOp{user_data, req});
                    return true;
                }
                if (ret == 0) {
                    last_errno = EAGAIN;
                    continue;
                }
                last_errno = (errno > 0) ? errno : EIO;
                if (last_errno == EINTR || last_errno == EAGAIN || last_errno == EBUSY) continue;
                break;
            }
            // Fatal io_uring_enter error or >8 EAGAIN/EBUSY retries AFTER publishing SQE:
            // Preserve drained in-flight completions (and fail any uncompleted ones with -last_errno)
            // into fallback_completions_ before tearing down ring so callers never hang and the
            // unsubmitted SQE can never be flushed into a freed dst on a future submit!
            cleanup_ring(/*preserve_completions=*/true, last_errno);
            effective_io_path_ = "pread_fallback";
            fallback_reason_ = "submit_async_enter_failed";
        }
#endif
        // Portable synchronous fallback via shared ExpertReadBatch<1> (stores completion for poll_completions)
        AsyncCompletion c{};
        c.user_data = user_data;
        try {
            const int read_fd = (req.fallback_fd >= 0) ? req.fallback_fd : req.fd;
            ExpertReadBatch<1> batch(req.dst, req.size);
            batch.file(read_fd, req.offset, 0, req.size, req.priority, req.buf_index, req.fallback_fd);
            const auto stats = batch.execute();
            c.res = static_cast<int32_t>(
                std::min<uint64_t>(stats.file_bytes, static_cast<uint64_t>(std::numeric_limits<int32_t>::max())));
        } catch (const std::system_error& e) {
            c.res = (e.code().value() > 0) ? -e.code().value() : -EIO;
        } catch (...) {
            c.res = -EIO;
        }
        fallback_completions_.push_back(c);
        return true;
    }

    // SPEC-16B: Non-blocking (min_wait==0) or wait-for-N CQE polling.
    size_t poll_completions(std::vector<AsyncCompletion>& out, uint32_t min_wait = 0) {
        size_t added = 0;
        while (!fallback_completions_.empty()) {
            out.push_back(fallback_completions_.front());
            fallback_completions_.pop_front();
            ++added;
        }
#ifdef __linux__
        if (ring_fd_ >= 0 && async_inflight_ > 0) {
            added += reap_ready_cqes(&out, /*preserve=*/true);
            if (async_inflight_ > 0 && added < min_wait) {
                uint32_t want = std::min(min_wait - static_cast<uint32_t>(added), async_inflight_);
                int enter_errno = 0;
                int retries = 0;
                bool enter_failed = false;
                for (;;) {
                    int ret = io_uring_enter_call(0u, want, IORING_ENTER_GETEVENTS);
                    if (ret >= 0) break;
                    int err = errno;
                    if (err == EINTR) continue;
                    if (err == EAGAIN || err == EBUSY) {
                        if (++retries <= 8) continue;
                    }
                    enter_errno = (err > 0) ? err : EIO;
                    enter_failed = true;
                    break;
                }
                added += reap_ready_cqes(&out, /*preserve=*/true);
                if (enter_failed && async_inflight_ > 0) {
                    cleanup_ring(/*preserve_completions=*/true, enter_errno);
                    effective_io_path_ = "pread_fallback";
                    fallback_reason_ = "poll_async_enter_failed: " + std::string(::strerror(enter_errno));
                    while (!fallback_completions_.empty()) {
                        out.push_back(fallback_completions_.front());
                        fallback_completions_.pop_front();
                        ++added;
                    }
                }
            }
        }
#else
        (void)min_wait;
#endif
        return added;
    }

#ifdef __linux__
    // Deterministic test hook for injecting io_uring_enter errors/retries without UB.
    void set_enter_hook_for_test(std::function<int(int, unsigned, unsigned, unsigned)> fn) {
        enter_hook_for_test_ = std::move(fn);
    }
#endif

private:
#ifdef __linux__
    // Drain all submitted in-flight read CQEs before tearing down the ring so the kernel
    // is guaranteed finished writing to every destination buffer before returning to caller.
    void drain_inflight_reads(size_t req_idx, uint32_t chunk,
                              uint32_t submitted_total, uint32_t& reaped,
                              uint32_t to_submit, bool issue_async_cancel,
                              std::vector<uint8_t>& done_mask,
                              int64_t* out_results) noexcept {
        constexpr uint64_t kCancelUserData = std::numeric_limits<uint64_t>::max();
        auto reap_available = [&](bool& cancel_pending) noexcept {
            uint32_t head = __atomic_load_n(cq_khead_, __ATOMIC_ACQUIRE);
            uint32_t cq_tail = __atomic_load_n(cq_ktail_, __ATOMIC_ACQUIRE);
            while (head != cq_tail) {
                uint32_t c_idx = head & (*cq_kring_mask_);
                struct io_uring_cqe* cqe = &cq_cqes_[c_idx];
                uint64_t udata = cqe->user_data;
                int32_t res = cqe->res;
                if (udata == kCancelUserData) {
                    cancel_pending = false;
                } else if (udata >= req_idx && udata < req_idx + chunk) {
                    size_t rel = static_cast<size_t>(udata - req_idx);
                    if (!done_mask[rel]) {
                        done_mask[rel] = 1;
                        out_results[udata] = static_cast<int64_t>(res);
                        reaped++;
                    }
                }
                head++;
            }
            __atomic_store_n(cq_khead_, head, __ATOMIC_RELEASE);
        };

        bool cancel_pending = false;
        reap_available(cancel_pending);
        if (reaped >= submitted_total) return;

        uint32_t cancel_to_submit = 0;
#if defined(IORING_ASYNC_CANCEL_ALL) && defined(IORING_ASYNC_CANCEL_ANY)
        if (issue_async_cancel && to_submit == 0 && sq_entries_ > 0) {
            uint32_t sq_head = __atomic_load_n(sq_khead_, __ATOMIC_ACQUIRE);
            uint32_t sq_tail = __atomic_load_n(sq_ktail_, __ATOMIC_ACQUIRE);
            if ((sq_tail - sq_head) < sq_entries_) {
                uint32_t mask = *sq_kring_mask_;
                uint32_t index = sq_tail & mask;
                struct io_uring_sqe* sqe = &sqes_[index];
                std::memset(sqe, 0, sizeof(*sqe));
                sqe->opcode = IORING_OP_ASYNC_CANCEL;
                sqe->cancel_flags = IORING_ASYNC_CANCEL_ALL | IORING_ASYNC_CANCEL_ANY;
                sqe->user_data = kCancelUserData;
                sq_karray_[index] = index;
                __atomic_store_n(sq_ktail_, sq_tail + 1u, __ATOMIC_RELEASE);
                cancel_to_submit = 1;
                cancel_pending = true;
            }
        }
#else
        (void)issue_async_cancel;
        (void)to_submit;
#endif

        uint32_t drain_eagain = 0;
        while (reaped < submitted_total || cancel_pending) {
            uint32_t min_complete = (submitted_total > reaped) ? (submitted_total - reaped) : 1u;
            int ret = static_cast<int>(::syscall(
                __NR_io_uring_enter, ring_fd_, cancel_to_submit, min_complete, IORING_ENTER_GETEVENTS, nullptr));
            if (ret < 0) {
                int err = errno;
                if (err == EINTR) continue;
                if (err == EAGAIN && ++drain_eagain <= 64u) continue;
                break;
            }
            drain_eagain = 0;
            if (cancel_to_submit > 0 && ret > 0) {
                uint32_t sub = std::min(static_cast<uint32_t>(ret), cancel_to_submit);
                cancel_to_submit -= sub;
            }
            reap_available(cancel_pending);
        }
    }
#endif

public:
    // Batched transport hook for ink::ExpertReadBatch<N>::execute_batched(...).
    // Returns true if io_uring (or cancellation) populated out_results[0..count), or false if
    // io_uring is unavailable/disabled and the caller should fall back to pread.
    bool submit_expert_ranges(const ExpertFileRange* ranges, size_t count,
                              int64_t* out_results,
                              const std::atomic<bool>* cancel = nullptr) {
        if (count == 0) return true;
        if (cancel && cancel->load(std::memory_order_acquire)) {
            for (size_t i = 0; i < count; ++i) out_results[i] = -ECANCELED;
            return true;
        }
#ifdef __linux__
        if (ring_fd_ >= 0 && async_inflight_ == 0) {
            constexpr size_t kMaxSingleIoBytes = 0x7ffff000ULL; // Linux MAX_RW_COUNT
            constexpr uint32_t kMaxEagainRetries = 16u;
            size_t req_idx = 0;
            uint32_t max_chunk = (sq_entries_ > 0) ? sq_entries_ : queue_depth_;
            std::vector<uint8_t> done_mask;
            done_mask.reserve(std::min<size_t>(max_chunk, count));

            while (req_idx < count) {
                if (cancel && cancel->load(std::memory_order_acquire)) {
                    for (size_t k = req_idx; k < count; ++k) out_results[k] = -ECANCELED;
                    return true;
                }
                uint32_t chunk = static_cast<uint32_t>(std::min(static_cast<size_t>(max_chunk), count - req_idx));
                // Pre-allocate done_mask BEFORE advancing sq_ktail_ so allocation cannot leave dangling SQEs
                done_mask.assign(chunk, 0);

                uint32_t tail = __atomic_load_n(sq_ktail_, __ATOMIC_ACQUIRE);
                uint32_t mask = *sq_kring_mask_;

                for (uint32_t i = 0; i < chunk; ++i) {
                    const auto& req = ranges[req_idx + i];
                    uint32_t index = (tail + i) & mask;
                    struct io_uring_sqe* sqe = &sqes_[index];
                    std::memset(sqe, 0, sizeof(*sqe));
                    const size_t io_len = std::min(req.size, kMaxSingleIoBytes);
                    if (is_valid_fixed_slice(req.buf_index, req.dst, io_len)) {
                        sqe->opcode = IORING_OP_READ_FIXED;
                        sqe->buf_index = static_cast<uint16_t>(req.buf_index);
                    } else {
                        sqe->opcode = IORING_OP_READ;
                    }
                    sqe->fd = req.fd;
                    sqe->off = req.offset;
                    sqe->addr = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(req.dst));
                    sqe->len = static_cast<uint32_t>(io_len);
                    sqe->user_data = static_cast<uint64_t>(req_idx + i);
                    sq_karray_[index] = index;
                }

                __atomic_store_n(sq_ktail_, tail + chunk, __ATOMIC_RELEASE);

                uint32_t to_submit = chunk;
                uint32_t submitted_total = 0;
                uint32_t reaped = 0;
                uint32_t eagain_retries = 0;

                auto abort_and_teardown = [&](bool is_cancel, int64_t fill_errno) {
                    drain_inflight_reads(req_idx, chunk, submitted_total, reaped, to_submit,
                                         is_cancel, done_mask, out_results);
                    cleanup_ring();
                    effective_io_path_ = "pread_fallback";
                    fallback_reason_ = is_cancel
                        ? "io_uring_cancelled"
                        : ("io_uring_enter_failed: " + std::string(::strerror(static_cast<int>(-fill_errno))));
                    for (uint32_t i = 0; i < chunk; ++i) {
                        if (!done_mask[i]) out_results[req_idx + i] = fill_errno;
                    }
                    for (size_t k = req_idx + chunk; k < count; ++k) {
                        out_results[k] = fill_errno;
                    }
                    if (is_cancel) {
                        // Ensure caller observes cancellation even if all submitted SQEs finished during drain
                        bool any_canceled = false;
                        for (size_t k = req_idx; k < count; ++k) {
                            if (out_results[k] == -ECANCELED) { any_canceled = true; break; }
                        }
                        if (!any_canceled) out_results[req_idx + chunk - 1] = -ECANCELED;
                    }
                };

                while (reaped < chunk) {
                    uint32_t min_complete = chunk - reaped;
                    int ret = static_cast<int>(::syscall(
                        __NR_io_uring_enter, ring_fd_, to_submit, min_complete, IORING_ENTER_GETEVENTS, nullptr));
                    if (ret < 0) {
                        int saved_errno = errno;
                        if (saved_errno == EINTR) {
                            if (cancel && cancel->load(std::memory_order_acquire)) {
                                abort_and_teardown(true, -ECANCELED);
                                return true;
                            }
                            continue;
                        }
                        if (saved_errno == EAGAIN) {
                            if (cancel && cancel->load(std::memory_order_acquire)) {
                                abort_and_teardown(true, -ECANCELED);
                                return true;
                            }
                            if (++eagain_retries <= kMaxEagainRetries) continue;
                        }
                        abort_and_teardown(false, -static_cast<int64_t>(saved_errno));
                        return true;
                    }
                    eagain_retries = 0;
                    uint32_t newly_submitted = std::min(static_cast<uint32_t>(ret), to_submit);
                    submitted_total += newly_submitted;
                    to_submit -= newly_submitted;

                    uint32_t head = __atomic_load_n(cq_khead_, __ATOMIC_ACQUIRE);
                    uint32_t cq_tail = __atomic_load_n(cq_ktail_, __ATOMIC_ACQUIRE);
                    while (head != cq_tail && reaped < chunk) {
                        uint32_t c_idx = head & (*cq_kring_mask_);
                        struct io_uring_cqe* cqe = &cq_cqes_[c_idx];
                        uint64_t udata = cqe->user_data;
                        int32_t res = cqe->res;
                        if (udata >= req_idx && udata < req_idx + chunk) {
                            size_t rel = static_cast<size_t>(udata - req_idx);
                            if (!done_mask[rel]) {
                                done_mask[rel] = 1;
                                out_results[udata] = static_cast<int64_t>(res);
                                reaped++;
                            }
                        }
                        head++;
                    }
                    __atomic_store_n(cq_khead_, head, __ATOMIC_RELEASE);

                    if (reaped < chunk && cancel && cancel->load(std::memory_order_acquire)) {
                        abort_and_teardown(true, -ECANCELED);
                        return true;
                    }
                }
                req_idx += chunk;
            }
            return true;
        }
#else
        (void)ranges;
        (void)out_results;
#endif
        return false;
    }

    auto batch_transport(const std::atomic<bool>* cancel = nullptr) {
        return [this, cancel](const ExpertFileRange* ranges, size_t count, int64_t* results) -> bool {
            return this->submit_expert_ranges(ranges, count, results, cancel);
        };
    }

    const std::string& effective_io_path() const { return effective_io_path_; }
    const std::string& fallback_reason() const { return fallback_reason_; }
    bool has_io_uring() const { return ring_fd_ >= 0; }
    bool has_fixed_buffers() const { return fixed_buffers_registered_; }
    const std::string& fixed_buffers_reason() const { return fixed_buffers_reason_; }
    uint32_t async_inflight() const { return async_inflight_; }
    uint32_t queue_depth() const { return queue_depth_; }
};

} // namespace ink
