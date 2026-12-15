#pragma once
#include <algorithm>
#include <array>
#include <cerrno>
#include <condition_variable>
#include <cstdint>
#include <cstring>
#include <exception>
#include <functional>
#include <limits>
#include <mutex>
#include <stdexcept>
#include <system_error>
#include <thread>
#include <utility>
#include <vector>
#ifdef _WIN32
#include "win32_compat.hpp"
#else
#include <unistd.h>
#endif

namespace ink {

template<class Budget, class Stride>
inline int expert_slot_count(Budget budget, Stride stride, int limit) {
    if (!(budget > 0) || !(stride > 0) || limit <= 0) return 0;
    const auto count = budget / stride;
    return count >= static_cast<decltype(count)>(limit) ? limit : static_cast<int>(count);
}

template<class Free, class Eligible, class Frequency, class Stamp>
int expert_victim(int count, Free free_slot, Eligible eligible, Frequency frequency, Stamp stamp) {
    int best = -1;
    for (int slot = 0; slot < count; ++slot) {
        if (free_slot(slot)) return slot;
        if (!eligible(slot)) continue;
        if (best < 0 || frequency(slot) < frequency(best) ||
            (frequency(slot) == frequency(best) && stamp(slot) < stamp(best))) best = slot;
    }
    return best;
}

template<class Fill, class Rollback>
void replace_expert_slot(int& owner, int key, Fill fill, Rollback rollback) {
    owner = -1;
    try {
        fill();
    } catch (...) {
        rollback();
        throw;
    }
    owner = key;
}

template<class Fill>
void replace_expert_slot(int& owner, int key, Fill fill) {
    replace_expert_slot(owner, key, std::move(fill), [] {});
}

struct ExpertReadStats {
    uint64_t file_bytes = 0;
    uint64_t mapped_bytes = 0;
    uint64_t reused_bytes = 0;
};

struct ExpertFileRange {
    int fd = -1;
    uint64_t offset = 0;
    uint8_t* dst = nullptr;
    size_t size = 0;
    uint8_t priority = 0;   // 0 = highest (Demand), 1 = Predicted, 2 = Background
    int buf_index = -1;     // Optional registered fixed buffer index (e.g., IORING_OP_READ_FIXED)
    int fallback_fd = -1;   // Optional buffered fd fallback if `fd` is O_DIRECT and returns EINVAL
};

template<size_t Capacity>
class ExpertReadBatch {
    struct Part {
        const uint8_t* ptr;
        int fd;
        uint64_t offset;
        size_t dest;
        size_t size;
        size_t source;
        uint8_t priority = 0;
        int buf_index = -1;
        int fallback_fd = -1;
    };
    std::array<Part, Capacity> parts_{};
    size_t count_ = 0;
    uint8_t* dst_;
    size_t capacity_;

    void add(Part part) {
        if (!part.size) return;
        if (!dst_ || part.dest > capacity_ || part.size > capacity_ - part.dest)
            throw std::out_of_range("Expert destination out of bounds");
        for (size_t i = 0; i < count_; ++i) {
            const auto& prev = parts_[i];
            if (part.offset == prev.offset && part.fd == prev.fd &&
                part.ptr == prev.ptr && part.size == prev.size) {
                auto& src = parts_[prev.source];
                if (part.priority < src.priority) src.priority = part.priority;
                if (src.fallback_fd < 0 && part.fallback_fd >= 0) src.fallback_fd = part.fallback_fd;
                if (prev.dest == part.dest) {
                    if (src.buf_index < 0 && part.buf_index >= 0) src.buf_index = part.buf_index;
                    return;
                }
                part.source = prev.source;
            }
            if (part.dest < prev.dest + prev.size && prev.dest < part.dest + part.size)
                throw std::invalid_argument("Overlapping expert destinations");
        }
        if (count_ == Capacity) throw std::length_error("Expert read batch full");
        parts_[count_++] = part;
    }

    static size_t read_at(int fd, uint64_t offset, uint8_t* dst, size_t size) {
        for (;;) {
#ifdef _WIN32
            const auto n = win32::pread_fd(fd, dst, size, static_cast<int64_t>(offset));
#else
            const auto n = ::pread(fd, dst, size, static_cast<off_t>(offset));
#endif
            if (n >= 0) return static_cast<size_t>(n);
            const int err = errno;
            if (err != EINTR) {
                throw std::system_error(err, std::generic_category(),
                    "Expert pread failed (offset=" + std::to_string(offset) +
                    " size=" + std::to_string(size) + ")");
            }
        }
    }

public:
    ExpertReadBatch(void* dst, size_t capacity)
        : dst_(static_cast<uint8_t*>(dst)), capacity_(capacity) {}

    void mapped(const uint8_t* ptr, size_t available, size_t offset, size_t dest, size_t size) {
        if (!size) return;
        if (!ptr || offset > available || size > available - offset)
            throw std::out_of_range("Mapped expert slice out of bounds");
        add({ptr, -1, offset, dest, size, count_});
    }

    void file(int fd, uint64_t offset, size_t dest, size_t size,
              uint8_t priority = 0, int buf_index = -1, int fallback_fd = -1) {
        if (!size) return;
        if (fd < 0 || offset > INT64_MAX || size - 1 > uint64_t(INT64_MAX) - offset)
            throw std::out_of_range("Invalid expert file range");
        add({nullptr, fd, offset, dest, size, count_, priority, buf_index, fallback_fd});
    }

    // Split a contiguous expert file range into fixed-size priority-tagged pieces so any MoE
    // backend can schedule piece-level priority I/O through ExpertReadBatch::execute_batched().
    void file_pieces(int fd, uint64_t offset, size_t dest, size_t size, size_t piece_bytes,
                     uint8_t priority = 0, int buf_index = -1, int fallback_fd = -1) {
        if (!size) return;
        if (!piece_bytes) throw std::invalid_argument("Piece size must be non-zero");
        if (fd < 0 || offset > INT64_MAX || size - 1 > uint64_t(INT64_MAX) - offset)
            throw std::out_of_range("Invalid expert file range");
        if (!dst_ || dest > capacity_ || size > capacity_ - dest)
            throw std::out_of_range("Expert destination out of bounds");
        size_t pos = 0;
        while (pos < size) {
            const size_t chunk = std::min(piece_bytes, size - pos);
            file(fd, offset + pos, dest + pos, chunk, priority, buf_index, fallback_fd);
            pos += chunk;
        }
    }

    template<class Store, class Name>
    void tensor(const Store& st, const Name& name, size_t offset, size_t dest, size_t size) {
        if (!size) return;
        const auto rs = st.resolve(name);
        if (rs.file_offset < 0 || offset > rs.nbytes || size > rs.nbytes - offset ||
            offset > uint64_t(INT64_MAX) - uint64_t(rs.file_offset))
            throw std::out_of_range("Expert tensor slice out of bounds");
        file(rs.fd, uint64_t(rs.file_offset) + offset, dest, size);
    }

    template<class ReadAt>
    ExpertReadStats execute(ReadAt read) const {
        ExpertReadStats stats;
        for (size_t i = 0; i < count_; ++i) {
            const auto& p = parts_[i];
            auto* out = dst_ + p.dest;
            if (p.source < i) {
                std::memcpy(out, dst_ + parts_[p.source].dest, p.size);
                stats.reused_bytes += p.size;
            } else if (p.ptr) {
                std::memcpy(out, p.ptr + p.offset, p.size);
                stats.mapped_bytes += p.size;
            } else {
                const int read_fd = (p.fallback_fd >= 0) ? p.fallback_fd : p.fd;
                size_t done = 0;
                while (done < p.size) {
                    const size_t n = read(read_fd, p.offset + done, out + done, p.size - done);
                    if (!n || n > p.size - done) throw std::runtime_error("Incomplete expert read");
                    done += n;
                }
                stats.file_bytes += done;
            }
        }
        return stats;
    }

    ExpertReadStats execute() const { return execute(read_at); }

    // Execute distinct file ranges through a batched/vectored transport (e.g., Linux io_uring)
    // while keeping bounds checks, overlap checks, and deduplication strictly above the transport.
    // `batch_read(const ExpertFileRange* ranges, size_t count, int64_t* results)` returns true if
    // it populated `results[0..count)` with per-range byte counts or negative errno codes, or false
    // if the transport is unavailable/unsupported and every range should fall back to `fallback_read`.
    // Short completions (0 < res < size) and non-cancellation negative errnos (e.g., -ENOSYS/-EPERM)
    // are completed via `fallback_read`. Cancellation (-ECANCELED) throws std::system_error without
    // running fallback.
    template<class BatchRead, class ReadAt>
    ExpertReadStats execute_batched(BatchRead&& batch_read, ReadAt&& fallback_read) const {
        ExpertReadStats stats;
        std::array<ExpertFileRange, Capacity> file_ranges{};
        size_t file_count = 0;

        bool needs_priority_sort = false;
        uint8_t prev_prio = 0;
        for (size_t i = 0; i < count_; ++i) {
            const auto& p = parts_[i];
            if (p.source == i && !p.ptr) {
                if (file_count > 0 && p.priority < prev_prio) needs_priority_sort = true;
                prev_prio = p.priority;
                file_ranges[file_count++] = ExpertFileRange{
                    p.fd, p.offset, dst_ + p.dest, p.size, p.priority, p.buf_index, p.fallback_fd};
            }
        }
        if constexpr (Capacity > 1) {
            if (needs_priority_sort) {
                // Stable insertion sort avoids heap allocations while ordering lower priority numbers
                // (0 = Demand, 1 = Predicted, 2 = Background) first in FIFO order per priority class.
                for (size_t i = 1; i < file_count; ++i) {
                    const ExpertFileRange key = file_ranges[i];
                    size_t j = i;
                    while (j > 0 && file_ranges[j - 1].priority > key.priority) {
                        file_ranges[j] = file_ranges[j - 1];
                        --j;
                    }
                    file_ranges[j] = key;
                }
            }
        }

        if (file_count > 0) {
            std::array<int64_t, Capacity> results{};
            results.fill(-ENOSYS);
            const bool ran_batch = batch_read(file_ranges.data(), file_count, results.data());
            if (ran_batch) {
                for (size_t k = 0; k < file_count; ++k) {
                    if (results[k] == -ECANCELED) {
                        throw std::system_error(ECANCELED, std::generic_category(),
                            "Expert batched read cancelled");
                    }
                }
            }
            for (size_t k = 0; k < file_count; ++k) {
                const auto& r = file_ranges[k];
                const int fb_fd = (r.fallback_fd >= 0) ? r.fallback_fd : r.fd;
                size_t done = 0;
                if (ran_batch) {
                    const int64_t res = results[k];
                    if (res == 0) {
                        throw std::runtime_error("Incomplete expert read");
                    }
                    if (res > 0) {
                        if (static_cast<uint64_t>(res) > r.size) {
                            throw std::runtime_error("Incomplete expert read");
                        }
                        done = static_cast<size_t>(res);
                    }
                    // Negative errno other than -ECANCELED (e.g., -ENOSYS, -EPERM, -EOPNOTSUPP,
                    // -EAGAIN, -EINTR) falls through with done = 0 to fallback_read.
                }
                while (done < r.size) {
                    const size_t n = fallback_read(fb_fd, r.offset + done, r.dst + done, r.size - done);
                    if (!n || n > r.size - done) throw std::runtime_error("Incomplete expert read");
                    done += n;
                }
                stats.file_bytes += done;
            }
        }

        for (size_t i = 0; i < count_; ++i) {
            const auto& p = parts_[i];
            if (p.source == i && p.ptr) {
                std::memcpy(dst_ + p.dest, p.ptr + p.offset, p.size);
                stats.mapped_bytes += p.size;
            }
        }
        for (size_t i = 0; i < count_; ++i) {
            const auto& p = parts_[i];
            if (p.source < i) {
                std::memcpy(dst_ + p.dest, dst_ + parts_[p.source].dest, p.size);
                stats.reused_bytes += p.size;
            }
        }
        return stats;
    }

    template<class BatchRead>
    ExpertReadStats execute_batched(BatchRead&& batch_read) const {
        return execute_batched(std::forward<BatchRead>(batch_read), read_at);
    }
};

template <int kSlots>
class ExpertReadQueue {
    static_assert(kSlots > 0);
    struct Job {
        int slot = 0;
        std::function<void()> fn;
        uint8_t priority = 0; // 0 = highest (Demand), 1 = Predicted, 2 = Background
    };
    std::vector<std::thread> threads_;
    std::mutex mtx_;
    std::condition_variable cv_;
    bool stop_ = false;
    bool busy_[kSlots] = {};
    std::exception_ptr errs_[kSlots] = {};
    std::vector<Job> queue_;

public:
    ~ExpertReadQueue() { shutdown(); }

    void start(int num_threads) {
        if (!threads_.empty()) return;
        stop_ = false;
        const int n = std::max(1, num_threads);
        threads_.reserve((size_t)n);
        for (int t = 0; t < n; ++t) {
            threads_.emplace_back([this]() {
                while (true) {
                    Job job;
                    {
                        std::unique_lock<std::mutex> lk(mtx_);
                        cv_.wait(lk, [&]() { return stop_ || !queue_.empty(); });
                        if (stop_ && queue_.empty()) return;
                        size_t best_idx = 0;
                        for (size_t i = 1; i < queue_.size(); ++i) {
                            if (queue_[i].priority < queue_[best_idx].priority) best_idx = i;
                        }
                        job = std::move(queue_[best_idx]);
                        queue_.erase(queue_.begin() + static_cast<std::ptrdiff_t>(best_idx));
                    }
                    std::exception_ptr err;
                    try {
                        if (job.fn) job.fn();
                    } catch (...) {
                        err = std::current_exception();
                    }
                    {
                        std::lock_guard<std::mutex> lk(mtx_);
                        errs_[job.slot] = err;
                        busy_[job.slot] = false;
                    }
                    cv_.notify_all();
                }
            });
        }
    }

    void submit(int slot, std::function<void()> fn, uint8_t priority = 0) {
        if (slot < 0 || slot >= kSlots) throw std::out_of_range("Invalid expert slot");
        {
            std::unique_lock<std::mutex> lk(mtx_);
            if (threads_.empty() || stop_) throw std::logic_error("Expert queue is stopped");
            cv_.wait(lk, [&] { return !busy_[slot]; });
            if (errs_[slot]) std::rethrow_exception(std::exchange(errs_[slot], nullptr));
            queue_.push_back(Job{slot, std::move(fn), priority});
            busy_[slot] = true;
        }
        cv_.notify_all();
    }

    void wait(int slot, bool rethrow = true) {
        if (slot < 0 || slot >= kSlots) throw std::out_of_range("Invalid expert slot");
        std::exception_ptr err;
        {
            std::unique_lock<std::mutex> lk(mtx_);
            cv_.wait(lk, [&]() { return !busy_[slot]; });
            err = errs_[slot];
            errs_[slot] = nullptr;
        }
        if (rethrow && err) std::rethrow_exception(err);
    }

    template<class Read, class Consume>
    void pipeline(size_t count, Read read, Consume consume) {
        if (count <= 1 || threads_.empty()) {
            if (count > 0 && !threads_.empty()) wait(0);
            for (size_t i = 0; i < count; ++i) {
                read(i, 0);
                consume(i, 0);
            }
            return;
        }
        size_t i = 0;
        size_t next = 0;
        try {
            for (; i < count; ++i) {
                while (next < count && next - i < kSlots) {
                    const size_t index = next;
                    submit(static_cast<int>(index % kSlots), [&, index] { read(index, index % kSlots); });
                    ++next;
                }
                wait(static_cast<int>(i % kSlots));
                consume(i, i % kSlots);
            }
        } catch (...) {
            for (size_t j = i; j < next; ++j) {
                wait(static_cast<int>(j % kSlots), false);
            }
            throw;
        }
    }

    void shutdown() {
        if (!threads_.empty()) {
            {
                std::lock_guard<std::mutex> lk(mtx_);
                stop_ = true;
            }
            cv_.notify_all();
            for (auto& th : threads_) {
                if (th.joinable()) th.join();
            }
            threads_.clear();
        }
        for (int i = 0; i < kSlots; ++i) {
            busy_[i] = false;
            errs_[i] = nullptr;
        }
        queue_.clear();
    }
};

}
