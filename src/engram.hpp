#pragma once
#include "gguf.hpp"
#include "safetensors.hpp"
#include <algorithm>
#include <atomic>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <functional>
#include <list>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>
#if defined(__linux__) && defined(WARPGRID_USE_IO_URING)
#include <cerrno>
#include <liburing.h>
#define WARPGRID_HAS_IO_URING 1
#endif

namespace ink {

inline float ggml_fp16_to_fp32(uint16_t h) {
    uint32_t sign = ((uint32_t)(h & 0x8000u)) << 16;
    uint32_t exp = (h >> 10) & 0x1Fu;
    uint32_t mant = h & 0x3FFu;
    uint32_t u = 0;
    if (exp == 0) {
        if (mant == 0) {
            u = sign;
        } else {
            exp = 1;
            while ((mant & 0x400u) == 0) {
                mant <<= 1;
                --exp;
            }
            mant &= 0x3FFu;
            u = sign | ((exp + 127 - 15) << 23) | (mant << 13);
        }
    } else if (exp == 31) {
        u = sign | 0x7F800000u | (mant << 13);
    } else {
        u = sign | ((exp + 127 - 15) << 23) | (mant << 13);
    }
    float out = 0.0f;
    std::memcpy(&out, &u, sizeof(out));
    return out;
}

inline float ggml_bf16_to_fp32(uint16_t b) {
    uint32_t u = ((uint32_t)b) << 16;
    float out = 0.0f;
    std::memcpy(&out, &u, sizeof(out));
    return out;
}

inline void dequant_row_fp32(GgmlType type, const uint8_t* src, float* dst, size_t n) {
    static constexpr int8_t kIq4NlValues[16] = {
        -127, -104, -83, -65, -49, -35, -22, -10,
           1,   13,  25,  38,  53,  69,  89, 113
    };

    if (type == GgmlType::F32) {
        std::memcpy(dst, src, n * sizeof(float));
        return;
    }
    if (type == GgmlType::F16) {
        const uint16_t* p = reinterpret_cast<const uint16_t*>(src);
        for (size_t i = 0; i < n; ++i) dst[i] = ggml_fp16_to_fp32(p[i]);
        return;
    }
    if (type == GgmlType::BF16) {
        const uint16_t* p = reinterpret_cast<const uint16_t*>(src);
        for (size_t i = 0; i < n; ++i) dst[i] = ggml_bf16_to_fp32(p[i]);
        return;
    }
    if (type == GgmlType::Q8_0) {
        size_t nb = n / 32;
        for (size_t b = 0; b < nb; ++b) {
            const uint8_t* blk = src + b * 34;
            uint16_t d_bits = 0;
            std::memcpy(&d_bits, blk, 2);
            float d = ggml_fp16_to_fp32(d_bits);
            const int8_t* qs = reinterpret_cast<const int8_t*>(blk + 2);
            for (int i = 0; i < 32; ++i) {
                dst[b * 32 + i] = d * (float)qs[i];
            }
        }
        return;
    }
    if (type == GgmlType::IQ4_NL) {
        size_t nb = n / 32;
        for (size_t b = 0; b < nb; ++b) {
            const uint8_t* blk = src + b * 18;
            uint16_t d_bits = 0;
            std::memcpy(&d_bits, blk, 2);
            float d = ggml_fp16_to_fp32(d_bits);
            const uint8_t* qs = blk + 2;
            for (int i = 0; i < 16; ++i) {
                dst[b * 32 + i] = d * (float)kIq4NlValues[qs[i] & 0x0Fu];
                dst[b * 32 + 16 + i] = d * (float)kIq4NlValues[qs[i] >> 4];
            }
        }
        return;
    }
    if (type == GgmlType::MXFP4) {
        static constexpr float kE2M1[16] = {
            0.0f,  0.5f,  1.0f,  1.5f,  2.0f,  3.0f,  4.0f,  6.0f,
           -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f
        };
        size_t nb = n / 32;
        for (size_t b = 0; b < nb; ++b) {
            const uint8_t* blk = src + b * 17;
            uint8_t e = blk[0];
            float sc = 5.877471754111438e-39f;
            if (e != 0) {
                uint32_t bits = (uint32_t)e << 23;
                std::memcpy(&sc, &bits, 4);
            }
            const uint8_t* qs = blk + 1;
            for (int i = 0; i < 16; ++i) {
                dst[b * 32 + i] = sc * kE2M1[qs[i] & 0x0Fu];
                dst[b * 32 + 16 + i] = sc * kE2M1[qs[i] >> 4];
            }
        }
        return;
    }
    if (type == GgmlType::Q4_K) {
        size_t nb = n / 256;
        for (size_t b = 0; b < nb; ++b) {
            const uint8_t* blk = src + b * 144;
            uint16_t d_bits = 0, dmin_bits = 0;
            std::memcpy(&d_bits, blk, 2);
            std::memcpy(&dmin_bits, blk + 2, 2);
            float d = ggml_fp16_to_fp32(d_bits);
            float dmin = ggml_fp16_to_fp32(dmin_bits);
            const uint8_t* scales = blk + 4;
            const uint8_t* qs = blk + 16;
            float* y = dst + b * 256;
            auto get_sm = [&](int j, uint8_t& sc_out, uint8_t& m_out) {
                if (j < 4) {
                    sc_out = scales[j] & 63u;
                    m_out = scales[j + 4] & 63u;
                } else {
                    sc_out = (scales[j + 4] & 0x0Fu) | ((scales[j - 4] >> 6) << 4);
                    m_out = (scales[j + 4] >> 4) | ((scales[j] >> 6) << 4);
                }
            };
            int is = 0;
            for (int j = 0; j < 256; j += 64) {
                uint8_t sc0 = 0, m0 = 0, sc1 = 0, m1 = 0;
                get_sm(is + 0, sc0, m0);
                get_sm(is + 1, sc1, m1);
                float d1 = d * (float)sc0, min1 = dmin * (float)m0;
                float d2 = d * (float)sc1, min2 = dmin * (float)m1;
                for (int l = 0; l < 32; ++l) {
                    y[j + l] = d1 * (float)(qs[l] & 0x0Fu) - min1;
                    y[j + 32 + l] = d2 * (float)(qs[l] >> 4) - min2;
                }
                qs += 32;
                is += 2;
            }
        }
        return;
    }
    if (type == GgmlType::Q2_K) {
        size_t nb = n / 256;
        for (size_t b = 0; b < nb; ++b) {
            const uint8_t* blk = src + b * 84;
            const uint8_t* scales = blk;
            const uint8_t* q = blk + 16;
            uint16_t d_bits = 0, dmin_bits = 0;
            std::memcpy(&d_bits, blk + 80, 2);
            std::memcpy(&dmin_bits, blk + 82, 2);
            float d = ggml_fp16_to_fp32(d_bits);
            float dmin = ggml_fp16_to_fp32(dmin_bits);
            float* y = dst + b * 256;
            int is = 0;
            for (int n128 = 0; n128 < 256; n128 += 128) {
                int shift = 0;
                for (int j = 0; j < 4; ++j) {
                    uint8_t sc = scales[is++];
                    float dl = d * (float)(sc & 0x0Fu);
                    float ml = dmin * (float)(sc >> 4);
                    for (int l = 0; l < 16; ++l) *y++ = dl * (float)((q[l] >> shift) & 3u) - ml;
                    sc = scales[is++];
                    dl = d * (float)(sc & 0x0Fu);
                    ml = dmin * (float)(sc >> 4);
                    for (int l = 0; l < 16; ++l) *y++ = dl * (float)((q[l + 16] >> shift) & 3u) - ml;
                    shift += 2;
                }
                q += 32;
            }
        }
        return;
    }
    if (type == GgmlType::Q6_K) {
        size_t nb = n / 256;
        for (size_t b = 0; b < nb; ++b) {
            const uint8_t* blk = src + b * 210;
            const uint8_t* ql = blk;
            const uint8_t* qh = blk + 128;
            const int8_t* sc = reinterpret_cast<const int8_t*>(blk + 192);
            uint16_t d_bits = 0;
            std::memcpy(&d_bits, blk + 208, 2);
            float d = ggml_fp16_to_fp32(d_bits);
            float* y = dst + b * 256;
            for (int n128 = 0; n128 < 256; n128 += 128) {
                for (int l = 0; l < 32; ++l) {
                    int is = l / 16;
                    int8_t q1 = (int8_t)((ql[l + 0] & 0xFu) | (((qh[l] >> 0) & 3u) << 4)) - 32;
                    int8_t q2 = (int8_t)((ql[l + 32] & 0xFu) | (((qh[l] >> 2) & 3u) << 4)) - 32;
                    int8_t q3 = (int8_t)((ql[l + 0] >> 4) | (((qh[l] >> 4) & 3u) << 4)) - 32;
                    int8_t q4 = (int8_t)((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3u) << 4)) - 32;
                    y[l + 0] = d * (float)sc[is + 0] * (float)q1;
                    y[l + 32] = d * (float)sc[is + 2] * (float)q2;
                    y[l + 64] = d * (float)sc[is + 4] * (float)q3;
                    y[l + 96] = d * (float)sc[is + 6] * (float)q4;
                }
                y += 128;
                ql += 64;
                qh += 32;
                sc += 8;
            }
        }
        return;
    }
    if (type == GgmlType::Q5_K) {
        size_t nb = n / 256;
        for (size_t b = 0; b < nb; ++b) {
            const uint8_t* blk = src + b * 176;
            uint16_t d_bits = 0, dmin_bits = 0;
            std::memcpy(&d_bits, blk, 2);
            std::memcpy(&dmin_bits, blk + 2, 2);
            float d = ggml_fp16_to_fp32(d_bits);
            float dmin = ggml_fp16_to_fp32(dmin_bits);
            const uint8_t* scales = blk + 4;
            const uint8_t* qh = blk + 16;
            const uint8_t* ql = blk + 48;
            float* y = dst + b * 256;

            auto get_scale_min = [&](int j, uint8_t& sc_out, uint8_t& m_out) {
                if (j < 4) {
                    sc_out = scales[j] & 63u;
                    m_out = scales[j + 4] & 63u;
                } else {
                    sc_out = (scales[j + 4] & 0xFu) | ((scales[j - 4] >> 6) << 4);
                    m_out = (scales[j + 4] >> 4) | ((scales[j] >> 6) << 4);
                }
            };

            uint8_t u1 = 1, u2 = 2;
            int is = 0;
            for (int j = 0; j < 256; j += 64) {
                uint8_t sc0 = 0, m0 = 0, sc1 = 0, m1 = 0;
                get_scale_min(is + 0, sc0, m0);
                get_scale_min(is + 1, sc1, m1);
                float d1 = d * (float)sc0;
                float min1 = dmin * (float)m0;
                float d2 = d * (float)sc1;
                float min2 = dmin * (float)m1;
                for (int l = 0; l < 32; ++l) {
                    uint8_t qlo = (ql[l] & 0x0Fu) + ((qh[l] & u1) ? 16u : 0u);
                    y[j + l] = d1 * (float)qlo - min1;
                }
                for (int l = 0; l < 32; ++l) {
                    uint8_t qhi = (ql[l] >> 4) + ((qh[l] & u2) ? 16u : 0u);
                    y[j + 32 + l] = d2 * (float)qhi - min2;
                }
                ql += 32;
                is += 2;
                u1 <<= 2;
                u2 <<= 2;
            }
        }
        return;
    }
    throw std::runtime_error("Unsupported Engram row quantization type: " + std::to_string((uint32_t)type));
}

inline uint64_t engram_hash_row(const int32_t* tok_ids, int n, uint64_t seed, uint64_t table_rows) {
    if (table_rows == 0) return 0;
    uint64_t h = 0x9E3779B97F4A7C15ULL ^ seed;
    for (int i = 0; i < n; ++i) {
        uint64_t k = (uint64_t)(uint32_t)tok_ids[i] + 0x9E3779B97F4A7C15ULL;
        k ^= (k >> 30);
        k *= 0xBF58476D1CE4E5B9ULL;
        k ^= (k >> 27);
        k *= 0x94D049BB133111EBULL;
        k ^= (k >> 31);
        h ^= k;
        h = (h << 27) | (h >> 37);
        h = h * 5ULL + 0x52DCE729ULL;
    }
    h ^= (h >> 33);
    h *= 0xFF51AFD7ED558CCDULL;
    h ^= (h >> 33);
    h *= 0xC4CEB9FE1A85EC53ULL;
    h ^= (h >> 33);
    return h % table_rows;
}

inline void dequant_fp8_e4m3_ue8m0_row(const uint8_t* w_fp8, const uint8_t* sc_ue8m0, float* dst, size_t n) {
    static const float* kLut = []() {
        static float t[256];
        for (int i = 0; i < 256; ++i) {
            int s = (i >> 7) & 1;
            int e = (i >> 3) & 0xF;
            int m = i & 0x7;
            float v = 0.0f;
            if (e == 0) {
                v = std::ldexp((float)m / 8.0f, -6);
            } else if (e == 15 && m == 7) {
                v = 0.0f;
            } else {
                v = std::ldexp(1.0f + (float)m / 8.0f, e - 7);
            }
            t[i] = s ? -v : v;
        }
        return t;
    }();
    size_t nblk = n / 32;
    for (size_t b = 0; b < nblk; ++b) {
        uint8_t eb = sc_ue8m0[b];
        float sc = 5.877471754111438e-39f;
        if (eb != 0) {
            uint32_t bits = (uint32_t)eb << 23;
            std::memcpy(&sc, &bits, 4);
        }
        const uint8_t* wp = w_fp8 + b * 32;
        float* dp = dst + b * 32;
        for (int i = 0; i < 32; ++i) {
            dp[i] = sc * kLut[wp[i]];
        }
    }
}

class EngramTable {
    struct CacheKey {
        std::string tensor_name;
        uint64_t row_idx = 0;
        bool operator==(const CacheKey& o) const {
            return row_idx == o.row_idx && tensor_name == o.tensor_name;
        }
    };

    struct CacheKeyHash {
        size_t operator()(const CacheKey& k) const {
            size_t h1 = std::hash<std::string>{}(k.tensor_name);
            size_t h2 = std::hash<uint64_t>{}(k.row_idx);
            return h1 ^ (h2 + 0x9E3779B97F4A7C15ULL + (h1 << 6) + (h1 >> 2));
        }
    };

    struct CacheEntry {
        CacheKey key;
        std::vector<float> values;
    };

    struct StLayerTable {
        const SafetensorsFile* w_shard = nullptr;
        const SafetensorsFile* s_shard = nullptr;
        std::string w_name;
        std::string s_name;
        uint64_t nrows = 0;
        size_t row_elems = 0;
        size_t scale_elems = 0;
        size_t w_abs_off = 0;
        size_t s_abs_off = 0;
    };

    struct StCacheEntry {
        uint64_t key = 0;
        std::vector<float> values;
    };

    struct StPool {
        std::vector<std::thread> threads;
        std::mutex mu;
        std::condition_variable cv_work;
        std::condition_variable cv_done;
        std::function<void(size_t, size_t)> fn;
        size_t total_items = 0;
        size_t active_workers = 0;
        uint64_t gen = 0;
        bool stop = false;

        void ensure(size_t n) {
            if (!threads.empty()) return;
            threads.reserve(n);
            for (size_t id = 0; id < n; ++id) {
                threads.emplace_back([this, id, n]() {
                    uint64_t my_gen = 0;
                    while (true) {
                        std::unique_lock<std::mutex> lk(mu);
                        cv_work.wait(lk, [&]() { return stop || gen != my_gen; });
                        if (stop) return;
                        my_gen = gen;
                        size_t tot = total_items;
                        auto work = fn;
                        lk.unlock();
                        size_t b = id * tot / n;
                        size_t e = (id + 1) * tot / n;
                        if (b < e) work(b, e);
                        lk.lock();
                        if (--active_workers == 0) cv_done.notify_one();
                    }
                });
            }
        }

        void run(size_t items, std::function<void(size_t, size_t)> f) {
            ensure(64);
            std::unique_lock<std::mutex> lk(mu);
            fn = std::move(f);
            total_items = items;
            active_workers = threads.size();
            ++gen;
            cv_work.notify_all();
            cv_done.wait(lk, [&]() { return active_workers == 0; });
        }

        ~StPool() {
            {
                std::lock_guard<std::mutex> lk(mu);
                stop = true;
            }
            cv_work.notify_all();
            for (auto& t : threads) {
                if (t.joinable()) t.join();
            }
        }
    };

    GgufFile file_;
    bool is_safetensors_ = false;
    std::vector<std::unique_ptr<SafetensorsFile>> st_shards_;
    std::unordered_map<int, StLayerTable> st_layers_;
    size_t max_cached_rows_ = 4096;
    uint64_t hits_ = 0;
    uint64_t misses_ = 0;
    std::list<CacheEntry> lru_;
    std::unordered_map<CacheKey, std::list<CacheEntry>::iterator, CacheKeyHash> index_;
    std::list<StCacheEntry> st_lru_;
    std::unordered_map<uint64_t, std::list<StCacheEntry>::iterator> st_index_;
    std::unique_ptr<StPool> pool_;
    std::thread async_prefetch_;
    std::exception_ptr async_err_;
#ifdef WARPGRID_HAS_IO_URING
    struct io_uring ring_{};
    bool ring_ok_ = false;
    bool ring_inited_ = false;
    uint8_t* uring_slab_ = nullptr;
    static constexpr size_t kUringBatch = 128;
    static constexpr size_t kUringSlotBytes = 8192;

    bool ensure_uring() {
        if (!ring_inited_) {
            ring_inited_ = true;
            if (::io_uring_queue_init((unsigned)(kUringBatch * 2), &ring_, 0) == 0) {
                if (::posix_memalign(reinterpret_cast<void**>(&uring_slab_), 4096, kUringBatch * 2 * kUringSlotBytes) == 0) {
                    ring_ok_ = true;
                } else {
                    ::io_uring_queue_exit(&ring_);
                    uring_slab_ = nullptr;
                }
            }
        }
        return ring_ok_;
    }

    struct StMissReq {
        const StLayerTable* tbl;
        uint64_t ridx;
        float* dst;
    };

    bool read_st_misses_uring(const std::vector<StMissReq>& reqs, size_t row_elems) {
        if (!ensure_uring() || reqs.empty()) return false;
        if (row_elems > 4096u) return false;
        size_t w_rel[kUringBatch];
        size_t s_rel[kUringBatch];
        bool ok_flag[kUringBatch * 2];

        auto teardown_ring = [&]() {
            if (ring_ok_) {
                ::io_uring_queue_exit(&ring_);
                ring_ok_ = false;
            }
        };

        for (size_t base = 0; base < reqs.size(); base += kUringBatch) {
            size_t cnt = std::min(kUringBatch, reqs.size() - base);
            size_t n_ops = cnt * 2;
            for (size_t j = 0; j < cnt; ++j) {
                const auto& rq = reqs[base + j];
                const auto& tbl = *rq.tbl;
                if (tbl.row_elems != row_elems || tbl.scale_elems > 4096u) {
                    teardown_ring();
                    return false;
                }
                int w_fd = tbl.w_shard->direct_fd() >= 0 ? tbl.w_shard->direct_fd() : tbl.w_shard->raw_fd();
                int s_fd = tbl.s_shard->direct_fd() >= 0 ? tbl.s_shard->direct_fd() : tbl.s_shard->raw_fd();
                bool w_dir = tbl.w_shard->direct_fd() >= 0;
                bool s_dir = tbl.s_shard->direct_fd() >= 0;
                if (w_fd < 0 || s_fd < 0) {
                    teardown_ring();
                    return false;
                }
                if (rq.ridx >= tbl.nrows) {
                    throw std::runtime_error("Engram safetensors row index out of bounds for " + tbl.w_name);
                }
                size_t w_abs = tbl.w_abs_off + (size_t)rq.ridx * row_elems;
                size_t s_abs = tbl.s_abs_off + (size_t)rq.ridx * tbl.scale_elems;
                size_t w_off = w_dir ? (w_abs & ~4095ull) : w_abs;
                size_t s_off = s_dir ? (s_abs & ~4095ull) : s_abs;
                w_rel[j] = w_abs - w_off;
                s_rel[j] = s_abs - s_off;
                size_t w_len = w_dir ? ((w_rel[j] + row_elems + 4095ull) & ~4095ull) : row_elems;
                size_t s_len = s_dir ? ((s_rel[j] + tbl.scale_elems + 4095ull) & ~4095ull) : tbl.scale_elems;
                uint8_t* wb = uring_slab_ + (j * 2) * kUringSlotBytes;
                uint8_t* sb = uring_slab_ + (j * 2 + 1) * kUringSlotBytes;

                struct io_uring_sqe* sqe0 = ::io_uring_get_sqe(&ring_);
                struct io_uring_sqe* sqe1 = ::io_uring_get_sqe(&ring_);
                if (!sqe0 || !sqe1) {
                    teardown_ring();
                    return false;
                }
                ::io_uring_prep_read(sqe0, w_fd, wb, (unsigned)w_len, (uint64_t)w_off);
                ::io_uring_sqe_set_data64(sqe0, (uint64_t)(j * 2));
                ::io_uring_prep_read(sqe1, s_fd, sb, (unsigned)s_len, (uint64_t)s_off);
                ::io_uring_sqe_set_data64(sqe1, (uint64_t)(j * 2 + 1));
                ok_flag[j * 2] = false;
                ok_flag[j * 2 + 1] = false;
            }
            size_t submitted = 0;
            while (submitted < n_ops) {
                int sub = ::io_uring_submit(&ring_);
                if (sub == -EINTR) continue;
                if (sub <= 0) {
                    teardown_ring();
                    return false;
                }
                submitted += (size_t)sub;
            }
            size_t done = 0;
            while (done < n_ops) {
                struct io_uring_cqe* cqe = nullptr;
                int rc = ::io_uring_wait_cqe(&ring_, &cqe);
                if (rc == -EINTR) continue;
                if (rc < 0 || !cqe) {
                    teardown_ring();
                    return false;
                }
                uint64_t tag = ::io_uring_cqe_get_data64(cqe);
                int res = cqe->res;
                ::io_uring_cqe_seen(&ring_, cqe);
                if (tag < n_ops) {
                    size_t j = (size_t)(tag >> 1);
                    const auto& tbl = *reqs[base + j].tbl;
                    size_t need = (tag & 1u) ? (s_rel[j] + tbl.scale_elems) : (w_rel[j] + row_elems);
                    ok_flag[tag] = (res >= (int)need);
                }
                ++done;
            }
            for (size_t j = 0; j < cnt; ++j) {
                const auto& rq = reqs[base + j];
                if (ok_flag[j * 2] && ok_flag[j * 2 + 1]) {
                    const uint8_t* wp = uring_slab_ + (j * 2) * kUringSlotBytes + w_rel[j];
                    const uint8_t* sp = uring_slab_ + (j * 2 + 1) * kUringSlotBytes + s_rel[j];
                    dequant_fp8_e4m3_ue8m0_row(wp, sp, rq.dst, row_elems);
                } else {
                    read_st_row_uncached(*rq.tbl, rq.ridx, rq.dst, row_elems);
                }
            }
        }
        return true;
    }

    static bool read_st_slice_uring(struct io_uring* ring, uint8_t* slab, size_t max_slots,
                                    const StLayerTable& tbl, const uint64_t* row_ids,
                                    const size_t* idxs, size_t count, float* out_fp32, size_t row_elems,
                                    int w_fd, int s_fd, bool w_dir, bool s_dir) {
        if (count == 0) return true;
        std::vector<size_t> w_rel(max_slots, 0), s_rel(max_slots, 0);
        std::vector<size_t> slot_idx(max_slots, 0);
        std::vector<uint8_t> slot_done_mask(max_slots, 0);
        std::vector<uint8_t> slot_ok_mask(max_slots, 0);
        std::vector<size_t> free_slots(max_slots);
        for (size_t i = 0; i < max_slots; ++i) free_slots[i] = max_slots - 1 - i;
        size_t free_top = max_slots;

        size_t next_i = 0;
        size_t inflight_ops = 0;
        struct io_uring_cqe* cqes[64];

        auto issue_one = [&](size_t slot, size_t idx) -> bool {
            uint64_t ridx = row_ids[idx];
            if (ridx >= tbl.nrows) {
                throw std::runtime_error("Engram safetensors row index out of bounds for " + tbl.w_name);
            }
            size_t w_abs = tbl.w_abs_off + (size_t)ridx * row_elems;
            size_t s_abs = tbl.s_abs_off + (size_t)ridx * tbl.scale_elems;
            size_t w_off = w_dir ? (w_abs & ~4095ull) : w_abs;
            size_t s_off = s_dir ? (s_abs & ~4095ull) : s_abs;
            w_rel[slot] = w_abs - w_off;
            s_rel[slot] = s_abs - s_off;
            size_t w_len = w_dir ? ((w_rel[slot] + row_elems + 4095ull) & ~4095ull) : row_elems;
            size_t s_len = s_dir ? ((s_rel[slot] + tbl.scale_elems + 4095ull) & ~4095ull) : tbl.scale_elems;
            uint8_t* wb = slab + (slot * 2) * kUringSlotBytes;
            uint8_t* sb = slab + (slot * 2 + 1) * kUringSlotBytes;

            struct io_uring_sqe* sqe0 = ::io_uring_get_sqe(ring);
            struct io_uring_sqe* sqe1 = ::io_uring_get_sqe(ring);
            if (!sqe0 || !sqe1) return false;
            ::io_uring_prep_read(sqe0, w_fd, wb, (unsigned)w_len, (uint64_t)w_off);
            ::io_uring_sqe_set_data64(sqe0, (uint64_t)(slot * 2));
            ::io_uring_prep_read(sqe1, s_fd, sb, (unsigned)s_len, (uint64_t)s_off);
            ::io_uring_sqe_set_data64(sqe1, (uint64_t)(slot * 2 + 1));
            slot_idx[slot] = idx;
            slot_done_mask[slot] = 0;
            slot_ok_mask[slot] = 0;
            inflight_ops += 2;
            return true;
        };

        while (next_i < count || inflight_ops > 0) {
            while (next_i < count && free_top > 0) {
                size_t slot = free_slots[--free_top];
                if (!issue_one(slot, idxs[next_i])) {
                    free_slots[free_top++] = slot;
                    break;
                }
                ++next_i;
            }
            while (::io_uring_sq_ready(ring) > 0u) {
                int sub = ::io_uring_submit(ring);
                if (sub == -EINTR) continue;
                if (sub <= 0) return false;
            }
            if (inflight_ops == 0) break;
            unsigned n_got = ::io_uring_peek_batch_cqe(ring, cqes, 64);
            if (n_got == 0) {
                struct io_uring_cqe* cqe = nullptr;
                int rc = ::io_uring_wait_cqe(ring, &cqe);
                if (rc == -EINTR) continue;
                if (rc < 0 || !cqe) return false;
                cqes[0] = cqe;
                n_got = 1;
            }
            for (unsigned c = 0; c < n_got; ++c) {
                uint64_t tag = ::io_uring_cqe_get_data64(cqes[c]);
                int res = cqes[c]->res;
                ::io_uring_cqe_seen(ring, cqes[c]);
                --inflight_ops;
                size_t slot = (size_t)(tag >> 1);
                uint8_t bit = (uint8_t)(1u << (tag & 1u));
                if (slot < max_slots) {
                    size_t need = (tag & 1u) ? (s_rel[slot] + tbl.scale_elems) : (w_rel[slot] + row_elems);
                    slot_done_mask[slot] |= bit;
                    if (res >= (int)need) slot_ok_mask[slot] |= bit;
                    if (slot_done_mask[slot] == 3u) {
                        size_t idx = slot_idx[slot];
                        if (slot_ok_mask[slot] == 3u) {
                            const uint8_t* wp = slab + (slot * 2) * kUringSlotBytes + w_rel[slot];
                            const uint8_t* sp = slab + (slot * 2 + 1) * kUringSlotBytes + s_rel[slot];
                            dequant_fp8_e4m3_ue8m0_row(wp, sp, out_fp32 + idx * row_elems, row_elems);
                        } else {
                            // Fallback handled by caller if partial read occurred
                            return false;
                        }
                        free_slots[free_top++] = slot;
                    }
                }
            }
        }
        return true;
    }

    bool read_st_rows_uring(const StLayerTable& tbl, const uint64_t* row_ids,
                            const std::vector<size_t>& uniq_first, float* out_fp32, size_t row_elems) {
        if (tbl.row_elems != row_elems || row_elems > 4096u || tbl.scale_elems > 4096u) return false;
        int w_fd = tbl.w_shard->direct_fd() >= 0 ? tbl.w_shard->direct_fd() : tbl.w_shard->raw_fd();
        int s_fd = tbl.s_shard->direct_fd() >= 0 ? tbl.s_shard->direct_fd() : tbl.s_shard->raw_fd();
        bool w_dir = tbl.w_shard->direct_fd() >= 0;
        bool s_dir = tbl.s_shard->direct_fd() >= 0;
        if (w_fd < 0 || s_fd < 0) return false;

        if (uniq_first.size() >= 1024u) {
            std::vector<size_t> sorted = uniq_first;
            std::sort(sorted.begin(), sorted.end(), [&](size_t a, size_t b) {
                return row_ids[a] < row_ids[b];
            });
            constexpr size_t kWorkers = 4;
            constexpr size_t kWorkerSlots = 128;
            std::atomic<bool> all_ok{true};
            std::mutex err_mu;
            std::exception_ptr first_err;
            std::vector<std::thread> workers;
            workers.reserve(kWorkers);
            for (size_t w = 0; w < kWorkers; ++w) {
                size_t b = w * sorted.size() / kWorkers;
                size_t e = (w + 1) * sorted.size() / kWorkers;
                workers.emplace_back([&, b, e]() {
                    struct io_uring r{};
                    uint8_t* slab = nullptr;
                    if (::io_uring_queue_init((unsigned)(kWorkerSlots * 2), &r, 0) != 0) {
                        all_ok.store(false, std::memory_order_relaxed);
                        return;
                    }
                    if (::posix_memalign(reinterpret_cast<void**>(&slab), 4096, kWorkerSlots * 2 * kUringSlotBytes) != 0) {
                        ::io_uring_queue_exit(&r);
                        all_ok.store(false, std::memory_order_relaxed);
                        return;
                    }
                    try {
                        bool ok = read_st_slice_uring(&r, slab, kWorkerSlots, tbl, row_ids,
                                                      sorted.data() + b, e - b, out_fp32, row_elems,
                                                      w_fd, s_fd, w_dir, s_dir);
                        if (!ok) all_ok.store(false, std::memory_order_relaxed);
                    } catch (...) {
                        std::lock_guard<std::mutex> lk(err_mu);
                        if (!first_err) first_err = std::current_exception();
                        all_ok.store(false, std::memory_order_relaxed);
                    }
                    ::io_uring_queue_exit(&r);
                    std::free(slab);
                });
            }
            for (auto& t : workers) t.join();
            if (first_err) std::rethrow_exception(first_err);
            return all_ok.load();
        }

        if (!ensure_uring()) return false;
        auto teardown_ring = [&]() {
            if (ring_ok_) {
                ::io_uring_queue_exit(&ring_);
                ring_ok_ = false;
            }
        };
        if (!read_st_slice_uring(&ring_, uring_slab_, kUringBatch, tbl, row_ids,
                                 uniq_first.data(), uniq_first.size(), out_fp32, row_elems,
                                 w_fd, s_fd, w_dir, s_dir)) {
            teardown_ring();
            return false;
        }
        return true;
    }
#endif

    static uint64_t pack_st_key(int layer_id, uint64_t row_idx) {
        return ((uint64_t)(uint16_t)layer_id << 48) | (row_idx & 0x0000FFFFFFFFFFFFULL);
    }

    void read_st_row_uncached(const StLayerTable& tbl, uint64_t row_idx, float* out_fp32, size_t row_elems) const {
        if (tbl.row_elems != row_elems) {
            throw std::runtime_error("Engram safetensors row width mismatch for " + tbl.w_name);
        }
        if (row_idx >= tbl.nrows) {
            throw std::runtime_error("Engram safetensors row index out of bounds for " + tbl.w_name);
        }
        uint8_t wbuf[512];
        uint8_t sbuf[32];
        std::vector<uint8_t> wvec, svec;
        uint8_t* wp = wbuf;
        uint8_t* sp = sbuf;
        if (row_elems > sizeof(wbuf)) { wvec.resize(row_elems); wp = wvec.data(); }
        if (tbl.scale_elems > sizeof(sbuf)) { svec.resize(tbl.scale_elems); sp = svec.data(); }
        tbl.w_shard->read_abs_slice(tbl.w_abs_off + (size_t)row_idx * row_elems, wp, row_elems);
        tbl.s_shard->read_abs_slice(tbl.s_abs_off + (size_t)row_idx * tbl.scale_elems, sp, tbl.scale_elems);
        dequant_fp8_e4m3_ue8m0_row(wp, sp, out_fp32, row_elems);
    }

public:
    void open(const std::string& path, size_t max_cached_rows = 4096) {
        clear_cache();
        max_cached_rows_ = max_cached_rows;
        st_shards_.clear();
        st_layers_.clear();
        is_safetensors_ = false;
        std::error_code ec;
        if (std::filesystem::is_directory(path, ec)) {
            namespace fs = std::filesystem;
            const fs::path dir_path(path);
            const fs::path index_path = dir_path / "model.safetensors.index.json";
            const std::string suffix = ".engram.embed.weight";
            const std::string scale_suffix = ".engram.embed.scale";
            std::unordered_map<std::string, const SafetensorsFile*> all_tensors;

            if (fs::is_regular_file(index_path, ec)) {
                std::ifstream idx_f(index_path);
                if (!idx_f) {
                    throw std::runtime_error("Failed to open Engram safetensors index: " + index_path.string());
                }
                std::string idx_text((std::istreambuf_iterator<char>(idx_f)), std::istreambuf_iterator<char>());
                auto root = json::parse(idx_text);
                if (!root.is_object() || !root.contains("weight_map") || !root["weight_map"].is_object()) {
                    throw std::runtime_error("Invalid model.safetensors.index.json in " + path);
                }
                const auto& wmap = root["weight_map"].obj;
                const fs::path canon_dir = fs::weakly_canonical(dir_path, ec);
                if (ec) {
                    throw std::runtime_error("Failed to canonicalize Engram directory: " + path);
                }
                std::unordered_map<std::string, const SafetensorsFile*> opened_shards;
                for (const auto& kv : wmap) {
                    const std::string& tname = kv.first;
                    bool is_w = tname.size() > suffix.size() &&
                                tname.compare(tname.size() - suffix.size(), suffix.size(), suffix) == 0;
                    bool is_s = tname.size() > scale_suffix.size() &&
                                tname.compare(tname.size() - scale_suffix.size(), scale_suffix.size(), scale_suffix) == 0;
                    if (!is_w && !is_s) continue;
                    std::string rel = kv.second.as_str();
                    if (rel.empty()) continue;
                    fs::path rel_p(rel);
                    if (rel_p.is_absolute()) {
                        throw std::runtime_error("Absolute shard path rejected in Engram index: " + rel);
                    }
                    for (const auto& part : rel_p) {
                        if (part == "..") {
                            throw std::runtime_error("Path traversal rejected in Engram shard path: " + rel);
                        }
                    }
                    fs::path sp = dir_path / rel_p;
                    fs::path canon_sp = fs::weakly_canonical(sp, ec);
                    if (ec) {
                        throw std::runtime_error("Failed to canonicalize Engram shard path: " + rel);
                    }
                    auto dir_it = canon_dir.begin();
                    auto sp_it = canon_sp.begin();
                    bool inside = true;
                    for (; dir_it != canon_dir.end(); ++dir_it, ++sp_it) {
                        if (sp_it == canon_sp.end() || *dir_it != *sp_it) {
                            inside = false;
                            break;
                        }
                    }
                    if (!inside) {
                        throw std::runtime_error("Escaping shard path rejected in Engram index: " + rel);
                    }
                    auto sit = opened_shards.find(rel);
                    const SafetensorsFile* raw = nullptr;
                    if (sit == opened_shards.end()) {
                        auto sf = std::make_unique<SafetensorsFile>();
                        sf->open(canon_sp.string());
                        sf->enable_random_direct_io(canon_sp.string());
                        raw = sf.get();
                        opened_shards[rel] = raw;
                        st_shards_.push_back(std::move(sf));
                    } else {
                        raw = sit->second;
                    }
                    if (raw->has(tname)) {
                        all_tensors[tname] = raw;
                    }
                }
            } else {
                std::vector<std::string> files;
                for (const auto& ent : fs::directory_iterator(path, ec)) {
                    if (!ent.is_regular_file()) continue;
                    auto fn = ent.path().filename().string();
                    if (fn.size() > 12 && fn.compare(fn.size() - 12, 12, ".safetensors") == 0) {
                        files.push_back(ent.path().string());
                    }
                }
                std::sort(files.begin(), files.end());
                for (const auto& f : files) {
                    auto sf = std::make_unique<SafetensorsFile>();
                    sf->open(f);
                    sf->enable_random_direct_io(f);
                    const SafetensorsFile* raw = sf.get();
                    for (const auto& kv : raw->all_meta()) {
                        all_tensors[kv.first] = raw;
                    }
                    st_shards_.push_back(std::move(sf));
                }
            }
            for (const auto& kv : all_tensors) {
                const std::string& name = kv.first;
                if (name.size() <= suffix.size() ||
                    name.compare(name.size() - suffix.size(), suffix.size(), suffix) != 0) {
                    continue;
                }
                std::string prefix = name.substr(0, name.size() - suffix.size());
                size_t dot = prefix.rfind('.');
                if (dot == std::string::npos) continue;
                int lid = std::stoi(prefix.substr(dot + 1));
                std::string s_name = prefix + ".engram.embed.scale";
                auto sit = all_tensors.find(s_name);
                if (sit == all_tensors.end()) continue;
                const SafetensorsFile* w_sf = kv.second;
                const SafetensorsFile* s_sf = sit->second;
                const auto& wm = w_sf->info(name);
                const auto& sm = s_sf->info(s_name);
                if (wm.shape.size() != 2 || sm.shape.size() != 2) continue;
                StLayerTable tbl;
                tbl.w_shard = w_sf;
                tbl.s_shard = s_sf;
                tbl.w_name = name;
                tbl.s_name = s_name;
                tbl.nrows = (uint64_t)wm.shape[0];
                tbl.row_elems = (size_t)wm.shape[1];
                tbl.scale_elems = (size_t)sm.shape[1];
                tbl.w_abs_off = w_sf->tensor_abs_offset(name);
                tbl.s_abs_off = s_sf->tensor_abs_offset(s_name);
                st_layers_[lid] = std::move(tbl);
            }
            if (st_layers_.empty()) {
                throw std::runtime_error("No *.engram.embed.weight safetensors found in " + path);
            }
            is_safetensors_ = true;
            return;
        }
        file_.open(path, true);
    }

    bool is_open() const { return is_safetensors_ ? !st_layers_.empty() : (file_.num_shards() > 0); }
    bool is_safetensors() const { return is_safetensors_; }
    const GgufFile& gguf() const { return file_; }
    bool has_tensor(const std::string& name) const { return !is_safetensors_ && file_.has_tensor(name); }
    bool has_layer_table(int layer_id) const { return st_layers_.count(layer_id) > 0; }
    const GgufTensorInfo& tensor_info(const std::string& name) const { return file_.tensor(name); }
    uint64_t cache_hits() const { return hits_; }
    uint64_t cache_misses() const { return misses_; }

    void clear_cache() {
        lru_.clear();
        index_.clear();
        st_lru_.clear();
        st_index_.clear();
        hits_ = 0;
        misses_ = 0;
    }

    void lookup_row(const std::string& tensor_name, uint64_t row_idx, float* out_fp32, size_t row_elems) {
        const auto& ti = file_.tensor(tensor_name);
        if (ti.dims.empty() || ti.dims[0] != row_elems) {
            throw std::runtime_error("Engram row width mismatch for " + tensor_name);
        }
        uint64_t nrows = ti.num_rows();
        if (row_idx >= nrows) {
            throw std::runtime_error("Engram row index out of bounds for " + tensor_name);
        }

        CacheKey key{tensor_name, row_idx};
        if (max_cached_rows_ > 0) {
            auto it = index_.find(key);
            if (it != index_.end()) {
                ++hits_;
                lru_.splice(lru_.begin(), lru_, it->second);
                std::memcpy(out_fp32, it->second->values.data(), row_elems * sizeof(float));
                return;
            }
        }

        ++misses_;
        size_t row_stride = ggml_row_nbytes(ti.type, ti.dims[0]);
        const uint8_t* base = file_.tensor_data(tensor_name);
        const uint8_t* row_ptr = base + (size_t)row_idx * row_stride;
        dequant_row_fp32(ti.type, row_ptr, out_fp32, row_elems);

        if (max_cached_rows_ > 0) {
            if (lru_.size() >= max_cached_rows_) {
                index_.erase(lru_.back().key);
                lru_.pop_back();
            }
            CacheEntry entry;
            entry.key = key;
            entry.values.assign(out_fp32, out_fp32 + row_elems);
            lru_.push_front(std::move(entry));
            index_[key] = lru_.begin();
        }
    }

    void lookup_layer_row(int layer_id, uint64_t row_idx, float* out_fp32, size_t row_elems) {
        if (!is_safetensors_) {
            lookup_row("per_layer_token_embd.weight", row_idx, out_fp32, row_elems);
            return;
        }
        auto lit = st_layers_.find(layer_id);
        if (lit == st_layers_.end()) {
            throw std::runtime_error("Missing safetensors Engram table for layer " + std::to_string(layer_id));
        }
        const auto& tbl = lit->second;
        uint64_t key = pack_st_key(layer_id, row_idx);
        if (max_cached_rows_ > 0) {
            auto it = st_index_.find(key);
            if (it != st_index_.end()) {
                ++hits_;
                st_lru_.splice(st_lru_.begin(), st_lru_, it->second);
                std::memcpy(out_fp32, it->second->values.data(), row_elems * sizeof(float));
                return;
            }
        }
        ++misses_;
        read_st_row_uncached(tbl, row_idx, out_fp32, row_elems);
        if (max_cached_rows_ > 0) {
            if (st_lru_.size() >= max_cached_rows_) {
                st_index_.erase(st_lru_.back().key);
                st_lru_.pop_back();
            }
            StCacheEntry entry;
            entry.key = key;
            entry.values.assign(out_fp32, out_fp32 + row_elems);
            st_lru_.push_front(std::move(entry));
            st_index_[key] = st_lru_.begin();
        }
    }

    void lookup_layer_rows_parallel(int layer_id, const uint64_t* row_ids, size_t count,
                                    float* out_fp32, size_t row_elems) {
        if (!is_safetensors_ || count < 4) {
            for (size_t i = 0; i < count; ++i) {
                lookup_layer_row(layer_id, row_ids[i], out_fp32 + i * row_elems, row_elems);
            }
            return;
        }
        auto lit = st_layers_.find(layer_id);
        if (lit == st_layers_.end()) {
            throw std::runtime_error("Missing safetensors Engram table for layer " + std::to_string(layer_id));
        }
        const auto& tbl = lit->second;
        std::vector<size_t> uniq_first;
        std::vector<std::pair<size_t, size_t>> dup_copies;
        std::unordered_map<uint64_t, size_t> seen_miss;
        uniq_first.reserve(count);
        seen_miss.reserve(count);
        for (size_t i = 0; i < count; ++i) {
            uint64_t key = pack_st_key(layer_id, row_ids[i]);
            auto it = st_index_.find(key);
            if (it != st_index_.end()) {
                ++hits_;
                st_lru_.splice(st_lru_.begin(), st_lru_, it->second);
                std::memcpy(out_fp32 + i * row_elems, it->second->values.data(), row_elems * sizeof(float));
            } else {
                auto [sit, inserted] = seen_miss.emplace(row_ids[i], i);
                if (inserted) {
                    uniq_first.push_back(i);
                } else {
                    dup_copies.emplace_back(i, sit->second);
                }
            }
        }
        if (uniq_first.empty()) return;
        misses_ += uniq_first.size();
        bool done_uring = false;
#ifdef WARPGRID_HAS_IO_URING
        done_uring = read_st_rows_uring(tbl, row_ids, uniq_first, out_fp32, row_elems);
#endif
        if (!done_uring) {
            if (!pool_) pool_ = std::make_unique<StPool>();
            std::mutex err_mu;
            std::exception_ptr first_err;
            pool_->run(uniq_first.size(), [&](size_t begin, size_t end) {
                try {
                    for (size_t k = begin; k < end; ++k) {
                        size_t idx = uniq_first[k];
                        read_st_row_uncached(tbl, row_ids[idx], out_fp32 + idx * row_elems, row_elems);
                    }
                } catch (...) {
                    std::lock_guard<std::mutex> lk(err_mu);
                    if (!first_err) first_err = std::current_exception();
                }
            });
            if (first_err) std::rethrow_exception(first_err);
        }
        for (const auto& dc : dup_copies) {
            std::memcpy(out_fp32 + dc.first * row_elems, out_fp32 + dc.second * row_elems, row_elems * sizeof(float));
        }
        if (max_cached_rows_ > 0 && uniq_first.size() <= max_cached_rows_) {
            for (size_t idx : uniq_first) {
                uint64_t key = pack_st_key(layer_id, row_ids[idx]);
                if (st_index_.count(key)) continue;
                if (st_lru_.size() >= max_cached_rows_) {
                    st_index_.erase(st_lru_.back().key);
                    st_lru_.pop_back();
                }
                StCacheEntry entry;
                entry.key = key;
                const float* rp = out_fp32 + idx * row_elems;
                entry.values.assign(rp, rp + row_elems);
                st_lru_.push_front(std::move(entry));
                st_index_[key] = st_lru_.begin();
            }
        }
    }

    void lookup_two_layers_parallel(int layer0, const uint64_t* rows0, float* out0,
                                    int layer1, const uint64_t* rows1, float* out1,
                                    size_t count, size_t row_elems) {
        if (!is_safetensors_ || count < 2) {
            lookup_layer_rows_parallel(layer0, rows0, count, out0, row_elems);
            lookup_layer_rows_parallel(layer1, rows1, count, out1, row_elems);
            return;
        }
        auto l0 = st_layers_.find(layer0);
        auto l1 = st_layers_.find(layer1);
        if (l0 == st_layers_.end() || l1 == st_layers_.end()) {
            lookup_layer_rows_parallel(layer0, rows0, count, out0, row_elems);
            lookup_layer_rows_parallel(layer1, rows1, count, out1, row_elems);
            return;
        }
        const StLayerTable* tbls[2] = {&l0->second, &l1->second};
        int lids[2] = {layer0, layer1};
        const uint64_t* rids[2] = {rows0, rows1};
        float* outs[2] = {out0, out1};

        std::vector<size_t> uniq_first[2];
        std::vector<std::pair<size_t, size_t>> dup_copies[2];
#ifdef WARPGRID_HAS_IO_URING
        std::vector<StMissReq> all_reqs;
        all_reqs.reserve(count * 2);
#endif
        for (int s = 0; s < 2; ++s) {
            std::unordered_map<uint64_t, size_t> seen_miss;
            uniq_first[s].reserve(count);
            seen_miss.reserve(count);
            for (size_t i = 0; i < count; ++i) {
                uint64_t key = pack_st_key(lids[s], rids[s][i]);
                auto it = st_index_.find(key);
                if (it != st_index_.end()) {
                    ++hits_;
                    st_lru_.splice(st_lru_.begin(), st_lru_, it->second);
                    std::memcpy(outs[s] + i * row_elems, it->second->values.data(), row_elems * sizeof(float));
                } else {
                    auto [sit, inserted] = seen_miss.emplace(rids[s][i], i);
                    if (inserted) {
                        uniq_first[s].push_back(i);
#ifdef WARPGRID_HAS_IO_URING
                        all_reqs.push_back(StMissReq{tbls[s], rids[s][i], outs[s] + i * row_elems});
#endif
                    } else {
                        dup_copies[s].emplace_back(i, sit->second);
                    }
                }
            }
        }
        size_t total_misses = uniq_first[0].size() + uniq_first[1].size();
        if (total_misses == 0) return;
        misses_ += total_misses;
        bool done_uring = false;
#ifdef WARPGRID_HAS_IO_URING
        done_uring = read_st_misses_uring(all_reqs, row_elems);
#endif
        if (!done_uring) {
            if (!pool_) pool_ = std::make_unique<StPool>();
            std::mutex err_mu;
            std::exception_ptr first_err;
            size_t n0 = uniq_first[0].size();
            pool_->run(total_misses, [&](size_t begin, size_t end) {
                try {
                    for (size_t k = begin; k < end; ++k) {
                        int s = (k < n0) ? 0 : 1;
                        size_t idx = uniq_first[s][s == 0 ? k : (k - n0)];
                        read_st_row_uncached(*tbls[s], rids[s][idx], outs[s] + idx * row_elems, row_elems);
                    }
                } catch (...) {
                    std::lock_guard<std::mutex> lk(err_mu);
                    if (!first_err) first_err = std::current_exception();
                }
            });
            if (first_err) std::rethrow_exception(first_err);
        }
        for (int s = 0; s < 2; ++s) {
            for (const auto& dc : dup_copies[s]) {
                std::memcpy(outs[s] + dc.first * row_elems, outs[s] + dc.second * row_elems, row_elems * sizeof(float));
            }
            if (max_cached_rows_ > 0 && uniq_first[s].size() <= max_cached_rows_) {
                for (size_t idx : uniq_first[s]) {
                    uint64_t key = pack_st_key(lids[s], rids[s][idx]);
                    if (st_index_.count(key)) continue;
                    if (st_lru_.size() >= max_cached_rows_) {
                        st_index_.erase(st_lru_.back().key);
                        st_lru_.pop_back();
                    }
                    StCacheEntry entry;
                    entry.key = key;
                    const float* rp = outs[s] + idx * row_elems;
                    entry.values.assign(rp, rp + row_elems);
                    st_lru_.push_front(std::move(entry));
                    st_index_[key] = st_lru_.begin();
                }
            }
        }
    }

    void prefetch_layer_rows_async(int layer_id, std::vector<uint64_t> row_ids,
                                   float* out_fp32, size_t row_elems) {
        wait_prefetch();
        async_err_ = nullptr;
        async_prefetch_ = std::thread([this, layer_id, rows = std::move(row_ids), out_fp32, row_elems]() {
            try {
                lookup_layer_rows_parallel(layer_id, rows.data(), rows.size(), out_fp32, row_elems);
            } catch (...) {
                async_err_ = std::current_exception();
            }
        });
    }

    void wait_prefetch() {
        if (async_prefetch_.joinable()) {
            async_prefetch_.join();
        }
        if (async_err_) {
            auto e = async_err_;
            async_err_ = nullptr;
            std::rethrow_exception(e);
        }
    }

    ~EngramTable() {
        if (async_prefetch_.joinable()) {
            async_prefetch_.join();
        }
#ifdef WARPGRID_HAS_IO_URING
        if (ring_ok_) {
            ::io_uring_queue_exit(&ring_);
            ring_ok_ = false;
        }
        if (uring_slab_) {
            std::free(uring_slab_);
            uring_slab_ = nullptr;
        }
#endif
    }
};

}
