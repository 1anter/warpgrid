#include "../src/cuda/kernels_gguf.cuh"
#include "../src/csa2_indexer_tile.hpp"
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

namespace {

#define CHECK_CUDA(call)                                                                 \
    do {                                                                                 \
        cudaError_t err__ = (call);                                                      \
        if (err__ != cudaSuccess) {                                                      \
            fprintf(stderr, "CUDA error %s:%d: %s\n", __FILE__, __LINE__,                \
                    cudaGetErrorString(err__));                                          \
            std::exit(1);                                                                \
        }                                                                                \
    } while (0)

uint16_t f32_to_f16_bits(float v) {
    __half h = __float2half_rn(v);
    uint16_t u = 0;
    std::memcpy(&u, &h, sizeof(u));
    return u;
}

float f16_bits_to_f32(uint16_t u) {
    __half h;
    std::memcpy(&h, &u, sizeof(h));
    return __half2float(h);
}

int test_indexer_parity(uint32_t n_elig, uint32_t T, uint32_t n_idx_head, uint32_t top_k, bool paged, bool batched) {
    const uint32_t idx_dim = 128u;
    const uint32_t ratio = 4u;
    const uint32_t epb = 64u / ratio;
    const uint32_t num_blocks = (n_elig + epb - 1u) / epb;
    const uint32_t max_comp = num_blocks * epb;
    const float iw_scale = 0.25f;

    std::mt19937 rng(2026u + n_elig + T * 13u + (paged ? 7u : 0u));
    std::uniform_real_distribution<float> dist(-0.5f, 0.5f);

    std::vector<float> h_q((size_t)T * n_idx_head * idx_dim);
    std::vector<float> h_w((size_t)T * n_idx_head);
    for (auto& v : h_q) v = dist(rng);
    for (auto& v : h_w) v = dist(rng) + 0.5f;

    std::vector<int32_t> h_bt(num_blocks);
    for (uint32_t b = 0; b < num_blocks; ++b) h_bt[b] = (int32_t)b;
    if (paged) {
        std::shuffle(h_bt.begin(), h_bt.end(), rng);
    }

    std::vector<uint16_t> h_ik((size_t)max_comp * idx_dim);
    for (auto& v : h_ik) v = f32_to_f16_bits(dist(rng));

    std::vector<int32_t> h_pos_slot(3);
    h_pos_slot[0] = (int32_t)(n_elig * ratio - T);
    h_pos_slot[1] = 0;
    h_pos_slot[2] = (int32_t)(T - 1u);

    std::vector<int32_t> h_slots(T, 0);
    std::vector<int32_t> h_pos(T);
    for (uint32_t t = 0; t < T; ++t) h_pos[t] = (int32_t)(n_elig * ratio - 1u);

    float *d_q = nullptr, *d_w = nullptr, *d_scores = nullptr;
    uint16_t* d_ik = nullptr;
    int32_t *d_topk = nullptr, *d_pos_slot = nullptr, *d_bt = nullptr, *d_slots = nullptr, *d_pos = nullptr;

    CHECK_CUDA(cudaMalloc(&d_q, h_q.size() * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_w, h_w.size() * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_ik, h_ik.size() * sizeof(uint16_t)));
    CHECK_CUDA(cudaMalloc(&d_scores, (size_t)T * max_comp * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_topk, (size_t)T * top_k * sizeof(int32_t)));
    CHECK_CUDA(cudaMalloc(&d_pos_slot, 3 * sizeof(int32_t)));
    CHECK_CUDA(cudaMalloc(&d_bt, h_bt.size() * sizeof(int32_t)));
    CHECK_CUDA(cudaMalloc(&d_slots, h_slots.size() * sizeof(int32_t)));
    CHECK_CUDA(cudaMalloc(&d_pos, h_pos.size() * sizeof(int32_t)));

    CHECK_CUDA(cudaMemcpy(d_q, h_q.data(), h_q.size() * sizeof(float), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_w, h_w.data(), h_w.size() * sizeof(float), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_ik, h_ik.data(), h_ik.size() * sizeof(uint16_t), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_pos_slot, h_pos_slot.data(), 3 * sizeof(int32_t), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_bt, h_bt.data(), h_bt.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_slots, h_slots.data(), h_slots.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_pos, h_pos.data(), h_pos.size() * sizeof(int32_t), cudaMemcpyHostToDevice));

    if (batched) {
        ink::cuda_gguf::launch_indexer_score_topk_batched(
            d_q, d_ik, d_w, d_scores, d_topk, d_slots, d_pos, T, max_comp,
            n_idx_head, idx_dim, ratio, 4096u, top_k, iw_scale, 0, false,
            paged ? d_bt : nullptr, paged ? num_blocks : 0u);
    } else {
        ink::cuda_gguf::launch_indexer_score_topk_dpos(
            d_q, d_ik, d_w, d_scores, d_topk, d_pos_slot, T, max_comp,
            n_idx_head, idx_dim, ratio, 4096u, top_k, iw_scale, 0,
            nullptr, nullptr, false,
            paged ? d_bt : nullptr, paged ? num_blocks : 0u);
    }
    CHECK_CUDA(cudaDeviceSynchronize());

    std::vector<float> h_scores((size_t)T * max_comp);
    std::vector<int32_t> h_topk((size_t)T * top_k);
    CHECK_CUDA(cudaMemcpy(h_scores.data(), d_scores, h_scores.size() * sizeof(float), cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(h_topk.data(), d_topk, h_topk.size() * sizeof(int32_t), cudaMemcpyDeviceToHost));

    int fails = 0;
    for (uint32_t t = 0; t < T; ++t) {
        uint32_t q_pos = batched ? (uint32_t)h_pos[t] : (uint32_t)(h_pos_slot[0] + (int32_t)t);
        uint32_t row_elig = (q_pos + 1u) / ratio;
        if (row_elig > max_comp) row_elig = max_comp;

        std::vector<int32_t> ref_logical(top_k);
        ink::csa2_radix12_select_topk_host(h_scores.data() + (size_t)t * max_comp, row_elig, top_k, ref_logical.data());
        for (uint32_t k = 0; k < top_k; ++k) {
            int32_t lidx = ref_logical[k];
            int32_t ref_phys = lidx;
            if (paged && lidx >= 0) {
                uint32_t b = (uint32_t)lidx / epb;
                uint32_t r = (uint32_t)lidx % epb;
                ref_phys = (int32_t)((uint32_t)h_bt[b] * epb + r);
            }
            if (h_topk[(size_t)t * top_k + k] != ref_phys) {
                if (fails < 5) {
                    fprintf(stderr, "MISMATCH n_elig=%u T=%u paged=%d batched=%d t=%u k=%u got=%d ref=%d\n",
                            n_elig, T, (int)paged, (int)batched, t, k, h_topk[(size_t)t * top_k + k], ref_phys);
                }
                ++fails;
            }
        }

        const uint32_t check_samples = std::min<uint32_t>(row_elig, 32u);
        for (uint32_t si = 0; si < check_samples; ++si) {
            uint32_t c = (si * 997u) % row_elig;
            uint32_t phys = paged ? ((uint32_t)h_bt[c / epb] * epb + (c % epb)) : c;
            float ref_sc = 0.0f;
            for (uint32_t h = 0; h < n_idx_head; ++h) {
                float dot = 0.0f;
                const float* qp = h_q.data() + ((size_t)t * n_idx_head + h) * idx_dim;
                const uint16_t* kp = h_ik.data() + (size_t)phys * idx_dim;
                for (uint32_t d = 0; d < idx_dim; ++d) {
                    dot += f16_bits_to_f32(f32_to_f16_bits(qp[d])) * f16_bits_to_f32(kp[d]);
                }
                ref_sc += std::max(dot, 0.0f) * h_w[(size_t)t * n_idx_head + h] * iw_scale;
            }
            float err = std::fabs(h_scores[(size_t)t * max_comp + c] - ref_sc);
            if (err > 1e-2f) {
                if (fails < 5) {
                    fprintf(stderr, "SCORE MISMATCH c=%u got=%.5f ref=%.5f err=%.5f\n",
                            c, h_scores[(size_t)t * max_comp + c], ref_sc, err);
                }
                ++fails;
            }
        }
    }

    cudaFree(d_q); cudaFree(d_w); cudaFree(d_ik); cudaFree(d_scores);
    cudaFree(d_topk); cudaFree(d_pos_slot); cudaFree(d_bt); cudaFree(d_slots); cudaFree(d_pos);

    printf("[CSA2 Indexer n_elig=%u T=%u paged=%d batched=%d] %s\n",
           n_elig, T, (int)paged, (int)batched, fails == 0 ? "PASS" : "FAIL");
    return fails == 0 ? 0 : 1;
}

void bench_indexer(uint32_t seq_len, uint32_t n_idx_head, uint32_t top_k) {
    const uint32_t ratio = 4u;
    const uint32_t idx_dim = 128u;
    const uint32_t n_elig = seq_len / ratio;
    const uint32_t epb = 64u / ratio;
    const uint32_t num_blocks = (n_elig + epb - 1u) / epb;
    const uint32_t max_comp = num_blocks * epb;

    std::vector<int32_t> h_bt(num_blocks);
    for (uint32_t b = 0; b < num_blocks; ++b) h_bt[b] = (int32_t)b;
    std::vector<int32_t> h_pos_slot = {(int32_t)(seq_len - 1u), 0, 0};

    float *d_q = nullptr, *d_w = nullptr, *d_scores = nullptr;
    uint16_t* d_ik = nullptr;
    int32_t *d_topk = nullptr, *d_pos_slot = nullptr, *d_bt = nullptr;
    CHECK_CUDA(cudaMalloc(&d_q, (size_t)n_idx_head * idx_dim * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_w, (size_t)n_idx_head * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_ik, (size_t)max_comp * idx_dim * sizeof(uint16_t)));
    CHECK_CUDA(cudaMalloc(&d_scores, (size_t)max_comp * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_topk, (size_t)top_k * sizeof(int32_t)));
    CHECK_CUDA(cudaMalloc(&d_pos_slot, 3 * sizeof(int32_t)));
    CHECK_CUDA(cudaMalloc(&d_bt, h_bt.size() * sizeof(int32_t)));
    std::vector<float> h_q((size_t)n_idx_head * idx_dim);
    std::vector<float> h_w((size_t)n_idx_head);
    for (size_t i = 0; i < h_q.size(); ++i) h_q[i] = ((float)((i * 2654435761u) & 0xFFFFu) / 65535.0f) - 0.5f;
    for (size_t i = 0; i < h_w.size(); ++i) h_w[i] = 0.25f + 0.5f * ((float)((i * 1597334677u) & 0xFFFFu) / 65535.0f);
    std::vector<uint16_t> h_ik((size_t)max_comp * idx_dim);
    uint16_t lut[64];
    for (int i = 0; i < 64; ++i) lut[i] = f32_to_f16_bits(((float)i / 63.0f) - 0.5f);
    for (size_t i = 0; i < h_ik.size(); ++i) {
        h_ik[i] = lut[((i * 2654435761u) >> 26) & 63u];
    }
    CHECK_CUDA(cudaMemcpy(d_q, h_q.data(), h_q.size() * sizeof(float), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_w, h_w.data(), h_w.size() * sizeof(float), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_ik, h_ik.data(), h_ik.size() * sizeof(uint16_t), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_pos_slot, h_pos_slot.data(), 3 * sizeof(int32_t), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_bt, h_bt.data(), h_bt.size() * sizeof(int32_t), cudaMemcpyHostToDevice));

    for (int i = 0; i < 5; ++i) {
        ink::cuda_gguf::launch_indexer_score_topk_dpos(
            d_q, d_ik, d_w, d_scores, d_topk, d_pos_slot, 1u, max_comp,
            n_idx_head, idx_dim, ratio, 4096u, top_k, 0.25f, 0,
            nullptr, nullptr, false, d_bt, num_blocks);
    }
    CHECK_CUDA(cudaDeviceSynchronize());

    cudaEvent_t ev0, ev1;
    CHECK_CUDA(cudaEventCreate(&ev0));
    CHECK_CUDA(cudaEventCreate(&ev1));
    const int iters = 30;
    CHECK_CUDA(cudaEventRecord(ev0, 0));
    for (int i = 0; i < iters; ++i) {
        ink::cuda_gguf::launch_indexer_score_topk_dpos(
            d_q, d_ik, d_w, d_scores, d_topk, d_pos_slot, 1u, max_comp,
            n_idx_head, idx_dim, ratio, 4096u, top_k, 0.25f, 0,
            nullptr, nullptr, false, d_bt, num_blocks);
    }
    CHECK_CUDA(cudaEventRecord(ev1, 0));
    CHECK_CUDA(cudaEventSynchronize(ev1));
    float ms = 0.0f;
    CHECK_CUDA(cudaEventElapsedTime(&ms, ev0, ev1));
    double us = (double)ms * 1000.0 / iters;
    double bytes = (double)n_elig * 256.0 + (double)n_elig * 4.0 * 3.0;
    printf("[CSA2 Bench seq_len=%u (n_elig=%u) H=%u topk=%u] %.1f us/layer (eff %.1f GB/s, 27 layers = %.2f ms)\n",
           seq_len, n_elig, n_idx_head, top_k, us, bytes / (us * 1e3), us * 27.0 / 1000.0);

    cudaEventDestroy(ev0);
    cudaEventDestroy(ev1);
    cudaFree(d_q); cudaFree(d_w); cudaFree(d_ik); cudaFree(d_scores);
    cudaFree(d_topk); cudaFree(d_pos_slot); cudaFree(d_bt);
}

}

int main() {
    int fails = 0;
    fails += test_indexer_parity(4096u, 1u, 64u, 512u, false, false);
    fails += test_indexer_parity(32768u, 1u, 64u, 512u, true, false);
    fails += test_indexer_parity(163840u, 1u, 64u, 512u, true, false);
    fails += test_indexer_parity(163840u, 4u, 64u, 512u, true, false);
    fails += test_indexer_parity(262144u, 1u, 64u, 512u, true, false);
    fails += test_indexer_parity(163840u, 4u, 64u, 512u, true, true);
    bench_indexer(32768u, 64u, 512u);
    bench_indexer(262144u, 64u, 512u);
    bench_indexer(655360u, 64u, 512u);
    bench_indexer(1048576u, 64u, 512u);
    return fails == 0 ? 0 : 1;
}
