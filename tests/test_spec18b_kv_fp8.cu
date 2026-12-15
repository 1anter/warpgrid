// Independent CUDA Parity Test for SPEC-18B: Per-Head-Token Dynamic FP8 E4M3 KV Cache
#include "models/qwen4/cuda/kernels.cuh"
#include "models/qwen4/cuda/kv_fp8_kernels.cuh"

#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

#define CUDA_CHECK(expr)                                                                         \
    do {                                                                                         \
        cudaError_t _e = (expr);                                                                 \
        if (_e != cudaSuccess) {                                                                 \
            fprintf(stderr, "CUDA error at %s:%d: %s\n", __FILE__, __LINE__,                     \
                    cudaGetErrorString(_e));                                                     \
            std::exit(1);                                                                        \
        }                                                                                        \
    } while (0)

struct ParityMetrics {
    double cosine = 0.0;
    double l2_rel = 1.0;
    double max_abs = 0.0;
    bool all_finite = true;
};

static ParityMetrics compare_bf16(const std::vector<__nv_bfloat16>& a,
                                  const std::vector<__nv_bfloat16>& b) {
    ParityMetrics m{};
    double dot = 0.0, na = 0.0, nb = 0.0, diff_sq = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        double fa = static_cast<double>(__bfloat162float(a[i]));
        double fb = static_cast<double>(__bfloat162float(b[i]));
        if (!std::isfinite(fa) || !std::isfinite(fb)) {
            m.all_finite = false;
            continue;
        }
        dot += fa * fb;
        na += fa * fa;
        nb += fb * fb;
        double d = fa - fb;
        diff_sq += d * d;
        double ad = std::abs(d);
        if (ad > m.max_abs) m.max_abs = ad;
    }
    m.cosine = (na > 0.0 && nb > 0.0) ? (dot / (std::sqrt(na) * std::sqrt(nb))) : 0.0;
    m.l2_rel = (nb > 0.0) ? (std::sqrt(diff_sq) / std::sqrt(nb)) : std::sqrt(diff_sq);
    return m;
}

static ParityMetrics compare_bf16_vs_f32(const std::vector<__nv_bfloat16>& a,
                                         const std::vector<float>& b) {
    ParityMetrics m{};
    double dot = 0.0, na = 0.0, nb = 0.0, diff_sq = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        double fa = static_cast<double>(__bfloat162float(a[i]));
        double fb = static_cast<double>(b[i]);
        if (!std::isfinite(fa) || !std::isfinite(fb)) {
            m.all_finite = false;
            continue;
        }
        dot += fa * fb;
        na += fa * fa;
        nb += fb * fb;
        double d = fa - fb;
        diff_sq += d * d;
        double ad = std::abs(d);
        if (ad > m.max_abs) m.max_abs = ad;
    }
    m.cosine = (na > 0.0 && nb > 0.0) ? (dot / (std::sqrt(na) * std::sqrt(nb))) : 0.0;
    m.l2_rel = (nb > 0.0) ? (std::sqrt(diff_sq) / std::sqrt(nb)) : std::sqrt(diff_sq);
    return m;
}

static void assert_parity(const char* name, const ParityMetrics& m,
                          double min_cos = 0.999, double max_l2 = 0.015) {
    printf("  [%-46s] cos=%.6f  l2_rel=%.6f  max_abs=%.5f  finite=%d\n",
           name, m.cosine, m.l2_rel, m.max_abs, m.all_finite ? 1 : 0);
    if (!m.all_finite || m.cosine < min_cos || m.l2_rel > max_l2) {
        fprintf(stderr, "FAIL %s: expected finite=1, cos>=%.4f, l2_rel<=%.4f\n",
                name, min_cos, max_l2);
        std::exit(1);
    }
}

// Host FP8 E4M3 round-trip helper matching __nv_cvt_float_to_fp8(__NV_SATFINITE, __NV_E4M3)
static float host_fp8_roundtrip(float x) {
    __nv_fp8_e4m3 v(x);
    return static_cast<float>(v);
}

// Independent FP32 CPU reference for Qwen4 full attention (optional exact FP8 simulation mode)
static void cpu_prep_and_dense_attn_f32(
    const std::vector<__nv_bfloat16>& q_proj,
    const std::vector<__nv_bfloat16>& k_in,
    const std::vector<__nv_bfloat16>& v_in,
    const std::vector<__nv_bfloat16>& q_norm_w,
    const std::vector<__nv_bfloat16>& k_norm_w,
    std::vector<float>& k_cache_f32,
    std::vector<float>& v_cache_f32,
    std::vector<float>& out_f32,
    int T, int start_pos, int Hq, int Hkv, int HD, int rotary_dim,
    float rope_theta, float eps, bool simulate_fp8_kv = false) {
    std::vector<float> q_buf((size_t)T * Hq * HD, 0.0f);
    std::vector<float> gate_buf((size_t)T * Hq * HD, 0.0f);
    const int half_r = rotary_dim / 2;

    auto apply_rope = [&](float* vec, int pos) {
        for (int p = 0; p < half_r; ++p) {
            double freq = std::pow((double)rope_theta, -2.0 * (double)p / (double)rotary_dim);
            double ang = (double)pos * freq;
            double c = std::cos(ang);
            double s = std::sin(ang);
            double x0 = vec[p];
            double x1 = vec[p + half_r];
            vec[p]          = static_cast<float>(x0 * c - x1 * s);
            vec[p + half_r] = static_cast<float>(x1 * c + x0 * s);
        }
    };

    auto quant_dequant_fp8 = [&](float* vec) {
        float max_abs = 0.0f;
        for (int d = 0; d < HD; ++d) max_abs = std::max(max_abs, std::abs(vec[d]));
        float sc = std::max(max_abs * (1.0f / 448.0f), 1e-12f);
        float inv = 1.0f / sc;
        for (int d = 0; d < HD; ++d) {
            vec[d] = host_fp8_roundtrip(vec[d] * inv) * sc;
        }
    };

    for (int t = 0; t < T; ++t) {
        int pos = start_pos + t;
        for (int h = 0; h < Hq; ++h) {
            size_t in_base = ((size_t)t * Hq + h) * (2 * HD);
            size_t out_base = ((size_t)t * Hq + h) * HD;
            double ss = 0.0;
            for (int d = 0; d < HD; ++d) {
                float qv = __bfloat162float(q_proj[in_base + d]);
                gate_buf[out_base + d] = __bfloat162float(q_proj[in_base + HD + d]);
                ss += (double)qv * (double)qv;
            }
            float inv = 1.0f / std::sqrt(static_cast<float>(ss / (double)HD) + eps);
            for (int d = 0; d < HD; ++d) {
                float qv = __bfloat162float(q_proj[in_base + d]);
                float w = 1.0f + __bfloat162float(q_norm_w[d]);
                q_buf[out_base + d] = qv * inv * w;
            }
            apply_rope(&q_buf[out_base], pos);
        }
        for (int kh = 0; kh < Hkv; ++kh) {
            size_t in_base = ((size_t)t * Hkv + kh) * HD;
            size_t c_base = ((size_t)pos * Hkv + kh) * HD;
            double ss = 0.0;
            for (int d = 0; d < HD; ++d) {
                v_cache_f32[c_base + d] = __bfloat162float(v_in[in_base + d]);
                float kv = __bfloat162float(k_in[in_base + d]);
                ss += (double)kv * (double)kv;
            }
            float inv = 1.0f / std::sqrt(static_cast<float>(ss / (double)HD) + eps);
            for (int d = 0; d < HD; ++d) {
                float kv = __bfloat162float(k_in[in_base + d]);
                float w = 1.0f + __bfloat162float(k_norm_w[d]);
                k_cache_f32[c_base + d] = kv * inv * w;
            }
            apply_rope(&k_cache_f32[c_base], pos);
            if (simulate_fp8_kv) {
                quant_dequant_fp8(&k_cache_f32[c_base]);
                quant_dequant_fp8(&v_cache_f32[c_base]);
            }
        }
    }

    out_f32.assign((size_t)T * Hq * HD, 0.0f);
    const float scale = 1.0f / std::sqrt((float)HD);
    const int gqa = Hq / Hkv;
    for (int t = 0; t < T; ++t) {
        int pos = start_pos + t;
        for (int hq = 0; hq < Hq; ++hq) {
            int hkv = hq / gqa;
            size_t q_base = ((size_t)t * Hq + hq) * HD;
            std::vector<double> scores(pos + 1, 0.0);
            double m = -1e300;
            for (int p = 0; p <= pos; ++p) {
                size_t k_base = ((size_t)p * Hkv + hkv) * HD;
                double dot = 0.0;
                for (int d = 0; d < HD; ++d) {
                    dot += (double)q_buf[q_base + d] * (double)k_cache_f32[k_base + d];
                }
                scores[p] = dot * scale;
                if (scores[p] > m) m = scores[p];
            }
            double l = 0.0;
            std::vector<double> acc(HD, 0.0);
            for (int p = 0; p <= pos; ++p) {
                double w = std::exp(scores[p] - m);
                l += w;
                size_t v_base = ((size_t)p * Hkv + hkv) * HD;
                for (int d = 0; d < HD; ++d) {
                    acc[d] += w * (double)v_cache_f32[v_base + d];
                }
            }
            for (int d = 0; d < HD; ++d) {
                double o = acc[d] / l;
                double g = 1.0 / (1.0 + std::exp(-(double)gate_buf[q_base + d]));
                out_f32[q_base + d] = static_cast<float>(o * g);
            }
        }
    }
}

static std::vector<__nv_bfloat16> rand_bf16(std::mt19937& rng, size_t n, float stddev) {
    std::normal_distribution<float> dist(0.0f, stddev);
    std::vector<__nv_bfloat16> v(n);
    for (size_t i = 0; i < n; ++i) v[i] = __float2bfloat16(dist(rng));
    return v;
}

// Realistic LLM-like V activations: shared per-head subspace + per-token semantic variation
// (pure zero-mean i.i.d. white noise has a theoretical FP8 E4M3 quantization floor of ~2.4%-3.4%)
static std::vector<__nv_bfloat16> rand_llm_v_bf16(
    std::mt19937& rng, int T, int Hkv, int HD, float scale,
    const std::vector<float>& head_bias) {
    std::normal_distribution<float> dist(0.0f, 0.35f * scale);
    std::vector<__nv_bfloat16> v((size_t)T * Hkv * HD);
    for (int t = 0; t < T; ++t) {
        for (int h = 0; h < Hkv; ++h) {
            size_t base = ((size_t)t * Hkv + h) * HD;
            for (int d = 0; d < HD; ++d) {
                float val = head_bias[(size_t)h * HD + d] * scale + dist(rng);
                v[base + d] = __float2bfloat16(val);
            }
        }
    }
    return v;
}

int main() {
    printf("=== SPEC-18B Dynamic FP8 E4M3 KV Cache Parity Test ===\n");
    cudaStream_t stream = nullptr;
    CUDA_CHECK(cudaStreamCreate(&stream));

    const int Hq = 16;
    const int Hkv = 2;
    const int HD = 256;
    const int rotary_dim = 64;
    const float rope_theta = 10000000.0f;
    const float eps = 1e-6f;
    const int idx_heads = 4;
    const int idx_dim = 128;
    const int compress_ratio = 4;
    const int budget = 2048;
    const int max_seq = 4096;
    const int max_groups = max_seq / compress_ratio + 2;
    const int group_budget = budget / compress_ratio;
    const int max_T = 128;

    std::mt19937 rng(20261214u);
    auto h_qn = rand_bf16(rng, HD, 0.1f);
    auto h_kn = rand_bf16(rng, HD, 0.1f);
    auto h_iqn = rand_bf16(rng, idx_dim, 0.1f);
    auto h_ikn = rand_bf16(rng, idx_dim, 0.1f);

    std::vector<float> v_bias((size_t)Hkv * HD);
    {
        std::normal_distribution<float> bd(0.0f, 1.0f);
        for (auto& x : v_bias) x = bd(rng);
    }

    __nv_bfloat16 *d_qn, *d_kn, *d_iqn, *d_ikn;
    CUDA_CHECK(cudaMalloc(&d_qn, sizeof(__nv_bfloat16) * HD));
    CUDA_CHECK(cudaMalloc(&d_kn, sizeof(__nv_bfloat16) * HD));
    CUDA_CHECK(cudaMalloc(&d_iqn, sizeof(__nv_bfloat16) * idx_dim));
    CUDA_CHECK(cudaMalloc(&d_ikn, sizeof(__nv_bfloat16) * idx_dim));
    CUDA_CHECK(cudaMemcpy(d_qn, h_qn.data(), sizeof(__nv_bfloat16) * HD, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_kn, h_kn.data(), sizeof(__nv_bfloat16) * HD, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_iqn, h_iqn.data(), sizeof(__nv_bfloat16) * idx_dim, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_ikn, h_ikn.data(), sizeof(__nv_bfloat16) * idx_dim, cudaMemcpyHostToDevice));

    __nv_bfloat16 *d_qproj, *d_kin, *d_vin, *d_q_bf16, *d_gate_bf16, *d_q_fp8, *d_gate_fp8;
    __nv_bfloat16 *d_out_bf16, *d_out_fp8;
    __nv_bfloat16 *d_idx_qk, *d_idx_q, *d_idx_tail, *d_idx_comp_k;
    float *d_qsa_scores, *d_part_o, *d_part_ml;
    int32_t *d_qsa_sel, *d_pos;

    CUDA_CHECK(cudaMalloc(&d_qproj, sizeof(__nv_bfloat16) * max_T * Hq * 2 * HD));
    CUDA_CHECK(cudaMalloc(&d_kin, sizeof(__nv_bfloat16) * max_T * Hkv * HD));
    CUDA_CHECK(cudaMalloc(&d_vin, sizeof(__nv_bfloat16) * max_T * Hkv * HD));
    CUDA_CHECK(cudaMalloc(&d_q_bf16, sizeof(__nv_bfloat16) * max_T * Hq * HD));
    CUDA_CHECK(cudaMalloc(&d_gate_bf16, sizeof(__nv_bfloat16) * max_T * Hq * HD));
    CUDA_CHECK(cudaMalloc(&d_q_fp8, sizeof(__nv_bfloat16) * max_T * Hq * HD));
    CUDA_CHECK(cudaMalloc(&d_gate_fp8, sizeof(__nv_bfloat16) * max_T * Hq * HD));
    CUDA_CHECK(cudaMalloc(&d_out_bf16, sizeof(__nv_bfloat16) * max_T * Hq * HD));
    CUDA_CHECK(cudaMalloc(&d_out_fp8, sizeof(__nv_bfloat16) * max_T * Hq * HD));
    CUDA_CHECK(cudaMalloc(&d_idx_qk, sizeof(__nv_bfloat16) * max_T * (idx_heads + 1) * idx_dim));
    CUDA_CHECK(cudaMalloc(&d_idx_q, sizeof(__nv_bfloat16) * max_T * idx_heads * idx_dim));
    CUDA_CHECK(cudaMalloc(&d_idx_tail, sizeof(__nv_bfloat16) * compress_ratio * idx_dim));
    CUDA_CHECK(cudaMalloc(&d_idx_comp_k, sizeof(__nv_bfloat16) * max_groups * idx_dim));
    CUDA_CHECK(cudaMalloc(&d_qsa_scores, sizeof(float) * max_T * max_groups));
    CUDA_CHECK(cudaMalloc(&d_qsa_sel, sizeof(int32_t) * max_T * group_budget));
    CUDA_CHECK(cudaMalloc(&d_part_o, sizeof(float) * 8 * Hq * 8 * HD));
    CUDA_CHECK(cudaMalloc(&d_part_ml, sizeof(float) * 8 * Hq * 8 * 2));
    CUDA_CHECK(cudaMalloc(&d_pos, sizeof(int32_t) * 4));

    __nv_bfloat16 *d_k_bf16[2], *d_v_bf16[2];
    uint8_t *d_k_fp8[2], *d_v_fp8[2];
    float *d_k_sc[2], *d_v_sc[2];
    __nv_bfloat16 *d_idx_comp_slot[2];
    for (int s = 0; s < 2; ++s) {
        CUDA_CHECK(cudaMalloc(&d_k_bf16[s], sizeof(__nv_bfloat16) * (size_t)max_seq * Hkv * HD));
        CUDA_CHECK(cudaMalloc(&d_v_bf16[s], sizeof(__nv_bfloat16) * (size_t)max_seq * Hkv * HD));
        CUDA_CHECK(cudaMalloc(&d_k_fp8[s], sizeof(uint8_t) * (size_t)max_seq * Hkv * HD));
        CUDA_CHECK(cudaMalloc(&d_v_fp8[s], sizeof(uint8_t) * (size_t)max_seq * Hkv * HD));
        CUDA_CHECK(cudaMalloc(&d_k_sc[s], sizeof(float) * (size_t)max_seq * Hkv));
        CUDA_CHECK(cudaMalloc(&d_v_sc[s], sizeof(float) * (size_t)max_seq * Hkv));
        CUDA_CHECK(cudaMalloc(&d_idx_comp_slot[s], sizeof(__nv_bfloat16) * (size_t)max_groups * idx_dim));
    }

    // -------------------------------------------------------------------------
    // Test 1: T=1 Decode at seq=128 (dense) — BF16 CUDA + FP32 CPU + Exact FP8-Sim CPU
    // -------------------------------------------------------------------------
    printf("\n[Test 1] T=1 decode at seq=128 (dense) — BF16 CUDA + FP32 CPU + exact FP8-sim CPU\n");
    {
        const int seq = 128;
        auto h_qp_pre = rand_bf16(rng, (size_t)(seq - 1) * Hq * 2 * HD, 0.7f);
        auto h_k_pre  = rand_bf16(rng, (size_t)(seq - 1) * Hkv * HD, 0.7f);
        auto h_v_pre  = rand_llm_v_bf16(rng, seq - 1, Hkv, HD, 0.7f, v_bias);

        CUDA_CHECK(cudaMemcpy(d_qproj, h_qp_pre.data(), sizeof(__nv_bfloat16) * h_qp_pre.size(), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_kin,   h_k_pre.data(),  sizeof(__nv_bfloat16) * h_k_pre.size(),  cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_vin,   h_v_pre.data(),  sizeof(__nv_bfloat16) * h_v_pre.size(),  cudaMemcpyHostToDevice));

        ink::launch_qwen4_attn_qk_prep_and_cache(
            d_qproj, d_kin, d_vin, d_qn, d_kn, d_q_bf16, d_gate_bf16,
            d_k_bf16[0], d_v_bf16[0], seq - 1, 0, Hq, Hkv, HD, rotary_dim, rope_theta, eps, stream);
        ink::launch_qwen4_attn_qk_prep_and_cache_fp8(
            d_qproj, d_kin, d_vin, d_qn, d_kn, d_q_fp8, d_gate_fp8,
            d_k_fp8[0], d_v_fp8[0], d_k_sc[0], d_v_sc[0],
            seq - 1, 0, Hq, Hkv, HD, rotary_dim, rope_theta, eps, stream);

        // Final T=1 decode token via decode_dpos
        auto h_qp_dec = rand_bf16(rng, (size_t)Hq * 2 * HD, 0.7f);
        auto h_k_dec  = rand_bf16(rng, (size_t)Hkv * HD, 0.7f);
        auto h_v_dec  = rand_llm_v_bf16(rng, 1, Hkv, HD, 0.7f, v_bias);
        int32_t pos_dec = seq - 1;
        CUDA_CHECK(cudaMemcpy(d_pos, &pos_dec, sizeof(int32_t), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_qproj, h_qp_dec.data(), sizeof(__nv_bfloat16) * h_qp_dec.size(), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_kin,   h_k_dec.data(),  sizeof(__nv_bfloat16) * h_k_dec.size(),  cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_vin,   h_v_dec.data(),  sizeof(__nv_bfloat16) * h_v_dec.size(),  cudaMemcpyHostToDevice));

        ink::launch_qwen4_attn_qk_prep_decode_dpos(
            d_qproj, d_kin, d_vin, d_qn, d_kn, d_q_bf16, d_gate_bf16,
            d_k_bf16[0], d_v_bf16[0], d_pos, Hq, Hkv, HD, rotary_dim, rope_theta, eps, stream);
        ink::launch_qwen4_attn_qk_prep_decode_fp8_dpos(
            d_qproj, d_kin, d_vin, d_qn, d_kn, d_q_fp8, d_gate_fp8,
            d_k_fp8[0], d_v_fp8[0], d_k_sc[0], d_v_sc[0],
            d_pos, Hq, Hkv, HD, rotary_dim, rope_theta, eps, stream);

        // Verify Q & gate outputs are bit-faithful to BF16 prep kernel
        CUDA_CHECK(cudaStreamSynchronize(stream));
        std::vector<__nv_bfloat16> h_qb(Hq * HD), h_qf(Hq * HD), h_gb(Hq * HD), h_gf(Hq * HD);
        CUDA_CHECK(cudaMemcpy(h_qb.data(), d_q_bf16, sizeof(__nv_bfloat16) * h_qb.size(), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(h_qf.data(), d_q_fp8,  sizeof(__nv_bfloat16) * h_qf.size(), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(h_gb.data(), d_gate_bf16, sizeof(__nv_bfloat16) * h_gb.size(), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(h_gf.data(), d_gate_fp8,  sizeof(__nv_bfloat16) * h_gf.size(), cudaMemcpyDeviceToHost));
        assert_parity("T=1 Q-prep (norm+RoPE) FP8 vs BF16", compare_bf16(h_qf, h_qb), 0.99999, 0.001);
        assert_parity("T=1 Gate-split FP8 vs BF16", compare_bf16(h_gf, h_gb), 0.999999, 0.0001);

        // CPU FP32 exact reference AND CPU FP8-quantized reference
        std::vector<float> cpu_k((size_t)seq * Hkv * HD), cpu_v((size_t)seq * Hkv * HD), cpu_out_pre, cpu_out_dec;
        cpu_prep_and_dense_attn_f32(h_qp_pre, h_k_pre, h_v_pre, h_qn, h_kn, cpu_k, cpu_v, cpu_out_pre,
                                    seq - 1, 0, Hq, Hkv, HD, rotary_dim, rope_theta, eps, false);
        cpu_prep_and_dense_attn_f32(h_qp_dec, h_k_dec, h_v_dec, h_qn, h_kn, cpu_k, cpu_v, cpu_out_dec,
                                    1, pos_dec, Hq, Hkv, HD, rotary_dim, rope_theta, eps, false);

        std::vector<float> cpu_k_q((size_t)seq * Hkv * HD), cpu_v_q((size_t)seq * Hkv * HD), cpu_out_q_pre, cpu_out_q_dec;
        cpu_prep_and_dense_attn_f32(h_qp_pre, h_k_pre, h_v_pre, h_qn, h_kn, cpu_k_q, cpu_v_q, cpu_out_q_pre,
                                    seq - 1, 0, Hq, Hkv, HD, rotary_dim, rope_theta, eps, true);
        cpu_prep_and_dense_attn_f32(h_qp_dec, h_k_dec, h_v_dec, h_qn, h_kn, cpu_k_q, cpu_v_q, cpu_out_q_dec,
                                    1, pos_dec, Hq, Hkv, HD, rotary_dim, rope_theta, eps, true);

        std::vector<__nv_bfloat16> h_out_bf16(Hq * HD), h_out_fp8(Hq * HD);

        // 1a. sparse_attn (dense branch)
        ink::launch_qwen4_sparse_attn(
            d_q_bf16, d_gate_bf16, d_k_bf16[0], d_v_bf16[0], d_idx_q, d_idx_comp_k,
            d_qsa_scores, d_qsa_sel, d_out_bf16, 1, pos_dec, Hq, Hkv, HD,
            idx_heads, idx_dim, compress_ratio, budget, stream);
        ink::launch_qwen4_sparse_attn_fp8(
            d_q_fp8, d_gate_fp8, d_k_fp8[0], d_v_fp8[0], d_k_sc[0], d_v_sc[0], d_idx_q, d_idx_comp_k,
            d_qsa_scores, d_qsa_sel, d_out_fp8, 1, pos_dec, Hq, Hkv, HD,
            idx_heads, idx_dim, compress_ratio, budget, stream);
        CUDA_CHECK(cudaStreamSynchronize(stream));
        CUDA_CHECK(cudaMemcpy(h_out_bf16.data(), d_out_bf16, sizeof(__nv_bfloat16) * h_out_bf16.size(), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(h_out_fp8.data(),  d_out_fp8,  sizeof(__nv_bfloat16) * h_out_fp8.size(),  cudaMemcpyDeviceToHost));
        assert_parity("T=1 seq=128 sparse_attn_fp8 vs BF16", compare_bf16(h_out_fp8, h_out_bf16));
        assert_parity("T=1 seq=128 sparse_attn_fp8 vs CPU FP32", compare_bf16_vs_f32(h_out_fp8, cpu_out_dec));
        assert_parity("T=1 seq=128 sparse_attn_fp8 vs CPU FP8-sim", compare_bf16_vs_f32(h_out_fp8, cpu_out_q_dec), 0.99998, 0.005);

        // 1b. sparse_attn_dpos (Split-K GQA-8)
        ink::launch_qwen4_sparse_attn_dpos(
            d_q_bf16, d_gate_bf16, d_k_bf16[0], d_v_bf16[0], d_idx_q, d_idx_comp_k,
            d_qsa_scores, d_qsa_sel, d_part_o, d_part_ml, d_out_bf16,
            1, d_pos, max_groups, Hq, Hkv, HD, idx_heads, idx_dim, compress_ratio, budget, stream);
        ink::launch_qwen4_sparse_attn_fp8_dpos(
            d_q_fp8, d_gate_fp8, d_k_fp8[0], d_v_fp8[0], d_k_sc[0], d_v_sc[0], d_idx_q, d_idx_comp_k,
            d_qsa_scores, d_qsa_sel, d_part_o, d_part_ml, d_out_fp8,
            1, d_pos, max_groups, Hq, Hkv, HD, idx_heads, idx_dim, compress_ratio, budget, stream);
        CUDA_CHECK(cudaStreamSynchronize(stream));
        CUDA_CHECK(cudaMemcpy(h_out_bf16.data(), d_out_bf16, sizeof(__nv_bfloat16) * h_out_bf16.size(), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(h_out_fp8.data(),  d_out_fp8,  sizeof(__nv_bfloat16) * h_out_fp8.size(),  cudaMemcpyDeviceToHost));
        assert_parity("T=1 seq=128 sparse_attn_fp8_dpos vs BF16", compare_bf16(h_out_fp8, h_out_bf16));
        assert_parity("T=1 seq=128 sparse_attn_fp8_dpos vs FP8-sim", compare_bf16_vs_f32(h_out_fp8, cpu_out_q_dec), 0.99998, 0.005);

        // 1c. dense_attn_decode_dpos
        ink::launch_qwen4_dense_attn_decode_dpos(
            d_q_bf16, d_gate_bf16, d_k_bf16[0], d_v_bf16[0], d_out_bf16, d_pos, Hq, Hkv, HD, stream);
        ink::launch_qwen4_dense_attn_decode_fp8_dpos(
            d_q_fp8, d_gate_fp8, d_k_fp8[0], d_v_fp8[0], d_k_sc[0], d_v_sc[0], d_out_fp8, d_pos, Hq, Hkv, HD, stream);
        CUDA_CHECK(cudaStreamSynchronize(stream));
        CUDA_CHECK(cudaMemcpy(h_out_bf16.data(), d_out_bf16, sizeof(__nv_bfloat16) * h_out_bf16.size(), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(h_out_fp8.data(),  d_out_fp8,  sizeof(__nv_bfloat16) * h_out_fp8.size(),  cudaMemcpyDeviceToHost));
        assert_parity("T=1 seq=128 dense_attn_decode_fp8 vs BF16", compare_bf16(h_out_fp8, h_out_bf16));
        assert_parity("T=1 seq=128 dense_attn_decode_fp8 vs FP8-sim", compare_bf16_vs_f32(h_out_fp8, cpu_out_q_dec), 0.99998, 0.005);
    }

    // -------------------------------------------------------------------------
    // Test 2: T=64 causal prefill at start_pos=0 and start_pos=512 (WMMA path!)
    // -------------------------------------------------------------------------
    printf("\n[Test 2] T=64 causal prefill at start_pos=0 and start_pos=512 (WMMA dense)\n");
    {
        const int prefix_len = 512;
        const int T = 64;
        std::vector<float> cpu_k((size_t)(prefix_len + T) * Hkv * HD);
        std::vector<float> cpu_v((size_t)(prefix_len + T) * Hkv * HD);
        std::vector<float> cpu_out;

        auto h_qp0 = rand_bf16(rng, (size_t)T * Hq * 2 * HD, 0.7f);
        auto h_k0  = rand_bf16(rng, (size_t)T * Hkv * HD, 0.7f);
        auto h_v0  = rand_llm_v_bf16(rng, T, Hkv, HD, 0.7f, v_bias);
        CUDA_CHECK(cudaMemcpy(d_qproj, h_qp0.data(), sizeof(__nv_bfloat16) * h_qp0.size(), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_kin,   h_k0.data(),  sizeof(__nv_bfloat16) * h_k0.size(),  cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_vin,   h_v0.data(),  sizeof(__nv_bfloat16) * h_v0.size(),  cudaMemcpyHostToDevice));

        ink::launch_qwen4_attn_qk_prep_and_cache(
            d_qproj, d_kin, d_vin, d_qn, d_kn, d_q_bf16, d_gate_bf16,
            d_k_bf16[0], d_v_bf16[0], T, 0, Hq, Hkv, HD, rotary_dim, rope_theta, eps, stream);
        ink::launch_qwen4_attn_qk_prep_and_cache_fp8(
            d_qproj, d_kin, d_vin, d_qn, d_kn, d_q_fp8, d_gate_fp8,
            d_k_fp8[0], d_v_fp8[0], d_k_sc[0], d_v_sc[0],
            T, 0, Hq, Hkv, HD, rotary_dim, rope_theta, eps, stream);

        ink::launch_qwen4_sparse_attn(
            d_q_bf16, d_gate_bf16, d_k_bf16[0], d_v_bf16[0], d_idx_q, d_idx_comp_k,
            d_qsa_scores, d_qsa_sel, d_out_bf16, T, 0, Hq, Hkv, HD,
            idx_heads, idx_dim, compress_ratio, budget, stream);
        ink::launch_qwen4_sparse_attn_fp8(
            d_q_fp8, d_gate_fp8, d_k_fp8[0], d_v_fp8[0], d_k_sc[0], d_v_sc[0], d_idx_q, d_idx_comp_k,
            d_qsa_scores, d_qsa_sel, d_out_fp8, T, 0, Hq, Hkv, HD,
            idx_heads, idx_dim, compress_ratio, budget, stream);
        CUDA_CHECK(cudaStreamSynchronize(stream));

        std::vector<__nv_bfloat16> h_out_bf16((size_t)T * Hq * HD), h_out_fp8((size_t)T * Hq * HD);
        CUDA_CHECK(cudaMemcpy(h_out_bf16.data(), d_out_bf16, sizeof(__nv_bfloat16) * h_out_bf16.size(), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(h_out_fp8.data(),  d_out_fp8,  sizeof(__nv_bfloat16) * h_out_fp8.size(),  cudaMemcpyDeviceToHost));
        cpu_prep_and_dense_attn_f32(h_qp0, h_k0, h_v0, h_qn, h_kn, cpu_k, cpu_v, cpu_out,
                                    T, 0, Hq, Hkv, HD, rotary_dim, rope_theta, eps, false);
        assert_parity("T=64 start=0 prefill WMMA FP8 vs BF16", compare_bf16(h_out_fp8, h_out_bf16));
        assert_parity("T=64 start=0 prefill WMMA FP8 vs CPU FP32", compare_bf16_vs_f32(h_out_fp8, cpu_out));

        for (int sp = 64; sp < prefix_len; sp += 64) {
            auto h_qpc = rand_bf16(rng, (size_t)64 * Hq * 2 * HD, 0.7f);
            auto h_kc  = rand_bf16(rng, (size_t)64 * Hkv * HD, 0.7f);
            auto h_vc  = rand_llm_v_bf16(rng, 64, Hkv, HD, 0.7f, v_bias);
            CUDA_CHECK(cudaMemcpy(d_qproj, h_qpc.data(), sizeof(__nv_bfloat16) * h_qpc.size(), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_kin,   h_kc.data(),  sizeof(__nv_bfloat16) * h_kc.size(),  cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_vin,   h_vc.data(),  sizeof(__nv_bfloat16) * h_vc.size(),  cudaMemcpyHostToDevice));
            ink::launch_qwen4_attn_qk_prep_and_cache(
                d_qproj, d_kin, d_vin, d_qn, d_kn, d_q_bf16, d_gate_bf16,
                d_k_bf16[0], d_v_bf16[0], 64, sp, Hq, Hkv, HD, rotary_dim, rope_theta, eps, stream);
            ink::launch_qwen4_attn_qk_prep_and_cache_fp8(
                d_qproj, d_kin, d_vin, d_qn, d_kn, d_q_fp8, d_gate_fp8,
                d_k_fp8[0], d_v_fp8[0], d_k_sc[0], d_v_sc[0],
                64, sp, Hq, Hkv, HD, rotary_dim, rope_theta, eps, stream);
            std::vector<float> dummy_out;
            cpu_prep_and_dense_attn_f32(h_qpc, h_kc, h_vc, h_qn, h_kn, cpu_k, cpu_v, dummy_out,
                                        64, sp, Hq, Hkv, HD, rotary_dim, rope_theta, eps, false);
        }

        auto h_qp512 = rand_bf16(rng, (size_t)T * Hq * 2 * HD, 0.7f);
        auto h_k512  = rand_bf16(rng, (size_t)T * Hkv * HD, 0.7f);
        auto h_v512  = rand_llm_v_bf16(rng, T, Hkv, HD, 0.7f, v_bias);
        CUDA_CHECK(cudaMemcpy(d_qproj, h_qp512.data(), sizeof(__nv_bfloat16) * h_qp512.size(), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_kin,   h_k512.data(),  sizeof(__nv_bfloat16) * h_k512.size(),  cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_vin,   h_v512.data(),  sizeof(__nv_bfloat16) * h_v512.size(),  cudaMemcpyHostToDevice));
        ink::launch_qwen4_attn_qk_prep_and_cache(
            d_qproj, d_kin, d_vin, d_qn, d_kn, d_q_bf16, d_gate_bf16,
            d_k_bf16[0], d_v_bf16[0], T, prefix_len, Hq, Hkv, HD, rotary_dim, rope_theta, eps, stream);
        ink::launch_qwen4_attn_qk_prep_and_cache_fp8(
            d_qproj, d_kin, d_vin, d_qn, d_kn, d_q_fp8, d_gate_fp8,
            d_k_fp8[0], d_v_fp8[0], d_k_sc[0], d_v_sc[0],
            T, prefix_len, Hq, Hkv, HD, rotary_dim, rope_theta, eps, stream);

        ink::launch_qwen4_sparse_attn(
            d_q_bf16, d_gate_bf16, d_k_bf16[0], d_v_bf16[0], d_idx_q, d_idx_comp_k,
            d_qsa_scores, d_qsa_sel, d_out_bf16, T, prefix_len, Hq, Hkv, HD,
            idx_heads, idx_dim, compress_ratio, budget, stream);
        ink::launch_qwen4_sparse_attn_fp8(
            d_q_fp8, d_gate_fp8, d_k_fp8[0], d_v_fp8[0], d_k_sc[0], d_v_sc[0], d_idx_q, d_idx_comp_k,
            d_qsa_scores, d_qsa_sel, d_out_fp8, T, prefix_len, Hq, Hkv, HD,
            idx_heads, idx_dim, compress_ratio, budget, stream);
        CUDA_CHECK(cudaStreamSynchronize(stream));
        CUDA_CHECK(cudaMemcpy(h_out_bf16.data(), d_out_bf16, sizeof(__nv_bfloat16) * h_out_bf16.size(), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(h_out_fp8.data(),  d_out_fp8,  sizeof(__nv_bfloat16) * h_out_fp8.size(),  cudaMemcpyDeviceToHost));
        cpu_prep_and_dense_attn_f32(h_qp512, h_k512, h_v512, h_qn, h_kn, cpu_k, cpu_v, cpu_out,
                                    T, prefix_len, Hq, Hkv, HD, rotary_dim, rope_theta, eps, false);
        assert_parity("T=64 start=512 prefill WMMA FP8 vs BF16", compare_bf16(h_out_fp8, h_out_bf16));
        assert_parity("T=64 start=512 prefill WMMA FP8 vs CPU", compare_bf16_vs_f32(h_out_fp8, cpu_out));
    }

    // -------------------------------------------------------------------------
    // Test 3: T=1 Decode at seq=4096 (sparse QSA top-k!)
    // -------------------------------------------------------------------------
    printf("\n[Test 3] T=1 decode at seq=4096 (sparse QSA top-k, budget=2048)\n");
    {
        CUDA_CHECK(cudaMemsetAsync(d_idx_tail, 0, sizeof(__nv_bfloat16) * compress_ratio * idx_dim, stream));
        const int seq = 4096;
        const int chunk = 128;
        for (int sp = 0; sp < seq - 1; sp += chunk) {
            int cur_T = std::min(chunk, seq - 1 - sp);
            auto h_qp = rand_bf16(rng, (size_t)cur_T * Hq * 2 * HD, 0.6f);
            auto h_k  = rand_bf16(rng, (size_t)cur_T * Hkv * HD, 0.6f);
            auto h_v  = rand_llm_v_bf16(rng, cur_T, Hkv, HD, 0.6f, v_bias);
            auto h_iqk = rand_bf16(rng, (size_t)cur_T * (idx_heads + 1) * idx_dim, 0.6f);
            CUDA_CHECK(cudaMemcpy(d_qproj, h_qp.data(), sizeof(__nv_bfloat16) * h_qp.size(), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_kin,   h_k.data(),  sizeof(__nv_bfloat16) * h_k.size(),  cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_vin,   h_v.data(),  sizeof(__nv_bfloat16) * h_v.size(),  cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_idx_qk, h_iqk.data(), sizeof(__nv_bfloat16) * h_iqk.size(), cudaMemcpyHostToDevice));

            ink::launch_qwen4_attn_qk_prep_and_cache(
                d_qproj, d_kin, d_vin, d_qn, d_kn, d_q_bf16, d_gate_bf16,
                d_k_bf16[0], d_v_bf16[0], cur_T, sp, Hq, Hkv, HD, rotary_dim, rope_theta, eps, stream);
            ink::launch_qwen4_attn_qk_prep_and_cache_fp8(
                d_qproj, d_kin, d_vin, d_qn, d_kn, d_q_fp8, d_gate_fp8,
                d_k_fp8[0], d_v_fp8[0], d_k_sc[0], d_v_sc[0],
                cur_T, sp, Hq, Hkv, HD, rotary_dim, rope_theta, eps, stream);
            ink::launch_qwen4_qsa_prep_and_compress(
                d_idx_qk, d_iqn, d_ikn, d_idx_q, d_idx_tail, d_idx_comp_slot[0],
                cur_T, sp, idx_heads, idx_dim, rotary_dim, compress_ratio, rope_theta, eps, stream);
        }

        int32_t pos_dec = seq - 1;
        auto h_qp_dec  = rand_bf16(rng, (size_t)Hq * 2 * HD, 0.6f);
        auto h_k_dec   = rand_bf16(rng, (size_t)Hkv * HD, 0.6f);
        auto h_v_dec   = rand_llm_v_bf16(rng, 1, Hkv, HD, 0.6f, v_bias);
        auto h_iqk_dec = rand_bf16(rng, (size_t)(idx_heads + 1) * idx_dim, 0.6f);
        CUDA_CHECK(cudaMemcpy(d_pos, &pos_dec, sizeof(int32_t), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_qproj, h_qp_dec.data(), sizeof(__nv_bfloat16) * h_qp_dec.size(), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_kin,   h_k_dec.data(),  sizeof(__nv_bfloat16) * h_k_dec.size(),  cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_vin,   h_v_dec.data(),  sizeof(__nv_bfloat16) * h_v_dec.size(),  cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_idx_qk, h_iqk_dec.data(), sizeof(__nv_bfloat16) * h_iqk_dec.size(), cudaMemcpyHostToDevice));

        ink::launch_qwen4_attn_qk_prep_decode_dpos(
            d_qproj, d_kin, d_vin, d_qn, d_kn, d_q_bf16, d_gate_bf16,
            d_k_bf16[0], d_v_bf16[0], d_pos, Hq, Hkv, HD, rotary_dim, rope_theta, eps, stream);
        ink::launch_qwen4_attn_qk_prep_decode_fp8_dpos(
            d_qproj, d_kin, d_vin, d_qn, d_kn, d_q_fp8, d_gate_fp8,
            d_k_fp8[0], d_v_fp8[0], d_k_sc[0], d_v_sc[0],
            d_pos, Hq, Hkv, HD, rotary_dim, rope_theta, eps, stream);
        ink::launch_qwen4_qsa_prep_and_compress_dpos(
            d_idx_qk, d_iqn, d_ikn, d_idx_q, d_idx_tail, d_idx_comp_slot[0],
            1, d_pos, idx_heads, idx_dim, rotary_dim, compress_ratio, budget, rope_theta, eps, stream);

        std::vector<__nv_bfloat16> h_out_bf16(Hq * HD), h_out_fp8(Hq * HD);

        // 3a. sparse_attn (eager sparse QSA)
        ink::launch_qwen4_sparse_attn(
            d_q_bf16, d_gate_bf16, d_k_bf16[0], d_v_bf16[0], d_idx_q, d_idx_comp_slot[0],
            d_qsa_scores, d_qsa_sel, d_out_bf16, 1, pos_dec, Hq, Hkv, HD,
            idx_heads, idx_dim, compress_ratio, budget, stream);
        ink::launch_qwen4_sparse_attn_fp8(
            d_q_fp8, d_gate_fp8, d_k_fp8[0], d_v_fp8[0], d_k_sc[0], d_v_sc[0], d_idx_q, d_idx_comp_slot[0],
            d_qsa_scores, d_qsa_sel, d_out_fp8, 1, pos_dec, Hq, Hkv, HD,
            idx_heads, idx_dim, compress_ratio, budget, stream);
        CUDA_CHECK(cudaStreamSynchronize(stream));
        CUDA_CHECK(cudaMemcpy(h_out_bf16.data(), d_out_bf16, sizeof(__nv_bfloat16) * h_out_bf16.size(), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(h_out_fp8.data(),  d_out_fp8,  sizeof(__nv_bfloat16) * h_out_fp8.size(),  cudaMemcpyDeviceToHost));
        assert_parity("T=1 seq=4096 sparse_attn_fp8 vs BF16", compare_bf16(h_out_fp8, h_out_bf16));

        // 3b. sparse_attn_dpos (Split-K GQA-8 sparse QSA)
        ink::launch_qwen4_sparse_attn_dpos(
            d_q_bf16, d_gate_bf16, d_k_bf16[0], d_v_bf16[0], d_idx_q, d_idx_comp_slot[0],
            d_qsa_scores, d_qsa_sel, d_part_o, d_part_ml, d_out_bf16,
            1, d_pos, max_groups, Hq, Hkv, HD, idx_heads, idx_dim, compress_ratio, budget, stream);
        ink::launch_qwen4_sparse_attn_fp8_dpos(
            d_q_fp8, d_gate_fp8, d_k_fp8[0], d_v_fp8[0], d_k_sc[0], d_v_sc[0], d_idx_q, d_idx_comp_slot[0],
            d_qsa_scores, d_qsa_sel, d_part_o, d_part_ml, d_out_fp8,
            1, d_pos, max_groups, Hq, Hkv, HD, idx_heads, idx_dim, compress_ratio, budget, stream);
        CUDA_CHECK(cudaStreamSynchronize(stream));
        CUDA_CHECK(cudaMemcpy(h_out_bf16.data(), d_out_bf16, sizeof(__nv_bfloat16) * h_out_bf16.size(), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(h_out_fp8.data(),  d_out_fp8,  sizeof(__nv_bfloat16) * h_out_fp8.size(),  cudaMemcpyDeviceToHost));
        assert_parity("T=1 seq=4096 sparse_attn_fp8_dpos vs BF16", compare_bf16(h_out_fp8, h_out_bf16));

        // 3c & 3d. Sparse prefill T=128 crossing budget=2048 (start_pos=1984) and pure sparse (start_pos=3072)
        for (int sp_test : {1984, 3072}) {
            const int T_sp = 128;
            auto h_qp_sp  = rand_bf16(rng, (size_t)T_sp * Hq * 2 * HD, 0.6f);
            auto h_k_sp   = rand_bf16(rng, (size_t)T_sp * Hkv * HD, 0.6f);
            auto h_v_sp   = rand_llm_v_bf16(rng, T_sp, Hkv, HD, 0.6f, v_bias);
            auto h_iqk_sp = rand_bf16(rng, (size_t)T_sp * (idx_heads + 1) * idx_dim, 0.6f);
            CUDA_CHECK(cudaMemcpy(d_qproj,  h_qp_sp.data(),  sizeof(__nv_bfloat16) * h_qp_sp.size(),  cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_kin,    h_k_sp.data(),   sizeof(__nv_bfloat16) * h_k_sp.size(),   cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_vin,    h_v_sp.data(),   sizeof(__nv_bfloat16) * h_v_sp.size(),   cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_idx_qk, h_iqk_sp.data(), sizeof(__nv_bfloat16) * h_iqk_sp.size(), cudaMemcpyHostToDevice));
            ink::launch_qwen4_attn_qk_prep_and_cache(
                d_qproj, d_kin, d_vin, d_qn, d_kn, d_q_bf16, d_gate_bf16,
                d_k_bf16[0], d_v_bf16[0], T_sp, sp_test, Hq, Hkv, HD, rotary_dim, rope_theta, eps, stream);
            ink::launch_qwen4_attn_qk_prep_and_cache_fp8(
                d_qproj, d_kin, d_vin, d_qn, d_kn, d_q_fp8, d_gate_fp8,
                d_k_fp8[0], d_v_fp8[0], d_k_sc[0], d_v_sc[0],
                T_sp, sp_test, Hq, Hkv, HD, rotary_dim, rope_theta, eps, stream);
            ink::launch_qwen4_qsa_prep_and_compress(
                d_idx_qk, d_iqn, d_ikn, d_idx_q, d_idx_tail, d_idx_comp_slot[0],
                T_sp, sp_test, idx_heads, idx_dim, rotary_dim, compress_ratio, rope_theta, eps, stream);
            ink::launch_qwen4_sparse_attn(
                d_q_bf16, d_gate_bf16, d_k_bf16[0], d_v_bf16[0], d_idx_q, d_idx_comp_slot[0],
                d_qsa_scores, d_qsa_sel, d_out_bf16, T_sp, sp_test, Hq, Hkv, HD,
                idx_heads, idx_dim, compress_ratio, budget, stream);
            ink::launch_qwen4_sparse_attn_fp8(
                d_q_fp8, d_gate_fp8, d_k_fp8[0], d_v_fp8[0], d_k_sc[0], d_v_sc[0], d_idx_q, d_idx_comp_slot[0],
                d_qsa_scores, d_qsa_sel, d_out_fp8, T_sp, sp_test, Hq, Hkv, HD,
                idx_heads, idx_dim, compress_ratio, budget, stream);
            CUDA_CHECK(cudaStreamSynchronize(stream));
            std::vector<__nv_bfloat16> ho_b((size_t)T_sp * Hq * HD), ho_f((size_t)T_sp * Hq * HD);
            CUDA_CHECK(cudaMemcpy(ho_b.data(), d_out_bf16, sizeof(__nv_bfloat16) * ho_b.size(), cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(ho_f.data(), d_out_fp8,  sizeof(__nv_bfloat16) * ho_f.size(), cudaMemcpyDeviceToHost));
            char label[96];
            snprintf(label, sizeof(label), "T=128 start=%d sparse prefill FP8 vs BF16", sp_test);
            assert_parity(label, compare_bf16(ho_f, ho_b));
        }
    }

    // -------------------------------------------------------------------------
    // Test 4: Verify dpos (T=4) + Batched (B=2, L=4) dense & mixed sparse/dense
    // -------------------------------------------------------------------------
    printf("\n[Test 4] Verify dpos (T=4) + Batched (B=2, L=4) dense & sparse QSA\n");
    {
        {
            auto h_qp = rand_bf16(rng, (size_t)64 * Hq * 2 * HD, 0.7f);
            auto h_k  = rand_bf16(rng, (size_t)64 * Hkv * HD, 0.7f);
            auto h_v  = rand_llm_v_bf16(rng, 64, Hkv, HD, 0.7f, v_bias);
            CUDA_CHECK(cudaMemcpy(d_qproj, h_qp.data(), sizeof(__nv_bfloat16) * h_qp.size(), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_kin,   h_k.data(),  sizeof(__nv_bfloat16) * h_k.size(),  cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_vin,   h_v.data(),  sizeof(__nv_bfloat16) * h_v.size(),  cudaMemcpyHostToDevice));
            ink::launch_qwen4_attn_qk_prep_and_cache(
                d_qproj, d_kin, d_vin, d_qn, d_kn, d_q_bf16, d_gate_bf16,
                d_k_bf16[1], d_v_bf16[1], 64, 0, Hq, Hkv, HD, rotary_dim, rope_theta, eps, stream);
            ink::launch_qwen4_attn_qk_prep_and_cache_fp8(
                d_qproj, d_kin, d_vin, d_qn, d_kn, d_q_fp8, d_gate_fp8,
                d_k_fp8[1], d_v_fp8[1], d_k_sc[1], d_v_sc[1],
                64, 0, Hq, Hkv, HD, rotary_dim, rope_theta, eps, stream);
        }

        // 4a. T=4 verify dpos on slot 1 (pos = 64)
        {
            const int L = 4;
            int32_t pos = 64;
            auto h_qp = rand_bf16(rng, (size_t)L * Hq * 2 * HD, 0.7f);
            auto h_k  = rand_bf16(rng, (size_t)L * Hkv * HD, 0.7f);
            auto h_v  = rand_llm_v_bf16(rng, L, Hkv, HD, 0.7f, v_bias);
            CUDA_CHECK(cudaMemcpy(d_pos, &pos, sizeof(int32_t), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_qproj, h_qp.data(), sizeof(__nv_bfloat16) * h_qp.size(), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_kin,   h_k.data(),  sizeof(__nv_bfloat16) * h_k.size(),  cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_vin,   h_v.data(),  sizeof(__nv_bfloat16) * h_v.size(),  cudaMemcpyHostToDevice));

            ink::launch_qwen4_attn_qk_prep_dpos(
                d_qproj, d_kin, d_vin, d_qn, d_kn, d_q_bf16, d_gate_bf16,
                d_k_bf16[1], d_v_bf16[1], L, d_pos, Hq, Hkv, HD, rotary_dim, rope_theta, eps, stream);
            ink::launch_qwen4_attn_qk_prep_fp8_dpos(
                d_qproj, d_kin, d_vin, d_qn, d_kn, d_q_fp8, d_gate_fp8,
                d_k_fp8[1], d_v_fp8[1], d_k_sc[1], d_v_sc[1],
                L, d_pos, Hq, Hkv, HD, rotary_dim, rope_theta, eps, stream);

            ink::launch_qwen4_dense_attn_dpos(
                d_q_bf16, d_gate_bf16, d_k_bf16[1], d_v_bf16[1], d_out_bf16, L, d_pos, Hq, Hkv, HD, stream);
            ink::launch_qwen4_dense_attn_fp8_dpos(
                d_q_fp8, d_gate_fp8, d_k_fp8[1], d_v_fp8[1], d_k_sc[1], d_v_sc[1],
                d_out_fp8, L, d_pos, Hq, Hkv, HD, stream);
            CUDA_CHECK(cudaStreamSynchronize(stream));
            std::vector<__nv_bfloat16> h_out_bf16((size_t)L * Hq * HD), h_out_fp8((size_t)L * Hq * HD);
            CUDA_CHECK(cudaMemcpy(h_out_bf16.data(), d_out_bf16, sizeof(__nv_bfloat16) * h_out_bf16.size(), cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(h_out_fp8.data(),  d_out_fp8,  sizeof(__nv_bfloat16) * h_out_fp8.size(),  cudaMemcpyDeviceToHost));
            assert_parity("T=4 verify dense_attn_fp8_dpos vs BF16", compare_bf16(h_out_fp8, h_out_bf16));
        }

        // 4b. Batched B=2, L=4 dense AND mixed sparse/dense
        {
            const int B = 2, L = 4, T = B * L;
            __nv_bfloat16 **d_kb_ptrs, **d_vb_ptrs, **d_comp_ptrs;
            uint8_t **d_kf_ptrs, **d_vf_ptrs;
            float **d_ks_ptrs, **d_vs_ptrs;
            CUDA_CHECK(cudaMalloc(&d_kb_ptrs, sizeof(__nv_bfloat16*) * 2));
            CUDA_CHECK(cudaMalloc(&d_vb_ptrs, sizeof(__nv_bfloat16*) * 2));
            CUDA_CHECK(cudaMalloc(&d_comp_ptrs, sizeof(__nv_bfloat16*) * 2));
            CUDA_CHECK(cudaMalloc(&d_kf_ptrs, sizeof(uint8_t*) * 2));
            CUDA_CHECK(cudaMalloc(&d_vf_ptrs, sizeof(uint8_t*) * 2));
            CUDA_CHECK(cudaMalloc(&d_ks_ptrs, sizeof(float*) * 2));
            CUDA_CHECK(cudaMalloc(&d_vs_ptrs, sizeof(float*) * 2));
            CUDA_CHECK(cudaMemcpy(d_kb_ptrs, d_k_bf16, sizeof(__nv_bfloat16*) * 2, cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_vb_ptrs, d_v_bf16, sizeof(__nv_bfloat16*) * 2, cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_comp_ptrs, d_idx_comp_slot, sizeof(__nv_bfloat16*) * 2, cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_kf_ptrs, d_k_fp8, sizeof(uint8_t*) * 2, cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_vf_ptrs, d_v_fp8, sizeof(uint8_t*) * 2, cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_ks_ptrs, d_k_sc, sizeof(float*) * 2, cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_vs_ptrs, d_v_sc, sizeof(float*) * 2, cudaMemcpyHostToDevice));

            auto h_qp = rand_bf16(rng, (size_t)T * Hq * 2 * HD, 0.7f);
            auto h_k  = rand_bf16(rng, (size_t)T * Hkv * HD, 0.7f);
            auto h_v  = rand_llm_v_bf16(rng, T, Hkv, HD, 0.7f, v_bias);
            auto h_iq = rand_bf16(rng, (size_t)T * idx_heads * idx_dim, 0.7f);
            CUDA_CHECK(cudaMemcpy(d_qproj, h_qp.data(), sizeof(__nv_bfloat16) * h_qp.size(), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_kin,   h_k.data(),  sizeof(__nv_bfloat16) * h_k.size(),  cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_vin,   h_v.data(),  sizeof(__nv_bfloat16) * h_v.size(),  cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_idx_q, h_iq.data(), sizeof(__nv_bfloat16) * h_iq.size(), cudaMemcpyHostToDevice));

            int32_t h_pos_dense[2] = {100, 68};
            CUDA_CHECK(cudaMemcpy(d_pos, h_pos_dense, sizeof(h_pos_dense), cudaMemcpyHostToDevice));
            ink::launch_qwen4_attn_qk_prep_batch(
                d_qproj, d_kin, d_vin, d_qn, d_kn, d_q_bf16, d_gate_bf16,
                d_kb_ptrs, d_vb_ptrs, B, L, d_pos, Hq, Hkv, HD, rotary_dim, rope_theta, eps, stream);
            ink::launch_qwen4_attn_qk_prep_batch_fp8(
                d_qproj, d_kin, d_vin, d_qn, d_kn, d_q_fp8, d_gate_fp8,
                d_kf_ptrs, d_vf_ptrs, d_ks_ptrs, d_vs_ptrs,
                B, L, d_pos, Hq, Hkv, HD, rotary_dim, rope_theta, eps, stream);

            ink::launch_qwen4_dense_attn_batch(
                d_q_bf16, d_gate_bf16, d_kb_ptrs, d_vb_ptrs, d_part_o, d_part_ml,
                d_out_bf16, B, L, d_pos, Hq, Hkv, HD, stream);
            ink::launch_qwen4_dense_attn_batch_fp8(
                d_q_fp8, d_gate_fp8, d_kf_ptrs, d_vf_ptrs, d_ks_ptrs, d_vs_ptrs,
                d_part_o, d_part_ml, d_out_fp8, B, L, d_pos, Hq, Hkv, HD, stream);
            CUDA_CHECK(cudaStreamSynchronize(stream));
            std::vector<__nv_bfloat16> h_out_bf16((size_t)T * Hq * HD), h_out_fp8((size_t)T * Hq * HD);
            CUDA_CHECK(cudaMemcpy(h_out_bf16.data(), d_out_bf16, sizeof(__nv_bfloat16) * h_out_bf16.size(), cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(h_out_fp8.data(),  d_out_fp8,  sizeof(__nv_bfloat16) * h_out_fp8.size(),  cudaMemcpyDeviceToHost));
            assert_parity("Batch B=2 L=4 dense_attn_batch_fp8 vs BF16", compare_bf16(h_out_fp8, h_out_bf16));

            int32_t h_pos_mixed[2] = {2600, 68};
            CUDA_CHECK(cudaMemcpy(d_pos, h_pos_mixed, sizeof(h_pos_mixed), cudaMemcpyHostToDevice));
            ink::launch_qwen4_sparse_attn_batch(
                d_q_bf16, d_gate_bf16, d_kb_ptrs, d_vb_ptrs, d_idx_q, d_comp_ptrs,
                d_qsa_scores, d_qsa_sel, d_part_o, d_part_ml, d_out_bf16,
                B, L, d_pos, max_groups, Hq, Hkv, HD, idx_heads, idx_dim, compress_ratio, budget, stream);
            ink::launch_qwen4_sparse_attn_batch_fp8(
                d_q_fp8, d_gate_fp8, d_kf_ptrs, d_vf_ptrs, d_ks_ptrs, d_vs_ptrs,
                d_idx_q, d_comp_ptrs, d_qsa_scores, d_qsa_sel, d_part_o, d_part_ml, d_out_fp8,
                B, L, d_pos, max_groups, Hq, Hkv, HD, idx_heads, idx_dim, compress_ratio, budget, stream);
            CUDA_CHECK(cudaStreamSynchronize(stream));
            CUDA_CHECK(cudaMemcpy(h_out_bf16.data(), d_out_bf16, sizeof(__nv_bfloat16) * h_out_bf16.size(), cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(h_out_fp8.data(),  d_out_fp8,  sizeof(__nv_bfloat16) * h_out_fp8.size(),  cudaMemcpyDeviceToHost));
            assert_parity("Batch B=2 L=4 sparse_attn_batch_fp8 vs BF16", compare_bf16(h_out_fp8, h_out_bf16));

            CUDA_CHECK(cudaFree(d_kb_ptrs));
            CUDA_CHECK(cudaFree(d_vb_ptrs));
            CUDA_CHECK(cudaFree(d_comp_ptrs));
            CUDA_CHECK(cudaFree(d_kf_ptrs));
            CUDA_CHECK(cudaFree(d_vf_ptrs));
            CUDA_CHECK(cudaFree(d_ks_ptrs));
            CUDA_CHECK(cudaFree(d_vs_ptrs));
        }
    }

    // -------------------------------------------------------------------------
    // Test 5: Extreme dynamic range (1e-3 to 50.0 + all-zero token)
    // -------------------------------------------------------------------------
    printf("\n[Test 5] Extreme dynamic range (1e-3 to 50.0 + all-zero token)\n");
    {
        const int seq = 64;
        std::vector<__nv_bfloat16> h_qp((size_t)seq * Hq * 2 * HD);
        std::vector<__nv_bfloat16> h_k((size_t)seq * Hkv * HD);
        std::vector<__nv_bfloat16> h_v((size_t)seq * Hkv * HD);
        std::normal_distribution<float> nd(0.0f, 1.0f);

        for (int t = 0; t < seq; ++t) {
            // Head 0: huge scale (50.0) across tokens; Head 1: tiny scale (1e-3) across tokens; token 7: all zeros!
            float mag_k0 = (t == 7) ? 0.0f : 50.0f;
            float mag_k1 = (t == 7) ? 0.0f : 1e-3f;
            float mag_v0 = (t == 7) ? 0.0f : 50.0f;
            float mag_v1 = (t == 7) ? 0.0f : 1e-3f;
            for (int h = 0; h < Hq; ++h) {
                size_t b = ((size_t)t * Hq + h) * (2 * HD);
                for (int d = 0; d < 2 * HD; ++d) h_qp[b + d] = __float2bfloat16(nd(rng) * 0.5f);
            }
            for (int d = 0; d < HD; ++d) {
                size_t b0 = ((size_t)t * Hkv + 0) * HD;
                size_t b1 = ((size_t)t * Hkv + 1) * HD;
                h_k[b0 + d] = __float2bfloat16(nd(rng) * mag_k0);
                h_k[b1 + d] = __float2bfloat16(nd(rng) * mag_k1);
                h_v[b0 + d] = __float2bfloat16((v_bias[d] + 0.25f * nd(rng)) * mag_v0);
                h_v[b1 + d] = __float2bfloat16((v_bias[HD + d] + 0.25f * nd(rng)) * mag_v1);
            }
        }

        CUDA_CHECK(cudaMemcpy(d_qproj, h_qp.data(), sizeof(__nv_bfloat16) * h_qp.size(), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_kin,   h_k.data(),  sizeof(__nv_bfloat16) * h_k.size(),  cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_vin,   h_v.data(),  sizeof(__nv_bfloat16) * h_v.size(),  cudaMemcpyHostToDevice));

        ink::launch_qwen4_attn_qk_prep_and_cache(
            d_qproj, d_kin, d_vin, d_qn, d_kn, d_q_bf16, d_gate_bf16,
            d_k_bf16[0], d_v_bf16[0], seq, 0, Hq, Hkv, HD, rotary_dim, rope_theta, eps, stream);
        ink::launch_qwen4_attn_qk_prep_and_cache_fp8(
            d_qproj, d_kin, d_vin, d_qn, d_kn, d_q_fp8, d_gate_fp8,
            d_k_fp8[0], d_v_fp8[0], d_k_sc[0], d_v_sc[0],
            seq, 0, Hq, Hkv, HD, rotary_dim, rope_theta, eps, stream);

        ink::launch_qwen4_sparse_attn(
            d_q_bf16, d_gate_bf16, d_k_bf16[0], d_v_bf16[0], d_idx_q, d_idx_comp_k,
            d_qsa_scores, d_qsa_sel, d_out_bf16, seq, 0, Hq, Hkv, HD,
            idx_heads, idx_dim, compress_ratio, budget, stream);
        ink::launch_qwen4_sparse_attn_fp8(
            d_q_fp8, d_gate_fp8, d_k_fp8[0], d_v_fp8[0], d_k_sc[0], d_v_sc[0], d_idx_q, d_idx_comp_k,
            d_qsa_scores, d_qsa_sel, d_out_fp8, seq, 0, Hq, Hkv, HD,
            idx_heads, idx_dim, compress_ratio, budget, stream);
        CUDA_CHECK(cudaStreamSynchronize(stream));

        std::vector<__nv_bfloat16> h_out_bf16((size_t)seq * Hq * HD), h_out_fp8((size_t)seq * Hq * HD);
        CUDA_CHECK(cudaMemcpy(h_out_bf16.data(), d_out_bf16, sizeof(__nv_bfloat16) * h_out_bf16.size(), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(h_out_fp8.data(),  d_out_fp8,  sizeof(__nv_bfloat16) * h_out_fp8.size(),  cudaMemcpyDeviceToHost));

        std::vector<float> cpu_k((size_t)seq * Hkv * HD), cpu_v((size_t)seq * Hkv * HD), cpu_out;
        cpu_prep_and_dense_attn_f32(h_qp, h_k, h_v, h_qn, h_kn, cpu_k, cpu_v, cpu_out,
                                    seq, 0, Hq, Hkv, HD, rotary_dim, rope_theta, eps, false);
        assert_parity("Extreme range [1e-3..50] WMMA FP8 vs BF16", compare_bf16(h_out_fp8, h_out_bf16));
        assert_parity("Extreme range [1e-3..50] WMMA FP8 vs CPU", compare_bf16_vs_f32(h_out_fp8, cpu_out));

        int32_t last_pos = seq - 1;
        CUDA_CHECK(cudaMemcpy(d_pos, &last_pos, sizeof(int32_t), cudaMemcpyHostToDevice));
        const __nv_bfloat16* d_q_last_bf16 = d_q_bf16 + (size_t)last_pos * Hq * HD;
        const __nv_bfloat16* d_g_last_bf16 = d_gate_bf16 + (size_t)last_pos * Hq * HD;
        const __nv_bfloat16* d_q_last_fp8  = d_q_fp8 + (size_t)last_pos * Hq * HD;
        const __nv_bfloat16* d_g_last_fp8  = d_gate_fp8 + (size_t)last_pos * Hq * HD;

        ink::launch_qwen4_sparse_attn_dpos(
            d_q_last_bf16, d_g_last_bf16, d_k_bf16[0], d_v_bf16[0], d_idx_q, d_idx_comp_k,
            d_qsa_scores, d_qsa_sel, d_part_o, d_part_ml, d_out_bf16,
            1, d_pos, max_groups, Hq, Hkv, HD, idx_heads, idx_dim, compress_ratio, budget, stream);
        ink::launch_qwen4_sparse_attn_fp8_dpos(
            d_q_last_fp8, d_g_last_fp8, d_k_fp8[0], d_v_fp8[0], d_k_sc[0], d_v_sc[0], d_idx_q, d_idx_comp_k,
            d_qsa_scores, d_qsa_sel, d_part_o, d_part_ml, d_out_fp8,
            1, d_pos, max_groups, Hq, Hkv, HD, idx_heads, idx_dim, compress_ratio, budget, stream);
        CUDA_CHECK(cudaStreamSynchronize(stream));

        std::vector<__nv_bfloat16> h_dec_bf16(Hq * HD), h_dec_fp8(Hq * HD);
        CUDA_CHECK(cudaMemcpy(h_dec_bf16.data(), d_out_bf16, sizeof(__nv_bfloat16) * h_dec_bf16.size(), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(h_dec_fp8.data(),  d_out_fp8,  sizeof(__nv_bfloat16) * h_dec_fp8.size(),  cudaMemcpyDeviceToHost));
        std::vector<__nv_bfloat16> h0_bf16(h_dec_bf16.begin(), h_dec_bf16.begin() + 8 * HD);
        std::vector<__nv_bfloat16> h0_fp8(h_dec_fp8.begin(), h_dec_fp8.begin() + 8 * HD);
        std::vector<__nv_bfloat16> h1_bf16(h_dec_bf16.begin() + 8 * HD, h_dec_bf16.end());
        std::vector<__nv_bfloat16> h1_fp8(h_dec_fp8.begin() + 8 * HD, h_dec_fp8.end());
        assert_parity("Extreme range T=1 head0 (50.0) FP8 vs BF16", compare_bf16(h0_fp8, h0_bf16));
        assert_parity("Extreme range T=1 head1 (1e-3) FP8 vs BF16", compare_bf16(h1_fp8, h1_bf16));
    }

    // Cleanup
    for (int s = 0; s < 2; ++s) {
        CUDA_CHECK(cudaFree(d_k_bf16[s]));
        CUDA_CHECK(cudaFree(d_v_bf16[s]));
        CUDA_CHECK(cudaFree(d_k_fp8[s]));
        CUDA_CHECK(cudaFree(d_v_fp8[s]));
        CUDA_CHECK(cudaFree(d_k_sc[s]));
        CUDA_CHECK(cudaFree(d_v_sc[s]));
        CUDA_CHECK(cudaFree(d_idx_comp_slot[s]));
    }
    CUDA_CHECK(cudaFree(d_qn));
    CUDA_CHECK(cudaFree(d_kn));
    CUDA_CHECK(cudaFree(d_iqn));
    CUDA_CHECK(cudaFree(d_ikn));
    CUDA_CHECK(cudaFree(d_qproj));
    CUDA_CHECK(cudaFree(d_kin));
    CUDA_CHECK(cudaFree(d_vin));
    CUDA_CHECK(cudaFree(d_q_bf16));
    CUDA_CHECK(cudaFree(d_gate_bf16));
    CUDA_CHECK(cudaFree(d_q_fp8));
    CUDA_CHECK(cudaFree(d_gate_fp8));
    CUDA_CHECK(cudaFree(d_out_bf16));
    CUDA_CHECK(cudaFree(d_out_fp8));
    CUDA_CHECK(cudaFree(d_idx_qk));
    CUDA_CHECK(cudaFree(d_idx_q));
    CUDA_CHECK(cudaFree(d_idx_tail));
    CUDA_CHECK(cudaFree(d_idx_comp_k));
    CUDA_CHECK(cudaFree(d_qsa_scores));
    CUDA_CHECK(cudaFree(d_qsa_sel));
    CUDA_CHECK(cudaFree(d_part_o));
    CUDA_CHECK(cudaFree(d_part_ml));
    CUDA_CHECK(cudaFree(d_pos));
    CUDA_CHECK(cudaStreamDestroy(stream));

    printf("\nALL SPEC-18B FP8 KV CACHE PARITY TESTS PASSED!\n");
    return 0;
}
