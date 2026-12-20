#pragma once

#include <cmath>
#include <cstdint>

#ifdef __CUDACC__
#define DSPARK_CHAIN_HD __host__ __device__ __forceinline__
#else
#define DSPARK_CHAIN_HD inline
#endif

namespace ink {

static constexpr int kDsparkSampledMaxK = 64;
static constexpr int kDsparkSampledMaxDraft = 8;

struct DsparkSampledCand {
    float weight;
    int32_t id;
};

struct DsparkTopKShardRow {
    float local_max;
    float local_sum;
    float u_bound;
    int32_t count;
    DsparkSampledCand cands[kDsparkSampledMaxK];
};

static_assert(sizeof(DsparkSampledCand) == 8, "DsparkSampledCand must be 8 bytes");
static_assert(sizeof(DsparkTopKShardRow) == 16 + kDsparkSampledMaxK * 8, "DsparkTopKShardRow must be 528 bytes");

struct DsparkDist {
    int32_t count;
    float probs[kDsparkSampledMaxK];
    int32_t ids[kDsparkSampledMaxK];
};

struct DsparkChainedSampledResult {
    int32_t accepted;
    int32_t bonus_tok;
    int32_t emitted;
    int32_t next_drafts[kDsparkSampledMaxDraft];
};

struct DsparkVerifySampledOut {
    int32_t accepted;
    int32_t bonus_tok;
};

DSPARK_CHAIN_HD bool dspark_isfinite(double x) {
#ifdef __CUDA_ARCH__
    return ::isfinite(x);
#else
    return std::isfinite(x);
#endif
}

DSPARK_CHAIN_HD double dspark_exp(double x) {
#ifdef __CUDA_ARCH__
    return ::exp(x);
#else
    return std::exp(x);
#endif
}

DSPARK_CHAIN_HD uint64_t dspark_philox4x32_10_u64(uint64_t seed, uint32_t tag, uint32_t counter) {
    uint32_t c0 = counter;
    uint32_t c1 = tag;
    uint32_t c2 = 0u;
    uint32_t c3 = 0u;
    uint32_t k0 = (uint32_t)(seed & 0xFFFFFFFFull);
    uint32_t k1 = (uint32_t)(seed >> 32);
    constexpr uint32_t kM0 = 0xD2511F53u;
    constexpr uint32_t kM1 = 0xCD9E8D57u;
    constexpr uint32_t kW0 = 0x9E3779B9u;
    constexpr uint32_t kW1 = 0xBB67AE85u;
    for (int r = 0; r < 10; ++r) {
        uint64_t p0 = (uint64_t)kM0 * (uint64_t)c0;
        uint64_t p1 = (uint64_t)kM1 * (uint64_t)c2;
        uint32_t hi0 = (uint32_t)(p0 >> 32);
        uint32_t lo0 = (uint32_t)(p0 & 0xFFFFFFFFull);
        uint32_t hi1 = (uint32_t)(p1 >> 32);
        uint32_t lo1 = (uint32_t)(p1 & 0xFFFFFFFFull);
        c0 = hi1 ^ c1 ^ k0;
        c1 = lo1;
        c2 = hi0 ^ c3 ^ k1;
        c3 = lo0;
        k0 += kW0;
        k1 += kW1;
    }
    return ((uint64_t)c0 << 32) | (uint64_t)c1;
}

DSPARK_CHAIN_HD double dspark_rng_uniform01(uint64_t step_seed, uint32_t tag, uint32_t index) {
    uint64_t bits53 = dspark_philox4x32_10_u64(step_seed, tag, index) >> 11;
    return (double)bits53 * (1.0 / 9007199254740992.0);
}

DSPARK_CHAIN_HD double dspark_dist_lookup_prob(const DsparkDist& dist, int32_t tok) {
    int n = dist.count;
    if (n > kDsparkSampledMaxK) n = kDsparkSampledMaxK;
    for (int i = 0; i < n; ++i) {
        if (dist.ids[i] == tok) return (double)dist.probs[i];
    }
    return 0.0;
}

DSPARK_CHAIN_HD void dspark_merge_shards_topk_topp(
    const DsparkTopKShardRow* const* shards,
    int num_shards,
    int vocab_size,
    float temp,
    float top_p,
    int top_k,
    DsparkDist& out) {
    out.count = 0;
    if (num_shards <= 0 || num_shards > 2 || !shards || vocab_size <= 0) {
        out.count = 1;
        out.probs[0] = 1.0f;
        out.ids[0] = 0;
        return;
    }
    int k_cap = top_k;
    if (k_cap < 1) k_cap = 1;
    if (k_cap > kDsparkSampledMaxK) k_cap = kDsparkSampledMaxK;
    if (k_cap > vocab_size) k_cap = vocab_size;

    double global_max = -1e300;
    int32_t fallback_id = 0;
    bool have_max = false;
    for (int s = 0; s < num_shards; ++s) {
        const DsparkTopKShardRow* sh = shards[s];
        if (!sh || sh->count <= 0) continue;
        double sm = (double)sh->local_max;
        if (!dspark_isfinite(sm)) continue;
        int32_t sid = sh->cands[0].id;
        if (!have_max || sm > global_max || (sm == global_max && sid < fallback_id)) {
            global_max = sm;
            fallback_id = sid;
            have_max = true;
        }
    }
    if (!have_max || temp <= 0.0f) {
        out.count = 1;
        out.probs[0] = 1.0f;
        out.ids[0] = fallback_id;
        return;
    }

    const double inv_t = 1.0 / (double)temp;
    double w_arr[2 * kDsparkSampledMaxK];
    int32_t id_arr[2 * kDsparkSampledMaxK];
    int n_cand = 0;

    for (int s = 0; s < num_shards; ++s) {
        const DsparkTopKShardRow* sh = shards[s];
        if (!sh || sh->count <= 0) continue;
        int cnt = sh->count;
        if (cnt > kDsparkSampledMaxK) cnt = kDsparkSampledMaxK;
        double scale = dspark_exp(((double)sh->local_max - global_max) * inv_t);
        if (!dspark_isfinite(scale) || scale <= 0.0) continue;
        for (int j = 0; j < cnt; ++j) {
            double w = (double)sh->cands[j].weight * scale;
            if (w > 0.0 && dspark_isfinite(w)) {
                w_arr[n_cand] = w;
                id_arr[n_cand] = sh->cands[j].id;
                ++n_cand;
            }
        }
    }

    if (n_cand == 0) {
        out.count = 1;
        out.probs[0] = 1.0f;
        out.ids[0] = fallback_id;
        return;
    }

    for (int i = 1; i < n_cand; ++i) {
        double kw = w_arr[i];
        int32_t kid = id_arr[i];
        int j = i - 1;
        while (j >= 0 && (kw > w_arr[j] || (kw == w_arr[j] && kid < id_arr[j]))) {
            w_arr[j + 1] = w_arr[j];
            id_arr[j + 1] = id_arr[j];
            --j;
        }
        w_arr[j + 1] = kw;
        id_arr[j + 1] = kid;
    }

    int need = (n_cand < k_cap) ? n_cand : k_cap;
    double topk_sum = 0.0;
    for (int i = 0; i < need; ++i) topk_sum += w_arr[i];
    if (topk_sum <= 0.0 || !dspark_isfinite(topk_sum)) {
        out.count = 1;
        out.probs[0] = 1.0f;
        out.ids[0] = id_arr[0];
        return;
    }

    if (top_p < 1.0f) {
        int cut = 1;
        if (top_p > 0.0f) {
            double cum = 0.0;
            cut = need;
            for (int i = 0; i < need; ++i) {
                cum += w_arr[i] / topk_sum;
                if (cum >= (double)top_p) {
                    cut = i + 1;
                    break;
                }
            }
        }
        need = cut;
    }

    double final_sum = 0.0;
    for (int i = 0; i < need; ++i) final_sum += w_arr[i];
    if (final_sum <= 0.0 || !dspark_isfinite(final_sum)) {
        out.count = 1;
        out.probs[0] = 1.0f;
        out.ids[0] = id_arr[0];
        return;
    }
    const double inv_sum = 1.0 / final_sum;
    out.count = need;
    for (int i = 0; i < need; ++i) {
        out.probs[i] = (float)(w_arr[i] * inv_sum);
        out.ids[i] = id_arr[i];
    }
}

DSPARK_CHAIN_HD int32_t dspark_sample_from_dist(const DsparkDist& dist, double u) {
    int n = dist.count;
    if (n <= 0) return 0;
    if (n > kDsparkSampledMaxK) n = kDsparkSampledMaxK;
    double cdf = 0.0;
    for (int i = 0; i < n; ++i) {
        cdf += (double)dist.probs[i];
        if (u < cdf) return dist.ids[i];
    }
    return dist.ids[n - 1];
}

DSPARK_CHAIN_HD DsparkVerifySampledOut dspark_verify_rejection_sample(
    const DsparkDist* target_p,
    const DsparkDist* draft_q,
    const int32_t* drafts,
    int cur_k,
    uint64_t step_seed) {
    if (cur_k <= 0) {
        double u_bonus = dspark_rng_uniform01(step_seed, 0u, 0u);
        return {0, dspark_sample_from_dist(target_p[0], u_bonus)};
    }
    for (int i = 0; i < cur_k; ++i) {
        int32_t d_i = drafts[i];
        double p_x = dspark_dist_lookup_prob(target_p[i], d_i);
        double q_x = draft_q ? dspark_dist_lookup_prob(draft_q[i], d_i) : 1.0;
        double alpha = 0.0;
        if (q_x > 0.0) {
            double ratio = p_x / q_x;
            if (ratio > 1.0) ratio = 1.0;
            if (ratio < 0.0) ratio = 0.0;
            alpha = ratio;
        }
        double u_i = dspark_rng_uniform01(step_seed, 0u, (uint32_t)i);
        if (u_i < alpha) continue;

        double r_w[kDsparkSampledMaxK];
        int32_t r_id[kDsparkSampledMaxK];
        int r_n = 0;
        double res_sum = 0.0;
        int pn = target_p[i].count;
        if (pn > kDsparkSampledMaxK) pn = kDsparkSampledMaxK;
        for (int j = 0; j < pn; ++j) {
            int32_t vid = target_p[i].ids[j];
            double q_v = draft_q ? dspark_dist_lookup_prob(draft_q[i], vid) : (vid == d_i ? 1.0 : 0.0);
            double w = (double)target_p[i].probs[j] - q_v;
            if (w > 0.0) {
                r_w[r_n] = w;
                r_id[r_n] = vid;
                res_sum += w;
                ++r_n;
            }
        }
        if (res_sum <= 0.0 || r_n == 0) {
            return {i, d_i};
        }
        double u_bonus = dspark_rng_uniform01(step_seed, 0u, (uint32_t)cur_k);
        double inv_res = 1.0 / res_sum;
        double cdf = 0.0;
        int32_t bonus = r_id[r_n - 1];
        for (int j = 0; j < r_n; ++j) {
            cdf += r_w[j] * inv_res;
            if (u_bonus < cdf) {
                bonus = r_id[j];
                break;
            }
        }
        return {i, bonus};
    }
    double u_bonus = dspark_rng_uniform01(step_seed, 0u, (uint32_t)cur_k);
    return {cur_k, dspark_sample_from_dist(target_p[cur_k], u_bonus)};
}

}
