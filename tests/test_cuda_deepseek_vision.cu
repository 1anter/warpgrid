#include "../src/cuda/deepseek_v41_vision.cuh"
#include <cuda_runtime.h>
#include <cmath>
#include <cstdio>
#include <vector>

static int g_passed = 0;
static int g_failed = 0;

#define EXPECT_TRUE(cond) do { \
    if (!(cond)) { \
        fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); \
        ++g_failed; \
        return; \
    } \
} while (0)

#define CHECK_CUDA_TEST(x) do { \
    cudaError_t _e = (x); \
    if (_e != cudaSuccess) { \
        fprintf(stderr, "CUDA FAIL %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(_e)); \
        ++g_failed; \
        return; \
    } \
} while (0)

static void run_test(const char* name, void (*fn)()) {
    int before = g_failed;
    fn();
    if (g_failed == before) {
        ++g_passed;
        printf("[PASS] %s\n", name);
    } else {
        printf("[FAIL] %s\n", name);
    }
}

static void test_ds_vision_bidir_attn_tiled_parity() {
    const int n_heads = 2;
    const int head_dim = 64;
    const int D = n_heads * head_dim;
    const int sizes[] = {1, 37, 64, 65, 129};
    for (int si = 0; si < (int)(sizeof(sizes) / sizeof(sizes[0])); ++si) {
        const int S = sizes[si];
        const size_t elems = (size_t)S * D;
        std::vector<float> h_q(elems), h_k(elems), h_v(elems), h_out(elems);
        for (size_t i = 0; i < elems; ++i) {
            h_q[i] = 0.5f * sinf(0.013f * (float)i + 0.1f);
            h_k[i] = 0.5f * cosf(0.017f * (float)i - 0.2f);
            h_v[i] = 0.5f * sinf(0.011f * (float)i + 0.3f);
        }
        float *d_q = nullptr, *d_k = nullptr, *d_v = nullptr, *d_out = nullptr;
        CHECK_CUDA_TEST(cudaMalloc(&d_q, elems * sizeof(float)));
        CHECK_CUDA_TEST(cudaMalloc(&d_k, elems * sizeof(float)));
        CHECK_CUDA_TEST(cudaMalloc(&d_v, elems * sizeof(float)));
        CHECK_CUDA_TEST(cudaMalloc(&d_out, elems * sizeof(float)));
        CHECK_CUDA_TEST(cudaMemcpy(d_q, h_q.data(), elems * sizeof(float), cudaMemcpyHostToDevice));
        CHECK_CUDA_TEST(cudaMemcpy(d_k, h_k.data(), elems * sizeof(float), cudaMemcpyHostToDevice));
        CHECK_CUDA_TEST(cudaMemcpy(d_v, h_v.data(), elems * sizeof(float), cudaMemcpyHostToDevice));
        const int q_tiles = (S + 63) / 64;
        ink::cuda_ds_vision::ds_vision_bidir_attn_tiled_kernel<<<dim3(n_heads, q_tiles), 256>>>(
            d_q, d_k, d_v, d_out, S, n_heads, head_dim);
        CHECK_CUDA_TEST(cudaDeviceSynchronize());
        CHECK_CUDA_TEST(cudaMemcpy(h_out.data(), d_out, elems * sizeof(float), cudaMemcpyDeviceToHost));
        cudaFree(d_q);
        cudaFree(d_k);
        cudaFree(d_v);
        cudaFree(d_out);

        const float scale = 1.0f / sqrtf((float)head_dim);
        for (int h = 0; h < n_heads; ++h) {
            for (int qi = 0; qi < S; ++qi) {
                std::vector<float> sc((size_t)S);
                float mx = -1e30f;
                for (int ki = 0; ki < S; ++ki) {
                    float dot = 0.0f;
                    for (int d = 0; d < head_dim; ++d) {
                        dot += h_q[(size_t)qi * D + h * head_dim + d] * h_k[(size_t)ki * D + h * head_dim + d];
                    }
                    sc[(size_t)ki] = dot * scale;
                    if (sc[(size_t)ki] > mx) mx = sc[(size_t)ki];
                }
                float lsum = 0.0f;
                for (int ki = 0; ki < S; ++ki) {
                    sc[(size_t)ki] = expf(sc[(size_t)ki] - mx);
                    lsum += sc[(size_t)ki];
                }
                for (int d = 0; d < head_dim; ++d) {
                    float acc = 0.0f;
                    for (int ki = 0; ki < S; ++ki) {
                        acc += (sc[(size_t)ki] / lsum) * h_v[(size_t)ki * D + h * head_dim + d];
                    }
                    const float got = h_out[(size_t)qi * D + h * head_dim + d];
                    EXPECT_TRUE(fabsf(got - acc) < 1e-4f);
                }
            }
        }
    }
}

int main() {
    run_test("ds_vision_bidir_attn_tiled_parity", test_ds_vision_bidir_attn_tiled_parity);
    printf("DeepSeek vision CUDA tests: %d passed, %d failed\n", g_passed, g_failed);
    return g_failed == 0 ? 0 : 1;
}
