#!/usr/bin/env python3
"""SPEC-22 unit & quantitative quality tests for scripts/qwen4/quantize_q3.py.

Proves measurable activation-weighted output MSE reduction for:
  1. Q3_G32_SYM_FP8: imatrix-weighted Lloyd-Max ALS + discrete E4M3 neighbor polish vs data-free baseline
  2. NVFP4 dense: clip-shrink + imatrix + discrete E4M3 neighbor polish vs blind blk_max/6.0 baseline
  3. WGIM v1 binary imatrix loader roundtrip & surgical BF16 protection rules
"""

import os
import struct
import sys
import tempfile
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "scripts", "qwen4"))
import quantize_q3 as q3


def _baseline_q3_datafree(w_f32: np.ndarray):
    """Exact pre-SPEC-22 data-free 2-step ALS without E4M3 neighbor polish."""
    R, K = w_f32.shape
    G = K // 32
    wg = w_f32.reshape(R, G, 32)
    wmax = np.maximum(np.max(np.abs(wg), axis=2, keepdims=True), 1e-8)
    best_err = np.full((R, G), np.inf, dtype=np.float32)
    best_sc = np.zeros((R, G), dtype=np.float32)
    best_q = np.zeros((R, G, 32), dtype=np.uint8)
    for shrink in (1.00, 0.88, 0.76, 0.64):
        sc = (shrink * wmax) / q3.Q3_LM_MAX
        q = np.searchsorted(q3.Q3_LM_BNDS, wg / sc).astype(np.uint8)
        err = np.sum((wg - q3.Q3_LM_LUT[q] * sc) ** 2, axis=2)
        m = err < best_err
        best_err = np.where(m, err, best_err)
        best_sc = np.where(m, sc[:, :, 0], best_sc)
        best_q = np.where(m[:, :, None], q, best_q)
    for _ in range(2):
        lv = q3.Q3_LM_LUT[best_q]
        nsc = np.maximum(np.sum(lv * wg, axis=2) / np.maximum(np.sum(lv * lv, axis=2), 1e-10), 1e-8)
        nq = np.searchsorted(q3.Q3_LM_BNDS, wg / nsc[:, :, None]).astype(np.uint8)
        err = np.sum((wg - q3.Q3_LM_LUT[nq] * nsc[:, :, None]) ** 2, axis=2)
        m = err < best_err
        best_err = np.where(m, err, best_err)
        best_sc = np.where(m, nsc, best_sc)
        best_q = np.where(m[:, :, None], nq, best_q)
    gscale = np.float32(max(float(np.max(best_sc)) / 448.0, 1e-12))
    sc_u8 = q3.encode_e4m3_pos(best_sc / gscale)
    eff_sc = np.maximum(q3.E4M3_LUT[sc_u8] * gscale, 1e-12)
    best_q = np.searchsorted(q3.Q3_LM_BNDS, wg / eff_sc[:, :, None]).astype(np.uint8)
    return q3.pack_q3_codes(best_q.reshape(R, K)), sc_u8, gscale


def test_q3_imatrix_als_beats_datafree():
    rng = np.random.default_rng(20261215)
    R, K = 512, 2048
    # Realistic transformer weights + heavy-tailed activation outlier channels (3% channels ~100x E[x^2])
    W = rng.standard_normal((R, K), dtype=np.float32) * 0.04
    # Add occasional weight outliers like real SwiGLU/MoE matrices
    out_mask = rng.random((R, K)) < 0.005
    W[out_mask] *= 5.0

    imp = rng.lognormal(mean=0.0, sigma=0.6, size=(K,)).astype(np.float32)
    outlier_cols = rng.choice(K, size=64, replace=False)
    imp[outlier_cols] *= 150.0  # E[x_j^2] for massive activation channels

    # Generate calibration activations X matching E[x_j^2] = imp[j]
    X = rng.standard_normal((128, K), dtype=np.float32) * np.sqrt(imp)[None, :]
    Y_ref = X @ W.T

    p_base, s_base, g_base = _baseline_q3_datafree(W)
    W_base = q3.dequant_q3_g32_sym_fp8(p_base, s_base, float(g_base))
    Y_base = X @ W_base.T
    mse_base = float(np.mean((Y_ref - Y_base) ** 2))

    p_new, s_new, g_new = q3.quantize_q3_g32_sym_fp8(W, imp_f32=imp, polish_e4m3=True)
    W_new = q3.dequant_q3_g32_sym_fp8(p_new, s_new, float(g_new))
    Y_new = X @ W_new.T
    mse_new = float(np.mean((Y_ref - Y_new) ** 2))

    reduction_pct = 100.0 * (1.0 - mse_new / mse_base)
    snr_gain_db = 10.0 * np.log10(mse_base / mse_new)
    assert mse_new < mse_base * 0.70, f"Expected >=30% output MSE reduction, got {reduction_pct:.1f}%"

    # Also test data-free polish improvement (imp=None)
    p_df, s_df, g_df = q3.quantize_q3_g32_sym_fp8(W, imp_f32=None, polish_e4m3=True)
    W_df = q3.dequant_q3_g32_sym_fp8(p_df, s_df, float(g_df))
    mse_w_base = float(np.mean((W - W_base) ** 2))
    mse_w_df = float(np.mean((W - W_df) ** 2))
    assert mse_w_df <= mse_w_base, f"Data-free polish regressed: {mse_w_df} > {mse_w_base}"

    print(
        f"[PASS] test_q3_imatrix_als_beats_datafree: output MSE {mse_base:.4f} -> {mse_new:.4f} "
        f"(-{reduction_pct:.1f}%, +{snr_gain_db:.2f} dB SNR at exact 3.25 bpw!)"
    )


def test_nvfp4_clip_and_imatrix_beats_blind_max():
    rng = np.random.default_rng(777)
    R, K = 512, 2048
    W = rng.standard_normal((R, K), dtype=np.float32) * 0.05
    W[rng.random((R, K)) < 0.01] *= 6.0  # weight outliers that crush naive blk_max/6.0

    imp = rng.lognormal(mean=0.0, sigma=0.5, size=(K,)).astype(np.float32)
    imp[rng.choice(K, size=64, replace=False)] *= 100.0
    X = rng.standard_normal((128, K), dtype=np.float32) * np.sqrt(imp)[None, :]
    Y_ref = X @ W.T

    p0, s0, g0 = q3.quantize_nvfp4(W, imp_f32=None, clip_search=False)
    W0 = q3.dequant_nvfp4(p0, s0, float(g0))
    mse0 = float(np.mean((Y_ref - X @ W0.T) ** 2))

    p1, s1, g1 = q3.quantize_nvfp4(W, imp_f32=imp, clip_search=True)
    W1 = q3.dequant_nvfp4(p1, s1, float(g1))
    mse1 = float(np.mean((Y_ref - X @ W1.T) ** 2))

    reduction_pct = 100.0 * (1.0 - mse1 / mse0)
    snr_gain_db = 10.0 * np.log10(mse0 / mse1)
    assert mse1 < mse0 * 0.65, f"Expected >=35% NVFP4 output MSE reduction, got {reduction_pct:.1f}%"
    print(
        f"[PASS] test_nvfp4_clip_and_imatrix_beats_blind_max: output MSE {mse0:.4f} -> {mse1:.4f} "
        f"(-{reduction_pct:.1f}%, +{snr_gain_db:.2f} dB SNR at exact NVFP4 size!)"
    )


def test_wgim_roundtrip_and_sensitive_protection():
    L, D = 40, 2048
    moe = np.linspace(1.0, 2.0, L * D, dtype=np.float32).reshape(L, D)
    attn = np.linspace(3.0, 4.0, L * D, dtype=np.float32).reshape(L, D)
    with tempfile.NamedTemporaryFile(suffix=".bin", delete=False) as tf:
        path = tf.name
        tf.write(b"WGIM" + struct.pack("<III", 1, L, D))
        tf.write(moe.tobytes())
        tf.write(attn.tobytes())
    try:
        m2, a2 = q3.load_qwen4_imatrix(path)
        assert m2.shape == (L, D) and a2.shape == (L, D)
        assert np.allclose(m2, moe) and np.allclose(a2, attn)
    finally:
        os.unlink(path)

    meta = {"dtype": "BF16", "shape": [2048, 2048]}
    assert not q3.should_quantize_dense_nvfp4("model.language_model.layers.3.self_attn.indexer.q_proj.weight", meta, {"qsa", "ple"})
    assert not q3.should_quantize_dense_nvfp4("model.language_model.layers.1.ple.key_proj.weight", meta, {"qsa", "ple"})
    assert not q3.should_quantize_dense_nvfp4("model.language_model.layers.1.ple.value_proj.weight", meta, {"qsa", "ple"})
    assert not q3.should_quantize_dense_nvfp4("model.language_model.layers.1.ple_embedding.key_proj.weight", meta, {"qsa", "ple"})
    assert q3.should_quantize_dense_nvfp4("model.language_model.layers.1.ple.key_proj.weight", meta, set())
    assert q3.should_quantize_dense_nvfp4("model.language_model.layers.3.self_attn.q_proj.weight", meta, {"qsa", "ple"})
    assert q3.should_quantize_dense_nvfp4("model.language_model.layers.3.self_attn.indexer.q_proj.weight", meta, set())

    # Reject NaN / Inf / negative imatrix inputs (H1 regression guard)
    bad_w = np.ones((4, 32), dtype=np.float32)
    for bad_val in (np.nan, np.inf, -1.0):
        bad_imp = np.ones(32, dtype=np.float32)
        bad_imp[0] = bad_val
        for fn in (q3.quantize_q3_g32_sym_fp8, q3.quantize_nvfp4):
            raised = False
            try:
                fn(bad_w, imp_f32=bad_imp)
            except ValueError:
                raised = True
            assert raised, f"{fn.__name__} failed to reject {bad_val}"
    print("[PASS] test_wgim_roundtrip_and_sensitive_protection (including NaN/Inf/neg rejection)")


if __name__ == "__main__":
    test_q3_imatrix_als_beats_datafree()
    test_nvfp4_clip_and_imatrix_beats_blind_max()
    test_wgim_roundtrip_and_sensitive_protection()
    print("SPEC-22 quantizer tests: ALL PASSED!")
