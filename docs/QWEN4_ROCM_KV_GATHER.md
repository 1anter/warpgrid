# Selective KV transfer for Qwen4 decode

On gfx1100 with one slot and `WARPGRID_Q4_KV_STREAM=1`, sparse single-token
decode reads the selected groups directly from mapped BF16 history. The new
token stays in the stage. For 2 KV heads of 256 elements, 10 full attention
layers and a budget of 2,048, the useful history is at most 40.04 MiB per
step, including up to two older rows in the incomplete group. Score and
index processing still scale with prompt length.

Set `WARPGRID_Q4_KV_GATHER=0` for full copies. Dense attention, prefill,
multi-slot execution and DFlash2 verification retain the existing path.

Run `tests/test_rocm_kernels` on gfx1100 to compare attention outputs and
group IDs for ties, budget boundaries and every tail length. The model
test in [the prefill guide](QWEN4_RDNA3_PREFILL.md) compares the final
single-token logits with full copies.
