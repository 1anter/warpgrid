# Qwen4 NVFP4 prefill on the RX 7900 XT

Run these commands inside the ROCm container with the device selected and the
RadixArk Qwen4 checkpoint mounted at `/models/qwen4-nvfp4`.

```bash
make -j ROCM=1 ROCM_ARCH=gfx1100 all tests/test_rocm_kernels tests/test_qwen4_rocm_prefill
./tests/test_rocm_kernels
./tests/test_qwen4_rocm_prefill /models/qwen4-nvfp4

export WARPGRID_Q4_KV_STREAM=1 WARPGRID_Q4_COLD_POOL=512 WARPGRID_Q4_PREFIX_GB=0
./warpgrid --model /models/qwen4-nvfp4 --max-slots 1 --max-chunk 2048 \
  --max-seq-len 393216 --bench --bench-prefill 393216
```

The benchmark uses synthetic token IDs and times prefill after model loading.
The integration test compares all logits at three checkpoints with the reference
path, including a three-token tail and a continuation.

## Local measurements

One fresh process per row on the same RX 7900 XT using the Podman image
`docker.io/rocm/dev-ubuntu-24.04:10.2.0-full` and the command above.
The context and prompt were both 393,216 tokens. No prompt pruning or
`--fast-fp8` was used.

| WarpGrid build | Prefill time | Tokens/s | Final argmax |
|---|---:|---:|---:|
| Local binary before changes | 597.468 s | 658.1 | 4216 |
| Layer-major scheduling, WMMA, tiled indexer and KV prefetch | 165.724 s | 2372.7 | 4216 |
| With radix selection and direct mapped PLE lookups | 146.602 s | 2682.2 | 4216 |

The baseline binary had SHA-256 prefix `0f33ac45a931`. The two optimized
runs agreed on the argmax at all six window boundaries. The original binary
only reported the final argmax. The separate integration test compared
744,960 finite logits bit for bit at positions 6,144, 16,387 and 16,388.

## What changes on gfx1100

For a single slot with streamed experts, up to 32 consecutive chunks run through
each layer in causal order. This reuses the layer's experts and loads its KV
history once per window. A window of 65,536 tokens still uses 2,048-token
compute buffers. The extra residuals occupy 992 MiB for this configuration.
The loader reduces the window based on free VRAM, leaving 1 GiB of headroom.
Multiple slots, a loaded DFlash2 drafter or multiple PLE layers use one chunk
at a time.

| Set before launching | Effect |
|---|---|
| `WARPGRID_Q4_PREFILL_CHUNKS=1` | Process each chunk through all layers before starting the next. |
| `WARPGRID_Q4_WMMA_FAST=0` | Use the previous 16-row MoE WMMA kernel. |
| `WARPGRID_Q4_QSA_TILED=0` | Use the reference attention indexer and group selection. |
| `WARPGRID_Q4_KV_PREFETCH=0` | Copy KV history on the compute stream. |

The default path keeps the original top-8 routing, FP32 WMMA accumulation
and BF16 KV. The checkpoint stores the PLE n-gram rows in FP8 E4M3. Each
2,048-token chunk gathers 4 MiB of FP8 rows for conversion to BF16 on the GPU.

## Serving multiple requests

Use the same exports and start the HTTP server without the benchmark flags.
To connect from the host, pass `-p 127.0.0.1:8888:8888` to Podman before
the image name.

```bash
./warpgrid --model /models/qwen4-nvfp4 --max-slots 2 --max-chunk 2048 \
  --max-seq-len 393216 --port 8888
```

For this checkpoint and maximum length, each slot reserves 7.50 GiB of pinned
host RAM for KV. Two slots share the same 0.75 GiB device staging buffer.
They can both be active, with the streamed model processing each slot in
turn and combining the outputs for the LM head. Check the active slots via
`GET /status`. The optional host expert tier uses another 16.88 GiB per model.

A local HTTP check used two simultaneous prompts of 18 and 2,553 tokens,
temperature zero and 16 generated tokens each. Both slots were active and the
responses matched independent requests. The full-context measurement above
used one slot.

## RDNA4 (`gfx1200` / `gfx1201`) & additional RDNA3 targets

The packed `BM32xBN128` WMMA kernel, tiled QSA indexer, radix selection, and
layer-major prefill are enabled across the explicit wave32 allowlist
(`gfx1100`..`gfx1153`, `gfx1200`, `gfx1201`). RDNA4 (`gfx12xx`) uses
`__builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12`, half-wave `ink::gfx11::unpack8`
(zero weight LDS), and the `gfx12` C-fragment row map (`(lane >> 4) * 8 + j`).

To qualify a new RDNA3/4 GPU (e.g. RX 9070 XT `gfx1201`) in ~10 s before
running the full model:

```bash
hipcc -O3 -std=c++20 --offload-arch=gfx1201 -Isrc -DUSE_HIPBLAS_ORACLE -DHIPBLAS_V2 \
  tools/rdna3_microbench.hip src/models/qwen4/rocm/kernels.hip \
  -lhipblas -o /tmp/mb && /tmp/mb
```

## Measuring long-context TTFT & decode (and next-cycle roadmap)

To record real-text TTFT, prefill tok/s, and decode tok/s at both short context
and 78.6K tokens via SSE:

```bash
export WARPGRID_Q4_KV_STREAM=1 WARPGRID_Q4_COLD_POOL=512 WARPGRID_Q4_PREFIX_GB=0
python3 tests/test_qwen4_chat.py --measure-decode
```

**Next optimization frontier (long-context decode under `WARPGRID_Q4_KV_STREAM=1`):**
During decode at 78K–393K tokens, streaming the full layer KV history (up to
7.50 GiB across the 10 full-attention layers) from host RAM on every generated
token becomes PCIe-bound. Because Qwen4 full attention uses QSA sparse group
selection (`group_budget` groups per token), the next cycle should keep the
compact `idx_comp_k` index resident in VRAM and DMA only the top-k selected KV
groups from pinned host RAM during decode (10x–40x less PCIe traffic per token).

## Single-query QSA selection

On gfx1100 a single query with at least 4,096 complete groups can use
the prefill radix selector while retaining the scalar score calculation.
Set `WARPGRID_Q4_QSA_DECODE_RADIX=0` to use the original threshold scan.
The ROCm kernel suite compares selected group IDs and attention output
for random scores and tied cutoffs near 384K tokens.
