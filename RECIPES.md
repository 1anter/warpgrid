# `warpgrid` Platform & Model Recipes

Ready-to-run launch recipes for **`NemoChonk` (`Nano-95B` & `Flash-422B`)**, **`Muse-Glimmer-1.5-30B-NVFP4`**, **`Qwen4-35B-A3B` (`NVFP4` & native `FP8`)**, **`DeepSeek-V4.1-Flash`** (`cglab-org/DeepSeek-V4.1-Flash-1017-EXL3-3.07bpw`), and **`Inkling-2-Mini`** (`thinkingmachines/Inkling-2-Mini` + `incoai/Inkling-2-Mini-DFlash2`) across all 6 supported platforms.

Every script in [`recipes/`](recipes/) is executable, defaults to **lossless checkpoint weights** and **safe sampling defaults**, and accepts environment overrides (`WARPGRID_BIN`, `MODEL_DIR`, `DFLASH2_DIR`, `PORT`, `MAX_SLOTS`, `MAX_SEQ_LEN`, `MAX_CHUNK`, `MODE`, plus extra CLI args via `"$@"`).

---

## Table of Contents

- [Quick Matrix](#quick-matrix)
- [Lossless Defaults vs Opt-In Speed & Sampling Flags](#lossless-defaults-vs-opt-in-speed--sampling-flags)
- [Model Downloads](#model-downloads)
- [1. CUDA — NVIDIA DGX Spark (`TP=1` & `2× TP=2`, `sm_121a`)](#1-cuda--nvidia-dgx-spark-tp1--2-tp2-sm_121a)
  - [Single DGX Spark (`TP=1`, 128 GB Unified Memory)](#single-dgx-spark-tp1-128-gb-unified-memory)
    - [`Qwen4-35B-A3B` (`1× DGX Spark`)](#qwen4-35b-a3b-1-dgx-spark)
    - [`Qwen4-35B-A3B-FP8` (`1× DGX Spark`)](#qwen4-35b-a3b-fp8-1-dgx-spark)
    - [`NemoChonk-Nano-95B` (`1× DGX Spark`)](#nemochonk-nano-95b-1-dgx-spark)
    - [`Muse-Glimmer-1.5-30B-NVFP4` (`1× DGX Spark`)](#muse-glimmer-15-30b-nvfp4-1-dgx-spark)
    - [`Inkling-2-Mini` (`1× DGX Spark`)](#inkling-2-mini-1-dgx-spark)
  - [2× DGX Spark (`TP=2` over 200GbE / Dual-Rail RoCE RDMA)](#2-dgx-spark-tp2-over-200gbe--dual-rail-roce-rdma)
    - [`NemoChonk-Flash-422B` EXL3 3.0 bpw (`2× DGX Spark`, 100% Resident)](#nemochonk-flash-422b-exl3-30-bpw-2-dgx-spark-100-resident)
    - [`DeepSeek-V4.1-Flash` (`2× DGX Spark`)](#deepseek-v41-flash-2-dgx-spark)
    - [`Qwen4-35B-A3B` (`2× DGX Spark`)](#qwen4-35b-a3b-2-dgx-spark)
    - [`Inkling-2-Mini` (`2× DGX Spark`)](#inkling-2-mini-2-dgx-spark)
- [2. CUDA — NVIDIA RTX PRO 6000 Blackwell (`sm_120a`, AWS `g7e.4xlarge`)](#2-cuda--nvidia-rtx-pro-6000-blackwell-sm_120a-aws-g7e4xlarge)
  - [`Qwen4-35B-A3B` (`RTX PRO 6000`)](#qwen4-35b-a3b-rtx-pro-6000)
  - [`Inkling-2-Mini` (`RTX PRO 6000`)](#inkling-2-mini-rtx-pro-6000)
- [3. ROCm — AMD Strix Halo (`gfx1151`, ROCm 7.2, 96–128 GB Unified Memory)](#3-rocm--amd-strix-halo-gfx1151-rocm-72-96128-gb-unified-memory)
  - [`Qwen4-35B-A3B-FP8` (`Strix Halo`)](#qwen4-35b-a3b-fp8-strix-halo)
  - [`NemoChonk-Nano-95B` (`Strix Halo` — MXFP4 + DFlash2 & EXL3 3.12 bpw)](#nemochonk-nano-95b-strix-halo--mxfp4--dflash2--exl3-312-bpw)
  - [`NemoChonk-Flash-422B` (`Strix Halo`, Zero-Spill `io_uring` Cold-MoE)](#nemochonk-flash-422b-strix-halo-zero-spill-io_uring-cold-moe)
  - [`Muse-Glimmer-1.5-30B-NVFP4` (`Strix Halo`)](#muse-glimmer-15-30b-nvfp4-strix-halo)
- [4. ROCm — AMD Instinct MI350X (`ROCM=1`, 288 GiB HBM3E)](#4-rocm--amd-instinct-mi350x-rocm1-288-gib-hbm3e)
  - [`Qwen4-35B-A3B` (`MI350X`)](#qwen4-35b-a3b-mi350x)
  - [`Inkling-2-Mini` (`MI350X`)](#inkling-2-mini-mi350x)
- [5. Metal — Apple M5 Max 128 GB (Metal 4.0)](#5-metal--apple-m5-max-128-gb-metal-40)
  - [`Qwen4-35B-A3B` (`M5 Max 128 GB`)](#qwen4-35b-a3b-m5-max-128-gb)
  - [`Qwen4-35B-A3B-FP8` (`M5 Max 128 GB`)](#qwen4-35b-a3b-fp8-m5-max-128-gb)
  - [`NemoChonk-Nano-95B` (`M5 Max 128 GB`)](#nemochonk-nano-95b-m5-max-128-gb)
  - [`NemoChonk-Flash-422B` (`M5 Max 128 GB`, Zero-Spill Cold-MoE)](#nemochonk-flash-422b-m5-max-128-gb-zero-spill-cold-moe)
  - [`Muse-Glimmer-1.5-30B-NVFP4` (`M5 Max 128 GB`)](#muse-glimmer-15-30b-nvfp4-m5-max-128-gb)
  - [`Inkling-2-Mini` (`M5 Max 128 GB`)](#inkling-2-mini-m5-max-128-gb)
- [6. Metal — Apple M4 Mac mini 16 GB](#6-metal--apple-m4-mac-mini-16-gb)
  - [Option A (Recommended): `Qwen4-35B-A3B-Q3` (`Q3_G32_SYM_FP8`, 3.25 bpw, 131K Context)](#option-a-recommended-qwen4-35b-a3b-q3-q3_g32_sym_fp8-325-bpw-131k-context)
  - [Option B: `Qwen4-35B-A3B-Q2` (100% RAM-Resident, `30.3 tok/s`, chat/prose)](#option-b-qwen4-35b-a3b-q2-100-ram-resident-303-toks-chatprose)
  - [Option C: `Qwen4-35B-A3B` — Native NVFP4 (Auto `nvme_ple=1` + `cold_moe=1`)](#option-c-qwen4-35b-a3b--native-nvfp4-auto-nvme_ple1--cold_moe1)
  - [Option D: `Inkling-2-Mini-Q3` — 131K Context (`--kv-int4` + `--ssd-cache`)](#option-d-inkling-2-mini-q3--131k-context---kv-int4----ssd-cache)
- [Coding Agent Client Configuration (`omp` & `pi.dev`)](#coding-agent-client-configuration-omp--pidev)
  - [`omp` (`~/.omp/agent/models.yml`)](#omp-ompagentmodelsyml)
  - [`pi.dev` (`~/.pi/agent/models.json`)](#pidev-piagentmodelsjson)

---

## Quick Matrix

| Platform | Backend / Build | `Qwen4-35B-A3B` (`NVFP4` / `FP8`) | `NemoChonk` (`Nano 95B` / `Flash 422B`) | `Muse-Glimmer-1.5` | `Inkling-2-Mini` | `DeepSeek-V4.1-Flash` |
|---|---|---|---|---|---|---|
| **1× NVIDIA DGX Spark (`TP=1`)** | CUDA `sm_121a` (`make -j ARCH=sm_121a`) | [`recipes/qwen4/dgx-spark.sh`](recipes/qwen4/dgx-spark.sh) (`NVFP4`)<br>[`recipes/qwen4/fp8-dgx-spark.sh`](recipes/qwen4/fp8-dgx-spark.sh) (`FP8`) | [`recipes/nemochonk/nano-dgx-spark.sh`](recipes/nemochonk/nano-dgx-spark.sh) (`Nano 95B`) | [`recipes/muse-glimmer/dgx-spark.sh`](recipes/muse-glimmer/dgx-spark.sh) | [`recipes/inkling/dgx-spark.sh`](recipes/inkling/dgx-spark.sh) | — |
| **2× NVIDIA DGX Spark (`TP=2`)** | CUDA `sm_121a` (`make -j ARCH=sm_121a`) | [`recipes/qwen4/dgx-spark-tp2.sh`](recipes/qwen4/dgx-spark-tp2.sh) | [`recipes/nemochonk/flash-422b-exl3-dgx-spark-tp2.sh`](recipes/nemochonk/flash-422b-exl3-dgx-spark-tp2.sh) (`Flash 422B EXL3`, 100% resident) | — | [`recipes/inkling/dgx-spark-tp2.sh`](recipes/inkling/dgx-spark-tp2.sh) | [`recipes/deepseek/dgx-spark-tp2.sh`](recipes/deepseek/dgx-spark-tp2.sh) (`1017`)<br>[`recipes/deepseek/dgx-spark-1214-tp2.sh`](recipes/deepseek/dgx-spark-1214-tp2.sh) (`1214`, `COLD_MOE_PCT=0` + Paged CSA2 `8×262K`) |
| **NVIDIA RTX PRO 6000 Blackwell** | CUDA `sm_120a` (`make -j ARCH=sm_120a`) | [`recipes/qwen4/rtx-pro-6000.sh`](recipes/qwen4/rtx-pro-6000.sh) | — | — | [`recipes/inkling/rtx-pro-6000.sh`](recipes/inkling/rtx-pro-6000.sh) | — |
| **AMD Strix Halo (`gfx1151`)** | ROCm 7.2 (`make -j ROCM=1 ROCM_ARCH=gfx1151`) | [`recipes/qwen4/fp8-strix-halo-rocm.sh`](recipes/qwen4/fp8-strix-halo-rocm.sh) (`FP8`) | [`recipes/nemochonk/nano-strix-halo-rocm.sh`](recipes/nemochonk/nano-strix-halo-rocm.sh) (`Nano 95B` / `EXL3`)<br>[`recipes/nemochonk/flash-422b-strix-halo-cold-moe.sh`](recipes/nemochonk/flash-422b-strix-halo-cold-moe.sh) (`Flash 422B` Cold-MoE) | [`recipes/muse-glimmer/strix-halo-rocm.sh`](recipes/muse-glimmer/strix-halo-rocm.sh) | — | — |
| **AMD Instinct MI350X** | ROCm/HIP (`make -j ROCM=1 ROCM_ARCH=gfx950`) | [`recipes/qwen4/mi350x-rocm.sh`](recipes/qwen4/mi350x-rocm.sh) | — | — | [`recipes/inkling/mi350x-rocm.sh`](recipes/inkling/mi350x-rocm.sh) | — |
| **Apple M5 Max 128 GB** | Metal 4 (`make -j`) | [`recipes/qwen4/m5max-128gb.sh`](recipes/qwen4/m5max-128gb.sh) (`NVFP4`)<br>[`recipes/qwen4/fp8-m5max-128gb.sh`](recipes/qwen4/fp8-m5max-128gb.sh) (`FP8`) | [`recipes/nemochonk/nano-m5max-128gb.sh`](recipes/nemochonk/nano-m5max-128gb.sh) (`Nano 95B`)<br>[`recipes/nemochonk/flash-422b-m5max-cold-moe.sh`](recipes/nemochonk/flash-422b-m5max-cold-moe.sh) (`Flash 422B` Cold-MoE) | [`recipes/muse-glimmer/m5max-128gb.sh`](recipes/muse-glimmer/m5max-128gb.sh) | [`recipes/inkling/m5max-128gb.sh`](recipes/inkling/m5max-128gb.sh) | — |
| **Apple M4 Mac mini 16 GB** | Metal (`make -j`) | [`recipes/qwen4/macmini-16gb-q3.sh`](recipes/qwen4/macmini-16gb-q3.sh) (**recommended `Q3_G32`**)<br>[`recipes/qwen4/macmini-16gb-native.sh`](recipes/qwen4/macmini-16gb-native.sh) (native NVFP4)<br>[`recipes/qwen4/macmini-16gb-q2.sh`](recipes/qwen4/macmini-16gb-q2.sh) (100% RAM Q2) | — | — | [`recipes/inkling/macmini-16gb-q3.sh`](recipes/inkling/macmini-16gb-q3.sh) (`Q3` + `--kv-int4`) | — |

To benchmark a recipe with the standard suite (it launches these scripts with `MODE`, `PORT`, `MAX_SLOTS` and `MAX_SEQ_LEN` set per run), see [bench/README.md](bench/README.md).

---

## Lossless Defaults vs Opt-In Speed & Sampling Flags

`warpgrid` separates **lossless defaults** from **opt-in speed/prose flags** so coding agents, tool calls, and deterministic benchmarks are never silently degraded:

| Tier | Flags | What It Does | When to Use |
|---|---|---|---|
| **Lossless Default** | *(none)* | Exact checkpoint weights (NVFP4/MXFP8 MoE + BF16 dense/head/KV), **DRY OFF (`--dry-multiplier 0.0`)** | Default for coding agents, tool calling, evaluations, and deterministic `temp=0` runs |
| **Opt-in Adaptive Loop** *(Qwen4 Metal 4 & CUDA)* | `--loop-sidecar <dir> --loop-mode auto\|t1\|t2\|t3` | Loads the `23.9 MB` Apache-2.0 Adaptive-Looped Qwen4 sidecar (`1.00×` KV/GDN footprint) for higher reasoning/coding accuracy (`+12.5 pp` LCB, `+10.0 pp` IFEval) | Pair with **lossless NVFP4 only** (do not pair with `--fast-fp8`); add `--low-mem` on `< 46 GiB` CUDA GPUs (e.g., 32 GB RTX 5090) |
| **Opt-in Draft NVFP4** *(CUDA Qwen4)* | `--draft-nvfp4` (`MODE=draft-nvfp4`) | Quantizes only the DFlash2 drafter + draft LM head to NVFP4; **target model stays 100% lossless** | Faster speculative decode on CUDA with exact target distribution parity |
| **Opt-in Dense NVFP4** *(Lossy, NemoChonk)* | `--dense-nvfp4` (`MODE=dense-nvfp4`) | Quantizes NemoChonk dense/attention/head weights for higher decode throughput while keeping routed MoE weights intact | Opt-in speed tier for NemoChonk across Metal 4.0, CUDA, and ROCm when minor quantization drift is acceptable |
| **Opt-in Fast FP8** *(Lossy)* | `--fast-fp8` (`MODE=fast-fp8`) | Quantizes dense/HC/shared/LM-head + drafter to NVFP4 and enables FP8 KV cache | Maximum throughput when minor quantization drift is acceptable |
| **Opt-in Prefill Mode** *(Metal)* | `--prefill-mode exact\|fast\|turbo` | `exact` (default, lossless); `fast` (near-lossless top-4 MoE on non-tail prompt tokens); `turbo` (`fast` + lossy Prefill Scout chunk pruning) | `fast` for ~1.2–1.4× faster long prefill; `turbo` for long prose/RAG only (**not dense code**) |
| **Opt-in Prose DRY** | `--dry-multiplier 0.8 --dry-allowed-length 8` | Suppresses long repetitive prose loops (`dry_allowed_length=8` avoids short identifier collisions) | Long-form creative writing only — **do not enable for coding/CLI workloads** |

> **Safe DRY Guarantee:** DRY is disabled by default (`0.0`) for **all models** (`Qwen4-35B-A3B`, `Inkling-2-Mini`, `NemoChonk`, and `Muse-Glimmer-1.5`). Even if a server is started with `--dry-multiplier <val>`, greedy requests (`temperature: 0.0`) automatically bypass server-default DRY unless the caller explicitly passes `dry_multiplier` in the request JSON.
>
> **Speculative vs No-Spec Toggle (`DRAFT_K=0`) & Official Sampling Defaults:** All `v0.10.x` recipes enable speculative drafting by default whenever `DFLASH2_DIR` is present and `DRAFT_K > 0`. To run pure no-spec decoding (disabling both `--dflash2` and any built-in MTP head), pass `DRAFT_K=0` (e.g., `DRAFT_K=0 ./recipes/nemochonk/nano-m5max-128gb.sh`), which explicitly forwards `--draft-k 0`. Each family defaults to its official recommended live sampling parameters and `263K` context (`MAX_SEQ_LEN=263000`):
> - **Mistral 5 NemoChonk (`Nano-95B` & `Flash-422B`):** `DEFAULT_TEMP=1.0`, `DEFAULT_TOP_P=1.0`, `DEFAULT_MIN_P=0.005`
> - **Meta Muse-Glimmer-1.5:** `DEFAULT_TEMP=1.0`, `DEFAULT_TOP_P=0.95`, `DEFAULT_TOP_K=64` (`DRAFT_K=15` default on Metal & CUDA, `DRAFT_K=3` on ROCm)
> - **Qwen4-35B-A3B (`NVFP4` & `FP8`):** `DEFAULT_TEMP=1.0`, `DEFAULT_TOP_P=0.95`, `DEFAULT_TOP_K=20`, `DEFAULT_MIN_P=0.0`

---

## Model Downloads

```bash
# NemoChonk-Flash-422B (EXL3 3.0 bpw, 155 GiB — 100% resident on 2x DGX Spark TP=2)
hf download Mia-AiLab/NemoChonk-Flash-422B-A24B-Preview-EXL3-3.0bpw --local-dir ./NemoChonk-Flash-422B-A24B-Preview-EXL3-3.0bpw

# NemoChonk-Nano-95B DFlash2 drafter (1.84 GB, 5L BF16 — works on Metal 4.0, CUDA, and ROCm)
hf download TensorFold/NemoChonk-Nano-95B-A7B-DFlash2 --local-dir ./NemoChonk-Nano-95B-A7B-DFlash2

# Native Qwen4-35B-A3B-FP8 (FP8_B128 block-FP8, ~56-57 GiB — 100% resident on 96-128 GB)
hf download Qwen/Qwen4-35B-A3B-FP8 --local-dir ./Qwen4-35B-A3B-FP8

# DeepSeek-V4.1-Flash (EXL3 3.07 bpw, 207.7 GiB — recommended for 2x DGX Spark TP=2)
hf download cglab-org/DeepSeek-V4.1-Flash-1017-EXL3-3.07bpw --local-dir ./DeepSeek-V4.1-Flash-1017-EXL3-3.07bpw

# Qwen4-35B-A3B + DFlash2 drafter (+ optional Adaptive-Looped sidecar, v0.8.0+)
hf download RadixArk/Qwen4-35B-A3B-NVFP4 --local-dir ./Qwen4-35B-A3B-NVFP4
hf download RadixArk/Qwen4-35B-A3B-Dflash2 --local-dir ./Qwen4-35B-A3B-Dflash2
hf download rapid-mlx/Adaptive-Looped-Qwen4-35B-A3B --local-dir ./Adaptive-Looped-Qwen4-35B-A3B

# Qwen4-35B-A3B Q3 (recommended for 16 GB Apple Silicon Macs)
hf download cglab-org/Qwen4-35B-A3B-Q3-warpgrid --local-dir ./Qwen4-35B-A3B-Q3

# Inkling-2-Mini + DFlash2 drafter
hf download thinkingmachines/Inkling-2-Mini --local-dir ./Inkling-2-Mini
hf download incoai/Inkling-2-Mini-DFlash2 --local-dir ./Inkling-2-Mini-DFlash2

# Inkling-2-Mini Q3 (for 16 GB Apple Silicon Macs)
hf download cglab-org/Inkling-2-Mini-Q3-warpgrid --local-dir ./Inkling-2-Mini-Q3
```

---

## 1. CUDA — NVIDIA DGX Spark (`TP=1` & `2× TP=2`, `sm_121a`)

Build on each node:
```bash
make -j ARCH=sm_121a
```

### Single DGX Spark (`TP=1`, 128 GB Unified Memory)

#### `Qwen4-35B-A3B` (`1× DGX Spark`)

```bash
# Lossless default (DFlash2 k=7, chunk=4096; or MODE=draft-nvfp4 / MODE=fast-fp8)
./recipes/qwen4/dgx-spark.sh
MODE=fast-fp8 ./recipes/qwen4/dgx-spark.sh

# Adaptive-Looped Qwen4-35B-A3B (lossless NVFP4 only — do not pair with --fast-fp8)
./recipes/qwen4/dgx-spark.sh --loop-sidecar ./Adaptive-Looped-Qwen4-35B-A3B --loop-mode auto
```

**Measured (`--fast-fp8`, DFlash2 `k=7`, `sm_121a`):** **`6,243 tok/s`** (`chunk=4096`) / **`6,300.1 tok/s`** (`chunk=8192`) 15.3K cold prefill; **`96.91 tok/s`** Rust (`temp=0`), **`123.82 tok/s`** JSON (`temp=0`); prose concurrency (`temp=0.7`, thinking ON, 256 tok): **`88.3 tok/s`** (`c=1`), **`121.1 tok/s`** (`c=2`), **`160.8 tok/s`** decode / **`156.1 tok/s`** wall (`c=4`), **`203.1 tok/s`** decode / **`196.6 tok/s`** wall (`c=8`).

#### `Qwen4-35B-A3B-FP8` (`1× DGX Spark`)

```bash
# Lossless FP8_B128 default (DFlash2 k=7, 263K ctx); opt-in MODE=draft-nvfp4 or MODE=fast-fp8
./recipes/qwen4/fp8-dgx-spark.sh
MODE=fast-fp8 ./recipes/qwen4/fp8-dgx-spark.sh
```

| Mode & Exact Flags (`sm_121a`, `--max-seq-len 263000`) | `c=1` Decode | Batched / Live Context | Prefill (`1024`-tok) |
|---|---:|---|---:|
| **Lossless `k=0` (no spec)** | **`39.59–40.05 tok/s`** | `c=2` **`65.12`** / `c=4` **`100.94 tok/s`** | **`2,458.2 tok/s`** |
| **Lossless `--dflash2`** | **`72.73 tok/s`** code · **`104.54 tok/s`** math | Live `21K` ctx **`64–69 tok/s`** (`3,706 tok/s` 17K prefill) | `2,458.2 tok/s` |
| **Opt-in `--fast-fp8`** *(lossy)* | **`83.39 tok/s`** (`k=0`) / **`85.96 tok/s`** (`--dflash2`) | `c=4` **`159.06 tok/s`** | **`2,556.0 tok/s`** |

#### `NemoChonk-Nano-95B` (`1× DGX Spark`)

```bash
# Lossless default + TensorFold/NemoChonk-Nano-95B-A7B-DFlash2 (--draft-k 3, 263K ctx)
./recipes/nemochonk/nano-dgx-spark.sh
# Opt-in lossy speed tier (--dense-nvfp4):
MODE=dense-nvfp4 ./recipes/nemochonk/nano-dgx-spark.sh
```

| Mode & Exact Flags (`sm_121a`, `256 tok`, `temp=0.0`) | Code | Math | Prose |
|---|---:|---:|---:|
| **Lossless `k=0` (no spec)** | `24.04–24.11 tok/s` | `24.04–24.11 tok/s` | `24.04–24.11 tok/s` |
| **Lossless `--dflash2 --draft-k 3`** | **`33.59 tok/s`** (`+39.7%`) | **`35.71 tok/s`** (`+48.4%`) | **`22.17 tok/s`** |
| **Opt-in `--dense-nvfp4 --dflash2 --draft-k 3`** *(lossy)* | **`45.98 tok/s`** | **`49.61 tok/s`** | **`32.17 tok/s`** |

#### `Muse-Glimmer-1.5-30B-NVFP4` (`1× DGX Spark`)

```bash
# Lossless NVFP4 Blackwell cublasLt TC prefill + DFlash2 verify CUDA graphs (L=2..16, default --draft-k 15)
./recipes/muse-glimmer/dgx-spark.sh
```

| Mode & Exact Flags (`v0.10.4`, `sm_121a`) | `c=1` Decode | Live / Concurrent | Prefill (`NVFP4 TC`) |
|---|---:|---|---:|
| **Lossless `k=0` (no spec)** | **`14.2 tok/s`** | `c=4` **`51.5 tok/s`** | **`1,110.4 tok/s`** (`3.0–4.4×` TC prefill) |
| **Lossless `--dflash2 --draft-k 15`** *(default)* | **`33.8 tok/s`** | Live code+thinking **`43.4–49.2 tok/s`** | — |

#### `Inkling-2-Mini` (`1× DGX Spark`)

```bash
# Lossless default (DFlash2 k=7, chunk=4096; or MODE=fast-fp8)
./recipes/inkling/dgx-spark.sh
MODE=fast-fp8 ./recipes/inkling/dgx-spark.sh
```

### 2× DGX Spark (`TP=2` over 200GbE / Dual-Rail RoCE RDMA)

Set your RoCE interface and HCA names (`ip -br a`, `ibv_devinfo`). Always start **Rank 0 first** so it binds `TP_MASTER` before Rank 1 connects. If `libnccl.so.2` is not in the default dynamic linker path, set `WARPGRID_NCCL_LIB=/path/to/libnccl.so.2`.

#### `NemoChonk-Flash-422B` EXL3 3.0 bpw (`2× DGX Spark`, 100% Resident)

Serves `Mia-AiLab/NemoChonk-Flash-422B-A24B-Preview-EXL3-3.0bpw` (`155 GiB`) **100% resident across `2× DGX Spark TP=2` (`0%` Cold-MoE spill)** over Dual-Rail RoCE RDMA (`NCCL_IB_HCA=rocep1s0f0,rocep1s0f1`), with optional external MTP or DFlash2 speculative sidecar via `DFLASH2_DIR`:

```bash
# 1. Master (Rank 0, serves OpenAI API + /dashboard on :8888):
TP_RANK=0 TP_MASTER=192.168.100.1:29500 \
  NCCL_SOCKET_IFNAME=enp1s0f0np0 NCCL_IB_HCA=rocep1s0f0,rocep1s0f1 \
  MODEL_DIR=./NemoChonk-Flash-422B-A24B-Preview-EXL3-3.0bpw \
  DFLASH2_DIR=./NemoChonk-Flash-422B-MTP-Sidecar \
  RANK_CACHE_DIR=/path/to/nvme-cache \
  ./recipes/nemochonk/flash-422b-exl3-dgx-spark-tp2.sh

# 2. Worker (Rank 1 — pass the same DFLASH2_DIR when using an external MTP sidecar):
TP_RANK=1 TP_MASTER=192.168.100.1:29500 \
  NCCL_SOCKET_IFNAME=enp1s0f0np0 NCCL_IB_HCA=rocep1s0f0,rocep1s0f1 \
  MODEL_DIR=./NemoChonk-Flash-422B-A24B-Preview-EXL3-3.0bpw \
  DFLASH2_DIR=./NemoChonk-Flash-422B-MTP-Sidecar \
  RANK_CACHE_DIR=/path/to/nvme-cache \
  ./recipes/nemochonk/flash-422b-exl3-dgx-spark-tp2.sh
```

| Mode & Exact Flags (`TP=2`, `--max-seq-len 263000 --max-slots 4`) | Workload | Measured Throughput |
|---|---|---:|
| **Lossless `k=0` (no spec)** | `c=1` / `c=2` / `c=4`, `temp=0.0` | **`25.40`** / **`42.78`** / **`69.97 tok/s`** |
| **Lossless + MTP sidecar** (`--dflash2 <MTP-sidecar> --draft-k 3`) | `c=1`, 192 tok, `temp=0.0` | **`34.12`** prose / **`34.17`** code / **`44.78 tok/s`** QA |
| **Prefill (`k=0`, grouped FP8 MoE)** | `519` / `1,025` / `2,045` / `4,085` tok | **`939.9`** / **`1,293.4`** / **`1,505.4`** / **`1,320.0 tok/s`** |
| **Live multi-turn session** | Configured `263K`, active `16.7K–20.2K` | `922.5 tok/s` 16.7K prefill · **`29.9–30.3 tok/s`** sustained (`MTP k=3`) |

#### `DeepSeek-V4.1-Flash` (`2× DGX Spark`)

```bash
# EXL3 3.07 bpw, 8x 300K KV slots + 64 GiB SSD spill + 10% Profiled Cold-MoE + DSpark k=5
# 1. Master (Rank 0, serves OpenAI API + /dashboard on :8000):
TP_RANK=0 TP_MASTER=192.168.100.1:29500 NCCL_SOCKET_IFNAME=enp1s0f0np0 \
  MODEL_DIR=./DeepSeek-V4.1-Flash-1017-EXL3-3.07bpw \
  ENGRAM_DIR=/path/to/engram \
  RANK_CACHE_DIR=/path/to/nvme-cache \
  ./recipes/deepseek/dgx-spark-tp2.sh

# 2. Worker (Rank 1):
TP_RANK=1 TP_MASTER=192.168.100.1:29500 NCCL_SOCKET_IFNAME=enp1s0f0np0 \
  RANK_CACHE_DIR=/path/to/nvme-cache \
  ./recipes/deepseek/dgx-spark-tp2.sh

# DeepSeek-V4.1-Flash-1214 (100% VRAM-resident COLD_MOE_PCT=0 + Shared Paged CSA2 8x262K + 64 GiB SSD spill):
TP_RANK=0 TP_MASTER=192.168.100.1:29500 NCCL_SOCKET_IFNAME=enp1s0f0np0 \
  MODEL_DIR=./DeepSeek-V4.1-Flash-1214-EXL3-3.07bpw \
  ENGRAM_DIR=/path/to/engram \
  RANK_CACHE_DIR=/path/to/nvme-cache \
  ./recipes/deepseek/dgx-spark-1214-tp2.sh

TP_RANK=1 TP_MASTER=192.168.100.1:29500 NCCL_SOCKET_IFNAME=enp1s0f0np0 \
  RANK_CACHE_DIR=/path/to/nvme-cache \
  ./recipes/deepseek/dgx-spark-1214-tp2.sh
```

> **Lossless Routing Default (`ROUTER_TOP_P=1.0`):** DeepSeek recipes default to 100% lossless MoE routing (`ROUTER_TOP_P=1.0`). For extra decode throughput you can opt in to `ROUTER_TOP_P=0.85 ROUTER_MIN_K=3`, noting the observed `114K` long-context exact-recall trade-off so you choose knowingly.
>
> **Self-Tuning Cold-MoE (`COLD_MOE_PCT=10` default):** On first run, Rank 0 exports live expert routing hits to `EXPERT_PROFILE` (`${MOE_NVME_DIR}/expert-profile.txt`). Subsequent restarts automatically load that profile via `--hot-experts`, keeping the hottest 90% of routed experts in unified RAM and offloading the coldest 10% (`~9.5 GiB/rank`) to NVMe (`0.003%` cold-miss share). Set `RANK_CACHE_DIR` on an NVMe mount on both nodes for fast warm boots, `REFRESH_EXPERT_PROFILE=1` to re-collect, or `COLD_MOE_PCT=0` to keep 100% of routed experts in RAM.

**Measured `DeepSeek-V4.1-Flash` (`cglab-org/DeepSeek-V4.1-Flash-1017-EXL3-3.07bpw`, `--max-slots 8 --max-seq-len 300000 --draft-k 5 --router-top-p 0.85 --router-min-k 3 --ssd-cache-gb 64 --cold-moe-pct 10` + `--hot-experts`) on 2× DGX Spark (`R620 / CUDA 13.5`):**
- **Single-user decode (`c=1`):** **`79.3–104.4 tok/s`** (`TTFT 259–316 ms`, DSpark `mean_a 4.50–5.09`); live coding-agent sessions at `43K–52K` cached context sustain **`25–34 tok/s`** (`TTFT 1.36s` @ `51.8K` cached).
- **8-dev Pi-shaped stress + 9th-dev SSD spill (`1 / 2 / 4 / 6 / 8` devs, `48` requests, `0` errors, `0` OOMs):** **`60.17 tok/s`** aggregate at `c=8`, **`0.003%`** cold-expert miss share, minimum OS `MemAvailable` **`8.18 GiB`** (Rank 0) / **`7.94 GiB`** (Rank 1), max swap **`44 KiB`**.
- **Quality (`gbench` on WarpGrid, `6` suites):** `IFEval avg@3` (`8192` tok) **`98.0%`**, `CRUXEval` **`98.0%`**, `HumanEval` **`94.5%`**, `HumanEval+` **`91.5%`**, `AMC/AIME avg@3` **`73.3%`**, `LiveCodeBench (N=20)` **`71.4%`** (Engram-ON exact `KL(BF16 ‖ Q)` = **`0.04115`**, Top-1 **`94.86%`**).

#### `Qwen4-35B-A3B` (`2× DGX Spark`)

```bash
# Lossless default, DFlash2 k=7
# 1. Master (Rank 0, serves HTTP/SSE on :8888):
TP_RANK=0 TP_MASTER=192.168.100.1:29500 NCCL_SOCKET_IFNAME=enp1s0f0np0 \
  ./recipes/qwen4/dgx-spark-tp2.sh
# 2. Worker (Rank 1):
TP_RANK=1 TP_MASTER=192.168.100.1:29500 NCCL_SOCKET_IFNAME=enp1s0f0np0 \
  ./recipes/qwen4/dgx-spark-tp2.sh

# Opt-in speed tiers (pass the same MODE on both ranks):
#   MODE=draft-nvfp4  -> NVFP4 DFlash2 drafter, lossless target
#   MODE=fast-fp8     -> NVFP4 dense/head/drafter + FP8 KV
MODE=draft-nvfp4 TP_RANK=0 TP_MASTER=192.168.100.1:29500 ./recipes/qwen4/dgx-spark-tp2.sh
```

**Measured (`--fast-fp8`, DFlash2 `k=7`, `sm_121a`):** **`7,781.5 tok/s`** ~30K–35K cold prefill; **`155.0–166.6 tok/s`** Rust decode (`step_ms=17.93 ms/step`), **`226.7–267.3 tok/s`** JSON decode.

#### `Inkling-2-Mini` (`2× DGX Spark`)

```bash
# Lossless default, DFlash2 k=7; or MODE=fast-fp8
TP_RANK=0 TP_MASTER=192.168.100.1:29500 ./recipes/inkling/dgx-spark-tp2.sh
TP_RANK=1 TP_MASTER=192.168.100.1:29500 ./recipes/inkling/dgx-spark-tp2.sh
```

---

## 2. CUDA — NVIDIA RTX PRO 6000 Blackwell (`sm_120a`, AWS `g7e.4xlarge`)

Single-GPU 96 GiB GDDR7 workstation/cloud node for high-concurrency serving.

Build:
```bash
make -j ARCH=sm_120a
```

### `Qwen4-35B-A3B` (`RTX PRO 6000`)

```bash
# 8 slots x 131K ctx; MODE=lossless | draft-nvfp4 | fast-fp8
./recipes/qwen4/rtx-pro-6000.sh
MODE=fast-fp8 MAX_SLOTS=16 ./recipes/qwen4/rtx-pro-6000.sh

# Adaptive-Looped Qwen4 on 32 GB RTX 5090 (CUDA pinned host-mapped PLE):
./recipes/qwen4/rtx-pro-6000.sh --low-mem --loop-sidecar ./Adaptive-Looped-Qwen4-35B-A3B --loop-mode auto
```

### `Inkling-2-Mini` (`RTX PRO 6000`)

```bash
# 16 slots x 139K ctx; MODE=lossless | fast-fp8
./recipes/inkling/rtx-pro-6000.sh
MODE=fast-fp8 MAX_SLOTS=24 ./recipes/inkling/rtx-pro-6000.sh
```

---

## 3. ROCm — AMD Strix Halo (`gfx1151`, ROCm 7.2, 96–128 GB Unified Memory)

Build:
```bash
make -j ROCM=1 ROCM_ARCH=gfx1151
```

### `Qwen4-35B-A3B-FP8` (`Strix Halo`)

```bash
# Lossless FP8_B128 default + DFlash2 (--draft-k 3, 263K ctx); opt-in MODE=fast-fp8
./recipes/qwen4/fp8-strix-halo-rocm.sh
MODE=fast-fp8 ./recipes/qwen4/fp8-strix-halo-rocm.sh
```

| Mode & Exact Flags (`gfx1151`, ROCm 7.2, `--max-seq-len 263000`) | `c=1` Decode | Live `21–22K` Context | Prefill (`1024`-tok) |
|---|---:|---|---:|
| **Lossless `k=0` (no spec)** | **`36.19 tok/s`** | — | **`1,356.5 tok/s`** |
| **Lossless `--dflash2 --draft-k 3`** | **`60.44–76.99 tok/s`** (`mean_a=3.04–3.66`) | **`42.16–44.48 tok/s`** (`1,121 tok/s` 17K prefill) | `1,356.5 tok/s` |
| **Opt-in `--fast-fp8`** *(lossy)* | **`55.00 tok/s`** (`k=0`) / **`69.4–88.9 tok/s`** (`--dflash2`) | — | — |

### `NemoChonk-Nano-95B` (`Strix Halo` — MXFP4 + DFlash2 & EXL3 3.12 bpw)

```bash
# Native MXFP4/BF16 + TensorFold/NemoChonk-Nano-95B-A7B-DFlash2 (--draft-k 3, 263K ctx):
./recipes/nemochonk/nano-strix-halo-rocm.sh
# Opt-in lossy speed tier (--dense-nvfp4):
MODE=dense-nvfp4 ./recipes/nemochonk/nano-strix-halo-rocm.sh

# Native EXL3 3.12 bpw (37.8-40.2 GB VRAM, 33.48 tok/s resident k=0, 32.7s load):
MODEL_DIR=./NemoChonk-Nano-95B-EXL3-3.12bpw ./recipes/nemochonk/nano-strix-halo-rocm.sh
```

| Checkpoint & Mode (`gfx1151`, ROCm 7.2, `temp=0.0`) | Lossless `k=0` | Lossless `--dflash2 --draft-k 3` | Opt-In `--dense-nvfp4 --dflash2 --draft-k 3` |
|---|---:|---:|---:|
| **MXFP4/BF16** (`256 tok`) | `22.29–22.35 tok/s` | **`26.60`** code / **`29.71`** math / **`19.00 tok/s`** prose | **`37.89`** code / **`39.51`** math / **`25.73 tok/s`** prose |
| **EXL3 `3.12 bpw`** (`37.8–40.2 GB` VRAM) | **`33.48 tok/s`** (`+52.5%` vs MXFP4) | — | — |

**EXL3 `3.12 bpw` Wave32 WMMA Prefill & Context Decode (`v0.10.4`, `gfx1151`, ROCm 7.2):** `pp512` **`592.9 tok/s`**, `pp2048` **`690.8 tok/s`**, `pp16k` **`471.5 tok/s`**; decode **`27.4`** / **`21.3`** / **`18.0 tok/s`** (`512` / `2K` / `16K` ctx).

### `NemoChonk-Flash-422B` (`Strix Halo`, Zero-Spill `io_uring` Cold-MoE)

Streams cold experts from NVMe via `io_uring` with zero experts dropped (mathematically identical to resident execution) and automatic hot-pool sizing for 96–128 GB unified memory:

```bash
# Lossless zero-spill Cold-MoE (5.02 tok/s warm c=1, 36s load); opt-in MODE=fast-fp8 (6.06 tok/s):
./recipes/nemochonk/flash-422b-strix-halo-cold-moe.sh
MODE=fast-fp8 ./recipes/nemochonk/flash-422b-strix-halo-cold-moe.sh
```

### `Muse-Glimmer-1.5-30B-NVFP4` (`Strix Halo`)

```bash
# Lossless NVFP4 + wave32 WMMA prefill (622.6 tok/s) + DFlash2 (default --draft-k 3 on ROCm):
./recipes/muse-glimmer/strix-halo-rocm.sh
```

**Measured (`v0.10.4`, `gfx1151`, ROCm 7.2):** **`13.11 tok/s`** lossless `k=0`, **`19.07 tok/s`** lossless `--dflash2 --draft-k 3` (default on ROCm), **`12.9–14.9 tok/s`** at `20K–35K` context (Split-K), **`38.1 tok/s`** (`c=4`), **`622.6 tok/s`** prefill.

---

## 4. ROCm — AMD Instinct MI350X (`ROCM=1`, 288 GiB HBM3E)

Build:
```bash
# ROCm 7.x (native CDNA 4 gfx950):
make -j ROCM=1 ROCM_ARCH=gfx950

# ROCm 6.4.4 compatibility note:
# ROCm 6.4.4 lacks native gfx950 ISA codegen; compile for gfx942 and override at runtime:
#   make -j ROCM=1 ROCM_ARCH=gfx942
#   HSA_OVERRIDE_GFX_VERSION=9.4.2 ./recipes/qwen4/mi350x-rocm.sh
```

### `Qwen4-35B-A3B` (`MI350X`)

```bash
# Lossless default + HIP-Graph DFlash2 k=7; or MODE=fast-fp8
./recipes/qwen4/mi350x-rocm.sh
```

### `Inkling-2-Mini` (`MI350X`)

```bash
# 16 slots default, scales up to MAX_SLOTS=64; or MODE=fast-fp8
./recipes/inkling/mi350x-rocm.sh
```

---

## 5. Metal — Apple M5 Max 128 GB (Metal 4.0)

Build:
```bash
make -j
```

### `Qwen4-35B-A3B` (`M5 Max 128 GB`)

```bash
# 100% resident lossless default; or MODE=fast-fp8
./recipes/qwen4/m5max-128gb.sh
MODE=fast-fp8 ./recipes/qwen4/m5max-128gb.sh

# Adaptive-Looped Qwen4-35B-A3B (lossless NVFP4 only — do not pair with --fast-fp8)
./recipes/qwen4/m5max-128gb.sh --loop-sidecar ./Adaptive-Looped-Qwen4-35B-A3B --loop-mode auto
```

### `Qwen4-35B-A3B-FP8` (`M5 Max 128 GB`)

```bash
# 100% resident lossless FP8_B128 + DFlash2 (--draft-k 5, 263K ctx); opt-in MODE=fast-fp8
./recipes/qwen4/fp8-m5max-128gb.sh
MODE=fast-fp8 ./recipes/qwen4/fp8-m5max-128gb.sh
```

**Measured (`M5 Max 128 GB`, Metal 4.0, `--max-seq-len 263000`):** **`70.8 tok/s`** lossless `k=0`, **`182.0 tok/s`** lossless `--dflash2` (code), **`98.8 tok/s`** opt-in `--fast-fp8` (`c=1` no-spec), **`200+ tok/s`** (`c=4`), **`1,735.8 tok/s`** prefill.

### `NemoChonk-Nano-95B` (`M5 Max 128 GB`)

```bash
# Lossless default + TensorFold/NemoChonk-Nano-95B-A7B-DFlash2 (--draft-k 3, 263K ctx):
./recipes/nemochonk/nano-m5max-128gb.sh
# Opt-in lossy speed tier (--dense-nvfp4):
MODE=dense-nvfp4 ./recipes/nemochonk/nano-m5max-128gb.sh
```

| Mode & Exact Flags (`M5 Max 128 GB`, Metal 4.0, `256 tok`, `temp=0.0`) | Code | Math | Prose |
|---|---:|---:|---:|
| **Lossless `k=0` (no spec)** | `45.7–46.0 tok/s` | `45.7–46.0 tok/s` | `45.7–46.0 tok/s` |
| **Lossless `--dflash2 --draft-k 3`** | **`69.23 tok/s`** | **`71.04 tok/s`** | **`47.71 tok/s`** |
| **Opt-in `--dense-nvfp4 --dflash2 --draft-k 3`** *(lossy)* | **`80.75 tok/s`** | **`89.53 tok/s`** | **`54.23 tok/s`** |

### `NemoChonk-Flash-422B` (`M5 Max 128 GB`, Zero-Spill Cold-MoE)

Streams cold experts from NVMe via `F_NOCACHE` `pread` + `MTLResidencySet` with zero experts dropped and `~11 s` cold load:

```bash
# Lossless zero-spill Cold-MoE (7.91 tok/s warm c=1); opt-in MODE=fast-fp8 (10.59 tok/s, 11.24 tok/s c=2):
./recipes/nemochonk/flash-422b-m5max-cold-moe.sh
MODE=fast-fp8 ./recipes/nemochonk/flash-422b-m5max-cold-moe.sh
```

### `Muse-Glimmer-1.5-30B-NVFP4` (`M5 Max 128 GB`)

```bash
# 100% resident lossless NVFP4 + DFlash2 (default --draft-k 15 on Metal):
./recipes/muse-glimmer/m5max-128gb.sh
```

**Measured (`v0.10.4`, `M5 Max 128 GB`, Metal 4.0):** **`33.1 tok/s`** lossless `k=0` (**`21.7 tok/s`** at `16K` ctx), **`68.4 tok/s`** lossless `--dflash2 --draft-k 3`, **`79.7 tok/s`** lossless `--dflash2 --draft-k 15` (default), **`1,008.7 tok/s`** `pp2048` prefill.

### `Inkling-2-Mini` (`M5 Max 128 GB`)

```bash
# 100% resident lossless default, DFlash2 k=6; or MODE=kv-int4 for 4-bit global KV
./recipes/inkling/m5max-128gb.sh
MODE=kv-int4 ./recipes/inkling/m5max-128gb.sh
```

---

## 6. Metal — Apple M4 Mac mini 16 GB

On 16 GB Macs, raising the Metal wired-memory limit before launching avoids unnecessary eviction:
```bash
sudo sysctl -w iogpu.wired_limit_mb=14336
```

### Option A (Recommended): `Qwen4-35B-A3B-Q3` (`Q3_G32_SYM_FP8`, 3.25 bpw, 131K Context)

Best balance of quality, context length, and speed for 16 GB Apple Silicon Macs: `cos = 0.9850–0.9865` vs NVFP4, **5/5 PASS** on math, coding, and strict XML `<tool_call>` gates (zero dropped tool calls), **131K context (`2.64 GiB` KV)** alongside **5,218 / 10,240 experts (`6.21 GiB`)** hot in the wired Metal LRU pool (or `7,113` experts / `69.5%` at `MAX_SEQ_LEN=16384`), **`~1.2 s`** cold load, **`85.1 tok/s`** Depth-First lossless prefill, and **`14–17+ tok/s`** warm decode with zero swap thrashing:

| Mode on M4 Mac mini 16 GB | Context | Load | 1K Prefill | Decode |
|---|---:|---:|---:|---:|
| **`Qwen4-Q3` Cold-MoE Offloading (default)** | **`131,072`** | **`1.2 s`** | **`85.1 tok/s`** | **`10.1` cold → `14–17+` warm** |
| **`Qwen4-Q3` Cold-MoE Offloading (`16K`)** | `16,384` | **`1.9 s`** | **`84.4 tok/s`** | **`10.1` cold → `14–17+` warm** |
| `Qwen4-Q3` Full GPU Resident (`--no-hybrid`, swap) | `2,048` | `38.9 s` | `9.9 tok/s` | `31.9 tok/s` *(unusable swap stalls)* |
| **`Inkling-2-Mini-Q3` Cold-MoE (`--hybrid --kv-int4`)** | **`131,072`** | fast | **`46.3 tok/s`** | **`18.6 tok/s`** |
| `Inkling-2-Mini-Q3` Full GPU Resident (`--no-hybrid`) | `16,384` | slower | `28.4 tok/s` | `23.2 tok/s` |

```bash
# Download pre-quantized checkpoint OR quantize locally from NVFP4:
hf download cglab-org/Qwen4-35B-A3B-Q3-warpgrid --local-dir ./Qwen4-35B-A3B-Q3
# OR: uv run --with numpy python3 scripts/qwen4/quantize_q3.py --src ./Qwen4-35B-A3B-NVFP4 --dst ./Qwen4-35B-A3B-Q3

# Serve at 131K context (zero swap thrashing; pass MAX_SEQ_LEN=16384 for 7,113 hot experts,
# or MAX_SEQ_LEN=524288 / 1048576 to auto-enable QSA Sparse KV NVMe offload)
./recipes/qwen4/macmini-16gb-q3.sh
```

> **Faster Startup & Initial Context Prefill (`pi`):** On 16 GB Macs where initial prefill scales with system prompt size, launching `pi` with fewer auto-loaded extensions/context files keeps turn-1 TTFT snappy:
> ```bash
> pi -ne --no-mcp --no-skills --no-context-files
> ```
> Adjust the flags depending on which MCP servers, skills, or project context files you actually need for the session.

### Option B: `Qwen4-35B-A3B-Q2` (100% RAM-Resident, `30.3 tok/s`, chat/prose)

Quantizes all 40 routed MoE layers to `Q2_G32_SYM_FP8` (`2.25 bpw`) + dense layers to NVFP4 (`10.43 GiB` total wired). Fastest option on 16 GB Macs (`30.3 tok/s`), though `Q3` above is strongly recommended for strict XML tool calling:

```bash
# Step 1: One-time offline quantization (~2-4 min on Apple Silicon)
uv run --with numpy python3 scripts/qwen4/quantize_q2.py \
  --src ./Qwen4-35B-A3B-NVFP4 \
  --dst ./Qwen4-35B-A3B-Q2

# Step 2: Serve 100% RAM-resident at 16K context
./recipes/qwen4/macmini-16gb-q2.sh

# Or run quantize + serve in one command:
QUANTIZE=1 SRC_MODEL_DIR=./Qwen4-35B-A3B-NVFP4 ./recipes/qwen4/macmini-16gb-q2.sh
```

> **256 GB Mac mini Disk-Saving Tip:** By default, `scripts/qwen4/quantize_q2.py` symlinks the 5 FP8 PLE shards from `--src`. If your SSD is tight, pass `--copy-ple` (or `COPY_PLE=1 QUANTIZE=1 ./recipes/qwen4/macmini-16gb-q2.sh`) and then delete the original `./Qwen4-35B-A3B-NVFP4` directory — keeping only the 5 FP8 PLE shards (`19.07 GiB`) + the `~10 GiB` Q2/dense shards cuts disk usage from `~44 GiB` down to `~29.5 GiB` (**saving ~13.5 GiB**).

### Option C: `Qwen4-35B-A3B` — Native NVFP4 (Auto `nvme_ple=1` + `cold_moe=1`)

Runs the unmodified `RadixArk/Qwen4-35B-A3B-NVFP4` checkpoint at 16K context with automatic NVMe PLE + Cold-MoE tiering inside the 66% RAM wired budget:

```bash
./recipes/qwen4/macmini-16gb-native.sh
```

### Option D: `Inkling-2-Mini-Q3` — 131K Context (`--kv-int4` + `--ssd-cache`)

Fits 131,072 context in `1.56 GiB` KV with persistent NVMe prefix rehydration (`~585–850 ms` for 15K prompt):

```bash
./recipes/inkling/macmini-16gb-q3.sh
```

---

## Coding Agent Client Configuration (`omp` & `pi.dev`)

> **Important `contextWindow` / `maxTokens` / `compaction` Rule:** Always set `contextWindow` to match your server's `--max-seq-len` (e.g., `131072` across all platforms including 16 GB Mac mini Q3 single-slot, or `16384` if you cap `MAX_SEQ_LEN=16384`) and set `maxTokens` strictly smaller than `contextWindow` (e.g., `8192` or `16384`). In `pi.dev`, if using a `<= 32K` `contextWindow`, also add a `compaction.modelOverrides` entry in `~/.pi/agent/settings.json` (e.g. `reserveTokens: 5120`, `keepRecentTokens: 4096`) because `pi.dev`'s default `keepRecentTokens: 20000` disables auto-compaction on `16K` models.

### `omp` (`~/.omp/agent/models.yml`)

```yaml
providers:
  warpgrid:
    baseUrl: http://127.0.0.1:8888/v1
    api: openai-completions
    apiKey: local-dummy-key
    models:
      - id: Qwen4-35B-A3B
        name: Qwen4-35B-A3B (warpgrid)
        reasoning: true
        input: [text]
        contextWindow: 131072   # set to 16384 when serving on 16 GB Mac mini
        maxTokens: 16384        # set to 4096 when contextWindow is 16384
        compat:
          supportsDeveloperRole: false
          supportsReasoningEffort: false
      - id: Inkling-2-Mini
        name: Inkling-2-Mini (warpgrid)
        reasoning: true
        input: [text, image]
        contextWindow: 131072
        maxTokens: 16384
        compat:
          supportsDeveloperRole: false
          supportsReasoningEffort: false
```

### `pi.dev` (`~/.pi/agent/models.json`)

```json
{
  "providers": {
    "warpgrid": {
      "baseUrl": "http://127.0.0.1:8888/v1",
      "api": "openai-completions",
      "apiKey": "local-dummy-key",
      "models": [
        {
          "id": "Qwen4-35B-A3B",
          "name": "Qwen4-35B-A3B (warpgrid)",
          "reasoning": true,
          "input": ["text"],
          "contextWindow": 131072,
          "maxTokens": 16384
        },
        {
          "id": "Inkling-2-Mini",
          "name": "Inkling-2-Mini (warpgrid)",
          "reasoning": true,
          "input": ["text", "image"],
          "contextWindow": 131072,
          "maxTokens": 16384
        }
      ]
    }
  }
}
```
