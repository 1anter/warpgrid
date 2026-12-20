<p align="center">
  <img src="assets/warpgrid-logo.svg" alt="warpgrid" width="680" />
</p>

<h3 align="center">
  Bare-metal C++20/GPU LLM inference engine for unified-memory workstations &amp; local accelerators.
</h3>

<p align="center">
  <strong>Native NVIDIA CUDA · AMD ROCm/HIP · Apple Metal 4 · Mistral 5 NemoChonk (Nano 95B &amp; Flash 422B) · Meta Muse-Glimmer-1.5 + DFlash2 · Native Qwen4-FP8 · DeepSeek-V4.1-Flash TP=2 EXL3 · Adaptive-Looped Qwen4 · Multimodal Vision · GPU-Driven Multi-Node TP=2 RoCE RDMA · 3-Tier VRAM+RAM+NVMe Hybrid MoE · Persistent SSD Prefix Cache · 64-Slot Batched DFlash 2 · 2-Tier Loop Defense · Daemon Lifecycle CLI · 300K Context</strong>
</p>

---

## Why `warpgrid`?

Modern LLM serving frameworks like vLLM are extraordinary pieces of software — engineered for datacenter fleets of H100/B200 GPUs with 3–8 TB/s of HBM bandwidth and hundreds of supported model architectures.

**Unified-memory workstations and local GPUs play by completely different physics:**

1. **Memory bandwidth is the entire game.** Machines like NVIDIA DGX Spark (GB10, `222 GB/s` LPDDR5X, `121 GiB` unified RAM) and Apple Silicon workstations pair huge unified memory pools with modest bandwidth compared to datacenter HBM. Every redundant DRAM read, extra kernel launch, or unquantized BF16 weight matrix directly caps `tok/s`.
2. **Novel architectures outrun generic frameworks.** Next-generation models like Thinking Machines' `Inkling-2-Mini` — with 4× looped transformer layers, Attention Residuals (`AttnRes`), dynamic short-convolutions (`sconv`), 128-expert NVFP4 MoE, and `DSpark` Markov speculative drafting — pay a steep tax in Python dispatch and generic fallback kernels.
3. **Single-binary simplicity.** Sometimes you don't want a 15 GB container, a 60-second Python boot, or a dependency tree of 200 packages just to serve a team of 8 developers from a single workstation.

**`warpgrid`** is a 100% from-scratch standalone **C++20/GPU** inference engine with native **NVIDIA CUDA (`sm_86`/`sm_89`/`sm_120a`/`sm_121a`)**, **AMD ROCm/HIP (`gfx950` CDNA 4 + portable `gfx1151` RDNA 3.5)**, and **Apple Silicon Metal 4** backends sharing a single portable C++20 host/HTTP/tokenizer/scheduler stack — engineered from first principles around GPU memory hierarchies, where every **warp** / **wavefront** / **SIMDgroup** and every GPU **grid** launch is hand-tuned to push close to the hardware bandwidth ceiling.

---

## Recent Highlights

> Always see **[GitHub Releases (latest)](https://github.com/cglab-public/warpgrid/releases/latest)** for the newest prebuilt binaries and release notes.

### `v0.10.3`: Shared `src/dflash2/`, Flash-422B DFlash2, Zero-Stutter 393K DeepSeek, `51×–300×` Metal TTFT &amp; ROCm `c=8` Batched Decode
- **Shared `src/dflash2/` Engine &amp; [`cglab-org/NemoChonk-Flash-422B-A24B-Preview-DFlash2`](https://huggingface.co/cglab-org/NemoChonk-Flash-422B-A24B-Preview-DFlash2) (`#207`, `#214`):**
  - Unified `src/dflash2/` across CUDA, ROCm, and Metal (`-4,181` lines removed), fixed `TP=2` local-NVMe sync deadlock, removed spurious RMSNorm on raw `block_readout` taps across all 3 backends, and bumped `kCacheMagic` to `NCHKRC04`.
  - Released `cglab-org/NemoChonk-Flash-422B-A24B-Preview-DFlash2` (`2.703B` 5L BF16, `5.405 GB`, 40K on-policy corpus, `val/unary_loss=0.824`, `val/eal=3.390`), verified on `2× DGX Spark TP=2` (`NemoChonk-Flash-422B-EXL3-3.0bpw`, `155 GiB` resident, `--max-seq-len 263000`): **TEB `--short` (15 scenarios, `temp=1.0`) `15/15 (100.0%)`**, exact `2039/2039` char-for-char greedy equivalence on Code, live multi-turn tool-calling (`321` spec steps, `0` errors).
  - Honest `2× DGX Spark TP=2` `c=1` median (Code/Math/Prose/QA): lossless `k=0` `23.44` (`t=0.0`) / `22.75 tok/s` (`t=1.0`); TP=2-sharded `MTP k=3` **`33.28`** (`38.50` Code) / **`27.62 tok/s`** (`t=1.0`); `--dflash2 --draft-k 7` `22.66` (`24.85` Math) / `18.88 tok/s` (`t=1.0`) — on Spark's `273 GB/s` LPDDR5X, the unsharded `5.405 GB` BF16 drafter on Rank 0 costs `~25–35 ms/step`, so `MTP k=3` leads on Spark today while `--draft-nvfp4` + TP=2 drafter sharding is next (higher-bandwidth datacenter GPUs already avoid that floor).
- **DeepSeek-V4.1-Flash `393K` Stutter Elimination, Sampled `top_k` &amp; Short/Medium EXL3 Prefill (`#212`, `#213`):**
  - HTTP/SSE `TCP_NODELAY`, lock-free SSD cache counts + out-of-lock unlinks, 16 MiB pinned staging + coalesced block runs, in-place DSpark resume, incremental `NgramSuffixDrafter`, exact bounded per-shard Top-`K` (`1 <= top_k <= 64`, 0% D2H fallback), `WARPGRID_DRAFT_Q4` on sampled draft, and 3 EXL3 prefill dead-zone fixes.
  - Verified on `2× DGX Spark TP=2` (`DeepSeek-V4.1-Flash-1214-REAP256-7dom-EXL3-3.07bpw`, `--max-seq-len 393216`, `--draft-k 5`, `--ssd-cache`): **393K cold prefill `3,787 tok/s`** (`4,080` at 133K), cached TTFT **`688.3 ms`** (`99.99%` hit), **`44.70 tok/s` sampled (`t=1.0, k=20`)** / `45.55` greedy, SSE gap **`p50/p95/p99/max = 0.02 / 52.42 / 57.81 / 68.20 ms`**, 393K SSD spill (`753.6 MiB`) in **`180.7 ms` (`4.17 GB/s`)**; `~pp128` `489.6 / 535.2` (`c=1/c=2`), `~pp512` `1,078.5 / 1,255.9`, `~pp2048` `1,724.0 / 1,833.3 tok/s`; short-ctx sampled Code **`74.49`**, Math **`61.05`**, Reasoning **`60.94 tok/s`** (`0` overflow fallbacks).
- **Metal 4.0 Prefix Cache, Multi-Slot Batching &amp; ROCm `gfx1151` `c>1` Batched Decode (`#208`, `#209`, `#210`, `#211`):**
  - **Apple M5 Max (Metal 4.0, `#209`):** NemoChonk-Nano cross-slot `RadixPrefixCache` boundary snapshots + register-tiled small-batch grouped MXFP4 MoE cut 5,335-tok coding TTFT `10.1–28.4s →` **`90–406 ms` (`51×–300×`)** and lift `c=4` `~50 →` **`115.6 tok/s` (`2.3×`)** with `spec=df2` preserved.
  - **Multi-Slot Scheduler Fix (`#210`):** Fixed `c>=2` serialized speculative decode (`effective_batch_draft_k` requires `batch_size == 1`, lifting Muse-Glimmer `c=4` `~20 →` **`56 tok/s`**) + `/status` `dflash2_active` fix.
  - **AMD Strix Halo (`gfx1151`, ROCm 7.2, `#211`):** Wave32 RPB batched `T=1..8` + compact active-expert grouped MXFP4 MoE (`244–264 GB/s`): lossless `c=4` **`63.97`**, `c=8` **`88.51 tok/s`**; opt-in `--fast-fp8` `c=1` `35.61`, `c=4` **`83.19`**, `c=8` **`109.54 tok/s`**; DFlash2 **`+8.6–13.5%`**.
  - **12 New `v0.10.x` Launch Recipes (`#208`):** `recipes/nemochonk/`, `recipes/muse-glimmer/`, `recipes/qwen4/fp8-*` + updated [RECIPES.md](RECIPES.md) (`temp=1.0`, `263K` ctx, `DRAFT_K=0` no-spec toggle).
- See **[BENCHMARKS.md](BENCHMARKS.md#v0103-highlights)** and **[bench/README.md](bench/README.md)** for full tables, exact CLI flags, and measurement methodology.

### `v0.10.2`: CUDA Half-Bit EXL3 &amp; `3.49×` `650K–1M` CSA2 Indexer, `4.37×` Muse-Glimmer `sm_121a` NVFP4 TC Prefill &amp; NemoChonk EXL3 on Metal 4.0 / ROCm
- **Full CUDA Half-Bit EXL3 (`1.5–8.0 bpw`), Worker Exception Safety &amp; `3.49×` Faster `650K–1M` DeepSeek CSA2 Indexer (`#203`):**
  - Full `bits_x2` (`3..16`, `1.5–8.0 bpw`, incl. `shape[2]=40 → 2.5 bpw`) across all CUDA EXL3 kernels &amp; DeepSeek / NemoChonk / Ergo loaders (with automatic rank-cache invalidation), plus `ink::run_parallel_workers` exception propagation across expert-loading threads.
  - DeepSeek CSA2 indexer decode (`sm_121a` microbenchmark, `--max-seq-len 1048576`, 27 layers, `cp.async` double-buffered scoring + CUDA-graph-safe multi-CTA radix-12 top-k): `32K` `1.56 → 1.28 ms` (`1.21×`), `262K` `7.79 → 6.44 ms` (`1.21×`), **`650K` `23.22 → 6.75 ms` (`3.44×`, `175.6 GB/s`)**, **`1M` `39.43 → 11.29 ms` (`3.49×`, `167.9 GB/s`)**.
- **Muse-Glimmer-1.5-30B-NVFP4 Blackwell `sm_121a` Native `cublasLt` NVFP4 TC Prefill (`3.0–4.4×`) &amp; DFlash2 Verify CUDA Graphs (`#204`, DGX Spark, CUDA 13.5):**
  - Prefill (`chunk=2048`): `512` tok `638.2 →` **`2,513.2 tok/s`** (`3.94×`), `1,024` tok `926.8 →` **`4,051.9 tok/s`** (`4.37×`), `2,048` tok `1,122.0 →` **`3,706.3 tok/s`** (`3.30×`), `4,096` tok `1,111.0 →` **`3,342.4 tok/s`** (`3.01×`).
  - Lossless `k=0` decode: `14.8 tok/s` (zero regression); lossless `--dflash2 --draft-k 3` (verify CUDA graphs `L=2..16`): `temp=0.0` math **`32.66–33.55 tok/s`** (`+13.8–16.9%`), code `24.29–24.43 tok/s`; `temp=1.0` math **`26.85–27.03 tok/s`** (`+17.2%`), code `23.01–24.55 tok/s`.
  - Live multi-turn agentic session (configured `--max-seq-len 263000`, `16.5K–20.5K` active ctx, `temp=1.0`): **`2,534 tok/s`** 16.5K cold prefill (`6.5s`), **`168.5 ms`** cached TTFT at 19.3K, `spec=df2` active cold &amp; cached (`15.7–21.7 tok/s`, `mean_a=2.02–2.38`), `0` ATEM XML leaks; **`97/100` TEB** (`--short`, `14/15` PASS, `29/30` pts, no observed degradation).
- **Native EXL3 (`1.5–8.0 bpw`) for NemoChonk on Metal 4.0 &amp; ROCm `gfx1151` (`#205`):** *(Resident + 6-span Cold-MoE NVMe streaming with zero experts dropped, HF + Mistral naming, MTP sidecar &amp; DFlash2 `lm_head` slicing on `NemoChonk-Nano-95B-EXL3-3.12bpw`.)*
  - **AMD Strix Halo (`gfx1151`, ROCm 7.2.4):** Resident `k=0` **`33.48 tok/s`** (**`+52.5%`** vs `21.95 tok/s` MXFP4/BF16) in `37.8–40.2 GB` VRAM (`55.8 GB` free at configured `263K` ctx) and `32.7s` load (vs `102.5s`); Cold-MoE 50% `io_uring`: `21.48 tok/s` (`88.5%` hit).
  - **Apple M5 Max (Metal 4.0):** `4.05s` load (`36.9 GB`), `14.40 tok/s` resident `k=0`, `18.20 tok/s` `--dflash2 --draft-k 5` (`mean_a=1.42`), `12.89 tok/s` Cold-MoE 50% (`89.3%` hit).
- See **[BENCHMARKS.md](BENCHMARKS.md#v0102-highlights)** and **[bench/README.md](bench/README.md)** for full tables, exact CLI flags, and measurement methodology.

### `v0.10.1`: Resident `NemoChonk-Flash-422B` EXL3 (`3.0 bpw`, `4.3×–8.7×`) &amp; Native `NemoChonk` DFlash2 Across Metal 4.0, CUDA, and ROCm
- **Native EXL3 (`mul1`, integer bpw) CUDA `sm_121a` (`TP=1` &amp; `TP=2`), Dual-Rail RDMA BF16 AllReduce, Grouped FP8 MoE Prefill &amp; External MTP Sidecar (`#198`):**
  - Serves `NemoChonk-Flash-422B-A24B-Preview-EXL3-3.0bpw` (`155 GiB`) **100% resident across `2× NVIDIA DGX Spark TP=2` (`0%` Cold-MoE spill)** with `--max-seq-len 263000 --max-slots 4`:
    - **Lossless `k=0` no-spec (`c=1`, 128 tok, `temp=0.0`):** **`25.40 tok/s`** (**`4.3×`** vs `5.92 tok/s` MXFP4 Cold-MoE); batched **`42.78 tok/s`** (`c=2`) / **`69.97 tok/s`** (`c=4`).
    - **Lossless + MTP sidecar (`--dflash2 <MTP-sidecar> --draft-k 3`, `c=1`, 192 tok, `temp=0.0`):** **`34.12`** prose (`mean_a=2.49`), **`34.17`** code (`mean_a=2.53`), **`44.78 tok/s`** QA (`mean_a=3.31`, **`7.6×`** vs MXFP4 Cold-MoE).
    - **Prefill (`k=0`, unique prompts):** `939.9` (`519` tok) / `1,293.4` (`1,025` tok) / **`1,505.4 tok/s`** (`2,045` tok, **`8.7×`** vs `172.9 tok/s` MXFP4 Cold-MoE) / `1,320.0 tok/s` (`4,085` tok).
    - **Live multi-turn agentic session** (configured `--max-seq-len 263000`, measured at `16.7K–20.2K` active context): `922.5 tok/s` 16.7K cold prefill (`k=0`); **`29.9–30.3 tok/s`** sustained `MTP k=3` decode at `19–20K` active context (`mean_a=3.13–3.17`, `3.04s` cached TTFT).
    - **Quality (smoke &amp; tool-calling checks, no observed degradation on tested cases):** **`100/100` TEB** (`--short`, `15/15` PASS, `30/30` pts, `299.8s`); `gbench` smoke (`--eval-limit 20`): **`IFEVAL 20/20 (100%)`**, **`CRUXEVAL 19/20 (95%)`**, tool-calling `5/5 (100%)` under `MTP k=3`.
- **Native `TensorFold/NemoChonk-Nano-95B-A7B-DFlash2` (`1.84 GB`, 5L BF16 `DFlash2DraftModel`) Across All 3 Backends (`#199`, `#201`):** *(Dimension-generic for both Nano-95B &amp; Flash-422B `TP=1`/`TP=2`; `256 tok`, `temp=0.0` unless noted.)*
  - **Apple M5 Max (Metal 4.0):** Lossless `k=0` `45.7–46.0 tok/s` → lossless `--dflash2 --draft-k 3` **`69.23` code / `71.04` math / `47.71` prose** (`mean_a=1.53–2.31`; CLI 64-tok `81.28 tok/s`); opt-in lossy `--dense-nvfp4 --dflash2 --draft-k 3` **`80.75` code / `89.53` math / `54.23` prose** (CLI `98.11 tok/s`). Live session (configured `263K`, `16.8–20.3K` active): `1,049 tok/s` 16.8K cold prefill, `39.73 tok/s` cached 19.3K (`mean_a=2.22`).
  - **NVIDIA DGX Spark (CUDA `sm_121a`):** Lossless `k=0` `24.04–24.11 tok/s` → lossless `--dflash2 --draft-k 3` **`33.59` code (`+39.7%`) / `35.71` math (`+48.4%`) / `22.17` prose** (`mean_a=1.41–2.41`); opt-in lossy `--dense-nvfp4 --dflash2 --draft-k 3` **`45.98` code / `49.61` math / `32.17` prose**; stochastic (`temp=1.0, min_p=0.005`) `28.86 tok/s` (`mean_a=2.06`).
  - **AMD Strix Halo (ROCm `gfx1151`):** Lossless `k=0` `22.29–22.35 tok/s` → lossless `--dflash2 --draft-k 3` **`26.60` code / `29.71` math / `19.00` prose** (`mean_a=1.50–2.43`; CLI `--draft-k 5` `32.47 tok/s`); opt-in lossy `--dense-nvfp4 --dflash2 --draft-k 3` **`37.89` code / `39.51` math / `25.73` prose**.
- See **[BENCHMARKS.md](BENCHMARKS.md#v0101-highlights)** and **[bench/README.md](bench/README.md)** for full tables, exact CLI flags, and measurement methodology.

### `v0.10.0`: Mistral 5 NemoChonk (Nano 95B &amp; Flash 422B), Meta Muse-Glimmer-1.5 + DFlash2 &amp; Native Qwen4-FP8 Across CUDA, ROCm, and Metal 4.0
- **Mistral 5 `NemoChonk-Nano-95B-A7B-Preview` (`#175` CUDA, `#182` ROCm, `#188` Metal 4.0):**
  - **NVIDIA DGX Spark (`sm_121a`, `TP=1` / `TP=2`):** lossless no-spec `23.3 tok/s` (`k=0`) / `31.1 tok/s` (`MTP k=3`); opt-in `--fast-fp8` `37.3 / 51.3 tok/s` `TP=1` (`75.3` prose / `93.0 tok/s` code-edit `TP=2`, `125.4–137.5 tok/s` `c=4`), `>1,000 tok/s` prefill, **`97/100` TEB**, `100%` CRUXEVAL.
  - **AMD Strix Halo (`gfx1151`, ROCm 7.2):** lossless no-spec `22.6 tok/s` (`k=0`) / `26.9 tok/s` (`MTP k=3`); opt-in `--fast-fp8` `32.7 / 36.8–43.7 tok/s`, `59.8 / 74.3 tok/s` `c=4`, **`1,025 tok/s` prefill**, **`97/100` TEB**.
  - **Apple M5 Max (`128 GB`, Metal 4.0):** lossless no-spec `46.9 tok/s` (`k=0`) / `67.1 tok/s` (`MTP k=3`); opt-in `--fast-fp8` `69.1 / 95.2 tok/s`, `119.6 / 131.7 tok/s` `c=4`, **`1,365 tok/s` prefill**, **`97/100` TEB** (`194.3s`).
- **Mistral 5 `NemoChonk-Flash-422B-A24B-Preview` (`287 GB` + Cold-MoE, `--max-seq-len 263000`; `#187` CUDA `TP=2`, `#190` ROCm, `#191` Metal 4.0):** *(Cold-MoE streams cold experts from NVMe on demand with zero experts dropped — mathematically identical to resident execution; `--fast-fp8` is an opt-in lossy speed tier.)*
  - **2× NVIDIA DGX Spark (`TP=2`, Dual-Rail RDMA + Cold-MoE):** lossless warm `5.92 tok/s` / opt-in `--fast-fp8` warm **`10.83 tok/s`**, `10.23 tok/s` `c=2`, `172.9 tok/s` prefill, **`100/100` TEB**, **`100%` IFEVAL &amp; CRUXEVAL**.
  - **Apple M5 Max (`128 GB`, Metal 4.0, zero-spill `F_NOCACHE` `pread` + `MTLResidencySet`, `11s` load):** lossless warm `7.91 tok/s` / opt-in `--fast-fp8` warm **`10.59 tok/s`**, `11.24 tok/s` `c=2`, **`100/100` TEB**.
  - **AMD Strix Halo (`96 GB`, ROCm `gfx1151`, zero-spill `io_uring` Cold-MoE, `36s` load):** lossless warm `5.02 tok/s` / opt-in `--fast-fp8` warm **`6.06 tok/s`**, `6.09 tok/s` `c=2`, **`100/100` TEB**.
- **Meta `Muse-Glimmer-1.5-30B-NVFP4` + Native `--dflash2` (`Muse-Glimmer-1.5-30B-NVFP4-assistant`) &amp; ATEM XML Tool Calling (`#176`, `#181`, `#193`, `#194`):** *(Includes prefix-cached `--dflash2` retention `+67–81%`, sampled `temp=1.0` DFlash2 acceptance fix `2.65×–2.86×`, and `/status` UTF-8 tail safety `trim_utf8_tail`.)*
  - **Apple M5 Max (`128 GB`, Metal 4.0):** lossless no-spec `32.8 tok/s` (`92%` blit peak); lossless `--dflash2` **`82.0` (code) / `95.9` (math) / `141.1 tok/s` (QA)**; `50.2–56+ tok/s` `c=4`; **`1,011.2 tok/s` wall / `1,077.8 tok/s` GPU prefill** (`90%` BF16 ceiling, `#193`); **`97/100` TEB**, **`100%` IFEVAL &amp; CRUXEVAL**.
  - **NVIDIA DGX Spark (`sm_121a`, CUDA):** lossless no-spec `14.7 tok/s` (`93.7%` empirical BW); lossless `--dflash2` **`32.90 tok/s` (`temp=0.0`) / `25.07 tok/s` (`temp=1.0`, `2.86×` fix)**; `51.5 tok/s` `c=4`; **`1,110.4 tok/s` prefill**.
  - **AMD Strix Halo (`gfx1151`, ROCm 7.2):** lossless no-spec `13.1 tok/s` (`80.7%` BW); lossless `--dflash2` **`25.9–26.2 tok/s` (`temp=0.0`) / `20.22 tok/s` (`temp=1.0`, `2.65×` fix)**; `38.1 tok/s` `c=4`; **`622.6 tok/s` wave32 WMMA prefill** (`~90%` ceiling); **`97/100` TEB**.
- **Native `Qwen/Qwen4-35B-A3B-FP8` (`FP8_B128` block-FP8, `56–57 GiB`, 100% resident on 96–128 GB; `#183`, `#186`, `#189`, `#195`, `#196`):**
  - **Apple M5 Max (`128 GB`, Metal 4.0):** lossless no-spec `70.8 tok/s` `c=1`; lossless `--dflash2` **`182.0 tok/s` code**; opt-in `--fast-fp8` `98.8 tok/s` `c=1`; `200+ tok/s` `c=4`; **`1,735.8 tok/s` prefill**; **`97/100` TEB**, **`100%` IFEVAL &amp; CRUXEVAL**.
  - **NVIDIA DGX Spark (`sm_121a`, CUDA, `#195`):** lossless no-spec `c=1` **`39.59–40.05 tok/s`** (`96%` of `235 GB/s` empirical BW ceiling), lossless `c=2` **`65.12 tok/s`**, lossless `c=4` **`100.94 tok/s`**; lossless `--dflash2` **`72.73 tok/s`** (`256`-tok code/tests, `mean_a=2.75`) / **`104.54 tok/s`** (`256`-tok math); opt-in `--fast-fp8` `c=1` **`83.39 tok/s`** (`85.96 tok/s` `--dflash2`, `159.06 tok/s` `c=4`); `1024`-tok bench prefill **`2,458.2 tok/s`** lossless / **`2,556.0 tok/s`** `--fast-fp8`; live `263K` ctx agentic dogfooding **`64–69 tok/s`** sustained at `21K` ctx (`3,706 tok/s` 17K prefill); **`100/100` TEB**, **`100%` IFEVAL &amp; CRUXEVAL**.
  - **AMD Strix Halo (`gfx1151`, ROCm 7.2, `#196`):** lossless no-spec `c=1` (`--max-seq-len 263000 --bench --bench-prefill 512 --bench-tokens 128 --max-slots 1`) **`36.19 tok/s`** (**`+60.5%`**, `84.5%` physical BW ceiling); lossless `--dflash2 --draft-k 3` (`temp=0.0`) **`60.44–76.99 tok/s`** (`mean_a=3.04–3.66`); opt-in `--fast-fp8` `c=1` no-spec **`55.00 tok/s`** (`+22.8%`; `69.4–88.9 tok/s` `--dflash2`, `102.1 tok/s` w/ `--kv-dtype fp8` + N-gram); `1024`-tok bench prefill **`1,356.5 tok/s`**; live `263K` ctx agentic dogfooding **`42.16–44.48 tok/s`** sustained at `21–22K` ctx (`1,121 tok/s` 17K prefill); **`97/100` TEB**.
- See **[BENCHMARKS.md](BENCHMARKS.md#v0100-highlights)** for the full `v0.10.0` cross-backend benchmark tables and flag disclosures.

### `v0.9.0`: `4,146 tok/s` Lossless DeepSeek-V4.1 Prefill, `94/100` TEB Hardmode &amp; Native Gemma 4 MoE
- **Mathematically Exact Decoder Suffix Prefill + FP8 EXL3 GEMMs (`3.06×–3.37×` faster lossless prefill):** Because DeepSeek-V4.1 writes global compressed KV &amp; CSA2 indexer state only in Layers `0–20` (`kv_source_layer_ids = [2, 8, 14, 20]`) while Layers `20–39` use `128`-token local SWA, early chunks run Layers `0–19` + Layer `20` compressor and the final `4,096`-token suffix covers the exact `128 + 20 × 127 = 2,668`-token causal dependency cone across all 40 layers — **mathematically lossless (`EXACT_PARITY: True`), `0 B` extra RAM**, reaching **`4,029 / 4,097 / 4,146 / 4,062 tok/s`** server (**`3,701 / 3,867 / 3,885 / 3,890 tok/s`** E2E) across **`64K / 114K / 128K / 229K`**, `1.136 s` warm `114K` delta-TTFT, and `467.7 ms` `64K` RoCE-broadcast SSD restore on 2× DGX Spark.
- **Verified Agentic Quality (`94 / 100` Tool-Eval-Bench `3.3.1` Hardmode):** **`205 / 218` (`94.04%`)**, `100 PASS / 5 PARTIAL / 4 FAIL`, `12/16` categories at `100%`, **`96%` (`77/80`, `0` fails) on Category P Hard Mode**, `Safety Gate PASSED` (`0` warnings) — **`+2 pts` vs `v0.8.8`**. See **[BENCHMARKS.md](BENCHMARKS.md#v090-highlights)** for the full 16-category breakdown and formal proof.
- **Native `Gemma-4-26B-A4B` Sparse MoE, `Gemma-4-E4B` &amp; Single-CB Resident Vulkan:** `97/100` TEB (`Q2_K`), `95/100` TEB (`QAT q4_0`), `131K` SWA Q4 KV in `1.13 GiB`, `5.29 tok/s` (`7.35×`, `76%` bandwidth ceiling) on mobile Vulkan, plus Apple Metal Q3 MoE `T=1`/batched `B>1` and AMD ROCm `gfx1100` prefill/HiCache improvements.

### Production Hardening, Async SSD Spill &amp; Contributor Tooling
- **Unattended Server Reliability &amp; HTTP-Edge Security:** Bounded concurrent connections (`503 server_overloaded`), tracked/joined client threads, fail-closed worker exception boundaries, bounded HTTP header (`64 KiB` / `431`) &amp; body (`64 MiB` / `413`) caps, portable `SO_RCVTIMEO`/`SO_SNDTIMEO`, strict RFC 7230 framing &amp; `Content-Length` validation, JSON depth cap (`128`), and OpenAI `stop` sequences.
- **Non-Blocking Async DeepSeek SSD Spill &amp; `--rank-cache`:** Background bounded writer thread cuts multi-turn NVMe spill TTFT blocking from `2–7 s` to `~11–29 ms` (with RAM read-your-writes &amp; dedup), plus fingerprinted per-rank WGRC weight caching for faster TP=2 restarts.
- **Standardized PR Benchmarks &amp; 8-Job CI:** `make bench-pr` (`PROFILE=quick|full` quality + throughput A/B harness), `make asan`, `make coverage`, and CI across Linux, macOS Apple Silicon, Windows MSYS2/MinGW, and Linux ROCm/HIP (`gfx950` + `gfx1100`).

### `DeepSeek-V4.1-Flash` (`EXL3 2.9 bpw` &amp; GGUF) on 2× NVIDIA DGX Spark (`TP=2`, `sm_121a`)

Native TP=2 CUDA serving with custom EXL3 trellis GEMM/GEMV, 2-stage multi-CTA CSA2 long-context indexer (`13.6×–33.4×` faster across `8K–300K`), GPU-chained ragged batch DSpark verify (`B=2..8`), `4–8 × 300K` KV Ring Buffer, `--ssd-cache` persistent NVMe prefix spill, Dual-Rail 400GbE Direct RoCE RDMA, DSML tool calling, and `/dashboard` parity. Recipe: [`recipes/deepseek/dgx-spark-tp2.sh`](recipes/deepseek/dgx-spark-tp2.sh).

**Controlled localhost medians (`R620 / CUDA 13.5`, `--draft-k 5 --router-top-p 0.85 --router-min-k 3`):**
- `c=1 prose`: **`72.97 tok/s`** · `c=1 code`: **`88.55 tok/s`** · `c=2`: **`106.21 tok/s`** · `c=4`: **`162.64 tok/s`** · `c=8`: **`203.05 tok/s`** (peak `208.66 tok/s`) · `prefill_4k`: **`2,190.5 tok/s`**

**Real-world multi-developer dogfood (`1 / 2 / 4 / 6 / 8` devs, `~75K–90K` ctx, `Exp(20s)` think, `--max-slots 8 --max-seq-len 300000 --ssd-cache-gb 64`, `0` errors across `251` turns, `99.6–99.7%` cache hit):**
| Concurrent Devs | Turn Latency p50 | TTFT p50 | Peak Decode | Turns / 5 min | Head RAM Avail |
|---:|---:|---:|---:|---:|---:|
| `1` | **`2.13s`** | **`0.80s`** | `85.7 tok/s` | `14` | `5.0 GiB` |
| `2` | **`2.59s`** | **`0.88s`** | `75.3 tok/s` | `24` | `5.0 GiB` |
| `4` | **`3.21s`** | **`0.88s`** | `97.5 tok/s` | `48` | `4.8 GiB` |
| `6` | **`4.21s`** | **`1.45s`** | `86.4 tok/s` | `72` | `4.6 GiB` |
| `8` | **`6.01s`** | **`1.71s`** | `75.6 tok/s` | `93` | `4.6 GiB` |

### Adaptive-Looped `Qwen4-35B-A3B` (`--loop-sidecar`, Metal 4 &amp; CUDA)

Load the Apache-2.0 `rapid-mlx/Adaptive-Looped-Qwen4-35B-A3B` sidecar (`23.9 MB`, `1.00×` KV/GDN cache footprint) via `--loop-sidecar <path> --loop-mode auto|t1|t2|t3`, with automatic CUDA pinned host-mapped PLE fallback on `< 46 GiB` GPUs (e.g., 32 GB RTX 5090). Measured quality gains on `google-deepmind/gbench` (`RTX 5090`, lossless NVFP4 `t1` → `auto`): **LiveCodeBench `+12.50 pp`** (`52.5% → 65.0%`), **IFEval `+10.00 pp`** (`74.0% → 84.0%`), **SEAL-Tools `+5.66 pp`** (`68.7% → 74.3%`). See [GitHub Releases](https://github.com/cglab-public/warpgrid/releases/latest) for full details.

---

## Reference Benchmarks — `Qwen4-35B-A3B` Across 6 Platforms (`v0.7.5+`)

> See **[BENCHMARKS.md](BENCHMARKS.md)** for full like-for-like concurrency ladders (`c=1/8/32/64`, lossless & `--fast-fp8`, no-spec & `DFlash 2 k=7`), exact methodology, Apple M5 Max Metal 4 concurrent hill-climb results (**6.0×** Qwen4 / **+33%** Inkling at `c=64`), and **AMD Ryzen AI Max+ 395 (`gfx1151` Strix Halo)** live ROCm 7.2 results.

Measured end-to-end on **`warpgrid v0.7.5+`** serving `RadixArk/Qwen4-35B-A3B-NVFP4` + `RadixArk/Qwen4-35B-A3B-Dflash2` (and `Q3_G32_SYM_FP8` on 16 GB Apple Silicon) across all 6 supported platforms from a single C++20 codebase — **lossless by default**, official Qwen4 sampling defaults (`temp=1.0, top_p=0.95, top_k=20, min_p=0.0, DRY=0.0`), with opt-in `--fast-fp8` / `--draft-nvfp4`:

| Platform | Backend / Build | Decode | Batched / Prefill | Highlights & Recipe |
|---|---|---:|---:|---|
| **AMD Instinct MI350X (288 GB)** | ROCm / HIP `gfx950` | **230.4 tok/s** lossless `c=1`<br>**251.3 tok/s** `--fast-fp8` `c=1` | **3,089.7 tok/s** SSE `c=64` lossless (**4,554.6** pure dec)<br>**7,214.0 / 7,863.6** steady-state GPU `c=64` | CDNA 4 MFMA16 grouped MoE, GQA-8 sparse attn, HIP-Graph DFlash 2 · [`recipes/qwen4/mi350x-rocm.sh`](recipes/qwen4/mi350x-rocm.sh) |
| **NVIDIA RTX PRO 6000 Blackwell (96 GB)** | CUDA `sm_120a` | **189.5 tok/s** lossless `c=1`<br>**278.1 tok/s** `--fast-fp8` `c=1`<br>**302.3 tok/s** DF2 `k=7` `--fast-fp8` | **1,806.1 tok/s** SSE `c=64` lossless (**2,144.6** pure dec)<br>**2,076.9 tok/s** SSE `c=64` `--fast-fp8` (**2,505.8** pure dec) | Wave-2 `sm_120a` kernels, batched QSA sparse attn, CUDA-Graph verify (`B=2..64`), stochastic DFlash 2 · [`recipes/qwen4/rtx-pro-6000.sh`](recipes/qwen4/rtx-pro-6000.sh) |
| **1× NVIDIA DGX Spark (`TP=1`, 128 GB)** | CUDA `sm_121a` | **96.9 tok/s** Rust / **123.8 tok/s** JSON (`--fast-fp8`, DF2 `k=7`)<br>**94.4 tok/s** CLI `--fast-fp8` (`40.6` lossless) | **346.6 / 529.7** SSE/pure `c=64` lossless (**409.6 / 638.7** `--fast-fp8`)<br>**6,300.1 tok/s** (15.3K cold prefill) | W4A4 small-M TC, Split-K HC TC, L2-cached MoE, `chunk=4096/8192` · [`recipes/qwen4/dgx-spark.sh`](recipes/qwen4/dgx-spark.sh) |
| **2× NVIDIA DGX Spark (`TP=2`, 256 GB)** | CUDA `sm_121a` | **155.0–166.6 tok/s** Rust (`17.9 ms/step`)<br>**226.7–267.3 tok/s** JSON (`--fast-fp8`, DF2 `k=7`) | **497.6 / 808.5** SSE/pure `c=64` lossless (**572.0 / 961.9** `--fast-fp8`)<br>**7,781.5 tok/s** (30K–35K cold prefill) | Multi-block fused Direct RoCE RDMA `TP=2`, W4A4 small-M TC, Split-K HC TC, L2-cached MoE · [`recipes/qwen4/dgx-spark-tp2.sh`](recipes/qwen4/dgx-spark-tp2.sh) |
| **Apple M5 Max (128 GB)** | Apple Metal 4 | **78.7 tok/s** lossless / **106.2 tok/s** `--fast-fp8` `c=1`<br>**123.4 tok/s** DF2 `k=7` `--fast-fp8` | **241.0 / 403.9** SSE/pure `c=64` lossless (**6.0×**)<br>**276.9 / 432.5** SSE/pure `c=64` `--fast-fp8` (**4.9×**) | Single-CB batched decode, concurrent GDN + Full Attn, `dedup` MoE (`T<=64`), `--ssd-cache` · [`recipes/qwen4/m5max-128gb.sh`](recipes/qwen4/m5max-128gb.sh) |
| **AMD Ryzen AI Max+ 395 (128 GB / 96 GB VRAM)** | ROCm / HIP `gfx1151` | **73.0 / 76.1 tok/s** code `c=1` (`--fast-fp8`, DF2 `k=3` + N-gram, `BF16` / `--kv-dtype fp8`)<br>**64.7–65.5 tok/s** sampled `temp=1.0` · **100.5 tok/s** QA | **84.2 tok/s** SSE `c=4` · **1,317 tok/s** 37K prefill<br>**65.1 tok/s** at 37K ctx (**262K** max ctx) | Wave32 WMMA chunked DeltaNet prefill, fused NVFP4 shared expert, Hybrid N-gram + DFlash 2 `k=3`, opt-in `--kv-dtype fp8` (`1.91×` RadixPrefixCache) |
| **Apple M4 Mac mini (16 GB)** | Apple Metal (`Q3_G32`) | **13.5 tok/s** HTTP / **15.8 tok/s** pure (`Q3_G32`, **5/5 tool-call PASS**)<br>**30.3 tok/s** (`Q2_G32` 100% RAM) | **131K ctx** (`--ssd-cache`)<br>**2.90 s** cold load (`16K` ctx) | `Q3_G32_SYM_FP8` (`3.25 bpw`, `cos=0.986`, wired LRU + NVMe `--ssd-cache`, zero swap) · [`recipes/qwen4/macmini-16gb-q3.sh`](recipes/qwen4/macmini-16gb-q3.sh) |

---

## Reference Benchmarks (NVIDIA DGX Spark — GB10, `sm_121a`)

Measured end-to-end on **`warpgrid v0.5.1`** (`pread`-staged GPU loader) serving official `thinkingmachines/Inkling-2-Mini` (`ed40e7da`) + `incoai/Inkling-2-Mini-DFlash2` (`4f9088ea`) with **24–48 concurrent slots × 262,144 max context**, and **30/30 Quality Guard PASS** on a standard multi-workload HTTP/SSE benchmark harness (`cmpbench.sh`). *(Note: as of `v0.7.5`, DRY is **OFF (`0.0`) by default** for coding safety — preventing identifier corruption — and Inkling uses official `temp=1.0, top_p=1.0, top_k=0, reasoning_effort=0.9` with 2-tier model-agnostic loop defense.)*

### 1× &amp; 2× DGX Spark Benchmarks (`v0.5.1`, `--fast-fp8`)

| Workload | `warpgrid` (1× GB10) | `warpgrid` (`TP=2`, 2× GB10) | Notes |
|---|---:|---:|---|
| **Speedbench `ALL-73 c=1` (73 prompts)** | **89.63 geo / 88.85 med tok/s** | — | 73/73 ok, GPU-native DRY ON |
| **Thinking `c=1` (`3×2048`, `T=0.8`)** | **96.6 agg / 99.0 med tok/s** | — | `0.42 s` TTFT, sampled block verify |
| **Thinking `c=8` (`16×4096`, `T=0.8`)** | **279.0 agg / 40.1 med tok/s** | — | `0.77 s` TTFT, batched DFlash 2 |
| **Thinking `c=24` (`48×4096`, `T=0.8`)** | **550.8 agg / 26.0 med tok/s** | — | `54.5 GiB` min `MemAvailable` |
| **Thinking `c=48` (`48×1024`, 0 failed)** | **631.2 agg tok/s** *(v0.4.8)* | — | `26.5 GiB` `MemAvailable` headroom |
| **Decode `code c=1` / `prose c=1`** | **119.1 / 79.8 tok/s** | **171.1 tok/s** *(code `c=1`, `0.13 s` TTFT)* | Direct RoCE RDMA AllReduce (`14.6 µs`) |
| **Prefill `4K / 8K / 32K / 128K` (CLI)** | **7,112 / 7,043 / 6,293 / 4,538 tok/s** | — | Blackwell FA2 + NVFP4 MoE TC |
| **Long-Context Decode `32K / 128K`** | **79.1** *(up to 103.4)* / **63.3** *(up to 87.2)* **tok/s** | — | FP8 KV split-K TC attention |
| **Cached Prefix TTFT `32K / 128K`** | **0.339 s / 0.374 s** *(99.85% / 99.97% hit)* | — | Paged RadixPrefixCache |
| **Needle-in-a-Haystack `128K / 240K`** | **PASS (29.6 s / 72.4 s)** *(v0.4.8)* | **3/3 exact PASS** *(v0.4.8)* | Full 262K window |
| **Cold Server Startup / Quality Guard** | **6.60 s / 30/30 PASS** *(92.18 geo)* | **8.84 s** *(7.77 s model + 0.36 s DF2)* | Single standalone binary |

> **Precision & Methodology Disclosure:** `--fast-fp8` is an opt-in **lossy** tier (FP8 E4M3 global & local SWA KV cache + NVFP4 dense projections, 200K LM head, DFlash 2 drafter, and MoE layers 20–23; official NVFP4 MoE layers 0–19 unchanged). Without `--fast-fp8`, `warpgrid` serves the official NVFP4/MXFP8 MoE weights and BF16x/FP8 dense & head (still `30/30` Quality Guard PASS). Decode rows above come from a multi-workload HTTP/SSE benchmark harness (`cmpbench.sh`) with explicit workload shapes (`ALL-73`, `16×4096` / `48×4096` at `T=0.8`); CLI prefill (`7,112` 4K / `7,043` 8K / `6,293` 32K / `4,538` 128K) is measured via `--bench-prefill` while cold HTTP API prefill on `cmpbench.sh` measures `5,476` (32K) / `4,072` (128K) tok/s.

---

## Reference Benchmarks (Apple Silicon Metal 4 — M5 Max, 128 GiB Unified RAM)

Measured end-to-end on **`warpgrid`** (standalone macOS `arm64` binary — zero Python/PyTorch/MLX dependencies — serving official `thinkingmachines/Inkling-2-Mini` NVFP4/MXFP8 + `DFlash 2`; release tags shown per row):

| Workload | **`warpgrid` (Metal 4)** | Notes |
|---|---:|---|
| **Short Code (`51p`, DFlash 2 `k=7`)** | **96.0 tok/s** *(v0.5.2, +8.3% vs v0.5.1)* | Metal 4 `matmul2d` FP8 GEMM (`32×64×64`) |
| **Long-Context Verify (`10.3K / 41.2K`, `k=7`)** | **94.5** *(1.93×)* / **74.7** *(2.13×)* **tok/s** *(v0.5.2)* | Metal 4 `matmul2d` (`32×32×128`) verify attention |
| **Batched `c=4` (`4×1.3K`, DFlash 2 `k=7`)** | **61.0 agg** *(FP8, 1.71×)* / **63.5 agg** *(`--kv-int4`)* **tok/s** *(v0.5.2)* | Batched `grid.z=n_seq` Metal 4 verify attention |
| **Apple M4 Mac mini (16 GB, [`Q3`](https://huggingface.co/cglab-org/Inkling-2-Mini-Q3-warpgrid))** | **131,072 ctx** in **`1.56 GiB` KV** (`--kv-int4` + `--ssd-cache`) · **15.5 tok/s** @ 16K (`T=0.6`, `spec=off` post-SSD restore) · **585–850 ms** 15K SSD restore *(v0.5.2)* | **90.0% HumanEval (50/164 subset)**, `Q3Core/Q2Outer` |
| **Cold Server Load** | **1.18 s** (+0.07 s DFlash 2) *(v0.4.8)* | Direct unified-memory load |
| **4K Prefill (`chunk=4096`)** | **3,124.9 tok/s** *(peak 3,132.7, v0.4.8)* | Metal 4 MPP + 3-pass parallel MoE |
| **8K / 32K Prefill (`chunk=4096`)** | **3,154.3 / 2,571.0 tok/s** *(v0.4.8)* | Metal 4 MPP + FA2 |
| **128K Prefill (`chunk=4096`)** | **1,462.5 tok/s** *(v0.4.8)* | FP8 KV FlashAttention-2 |
| **Raw `T=1` Decode (no spec)** | **87.5 tok/s** *(v0.4.8)* | Fused Metal 4 decode kernels |
| **Canary DFlash 2 `k=7`** | **164.34 tok/s** *(step 33.9 ms, v0.4.8)* | Official NVFP4/MXFP8 weights |

> **Apple Silicon KV Precision & Dogfooding Guide (`v0.5.2`):**
> - **Default FP8 KV (recommended on 64–128 GB+ Macs):** Best fidelity for deep 50K–128K+ multi-turn coding/tool-calling sessions while getting all `v0.5.2` Metal 4 verify attention & FP8 GEMM speedups.
> - **Opt-in `--kv-int4` ([SealKV](https://arxiv.org/abs/2612.02036)-style 16-token Block-Mean Subtraction paged global KV, `1.88×` smaller):**
>   - **Recommended on 16–32 GB Macs:** Unlocks **131,072 (128K) context in `1.56 GiB` KV** on a 16 GB M4 Mac mini (`2×` context for `+60 MiB` vs 64K FP8) with `simdgroup_matrix` (Metal 3.1) and `matmul2d` (Metal 4.0) FlashAttention prefill.
>   - **Also useful on 64–128 GB Macs for ultra-long / high-concurrency serving:** Fits `4 × 131K` in `16.88 GiB` KV (or `4 × 262K` in `~26 GiB`) on M5 Max, with verbatim 33K Needle-in-a-Haystack recall. Note that `--kv-int4` is a **lossy 4-bit KV tier** — coherent through 59K+ tokens, though occasional minor tool-call syntax stutters can surface at 55K+ compared to FP8.
> - **Always pair `--kv-int4` with `--ssd-cache` on 16 GB Macs (`--max-slots 1`):** `v0.5.2` persists `INT4+BMS` blocks directly to NVMe (distinct format flag & model fingerprint so FP8 and INT4+BMS entries coexist safely, `1.88×` smaller on disk). Rehydrating a 15K-token coding-agent prompt from NVMe takes **`585–850 ms`** on M4 Mac mini vs **`144 s`** cold prefill (**~246× faster**), and enables a boundary snapshot slot (`num_snapshots=1`) so tiny background title/summary calls from coding agents don't evict your active 15K–20K session prefix.
> - **Coding-agent tip for `--max-slots 1`:** If your client issues parallel background requests (titles, summaries), route its lightweight/smol model role to a separate endpoint (or enable `--ssd-cache`) so they don't queue behind a long cold prefill.

---

## Reference Benchmarks (AMD ROCm/HIP — Instinct MI350X, `gfx950` CDNA 4, 288 GiB HBM3E)

Measured end-to-end on **`warpgrid`** (`make ROCM=1` / auto-detected via `hipcc` + `rocminfo`, ROCm 7.2.0) serving official `thinkingmachines/Inkling-2-Mini` + `incoai/Inkling-2-Mini-DFlash2` with `--fast-fp8`, GPU-native DRY, HIP Graphs, CDNA 4 FP8 MFMA (`16x16x128_f8f6f4`) grouped MoE, and CDNA 4 BF16 MFMA (`16x16x32_bf16`) batched FlashAttention:

| Workload | `warpgrid v0.5.0` (1× MI350X) | **`warpgrid` Now (1× MI350X)** | Notes |
|---|---:|---:|---|
| **4K Prefill (`chunk=4096`)** | 29,196 tok/s | **29,196 tok/s** *(peak 30,998, `0.140 s`)* | Double-buffered FP8 MFMA MoE + bank-conflict-free FA2 |
| **8K / 32K Prefill (`chunk=4096`)** | 25,982 / 22,210 tok/s | **25,982 / 22,210 tok/s** | `0.315 s` / `1.475 s` |
| **Raw `c=1` Decode (no spec)** | 120.9 tok/s (`8.27 ms/tok`) | **167.33 tok/s** (`5.98 ms/tok`) | `+38.4%` vs `v0.5.0`; 16-wave FP8-KV decode, LDS `attn_res`, fused global prep & MoE W13/W2 |
| **DFlash 2 `k=7` `c=1` (`T=0`)** | 291.7 tok/s (`draft=2.01 ms`) | **450.61 tok/s** *(423.9 HTTP, `draft=1.73 ms`)* | `+54.5%` vs `v0.5.0`; `BM=16` FP8 MFMA MoE + GPU-side sampled verify & sparse DRY |
| **Concurrent `c=64` HTTP/SSE DFlash 2** | 4,081 greedy / 3,363 `T=0.6+DRY` | **5,291–5,376 tok/s** greedy / **4,622 tok/s** `T=0.6+DRY` | `+31.7%` greedy / `+37.4%` DRY vs `v0.5.0` (`64/64 ok`, `batch_verify_graphs[65][9]`, MFMA batched FA2, parallel MoE tiling) |
| **Live Agentic Coding (`omp`, 15K–49.5K ctx)** | 182–203 (18K) · 102 (49.5K) | **182–203 tok/s** (18K) · **102 tok/s** (49.5K) | `12/12` tool calls PASS, exact Metal token-for-token parity |
| **RDNA 3.5 (`gfx1151` / Ryzen AI Max+ 395)** | Compiles cleanly | **73.0–76.1 tok/s** code `c=1` (`Qwen4-35B-A3B --fast-fp8` + DFlash 2 `k=3` + N-gram) | Wave32 WMMA prefill (`1,317 tok/s`), opt-in `--kv-dtype fp8` (`1.91×` prefix cache), UMA auto-sizing (`262K` ctx) |

---

## Small-Box 3-Tier Hybrid MoE & Persistent NVMe Prefix Cache (`v0.5.0`)

`warpgrid v0.5.0` unlocks **64K+ context** on small-memory consumer GPUs and 16 GB Apple Silicon Macs while keeping high-RAM workstations 100% untouched:

- **6 GiB NVIDIA RTX 4050 Laptop (`sm_89`, `--hybrid --ssd-cache`):** Runs 12.9 GiB Q3 and 20.2 GB 5-shard NVFP4+MXFP8 checkpoints (`3.6×` larger than VRAM) at **16K–64K context** with 3-tier **VRAM + Host RAM + NVMe `mmap`** MoE + concurrent AVX2 CPU overlap (`18.1 tok/s` at 16K, `12.0–14.3 tok/s` at 50K, **3.22 s** 50K NVMe prefix reload across restarts).
- **16 GB Apple M4 Mac mini (`65,536` context, `iogpu.wired_limit_mb=14336`, `--low-mem --no-vision --ssd-cache`):**
  - **Memory profile (100%-resident `Q3Core/Q2Outer`, `hybrid=0`):** `11.54 GiB` weights (`L6..L17` looped core in `Q3_G64`, `L0..L5` & `L18..L23` outer layers in `Q2_G64`, vision dropped) + `1.50 GiB` 64K FP8 KV (`1 slot × 65,536`) + DFlash 2 (`W8A16 FP8`, `65K` draft vocab) = **`~12–14 GiB` total process footprint** (`~1.9 GiB` unused RAM immediately after load on a clean 16 GB host, `~13 GiB` wired under active generation, **zero active swap-in/swap-out churn**).
  - **Real multi-turn agentic coding session (live HTTP/SSE, `0` errors, `81.0%` prefix cache hit ratio):**

| Workload (16 GB Apple M4 Mac mini, `65,536` ctx) | `100% Resident` (`Q3Core/Q2Outer`, `hybrid=0`) | `Hybrid NVMe` (`All-Q3`, `10/12` outer tiered) |
|---|---:|---:|
| **Cross-Restart SSD Prefix Rehydration** | **405 ms** (`1,664 tok` / 26 blocks) | **483 ms** (`5,056 tok` / 79 blocks) |
| **Warm Short Canary (`30 tok`, DFlash 2)** | **29.18 tok/s** (`577 ms` TTFT) | **10.09 tok/s** (`1,545 ms` TTFT) |
| **Cached Follow-Up (`1.75K` ctx, `1.66K` cached)** | **19.86 tok/s** (`2.04 s` TTFT, `tool_calls`) | **6.69 tok/s** (`8.61 s` TTFT, `tool_calls`) |
| **Mid-Context Agentic Turns (`4.8K–8.9K` ctx)** | **19.40–19.60 tok/s** *(raw, `tool_calls`)* | **6.84–6.90 tok/s** *(DFlash 2)* |
| **10.2K Context Turn (`8.8K` cached, `572` gen)** | **18.52 tok/s** (`14.3 s` TTFT) | **6.84 tok/s** |
| **16K Prefill / Steady Chunk (`chunk=1024`)** | **102.1 tok/s** | **66.9 / 82.4 tok/s** *(double-buffered `F_NOCACHE`)* |
| **Memory & Swap Stability** | **~13–14 GiB** active (`~1.9 GiB` free at boot, `0` swap churn) | **10.99 GiB** peak wired (`11.8 GiB` budget, `0` OOM) |

---

## Architecture & Key Optimizations

- **Native AMD ROCm/HIP Backend (`src/rocm/`):** CDNA 4 `gfx950` double-buffered FP8 MFMA (`16x16x128_f8f6f4`) grouped MoE, CDNA 4 BF16 MFMA (`16x16x32_bf16`) batched verify FlashAttention, 16-wave FP8-KV decode, parallel 128-expert MoE tile builder, HIP Graph capture up to `B=64` slots, GPU-side sampled verify + GPU sparse DRY, fused global prep & `sconv` epilogues, and portable `wave32` (`gfx1151`) guards — reaching **29,196 tok/s** 4K prefill, **167.33 tok/s** raw `c=1`, **450.61 tok/s** `c=1` DFlash 2, and **5,291–5,376 tok/s** `c=64` live HTTP/SSE on 1× MI350X.
- **Pre-Blackwell CUDA (`sm_86`/`sm_89`), 3-Tier Hybrid MoE & Persistent NVMe Prefix Cache (`v0.5.0`):** Runtime compute-capability dispatch for Ampere/Ada GPUs, CUDA `Q3_G64`/`Q2_G64` + AVX2 CPU MoE executor, 3-tier VRAM+RAM+NVMe MoE engine (`--hybrid`), crash-safe SHA-256-fingerprinted NVMe `RadixPrefixCache` (`--ssd-cache`) across CUDA & Apple Metal, and multi-shard `model.safetensors.index.json` `mmap` loader.
- **Custom Blackwell NVFP4 & MXFP8 Tensor Core Kernels (`sm_121a` / `sm_120a`):** XOR-swizzled `K_STEP=256, BN=64` NVFP4 MoE TC kernels (`w13+SwiGLU+quant` and `w2`), single-pass pre-quantized NVFP4 W4A4 TC GEMM for dense projections & 200K LM head, and fused Blackwell FA2 FP8-KV prefill — delivering **7,203 tok/s** 8K prefill, **554.7 tok/s** `c=24`, and **289.5 tok/s** `c=8` on 1× DGX Spark.
- **Zero-Copy GPU-Driven Multi-Node `TP=2` Direct RoCE RDMA (`src/tp_comm.hpp`):** System-scope `st.release.sys` / `ld.acquire.sys` GPU-driven RDMA AllReduce with a dedicated poller thread (**14.6 µs median per AllReduce**, **8.2× faster**), full `TP=2` CUDA graph capture (`T=1..8`), rank-0-only DFlash 2, and `dlopen("libnccl.so.2")` / `dlopen("libibverbs.so.1")` zero hard dependencies — reaching **178.6 med / 190.6 peak tok/s** on 2× DGX Spark.
- **Inline `rel_logits` Blackwell FP8-KV Split-K TC Decode/Verify Attention:** Computes relative-position logits inline inside `m16n8k32` FP8 Tensor Core GQA-3 attention for both local SWA (default FP8 KV) and global paged KV (zero-spill `M_TILES=1`, wave-aligned split-K, **225.4 GB/s** at 149K = 82.6% peak LPDDR5X).
- **Exact Sampled Block Verification & 48-Slot Batched DFlash 2 (`CUDA` & `Metal 4`):** Sun et al. (ICLR 2025) Algorithm 1 on GPU with keyed-noise coupling, 65K hot-vocab MXFP8/NVFP4 batch DFlash 2 LM head, GQA-4 shared-KV TC draft attention, dynamic paged KV pool budgeting (`--kv-budget-gb`, 48 slots in 121 GiB), and opt-in `--fast-fp8` (`--head-nvfp4 --dense-nvfp4 --moe-nvfp4 --draft-nvfp4`).
- **GPU-Native Lazy DRY Loop Prevention & `min_p` Sampling (`<5 µs`):** Canonical `O(N)` reverse Z-algorithm DRY sampler with 7 code-safe sequence breakers (`\n`, `:`, `"`, `*`, `{`, `}`, `;`), exponent overflow clamp, zero-cost lazy gate (**0.0% overhead** on normal turns), and `<5 µs` sparse GPU logit application across CUDA & Metal, plus `min_p` and OpenAI `context_length_exceeded` 400 error JSON.
- **Apple Silicon Metal 4 MPP, Batched Verify Attention & Opt-In `--kv-int4` (`src/metal/`, `v0.5.2`):** 3-pass 32-TG parallel MoE token grouping, fused Q-prep + transpose, `128×64` Metal 4 MPP prefill tiling, batched `grid.z=n_seq` Metal 4 `matmul2d` (`32×32×128`) verify attention (`1.93×` @ 10.3K, `2.13×` @ 41.2K, `1.71×` `c=4`), Metal 4 `matmul2d` (`32×64×64`) FP8 dense GEMM, opt-in `--kv-int4` (inspired by [*SealKV: Accurate Low-Bit KV Compression for Faster LLM Inference*](https://arxiv.org/abs/2612.02036), Yang et al., 2026 — 16-token BMS paged global KV, `1.88×` smaller, with Metal 4 `matmul2d` + Metal 3.1 `simdgroup_matrix` FlashAttention prefill & native `--ssd-cache` persistence), and runtime Metal 3.1 fallback.
- **Compact `Q3_G64` / `Q2_G64` Native MoE Quantizer (`scripts/inkling/quantize_q2.py`):** Activation-`imatrix` Lloyd-Max bit-split 3-bit/2-bit MoE weights delivering **90.0% HumanEval Pass@1 (50/164 subset)** and **25.45 tok/s** coding on a **16 GB Apple M4 Mac mini**.
- **Paged Radix Prefix Cache & Native Multimodal Vision:** Block-size 64 paged FP8 global KV with tail-backoff checkpoints (`99.85%` 32K cached hit, `0.335s` TTFT), 63-bit image-hashed prefix caching, and zero-dependency 23-layer ViT (`Inkling2VisionModel`, CUDA `TP=1/TP=2` & Metal).

---

## Quick Start

### 1. Install (Prebuilt Binary or Build from Source)

**Option A — Download the latest release** from [GitHub Releases (latest)](https://github.com/cglab-public/warpgrid/releases/latest) (`darwin-arm64`, `linux-aarch64-sm121a-cuda13.0`, `linux-aarch64-sm121a-cuda13.5`, `linux-x86_64-gfx1151-rocm7.2`, `linux-x86_64-gfx950-rocm7.2`, `linux-x86_64-gfx1100-rocm7.2` + `SHA256SUMS`) or [GitLab Releases](https://gitlab.com/opensource_cglab/warpgrid/-/releases). Prebuilt binaries from earlier releases are archived on GitHub Releases.

**Option B — Build from source** (auto-detects macOS/Metal, Linux/CUDA, or Linux/ROCm):
- **macOS (Apple Silicon M3/M4/M5):** Requires Xcode Command Line Tools (`clang++`, Metal framework; optional `xcrun metal` toolchain for precompiled `.metallib` embedding).
- **Linux (NVIDIA CUDA):** Requires CUDA Toolkit (12.8+ for `sm_121a`; pass `ARCH=sm_89` or `ARCH=sm_86` for Ada/Ampere) and `g++` (C++20).
- **Linux (AMD ROCm/HIP):** Requires ROCm 6.4+ / 7.x (`hipcc`, `rocminfo`, `hipBLAS`); `Makefile` auto-detects the GPU arch (`gfx950`, `gfx1151`, etc.) or pass `ROCM=1 ROCM_ARCH=gfx950`.

```bash
make -j
make test
```

This builds a single standalone binary: `./warpgrid` (and runs the portable C++20 host + GPU kernel unit test suite).

### 2. Serve (OpenAI-Compatible API)

For Qwen4 NVFP4 on a Radeon RX 7900 XT, see [ROCm prefill and streamed KV on gfx1100](docs/QWEN4_RDNA3_PREFILL.md).

> **Looking for per-platform & per-model launch scripts?** See **[RECIPES.md](RECIPES.md)** and [`recipes/`](recipes/) for ready-to-run `DeepSeek-V4.1-Flash`, `Qwen4-35B-A3B`, and `Inkling-2-Mini` launchers across **2× DGX Spark (`TP=2`)**, **RTX PRO 6000 Blackwell**, **AMD MI350X (ROCm)**, **Apple M5 Max 128 GB**, and **Apple M4 Mac mini 16 GB** (including the 100%-RAM-resident `Qwen4-35B-A3B-Q2` recipe and `omp` / `pi.dev` client configs).

```bash
# Download official weights + DFlash 2 drafter and serve (CUDA & Apple Metal)
hf download thinkingmachines/Inkling-2-Mini --local-dir ./Inkling-2-Mini
hf download incoai/Inkling-2-Mini-DFlash2 --local-dir ./Inkling-2-Mini-DFlash2
./warpgrid \
  --model ./Inkling-2-Mini \
  --dflash2 ./Inkling-2-Mini-DFlash2 \
  --draft-k 6 \
  --port 8888 \
  --max-slots 8 \
  --max-seq-len 139264 \
  --max-chunk 4096

# Multi-node CUDA Tensor Parallelism (TP=2 across 2x NVIDIA DGX Spark over 200GbE RoCE):
# Worker (Rank 1):
NCCL_SOCKET_IFNAME=enp1s0f0np0 NCCL_IB_HCA=rocep1s0f0 NCCL_IB_GID_INDEX=3 \
  ./warpgrid --model ./Inkling-2-Mini --dflash2 ./Inkling-2-Mini-DFlash2 --draft-k 7 \
  --tp-size 2 --tp-rank 1 --tp-master 192.168.100.59:29500
# Master (Rank 0, serves OpenAI HTTP/SSE on :8888):
NCCL_SOCKET_IFNAME=enp1s0f0np0 NCCL_IB_HCA=rocep1s0f0 NCCL_IB_GID_INDEX=3 \
  ./warpgrid --model ./Inkling-2-Mini --dflash2 ./Inkling-2-Mini-DFlash2 --draft-k 7 \
  --tp-size 2 --tp-rank 0 --tp-master 192.168.100.59:29500 --port 8888 --max-chunk 4096

# 16 GB Apple Silicon Macs (e.g., M4 Mac mini): 128K context in 1.56 GiB RAM with Q3 + --kv-int4 + --ssd-cache
hf download cglab-org/Inkling-2-Mini-Q3-warpgrid --local-dir ./Inkling-2-Mini-Q3
hf download incoai/Inkling-2-Mini-DFlash2 --local-dir ./Inkling-2-Mini-DFlash2
./warpgrid \
  --model ./Inkling-2-Mini-Q3 \
  --dflash2 ./Inkling-2-Mini-DFlash2 \
  --draft-k 7 \
  --max-slots 1 \
  --max-chunk 512 \
  --max-seq-len 131072 \
  --kv-int4 \
  --low-mem \
  --no-hybrid \
  --no-vision \
  --ssd-cache ~/.cache/warpgrid-ssd \
  --ssd-cache-gb 12 \
  --port 8888
# (Tip: on 16 GB Macs, `sudo sysctl -w iogpu.wired_limit_mb=14336` gives 14 GiB GPU working set — 128K ctx fits in 1.56 GiB KV with ~585 ms 15K NVMe prefix rehydration!)

# Or quantize your own Q3/Q2 checkpoint from official weights:
uv run --with numpy python3 scripts/inkling/quantize_q2.py \
  --src ./Inkling-2-Mini \
  --dst ./Inkling-2-Mini-Q3 \
  --keep-nvfp4-layers "" \
  --q3-layers 0,1,2,3,4,5,6,11,12,15,16,17,18,19,20,21,22,23 \
  --imatrix ./imatrix.bin \
  --drop-vision
```

```bash
# Background daemon lifecycle management (v0.7.5+):
./warpgrid --version
./warpgrid start   --instance my-model --model ./Inkling-2-Mini --dflash2 ./Inkling-2-Mini-DFlash2 --draft-k 7 --port 8888 --dashboard --start-timeout-ms 120000
./warpgrid list    # (or: ./warpgrid ps) list all instances in ~/.warpgrid
./warpgrid status  # [--instance my-model | --all]
./warpgrid logs    --instance my-model --tail 50 -f
./warpgrid restart --instance my-model [--api-key <key>]
./warpgrid stop    --instance my-model
```

Endpoints (see [OBSERVABILITY.md](OBSERVABILITY.md) for Prometheus, Datadog, and OpenTelemetry setup):
- `GET /health` *(always unauthenticated for liveness probes; returns `{"status":"ok","version":"..."}`)*
- `GET /status` (live JSON snapshot: active/pending requests, per-slot KV occupancy, prefix-cache hit ratio, decode `tok/s`, DFlash 2 `mean_a`)
- `GET /metrics` (Prometheus / Datadog OpenMetrics text format)
- `GET /v1/models`
- `POST /v1/chat/completions` (streaming SSE & non-streaming, tool calls, `reasoning_content`, `cached_tokens` usage stats)

Optional authentication: pass `--api-key <key>` or set `WARPGRID_API_KEY=<key>` to require `Authorization: Bearer <key>` (or `X-API-Key: <key>`) on all endpoints except `GET /health`.

### 3. CLI Options

> **Full CLI & Environment Variable Reference:** See **[docs/CLI_REFERENCE.md](docs/CLI_REFERENCE.md)** for every CLI switch, daemon lifecycle subcommand, and environment variable supported by `warpgrid`.

| Flag | Default | Description |
|---|---:|---|
| `--model <dir>` | *(required)* | Hugging Face model snapshot directory (NVFP4/MXFP8 or `Q2_G64`) |
| `--served-model-name <name>` | `Inkling-2-Mini` | Advertised model ID |
| `--port <int>` | `8888` | HTTP listen port |
| `--api-key <key>` | *(off)* | Optional auth key (also read from `WARPGRID_API_KEY`); requires `Authorization: Bearer <key>` or `X-API-Key: <key>` |
| `--max-slots <int>` | `8` | Max concurrent continuous-batching slots (`1..8`) |
| `--max-seq-len <int>` | `32768` | Max context length per slot (`139264` for ~136K/slot) |
| `--max-chunk <int>` | `512` | Max prefill chunk size (`4096` recommended on M5 Max / CUDA; `512` on 16 GB Macs) |
| `--kv-int4` | `false` | Opt-in [SealKV](https://arxiv.org/abs/2612.02036)-style `INT4 + BMS` (16-token Block-Mean Subtraction) paged global KV cache on Apple Metal and NVIDIA CUDA (`1.88×` smaller KV, native `--ssd-cache` support; ROCm falls back to FP8) |
| `--ssd-cache <dir>[,<dir2>,...]` | *(off)* | Persistent NVMe `RadixPrefixCache` directory (supports FP8 and `--kv-int4` on Metal and CUDA). A comma-separated list (e.g. `/mnt/nvme0/wg,/mnt/nvme1/wg`) stripes entries ≥ 1 MiB across all dirs with parallel `pread`/`pwrite` and per-stripe checksums |
| `--ssd-cache-gb <float>` | `16` | Max disk quota in GiB for `--ssd-cache` (total across all stripe dirs) |
| `--dflash2 <dir>` | *(empty)* | Enable native DFlash 2 drafter (`incoai/Inkling-2-Mini-DFlash2` or `RadixArk/Qwen4-35B-A3B-Dflash2`) |
| `--draft-k <int>` | `0` | Max speculative draft tokens (`1..7`; `6` on Metal, `7` on CUDA) |
| `--draft-nvfp4` | `false` | Opt-in (CUDA Qwen4): quantize DFlash2 drafter + draft LM head to NVFP4 while keeping the target model lossless |
| `--loop-sidecar <path>` | *(empty)* | Load Adaptive-Looped Qwen4 sidecar (`--loop-mode auto\|t1\|t2\|t3`; Metal 4 &amp; CUDA) |
| `--engram <dir>` | *(empty)* | Optional Engram embedding directory for DeepSeek-V4.1-Flash |
| `--router-top-p <float>` | `1.0` | Opt-in DeepSeek MoE router top-p pruning (pair with `--router-min-k`, e.g. `0.85` / `3`) |
| `--fast-fp8` | `false` | Opt-in lossy speed tier: quantize dense/HC/shared/LM-head + drafter to NVFP4 + FP8 KV |
| `--dry-multiplier <float>` | `0.0` | Opt-in DRY repetition penalty (`0.0` = off by default for all models; auto-disabled at `temperature=0.0` unless set per-request; for creative prose only, pair with `--dry-allowed-length 8`) |
| `--default-temp <float>` | model default | Default sampling temperature (`1.0` for Qwen4, Inkling & DeepSeek-V4.1; `0.6` otherwise) |
| `--default-top-p <float>` | model default | Default nucleus sampling `top_p` (`0.95` for Qwen4, `1.0` for Inkling) |
| `--default-top-k <int>` | model default | Default `top_k` (`20` for Qwen4, `0` = disabled for Inkling) |
| `--default-min-p <float>` | `0.0` | Default `min_p` threshold |
| `--default-thinking-budget <int>` | `0` | Soft token cap on `<think>` / reasoning blocks (`0` = unlimited; supports both Inkling & Qwen4 `</think>`) |
| `--loop-action <mode>` | `stop` | 2-tier loop defense action: `stop` (clean halt + metadata), `compact-hint`, or `context-error` (HTTP 400 `context_length_exceeded`); disable with `--no-loop-guard` |
| `--loop-nudge` | `false` | Opt-in Stage-1 soft sampling nudge before halting on detected loops |
| `--dashboard` | `false` | Serve built-in live telemetry UI at `GET /dashboard` (and `GET /`) |
| `--version` / `-V` | — | Print `warpgrid` version and exit |
| `--draft-vocab-file <path>` | *(empty)* | Optional pruned frequency-ranked draft vocab binary (DSpark & CUDA DFlash 2) |
| `--otlp-endpoint <url>` | *(off)* | Optional OTLP/HTTP JSON trace exporter (e.g. `http://127.0.0.1:4318` for Datadog / OTel Collector) |
| `--moe-group-thresh <int>` | `64` | Token threshold `T` for grouped `cuBLASLt` NVFP4 MoE |
| `--tp-size <int>` | `1` | Tensor parallel world size (CUDA only; `1` or `2+` dividing KV heads & `inter`) |
| `--tp-rank <int>` | `0` | Tensor parallel rank (`0` = HTTP master, `1..tp_size-1` = workers) |
| `--tp-master <host:port>` | *(empty)* | TCP control bootstrap address for Rank 0 / workers (e.g. `192.168.100.59:29500`) |
| `--bench` / `--bench-tokens <N>` | `false` / `128` | Run standalone single-request decode benchmark |
| `--prompt <text>` | *(math canary)* | Custom prompt for `--bench` mode |
| `--bench-prefill <N>` | `0` | Run synthetic `N`-token prefill benchmark |
| `--profile` / `--no-graph` | `false` | Per-stage GPU timing breakdown |

---

## Roadmap

- ~~**Apple Metal Backend:**~~ Shipped (`src/metal/`, zero-Python/zero-MLX, M3/M4/M5 + 16 GB `Q2_G64`).
- ~~**DFlash 2 Block-Diffusion Speculative Drafting:**~~ Shipped on both Apple Metal and NVIDIA Blackwell CUDA.
- ~~**Paged Radix Prefix Cache & Chunked Prefill Interleaving:**~~ Shipped (`src/prefix_cache.hpp`, block-size 64 paged FP8 global KV on CUDA & Metal, leader/follower concurrent prefix sharing, chunked prefill interleaving).
- ~~**Multi-Node CUDA Tensor Parallelism (`TP > 1`) & Direct RoCE RDMA:**~~ Shipped (`src/tp_comm.hpp`, dynamic NCCL + TCP bootstrap + Direct `libibverbs` RoCE RDMA AllReduce).
- ~~**Native AMD ROCm/HIP Backend:**~~ Shipped (`src/rocm/`, CDNA 4 `gfx950` FP8 MFMA + portable RDNA 3.5 `gfx1151`).
- ~~**Small-Box 3-Tier Hybrid MoE & Persistent NVMe Prefix Cache:**~~ Shipped across CUDA & Apple Metal (`--hybrid`, `--low-mem`, `--ssd-cache`).
- ~~**Multi-Model Support:**~~ Shipped (`Mistral 5 NemoChonk Nano 95B & Flash 422B`, `Meta Muse-Glimmer-1.5-30B-NVFP4`, `Qwen4-35B-A3B` NVFP4 & native `FP8_B128`, `DeepSeek-V4.1-Flash` EXL3, `Inkling-2-Mini` across CUDA/ROCm/Metal, and portable GGUF CPU/Vulkan engine for Gemma 4, Qwen2/3, DeepSeek-R1/V2/V3 MLA, Llama 3, SmolLM3).
- ~~**Daemon Lifecycle & 2-Tier Loop Defense:**~~ Shipped (`start`/`stop`/`restart`/`status`/`list`/`logs`, `--version`, intra-gen 24-tok n-gram + stateless session loop analyzer).

---

## Contributing &amp; License

Contributions are welcome! See [CONTRIBUTING.md](CONTRIBUTING.md) for build/test instructions and PR guidelines.

Apache License 2.0 — see [LICENSE](LICENSE).


## Community Benchmarks

See [docs/COMMUNITY_BENCHMARKS.md](docs/COMMUNITY_BENCHMARKS.md) for verified consumer GPU (6 GB NVIDIA), integrated GPU (Intel ANV Vulkan), and CPU 128K benchmarks and submission guidelines.

## Standard Benchmark Suite

`BENCHMARKS.md` and the measured-results block of `docs/COMMUNITY_BENCHMARKS.md` are generated from committed result files. See [bench/README.md](bench/README.md) for how to run the standard prose + code suite on a box between releases and regenerate both documents.

