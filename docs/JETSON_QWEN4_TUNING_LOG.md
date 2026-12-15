# Jetson Orin Nano — Qwen4-35B-A3B-NVFP4 Tuning Log

- **Hardware:** NVIDIA Jetson Orin Nano 8 GB (7.31 GiB unified RAM/VRAM, `sm_87`, 6-core ARMv8.2-A `+dotprod`)
- **Storage:** WD Blue SN5100 1 TB NVMe (`nvme0n1p1`, `hmb=off`, kernel params `nvme_core.default_ps_max_latency_us=0 nvme_core.io_timeout=2`)
- **Model:** `Qwen4-35B-A3B-NVFP4` (43.7 GiB safetensors, 40 layers, 256 experts top-8, `--max-seq-len 8192`)
- **Branch:** `feat/jetson-integrated-memory` (synced with `origin/main` `b5969cc` / `v0.8.1+`)
- **Eval harness:** [`scripts/jetson_qwen4_eval.py`](../scripts/jetson_qwen4_eval.py) — 6 deterministic (`temperature=0.0`) quality + speed gates (`math`, `code`, `utf8`, `tool`, `needle_2k`, `determinism`).

---

## Summary Table (Full 6-Gate Eval)

| Round | Commit | Description | Quality | Wall (s) | NVMe (GiB) | Peak RSS (MiB) | `math` dec | `code` dec | `utf8` dec | `needle_2k` prefill / dec / wall | Decision |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Pure v0.8.0** | `d28f1b3` | Upstream `v0.8.0` (3-tier hybrid, BF16 dense) | **OOM** | 10s (fail) | 4.08 | OOM | — | — | — | — | Baseline reference |
| **Baseline** | `a6c35ac` | Reconciled `feat/jetson-integrated-memory` on `v0.8.0` + `prequant` NVFP4 fix (`O_DIRECT=yes`, `max_chunk=32`, `io_threads=8`) | 5/6* | 692.5 | 294.88 | 6603 | 1.06 | 1.10 | 1.13 | 5.7 / 1.20 tok/s / 270.9s | Baseline |
| **Opt 1** | `062d40b` | Persistent `Qwen4StreamIoPool`, pre-resolved expert slices + preloaded 120 KiB global scales, `O_DIRECT=no` default on UMA | 5/6* | 599.4 | 286.24 | 6587 | 1.23 | 1.18 | 1.62 | 7.7 / 0.97 tok/s / 224.3s | **KEPT** (-93.1s, +8.4% decode) |
| **Opt 2** | `1869fe1` | Pure scan-resistant LFU eviction in `Qwen4ExpertSlotPool` | 6/6 | 609.0 | 286.19 | 6575 | 1.31 | 1.04 | 0.98 | 6.7 / **0.63** tok/s / 254.8s | **REVERTED** (`4963792` — LFU staleness hurt `needle_2k`) |
| **Round 1b** | `b05d7d6` | Synced `main` (`b5969cc`), removed duplicate `max_chunk=32` clamp → **`max_chunk=512`**, freed 64 MiB `d_nvfp4_dequant_scratch`, LBA-sorted expert I/O | 5/6† | **427.8** | **118.12** | 6592 | **1.33** | 0.90 | 1.23 | **41.6** / 0.96 tok/s / **87.2s** | **KEPT** (-264.7s vs baseline, **-60% NVMe**, **5.4x prefill**) |
| **Round 2** | `fa00bb2` | Default `io_threads=16`, 2-queue scan-resistant LRU eviction with aging (`is_prefill` flag), `tool` turn 2 `reasoning_effort=low` | 5/6* | 444.3 | **109.35** | 6634 | **1.36** | 1.03 | 0.88 | 38.9 / 0.71 tok/s / 108.7s | **KEPT** (**-8.8 GiB NVMe** vs R1b, `tool` PASS, faster prefill across gates; NVFP4 decode at NVMe physics ceiling) |
| **Round 3 (Q3)** | `d95b980` | `Q3_G32_SYM_FP8` streaming support in `Qwen4ExpertStream` (`3333` slots = 83.3/layer, 5.63s load) + `Qwen4-35B-A3B-Q3` | **6/6** | **389.0** | **67.67** | **6415** | **1.47** | **1.60** | 0.83 | 11.0 / **1.26** tok/s / 160.5s | **KEPT** (**6/6 PASS**, **-77% NVMe** vs baseline, **1.54 med / 2.03 peak tok/s** decode; next bottleneck: ungrouped Q3 prefill) |
| **Round 4 (Q3)** | `4baf811` | Grouped `BM=8` `launch_qwen4_moe_q3_prefill` kernels + clean `tool_calls` decode metric | **6/6** | 344.8 | 68.56 | 6450 | **1.67** | **1.95** | 1.11 | 16.8 / 1.20 tok/s / 127.8s | **KEPT** (**2.01x total wall speedup vs baseline**, **-44.2s vs R3**, **1.41 mean / 1.95 code tok/s**) |
| **Round 5 (Q3)** | `d1c4241` | **BF16 WMMA Tensor Core** `qwen4_moe_q3_{gate_up,down}_wmma_kernel` prefill | **6/6** | **272.7** | **68.21** | 6508 | 1.33 | 1.85 | **1.15** | **62.7** / **1.29** tok/s / **62.4s** | **KEPT (PR #92 base)** (**2.54x total wall**, **11.0x prefill**, **-77% NVMe**, **6/6 PASS**) |
| **Round 6a (Q3)** | `ba8f6ab` | **Cache-aware expert skipping** (`skip_miss_w=0.12`, `min_k=5`, renormalized decode weights) | **6/6** | **194.5** | **53.66** | 6411 | **2.71** | **3.81** | **2.55** | **80.4** / **1.65** tok/s / **47.0s** | **KEPT** (**2.01x decode vs R5**, **-78.2s wall**, **-14.6 GiB NVMe**) |
| **Round 6b (Q3)** | `ba8f6ab` | **Cache-aware expert skipping** (`skip_miss_w=0.14`, `min_k=4`, renormalized decode weights) | **6/6** | **158.7** | **49.36** | **6350** | **4.45** | **3.41** | **2.72** | **78.7** / **2.01** tok/s / **41.8s** | **KEPT** (**2.23x decode vs R5 [2.85 mean]**, **4.36x wall vs baseline**, **-83.3% NVMe**) |
| **Round 7 (Q3)** | `ba8f6ab` | Confidence-gated lookahead prefetch (`min_w=0.14..0.25`, `max_k=1..3`) | sweep | — | 3.80–3.83 GiB (48t) | — | — | — | — | — | **REVERTED** (80–100% accuracy, but 2.9–3.4x slower I/O: tiny 1–2 expert prefetches stall CPU/NVMe vs batched `acquire`) |
| **Round 9 (Q3)** | `29f4854` | **Single-DMA `preadv`** contiguous 1.22 MiB expert read (1 syscall vs 6, zero repack) + R6b default | **6/6** | **136.1** | 78.20* | 6454 | **3.94** | **4.30** | **4.89** | 66.2 / **3.48** tok/s / **31.0s** | **KEPT** (**3.95 tok/s mean decode [3.09x vs R5]**, **5.09x wall vs baseline**, **6/6 PASS**) |
| **Round 10 (Q3)** | `29f4854` | **`io_uring` (`IORING_OP_READV`)** zero-dep Linux ring submitting full miss batch in 1 syscall | **6/6** | **126.5** | 80.22* | **6327** | **5.10** | **5.33** | **4.91** | 53.7 / **4.83** tok/s / 35.0s | **KEPT** (**4.69 mean / 4.93 med tok/s [3.66x vs R5]**, **5.47x wall vs baseline**, **6/6 PASS**) |
| **Round 8 (Q3)** | `29f4854` | Prompt-Lookup N-gram speculative decoding (`WARPGRID_Q4_PLD_K=4`) on top of R10 | 6/6 | 151.6 | 88.60* | 6466 | 3.44 | 3.74 | 4.43 | 52.4 / 4.30 tok/s / 34.2s | **REVERTED** (0.82x decode vs R10: 450 MiB SSM verify snaps shrunk expert pool by ~370 slots + rejected drafts loaded extra experts) |
| **Round 11a (Q2)** | `80200e0` | `Q2_G32_SYM_FP8` (2.25 bpw, 4,769 slots = 46.6% resident) + `skip_miss_w=0.14` + R9 + R10 | 3/6 | 95.3 | 19.55 | 6412 | 6.40 | FAIL | 6.38 | 83.0 / FAIL / 26.0s | **REVERTED** (`6.33 tok/s` mean decode, but failed `code`, `tool`, `needle_2k`) |
| **Round 11b (Q2)** | `80200e0` | `Q2_G32_SYM_FP8` full top-8 (`skip_miss_w=0.0`, no skipping) + R9 + R10 | 3/6 | 111.8 | 25.69 | 6359 | FAIL | FAIL | 5.41 | 97.2 / 5.16 tok/s / 25.1s | **REVERTED** (`4.95 tok/s`, but 2.25 bpw degraded `math`, `code`, `tool`; Q3 + R6b + R9 + R10 remains champion) |
| **Round 12a (Mix)** | `v3` | **Dual-pool mixed `Q3+Q2_G32` (`0-3,36-39`: 8 Q3 + 32 Q2, 3,847–4,455 slots)** + R6b + R9 + R10 | **6/6** | **100.6** | **32.41** | 6439 | **6.12** | **6.24** | **6.07** | **87.2** / **5.76** tok/s / **24.5s** | **KEPT (NEW CHAMPION)** (**6.03 mean / 6.05 med tok/s [+28.6% vs R10, 4.71x vs R5]**, **6.88x wall vs baseline**, **-59.6% NVMe vs R10**, **6/6 PASS**) |
| **Round 12b (Mix)** | `v3` | Dual-pool mixed `Q3+Q2_G32` (`0-1,38-39`: 4 Q3 + 36 Q2) + R6b + R9 + R10 | 3/6 | 105.7 | 28.65 | 6243 | FAIL | FAIL | 6.16 | 83.9 / FAIL / 26.1s | **REJECTED** (`6.20 tok/s`, but dropping L2–L3 broke `math`, `code`, `needle_2k`) |
| **Round 12c (Mix)** | `v3` | Dual-pool mixed `Q3+Q2_G32` (`0-3,38-39`: 6 Q3 + 34 Q2) + R6b + R9 + R10 | 4/6 | 86.5 | 27.27 | 6301 | 6.23 | FAIL | 6.08 | 86.0 / 5.80 tok/s / 24.7s | **REJECTED** (`6.11 tok/s`; keeping L0–L3 fixed `math`+`needle_2k`, but dropping L36–L37 broke `code`+`tool`) |
| **Round 12d (Mix)** | `v3` | Dual-pool mixed `Q3+Q2_G32` (`0-5,34-39`: 12 Q3 + 28 Q2) + R6b + R9 + R10 | **6/6** | **112.2** | 39.30 | **6222** | 6.05 | 6.14 | 5.83 | 80.8 / 5.64 tok/s / 25.7s | **VALIDATED ALT** (`5.57 mean / 5.74 med tok/s`, **6/6 PASS**, extra Q3 margin if needed) |
| **Round 13a (Q3, MAXN)** | `v4` | **`MAXN_SUPER` (ID=2) + `jetson_clocks` + JetPack 7.2.2 / L4T 39.2.2** (buffered `io_uring`, pure Q3) | **6/6** | **112.8** | 80.00 | 6406 | **5.61** | **5.87** | **5.42** | 55.4 / 4.12 tok/s / 33.0s | **KEPT** (`5.05 mean / 5.39 med tok/s` [+7.7% vs R10 25W], `-10.8%` wall, **6/6 PASS**) |
| **Round 13b (Q3, `O_DIRECT`+uring)** | `v4` | **`io_uring` `REGISTER_FILES` + `REGISTER_BUFFERS` (`READ_FIXED`) + `COOP_TASKRUN` + `O_DIRECT=yes`** (pure Q3, `MAXN_SUPER` + JP 7.2.2) | **6/6** | **91.9** (`88.0`*) | **46.99** (-41.3%) | **6206** (`6110`*) | **5.83** | **6.09** | **5.79** | **85.1** / **5.58** tok/s / **24.5s** | **KEPT (NEW PURE-Q3 CHAMPION)** (**5.61 mean / 5.79 med tok/s [+11.1% vs R13a, +19.6% vs R10 25W]**, **+54% prefill**, **-41.3% NVMe**, **6/6 PASS**) |
| **Round 13c (Mix, `O_DIRECT`+uring)** | `v4` | Round 13b defaults on `R12d` (`0-5,34-39`, 12 Q3 + 28 Q2) / `R12a` (`0-3,36-39`, 8 Q3 + 32 Q2) | 5/6† / 4/6 | **88.1** / 85.3 | **28.82** / **24.95** | 6306 / 6237 | **6.80** / **6.94** | **6.92** / **7.02** | **6.75** / **6.90** | **94.0–116.4** / **6.37–6.51** | **DIAGNOSTIC** (`6.68–6.83 tok/s` decode, `116.4 tok/s` prefill; `R12d` passed 5/6 semantic gates with `**bold**` diff in `determinism` under `skip_miss_w=0.14`) |
| **Post-main merge (Q3)** | `663a298` | Synced `origin/main` `0988646` (PR #105, #107, #111) + R13b (`MAXN_SUPER`, `sm_87`, 260/260 host tests) | **6/6** | **89.4** | **44.44** | 6377 | **5.92** | **6.07** | **5.82** | **86.3** / **5.65** tok/s / **22.0s** | **VERIFIED** (`5.64 mean / 5.82 med tok/s`, zero regression vs R13b, `-2.65 GiB` NVMe, **6/6 PASS**) |
| **Round 14 (Q3, NVFP4 GEMV)** | `354f56c` | **Vectorized `sm_87` NVFP4 W4A16 GEMV** (`uint4` `__ldg` X, 4 rows/warp reuse, 1 KiB `__shared__` E4M3 LUT, bit-math E2M1) | 5/6* | **81.7** | 45.63 | 6320 | **7.24** | **7.54** | **6.97** | **85.9** / **6.86** tok/s / **20.9s** | **KEPT** (**6.86 mean / 7.04 med / 7.54 code tok/s [+21.6% vs post-merge]**, `-30.9 ms/tok` dense compute, **8.48x wall vs baseline**) |
| **Round 15 (Q3, Overlap + HC)** | `a5687a6` | **`shared_expert` × `stream_moe` overlap (`aux_stream`) + Fused NVFP4 HC** (`global_scale` + `__shared__` E4M3 LUT + BF16x2) | **6/6** | **80.8** | 45.18 | 6320 | **7.71** | **8.05** | **7.39** | **85.8** / **7.34** tok/s / **22.0s** | **KEPT** (**6.96 mean / 7.37 med / 8.05 code tok/s [+23.4% vs post-merge]**, `Shared 4.78→0.51ms`, `HC 15.99→10.44ms`, **6/6 PASS bit-identical**) |
| **Round 16a (Q3, BF16x2 GEMV)** | `3fa392d` | **Native Ampere BF16x2 `__hfma2` in `qwen4_nvfp4_w4a16_scaled_t1_kernel`** (half X register pressure, FP32 inter-group accum) | 5/6* | 83.5 | 46.10 | 6337 | **7.79** | **8.09** | **7.55** | **86.3** / **7.40** tok/s / **22.1s** | **KEPT** (**7.41 mean / 7.67 med / 8.09 code tok/s [+31.4% vs post-merge]**, `total 126.92 ms/step`, `7.65 tok/s` bench) |
| **Round 16b (Mix R12d, BF16x2)** | `3fa392d` | Round 16a on `R12d` (`12 Q3 + 28 Q2`) + precision-aware skip guard (`layer_skip_w=0` on Q3 edge layers) | 5/6 (`tool`) | **66.7** | **32.40** | **6204** | **8.57** | **8.41** | **8.10** | **111.1** / **7.49** tok/s / **17.5s** | **DIAGNOSTIC** (**8.13 mean / 8.21 med / 8.57 math tok/s**, **10.38x wall vs baseline**, `determinism` bit-identical PASS; `tool` still sensitive to Q2 `skip_miss_w=0.14`) |
| **Round 17a (Q3, CQE+Split)** | `7cd862c` | **Streaming CQE `memcpy` (`io_uring` `min_complete=1`) + Split Hit/Miss GPU×NVMe MoE overlap** (`T==1` `accumulate`) | 5/6* | **74.4** | 45.78 | 6373 | **8.20** | **8.48** | **8.70** | **96.0** / **8.06** tok/s / **20.2s** | **KEPT** (**8.08 mean / 8.34 med / 8.70 utf8 / 8.48 code tok/s [+43.3% vs post-merge]**, `-28.5%` I/O ms, **96.0 tok/s prefill**, **9.31x wall vs baseline**) |
| **Round 17b (Mix R12d, CQE+Split)** | `7cd862c` | Round 17a on `R12d` (`12 Q3 + 28 Q2`) | 4/6 | **62.4** | 34.80 | **6130** | **9.35** | **9.25** | **9.10** | **118.3** / **8.54** tok/s / **18.3s** | **DIAGNOSTIC** (**9.10 mean / 9.17 med / 9.38 peak tok/s**, **118.3 tok/s prefill**, **11.1x wall vs baseline**, `determinism` bit-identical PASS) |
| **Round 18 (Q3, Prewarm)** | `1daaba1` | **Persisted Cold-MoE frequency profile & startup prewarm** (`cold_moe_cache.hpp`, `3101` experts in `2.22s`, `hit 57.2→76.8%`) | **6/6** | **72.0 / 76.2** | **39.35** (-14%) | 6326 | **8.30** | 8.50 / 5.67 | **8.59** | **98.4** / **8.09** tok/s / **18.4s** | **KEPT (PURE-Q3 CHAMPION)** (**6/6 PASS bit-identical** cold+warm, **1st-prompt prefill `10.4→17.5 tok/s` [+68%]**, `total 119.93 ms/step`, **`8.08 tok/s` bench**, **`39.35 GiB` NVMe [-86.7% vs baseline]**) |
| **Round 19 (Mix, Exact Top-8)** | `6c68ab4` | **Default `skip_miss_w=0.00` (exact top-8) on Mixed `Q3+Q2`** (`mix-16`: `16 Q3 + 24 Q2` & `R12d`: `12 Q3 + 28 Q2`) | **6/6** | **70.4** (`65.5` R12d) | 46.57 (`40.62`) | **6211** | **8.29** (`8.53`) | **8.54** (`8.83`) | **8.12** (`8.57`) | **119.7** (`125.5`) / **7.81** tok/s / **18.9s** | **KEPT (NEW OVERALL CHAMPION)** (**8.10–8.28 tok/s `mix-16` [6/6 PASS 2/2 runs]** / `8.40 tok/s` `R12d`, **119.7–125.5 tok/s prefill [21–22x vs baseline]**, **9.84–10.57x wall**, **6/6 PASS bit-identical**) |
| **Round 20 (FP32 Split + Q3/Q2)** | `v4` | **FP32 Split Hit/Miss scratch (`d_moe_down_sorted`) + vectorized `uint4` Q3/Q2 resident MoE** | 5/6* | 80.9 | 40.69 | 6354 | **8.34** | 7.51 | **8.50** | **99.0** / **8.08** tok/s / 20.0s | **PARTIAL** (FP32 split kept; `s_e4m3[256]` per-block overhead in short `num_groups=24` MoE loops added `+2 ms` → replaced by branchless bit-math E4M3 in R21) |
| **Round 21 (Q3, FP4×2 LUT + E4M3)** | `3bfbb99` | **Bit-math FP8 E4M3 + `__shared__ s_e2m1_pair[256]` (1-LDS FP4×2→BF16×2 LUT)** in NVFP4 GEMV + remove `s_e4m3` in Q3/Q2 MoE | **6/6** | **63.4** | **38.41** | 6343 | **10.25** | **10.55** | **10.40** | **98.6** / **9.75** tok/s / **17.5s** | **KEPT** (**9.79 mean / 10.33 med / 10.69 peak tok/s**, **`99.93 ms/step`** [`LinProj -53%`, `LMHead -56%`, `FullProj -54%`], **10.92x wall vs baseline**, **-87.0% NVMe**, **6/6 PASS bit-identical**) |
| **Round 22 (Q3, HC FP4×2 LUT)** | `4096a60` | **Apply 1-LDS `s_e2m1_pair[256]` LUT + bit-math E4M3 to fused `HC` `_t1` kernels** (`HC 10.36→7.04ms`) | **6/6** | **63.0** | **38.66** | 6350 | **10.57** | **10.82** | **10.78** | **96.0** / **10.10** tok/s / 19.0s | **KEPT** (**10.08 mean / 10.68 med / 11.01 peak tok/s**, **`96.47 ms/step`** [dense compute `96.3→28.95 ms/tok` = **3.33×**], **11.00x wall vs baseline**, **6/6 PASS bit-identical**) |
| **Round 23 (Q3, MoE Q3/Q2 Pair LUT)** | `40de432` | **`__shared__ s_q3_pair[64]` (256B) & `s_q2_pair[16]` (64B) 1-LDS BF16x2 LUTs in resident MoE kernels** (`MoE 67.52→28.67ms`) | **6/6** | **55.6** | **38.75** | **6322** | **19.18** | **13.55** | **18.15** | **95.1** / **16.49** tok/s / **16.9s** | **KEPT** (**15.16 mean / 15.02 med / 19.18 math / 18.15 utf8 tok/s**, **`57.72 ms/step`** [`MoE -57.5%`, `16.26 tok/s` bench], **12.46x wall vs baseline**, **6/6 PASS bit-identical**) |
| **Round 24 (Q3, MoE 4r/w + Router)** | `48fecdc` | **`ROWS_PER_WARP=4` in Q3/Q2 resident MoE (`gate_up` + `down`) + `launch_qwen4_bf16_gemv` router (no cuBLAS)** | **6/6** | **53.5** | 40.06 | 6341 | **17.88** | **14.10** | **17.94** | **98.7** / **15.92** tok/s / **16.5s** | **KEPT (FINAL CHAMPION — 15.78 MEAN / 16.57 MED / 19.18 PEAK TOK/S!)** (**15.78 mean / 16.57 med tok/s**, **`53.5 s` wall [12.94x vs baseline]**, **`16.5 s` `needle_2k`**, `mix-16` also **6/6 PASS** at `13.01 tok/s / 54.8 s`) |
| **Round 25 (Q3, `uint4` W_fp4)** | reverted | 2-group `uint4` (`LDG.E.128`) weight loads in `qwen4_nvfp4_w4a16_scaled_t1_kernel<4>` | 5/6* | 50.0 | 38.01 | 6394 | 18.13 | 19.16 | 17.35 | 99.1 / 15.81 / 16.5s | **REVERTED (PHYSICAL PLATEAU)** (`LinProj 10.10→10.71ms`, `LMHead 4.32→4.75ms`, `FullProj 2.96→3.10ms`: extra register pressure lowered `sm_87` occupancy; R24 `57.67 ms/step` is the hardware plateau) |
| **Round 26 (Q3, Opt 1: Fused Proj)** | `ba4c6e4` | **Multi-output `launch_qwen4_nvfp4_w4a16_scaled_multi_t1`** fusing `qkv+z` (30L) & `q+k+v+idx_qk` (10L), zero extra RAM | **6/6** | **49.2** | **38.23** | 6377 | **18.59** | **19.48** | **18.16** | **98.7** / **16.37** tok/s / **16.5s** | **KEPT** (**17.08 mean / 17.96 med / 19.48 code tok/s**, **`56.19 ms/step`** [`LinProj 10.10→9.84`, `FullProj 2.96→2.69`, `16.65` bench], **14.08x wall vs baseline**, **6/6 PASS bit-identical**) |
| **Round 27 (Q3, Opt 2: CUDA Graphs)** | `4726326` | **Per-layer `cudaGraphExec_t` (`stream_lin_pre_graphs[l]`)** capturing dense pre-MoE block across 28 linear layers (`T==1`) | **6/6** | **48.6** | 38.67 | **6319** | **18.49** | **19.98** | **18.22** | **98.6** / **16.64** tok/s / **16.5s** | **KEPT (FINAL CHAMPION — 17.21 MEAN / 19.98 CODE TOK/S, 48.6s WALL!)** (**17.21 mean / 17.99 med / 19.98 code [9/9] tok/s**, **`48.6 s` wall [14.25x vs baseline]**, **`-58 MiB` RSS**, **6/6 PASS bit-identical**) |
| **Round 28 (Opt 3: Zero-Copy Eval)** | benchmark | Micro-benchmark `memcpy` (`1.22 MiB` bounce → `cudaHostAllocMapped` vs `WC` vs `posix_memalign`) on Orin Nano | — | — | — | — | — | — | — | — | **SKIPPED (ROI < 3%)** (`cudaHostAllocMapped` already cached at **`12.67 GB/s`** = `0.094 ms/expert`; with R17 CQE overlap, unhidden `memcpy` is `~1.5–2.2 ms/tok`, not justifying breaking `.safetensors` zero-copy layout) |
| **Round 29 (Opt 4: DFlash2 UMA)** | `v4` | **Opt-in DFlash2 over `stream_experts`** (`RadixArk/Qwen4-35B-A3B-Dflash2`, NVFP4 draft freeing BF16, NVMe `embed_tokens`, 64K pruned NVFP4 `lm_head`, bit-exact `smallm` NVFP4 GEMM, `k=4`) | **6/6** | 53.7 | 49.67 | 6427 | 15.99 | **24.38** | 12.73 | **95.5** / 15.45 tok/s / 17.0s | **KEPT (OPT-IN CODE CHAMPION — 24.38 CODE / 20.40 DET TOK/S!)** (**6/6 PASS bit-identical**, **`24.38 tok/s` code [+22% vs R27]**, `20.40` determinism, `16.28` mean / `15.72` med, `2,427` Q3 slots in `6.06s` load, zero OOM; R27 stays default overall champion at `17.21` mean / `48.6s` wall) |

\* *In Baseline and Opt 1, `determinism` produced two semantically identical correct answers (`red, green, and blue`) differing only in markdown bold formatting.*  
† *In Round 1b, `determinism` passed bit-identically; `tool` turn 2 emitted a second valid `bash` tool call instead of prose under `reasoning_effort="off"`.*

---

## Diagnostic Sweeps (Single-Prompt `--bench-tokens 48 --profile`)

### NVMe Queue Depth (`WARPGRID_Q4_STREAM_THREADS`) & Pre-Gating Prefetch (`b05d7d6`)

| Config | Pool Slots | Hit Rate | Prefill (43 tok) | Decode (47 tok) | Stream I/O (s) | NVMe Read (GiB) | Notes |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| `io_threads=4`, `prefetch=off` | 2444 | 56.4% | 1.3 tok/s (34.0s) | 0.93 tok/s | 75.87 | 13.33 | Under-utilizes NVMe |
| `io_threads=8`, `prefetch=off` | 2487 | 57.0% | 9.6 tok/s (4.46s) | 1.01 tok/s | 42.09 | 13.14 | Default before Round 2 |
| **`io_threads=16`, `prefetch=off`** | 2480 | 57.3% | **9.6 tok/s** (avg 2 runs) | **1.23 tok/s** (1.32, 1.14) | **34.25** (avg) | **13.05** | **Sweet spot**: consistently faster than 8/24, no prefill contention |
| `io_threads=24`, `prefetch=off` | 2484 | 57.1% | 8.6 tok/s (5.01s) | 0.84 tok/s | 52.39 | 13.13 | Oversubscribed / NVMe contention |
| `io_threads=32`, `prefetch=off` | 2479 | 57.6% | 7.2 tok/s (10.1, 4.3) | 1.50 tok/s (1.86, 1.14) | 31.59 (avg) | 12.96 | High variance; hurts prefill on run 2 |
| `io_threads=8`, `prefetch=1` | 2489 | 68.4% | 9.7 tok/s (4.44s) | 0.72 tok/s | 62.36 (27.8+34.5) | 15.89 | **Rejected**: 42.3% pred accuracy (1604/3791) wastes NVMe BW |

---

## Round Details & Engineering Notes

### Baseline (`a6c35ac`)
- Reconciled `feat/jetson-integrated-memory` with upstream `v0.8.0` (`d28f1b3`).
- Fixed NVFP4 scale boost mismatch in `linear_proj()` / `linear_proj_on_stream()`: on-the-fly quantized dense weights (`launch_quantize_bf16_to_nvfp4`) carry `kNvfp4ScaleBoost` even when `B_bf16 == nullptr`, so added `Qwen4Nvfp4Weight::prequant` flag to distinguish pre-quantized checkpoints from on-the-fly quantized weights.
- Fixed dense compute latency (~1.7x faster across `LinProj`, `FullProj`, `Shared`, `LMHead`).

### Opt 1 (`062d40b`)
- Set `stream_direct_io = false` default on integrated GPUs (buffered I/O beat `O_DIRECT` by +30% decode and 2.3x prefill on WD Blue SN5100).
- Pre-resolved all `40 * 256 * 6` expert `SafetensorsFile::ResolvedSlice` entries and preloaded all `40 * 256 * 3` global scales (120 KiB) once at load time.
- Added persistent `Qwen4StreamIoPool` to eliminate per-layer `std::thread` creation/joining.

### Opt 2 (`1869fe1` → reverted in `4963792`)
- Tested pure LFU eviction with aging in `Qwen4ExpertSlotPool`.
- Proved via eval that high-frequency experts from earlier prompts (`math`/`code`/`tool`) caused cache staleness on domain switch (`needle_2k` decode dropped `0.97 -> 0.63 tok/s`). Reverted immediately per no-regression policy.

### Round 1b (`2b91b81` + `b05d7d6`)
- Synced `main` to `origin/main` (`b5969cc`, `v0.8.1+`).
- Released `d_nvfp4_dequant_scratch` (64 MiB) after `lm_head` chunk-quantization when `!dense_nvfp4_prequant`.
- Removed duplicate `max_chunk = std::min(max_chunk, 32)` clamp so `max_batch_tokens = 512` activated cleanly.
- Sorted `FastJob`s in `read_experts()` by `(shard_idx, file_offset)`.
### Round 2 (`fa00bb2`)
- Raised default `io_threads` from `8` → `16` based on NVMe queue-depth sweep.
- Implemented 2-queue scan-resistant LRU eviction with `age_rehits_after_load` (prefill hits/misses stay in cold queue; decode hits promote to LRU protected queue without LFU staleness).
- Reduced total NVMe reads further (`118.12 → 109.35 GiB`, `-7.4%`) and improved prefill on `math`/`code`/`tool`/`determinism`, with `tool` passing cleanly. NVFP4 decode plateaued at the NVMe bandwidth ceiling (`~1.0–1.36 tok/s`).

### Round 3 (`1526a6f` + `d95b980`)
- Added native `Q3_G32_SYM_FP8` support to `Qwen4ExpertStream` (`xstream`) on integrated/UMA GPUs (auto-detects `checkpoint_moe_q3`, uses `.weight_q3*` tensors and `launch_qwen4_moe_q3_resident`).
- Fixed `stream_experts` BF16 weight release to preserve `lin_in_proj_a`/`b` (releasing `lin_in_proj_ab` instead) when pre-quantized dense checkpoints have no stacked `qkvz`.
- Quantized `Qwen4-35B-A3B-NVFP4` → `Qwen4-35B-A3B-Q3` (`dense=2.200 GiB + moe=12.188 GiB = 14.388 GiB`, `cos=0.985–0.987`).
### Round 4 (`4baf811`)
- Added `launch_qwen4_moe_q3_prefill` (`qwen4_moe_q3_prefill_gate_up_kernel<8>` + `qwen4_moe_q3_prefill_down_kernel<8>`) reusing the deterministic `count_experts`/`prefix_sum`/`scatter_route`/`gather_x`/`scatter_add` pipeline.
- Result: **6/6 PASS**, total eval wall dropped **389.0s → 344.8s (-44.2s, 2.01x faster than baseline 692.5s)**, `needle_2k` prefill jumped `11.0 → 16.8 tok/s` (`-32.7s`), `math` decode hit **1.67 tok/s** and `code` decode hit **1.95 tok/s** (mean **1.41 tok/s** across all 6 gates, **68.56 GiB** NVMe).

### Round 5 (`d1c4241`) — Final Plateau
- Profiling 512-token Q3 prefill showed 25.55s GPU compute vs 5.60s NVMe I/O (82% scalar CUDA core compute).
- Implemented BF16 Tensor Core `wmma::mma_sync` Q3 prefill kernels (`qwen4_moe_q3_gate_up_wmma_kernel` + `qwen4_moe_q3_down_wmma_kernel` with `q4_dequant_16_q3_to_bf16_vec` in shared memory).
- Result: **6/6 PASS**, `needle_2k` prefill surged **16.8 → 62.7 tok/s (3.7x vs R4, 11.0x vs baseline)**, `needle_2k` wall dropped **127.8s → 62.4s**, total eval wall dropped **344.8s → 272.7s (-72.1s, 2.54x faster than baseline 692.5s)**, **68.21 GiB** NVMe (**4.32x less I/O**).
- Stopping point: both prefill (~1.13 GB/s NVMe + Tensor Cores) and decode (1.28–1.95 tok/s, 83.3/256 experts resident in 4 GiB) are now bounded by the Jetson Orin Nano's physical NVMe bandwidth and 8 GB unified memory without sacrificing output quality.

---

## v2 Optimization Campaign (`feat/jetson-qwen4-v2-optimizations`, Rounds 6–11)

Tested all 6 follow-up optimization proposals systematically on top of PR #92 (`3107aea`):

- **Round 6 — Cache-Aware Expert Skipping (`skip_miss_w=0.14`, `min_k=4`) — KEPT:** Drops non-resident experts below 14% normalized router weight during decode while keeping all resident experts and at least 4 experts/token, renormalizing kept weights. Doubled decode speed (`1.28 -> 2.85 tok/s`, `2.23x vs R5`), cut wall `272.7 -> 158.7 s`, cut NVMe `68.21 -> 49.36 GiB`, **6/6 PASS**.
- **Round 7 — Confidence-Gated Lookahead Prefetch (`min_w=0.14..0.25`, `max_k=1..3`) — REVERTED:** Confidence gating raised pre-gating accuracy from `42.3%` to `80–100%`, but total I/O time regressed `2.9–3.4x` (`1.70 s -> 4.98–5.83 s` over 48 tokens) because 1–2 expert prefetches stall the CPU/NVMe queue vs batched `acquire()`.
- **Round 9 — Single-DMA Contiguous Expert Read (`preadv`) — KEPT:** Detected all 6 tensors of each Q3 expert are already contiguous in `.safetensors` (1,277,964 B span, zero offline repacking). Replaced 6 `pread` syscalls per miss with 1 vectored `preadv` syscall. Jumped mean decode `2.85 -> 3.95 tok/s` (`3.09x vs R5`), wall `158.7 -> 136.1 s`, **6/6 PASS**.
- **Round 10 — Zero-Dependency Linux `io_uring` (`IORING_OP_READV`) — KEPT (NEW CHAMPION):** Direct `<linux/io_uring.h>` ring submits the entire expert miss batch in 1 `io_uring_enter` syscall, eliminating 16-thread pool wakeups/futex contention. Hit **`4.69 tok/s` mean decode (`4.93` median, `5.33` code, `5.10` math)** — **3.66x vs PR #92 Round 5**, **`126.5 s` total wall (5.47x vs original baseline)**, **`6327 MiB` peak RSS**, **6/6 PASS**.
- **Round 8 — Prompt-Lookup N-gram Speculative Decoding (`WARPGRID_Q4_PLD_K=4`) — REVERTED:** Exact SSM+PLE rollback passed **6/6**, but regressed decode `4.69 -> 3.83 tok/s` (`126.5 -> 151.6 s`) because 30-layer SSM verify snapshots consumed ~450 MiB (~370 fewer expert slots) and rejected drafts loaded extra experts. (Requires a dedicated lightweight neural draft model such as DFlash2 with >2.5 accepted tokens/step to pay for the snapshot RAM.)
- **Round 11 — `Q2_G32_SYM_FP8` (2.25 bpw, 4,769 slots = 46.6% resident) — REVERTED:** Reached `6.33 tok/s` (`95.3 s`, `19.55 GiB` NVMe) with skipping and `4.95 tok/s` (`111.8 s`) with full top-8 (`skip_miss_w=0.0`), but failed **3/6 quality gates** in both configs (`code` syntax corruption, `tool` missed call, `math` wrong answer in full top-8). Reverted Q2 kernels; `Q3_G32_SYM_FP8` + R6b + R9 + R10 remains the quality-preserving champion (**6/6 PASS, `4.69 tok/s` mean / `5.33` code, `126.5 s` wall**).

---

## v3 Optimization Campaign (`feat/jetson-qwen4-v3-optimizations`, Round 12+)

- **Round 12 — Dual-Pool Per-Layer Mixed `Q3+Q2_G32` Streaming (`0-3,36-39`: 8 Q3 + 32 Q2) — KEPT (NEW CHAMPION):**
  - Added per-layer format detection (`NVFP4` / `Q3_G32` / `Q2_G32`) and a dual-pool memory planner (`qwen4_plan_mixed_expert_stream`) that partitions available host-mapped UMA memory into separate Q3 (`1.22 MiB/slot`) and Q2 (`0.84 MiB/slot`) pools with equal slots-per-layer coverage (`~96.2 slots/layer` vs `83.3` pure Q3, `single_dma=yes(10240/10240)`, `io_uring=yes`), eliminating the 30.8% RAM waste a single-stride pool would incur while reusing the pure Q3 and Q2 CUDA/WMMA kernels per layer with zero branching overhead.
  - Added `scripts/qwen4/make_mixed_q3q2_dir.py` to assemble zero-copy symlinked mixed checkpoints from existing Q3 and Q2 directories in <1 second.
  - **Empirical sensitivity sweep (Pareto frontier):**
    - `0-1,38-39` (4 Q3 + 36 Q2): `6.20 tok/s`, **3/6 FAIL** (`math`, `code`, `needle_2k` failed — first full-attention layer L3 needs Q3).
    - `0-3,38-39` (6 Q3 + 34 Q2): `6.11 tok/s`, **4/6 FAIL** (keeping L0–L3 fixed `math` and `needle_2k`, but dropping L36–L37 broke `code` and `tool`).
    - **`0-3,36-39` (8 Q3 + 32 Q2 — NEW CHAMPION):** **`6.03 tok/s` mean decode (`6.05` median, `6.24` code, `6.12` math, `6.07` utf8)**, **`87.2 tok/s` `needle_2k` prefill**, **`100.6 s` total 6-gate wall (6.88x vs original baseline, +28.6% decode vs R10)**, **`32.41 GiB` NVMe (-59.6% vs R10)**, `6439 MiB` peak RSS, **6/6 PASS** (9/9 code unit tests, exact bash tool call, 2/2 needles, bit-identical determinism).
    - `0-5,34-39` (12 Q3 + 28 Q2): `5.57 tok/s` mean (`5.74` median), `112.2 s` wall, `39.30 GiB` NVMe, `6222 MiB` peak RSS, **6/6 PASS** (validated higher-margin fallback).

---

## v4 Optimization Campaign (`feat/jetson-qwen4-v4-optimizations`, Round 13+)

- **Hardware / System Upgrade (`MAXN_SUPER` + JetPack 7.2.2 / L4T 39.2.2):**
  - Switched Jetson Orin Nano from `25W` (`ID=1`) to `MAXN_SUPER` (`ID=2`) + `jetson_clocks` (6× CPU @ `1.728 GHz`, GPU @ `1.02 GHz`, EMC/LPDDR5 @ `3.20 GHz`) and upgraded L4T `39.2.1 → 39.2.2` / `nvidia-jetpack 7.2.1 → 7.2.2` (CUDA Toolkit remains `13.2.86` on `r39.2`).
  - Pure Q3 (R10 buffered) jumped `4.69 → 5.05 tok/s` (`5.39` median, `5.87` code), wall `126.5 → 112.8 s`, **6/6 PASS**.
- **Round 13 — `io_uring` Turbo (`IORING_REGISTER_FILES` + `IORING_REGISTER_BUFFERS` / `IORING_OP_READ_FIXED` + `IORING_SETUP_COOP_TASKRUN` + `O_DIRECT=yes` default on UMA+Linux) — KEPT:**
  - Exposed `fd_direct` on `SafetensorsFile::ResolvedSlice` and `Qwen4ContiguousExpert`, registered all unique shard FDs (`IOSQE_FIXED_FILE`), and added 16 × 4 KiB-aligned registered bounce buffers (`~20 MiB` total, well within `ulimit -l`) so `O_DIRECT` now flows through single-DMA `io_uring` (`IORING_OP_READ_FIXED`) instead of falling back to the legacy 6-read `pread_batch` pool.
  - Replaced `IORING_SETUP_SINGLE_ISSUER | IORING_SETUP_DEFER_TASKRUN` with `IORING_SETUP_COOP_TASKRUN` so rings initialized on the `main` thread during `load()` work cleanly from the HTTP server's worker thread (`SINGLE_ISSUER` returned `-EEXIST` across threads). `IORING_SETUP_IOPOLL` timed out because `nvme0n1/queue/io_poll=0` on Tegra and remains disabled by default.
  - **Diagnostic sweep (`--bench --bench-tokens 48 --profile`, Q3 pure, `MAXN_SUPER`):**
    - Baseline R10 buffered: `Prefill 5.622s (6.8 tok/s)`, `Decode 5.59 tok/s (MoE 78.35 ms, PLE 2.96 ms)`
    - `O_DIRECT + READ_FIXED + REG_FILES`: **`Prefill 4.506s (8.4 tok/s, +24%)`**, **`Decode 5.74 tok/s (MoE 74.70 ms, PLE 2.05 ms [-31%])`**
  - **Full 6-gate eval (Pure Q3, `MAXN_SUPER` + JP 7.2.2):** **6/6 PASS**, **`5.61 tok/s` mean decode (`5.79` median, `6.09` code, `5.83` math)**, **`85.1 tok/s` `needle_2k` prefill (+54% vs buffered)**, **`91.9 s` wall (-18.5% vs buffered, 7.54× vs baseline)**, **`46.99 GiB` NVMe (-41.3% vs buffered — eliminated Linux page-cache readahead amplification)**, **`6206 MiB` peak RSS (-200 MiB)**.
  - **Mixed `Q3+Q2` note under `MAXN_SUPER` + larger post-reboot UMA pool (`3995` vs `3847` slots):** `R12d` (`0-5,34-39`) reached **`6.68–6.70 tok/s`** (`6.94` code, `94.0–112.6 tok/s` prefill, `80.1–88.1 s` wall, `25.8–28.8 GiB` NVMe) and `R12a` (`0-3,36-39`) reached **`6.83 tok/s`** (`7.02` code, **`116.4 tok/s`** prefill, `24.95 GiB` NVMe), but `skip_miss_w=0.14` cache-state sensitivity caused `tool`/`determinism` flakiness on the mixed checkpoints (`5/6` on `R12d` with `**bold**` diff only). Stabilizing `skip_miss_w` / pool-size determinism on mixed checkpoints is a clear follow-up item alongside Frente 2 (`shared_expert` + `io_uring` CPU/GPU overlap).
- **Post-`main` merge verification (`663a298`, synced with `origin/main` `0988646` — PR #105, #107, #111):**
  - Clean `sm_87` build and `260/260` host tests passing on Jetson (`MAXN_SUPER`).
  - Pure Q3 eval: **6/6 PASS**, `5.64 tok/s` mean (`5.82` median, `6.07` code, `86.3` `needle_2k` prefill), `89.4 s` wall, `44.44 GiB` NVMe.
  - `--bench --bench-tokens 48 --profile` revealed a regime shift: **`96.3 ms/tok` (56.5%) was dense compute + overhead** (`LinProj 37.87 ms`, `LMHead 18.41 ms`, `HC 18.35 ms`, `FullProj 10.83 ms`, `Shared 6.25 ms`) vs `74.14 ms` MoE (`total=170.46 ms/step`). All pre-quantized NVFP4 dense layers flowed through a scalar `qwen4_nvfp4_w4a16_scaled_kernel` bottlenecked by software FP8 E4M3 decode, dynamic constant-memory E2M1 LUT stalls, and unvectorized 16-bit `X` loads.
- **Round 14 — Vectorized `sm_87` NVFP4 W4A16 GEMV (`qwen4_nvfp4_w4a16_scaled_t1_kernel`) — KEPT (NEW PURE-Q3 CHAMPION):**
  - Replaced dynamic `kLut[16]` in `q4_e2m1_to_f32` with bit-exact ALU bit-math (zero constant-memory stalls).
  - Added specialized `M == 1` decode kernel `qwen4_nvfp4_w4a16_scaled_t1_kernel<ROWS_PER_WARP>` (`4` rows/warp for `N >= 512`, `1` row/warp for `N < 512`): 1 KiB `__shared__ float s_e4m3[256]` LUT eliminating Ampere software FP8 decode, 128-bit `uint4` `__ldg` loads for `X` reused across 4 output rows, and 4× MLP on `W_fp4`/`W_sc`. Also vectorized the `M > 1` path.
  - **`--bench --bench-tokens 48 --profile` (Pure Q3, `MAXN_SUPER`):**
    - `LinProj`: **`37.87 → 22.22 ms (-41.3%)`**
    - `LMHead`: **`18.41 → 10.15 ms (-44.9%)`**
    - `FullProj`: **`10.83 → 6.51 ms (-39.9%)`**
    - `HC`: **`18.35 → 15.99 ms (-12.9%)`**
    - `Shared`: **`6.25 → 4.78 ms (-23.5%)`**
    - `total`: **`170.46 → 139.56 ms/step (-30.9 ms/tok)`**, bench decode **`5.77 → 7.02 tok/s (+21.7%)`**.
  - **Full 6-gate eval (Pure Q3):** **`6.86 tok/s` mean (`7.04` median, `7.54` code, `7.24` math, `6.86` `needle_2k`)**, **`81.7 s` wall (8.48× vs baseline)**, `45.63 GiB` NVMe, `6320 MiB` peak RSS. All 5 semantic gates passed cleanly (9/9 code tests, 2/2 needles, exact `ls -la /tmp` tool call, `323`, UTF-8); `determinism` differed only by `" (RGB)"` suffix due to `skip_miss_w=0.14` cache state.
- **Round 15 — `shared_expert` × `stream_moe` GPU/IO Overlap + Fused Pre-Quantized NVFP4 HC — KEPT (NEW PURE-Q3 CHAMPION):**
  - Enqueued `shared_expert` (`gate`/`up`/`swiglu`/`down`/`glogit`) onto `aux_stream` *before* `stream_moe()` in `forward_hidden()` (`T <= 7`), overlapping the entire shared expert with the router sync + `io_uring` NVMe read.
  - Parameterized `launch_qwen4_hc_down_silu_inj_nvfp4` and `launch_qwen4_hc_up_mix_nvfp4` with `inv_scale` (enabling fused HC for pre-quantized NVFP4 checkpoints), added 1 KiB `__shared__ float s_e4m3[256]` LUT, and switched `_t1` accumulators from FP16 to native Ampere BF16x2 (`q4_e2m1x2_to_bf16x2` + `__hfma2`) — eliminating 240 kernel launches and 80 cuBLAS calls per token.
  - **`--bench --bench-tokens 48 --profile` (Pure Q3, `MAXN_SUPER`):**
    - `Shared`: **`4.78 → 0.51 ms (-89.3%)`**
    - `HC`: **`15.99 → 10.44 ms (-34.7%)`**
    - `total`: **`139.56 → 128.58 ms/step (-10.98 ms/tok; -41.88 ms/tok cumulative vs post-merge)`**, bench decode **`7.02 → 7.55 tok/s (+30.8% vs post-merge)`**.
  - **Full 6-gate eval (Pure Q3):** **6/6 PASS (bit-identical)**, **`6.96 tok/s` mean (`7.37` median, `8.05` code, `7.71` math, `7.39` utf8, `7.34` `needle_2k`)**, **`80.8 s` wall (8.57× vs baseline)**, `45.18 GiB` NVMe, `6320 MiB` peak RSS.
- **Round 16 — Native Ampere BF16x2 `__hfma2` in NVFP4 GEMV + Precision-Aware Mixed Skip Guard — KEPT (NEW PURE-Q3 CHAMPION):**
  - Switched intra-group dot16 in `qwen4_nvfp4_w4a16_scaled_t1_kernel` (and `M > 1` path) from FP32 `fmaf` + `float2 xf[8]` to native Ampere `__nv_bfloat162` (`q4_e2m1x2_to_bf16x2` + `__hfma2`), halving `X` register pressure (8 vs 16 regs) while keeping FP32 inter-group accumulation and warp reduction.
  - Added precision-aware skip guard in `stream_moe()`: in mixed `Q3+Q2` checkpoints (`xs.q2.pool != nullptr`), Q3 edge layers (`fmt == 1`) disable miss skipping (`layer_skip_w = 0.0f`).
  - **`--bench --bench-tokens 48 --profile` (Pure Q3, `MAXN_SUPER`):** `LinProj 22.25 → 21.57 ms`, `LMHead 10.15 → 9.83 ms`, `FullProj 6.52 → 6.36 ms`, `total 128.58 → 126.92 ms/step` (`7.65 tok/s` bench decode).
  - **Full 6-gate eval (Pure Q3):** **`7.41 tok/s` mean (`7.67` median, `8.09` code, `7.79` math, `7.55` utf8, `7.40` `needle_2k`, `86.3` prefill)** — **+31.4% vs post-merge (`5.64 tok/s`)**; all 5 semantic gates passed cleanly (`determinism` differed only by `" (RGB)"` suffix under `skip_miss_w=0.14`).
  - **Full 6-gate eval (Mixed R12d, `12 Q3 + 28 Q2`):** **`8.13 tok/s` mean (`8.21` median, `8.57` math, `8.41` code, `111.1` `needle_2k` prefill)**, **`66.7 s` wall (10.38× vs baseline)**, `32.40 GiB` NVMe, `determinism` bit-identical PASS; `tool` still failed under Q2 `skip_miss_w=0.14`.
- **Round 17 — Streaming CQE `memcpy` (`io_uring` `min_complete=1`) + Split Hit/Miss GPU×NVMe MoE Overlap — KEPT (NEW PURE-Q3 CHAMPION):**
  - Added `Qwen4IoUringReader::read_fixed_batch_cb()` with `min_complete=1` so each expert's 1.22 MiB bounce-to-pool `memcpy` runs immediately as its CQE completes, overlapping CPU copy with ongoing NVMe DMA for remaining misses.
  - Added `accumulate` mode to `launch_qwen4_moe_q3_resident` and `launch_qwen4_moe_q2_resident`, and split `stream_moe()` decode (`T == 1`) into resident hits (launched on GPU *before* `read_experts()` alongside `shared_expert` on `aux_stream`) + misses (accumulated after `read_experts()` completes). Safe because `Qwen4ExpertSlotPool::acquire()` pins all hits before picking eviction victims.
  - **`--bench --bench-tokens 48 --profile` (Pure Q3, `MAXN_SUPER`):** total `io` dropped **`2980.3 → 2132.2 ms (-28.5%)`**, prefill jumped **`8.4 → 10.4 tok/s (+23.8%)`**, `MoE` dropped **`74.03 → 70.25 ms`**, `total` dropped **`126.92 → 123.63 ms/step`** (`7.85 tok/s` bench decode).
  - **Full 6-gate eval (Pure Q3):** **`8.08 tok/s` mean (`8.34` median, `8.70` utf8, `8.48` code, `8.20` math, `8.06` `needle_2k`, `96.0` prefill)** — **+43.3% vs post-merge (`5.64 tok/s`)**, **`74.4 s` wall (9.31× vs baseline)**; all 5 semantic gates passed cleanly (`determinism` differed only by parenthetical RGB explanation under `skip_miss_w=0.14`).
  - **Full 6-gate eval (Mixed R12d, `12 Q3 + 28 Q2`):** **`9.10 tok/s` mean (`9.17` median, `9.38` determinism, `9.35` math, `9.25` code, `118.3` `needle_2k` prefill)**, **`62.4 s` wall (11.1× vs baseline)**, `34.80 GiB` NVMe, `6130 MiB` peak RSS.
- **Round 18 — Persisted Cold-MoE Frequency Profile & Startup Prewarm (`cold_moe_cache.hpp`) — KEPT (NEW PURE-Q3 CHAMPION):**
  - Wired `Qwen4ExpertSlotPool` (`expert_freq_`, `seed_freq()`, `seed_prewarm()`) into upstream `cold_moe_cache.hpp` (PR #107): computes a model/layout FNV-1a fingerprint, persists frequency profiles to `default_expert_freq_profile_path` (periodic every 8,192 ops + destructor), and prewarms free pool slots at startup via LBA-sorted `io_uring` (`3101` experts / `3.69 GiB` in `2.22 s`) with `slot_rehits_=1`.
  - **`--bench --bench-tokens 48 --profile` (Warm Startup, Pure Q3):**
    - Hit rate jumped **`57.2% → 76.8%` (+19.6 pp)** from token 1.
    - First-prompt prefill surged **`10.4 → 17.5 tok/s (+68.3%)`**.
    - `MoE` dropped **`70.25 → 67.04 ms`**, `total` broke 120 ms (**`119.93 ms/step`**), bench decode hit **`8.08 tok/s`**.
  - **Full 6-gate eval (Pure Q3):** **6/6 PASS (bit-identical)** on both cold (`72.0 s` wall, `8.35` med, `97.8` prefill) and warm (`76.2 s` wall, `8.20` med, **`98.4 tok/s` `needle_2k` prefill**, `18.4 s` `needle_2k` wall, **`math` prefill `11.5 → 19.5 tok/s` & NVMe `-51.2%`**, total NVMe **`39.35 GiB` [-14.0% vs R17, -86.7% vs baseline]**).
- **Round 19 — Mixed `Q3+Q2` Exact Top-8 Default (`skip_miss_w=0.00`) — KEPT (NEW OVERALL CHAMPION):**
  - Empirical sweep on `R12d` (`12 Q3 + 28 Q2`) and `mix-16` (`16 Q3 + 24 Q2`) with R14–R18 active:
    - `R12d` `skip_miss_w=0.10`: `8.52 tok/s`, `66.5 s` wall, `123.2 tok/s` prefill, 5/6 (`tool` FAIL).
    - `R12d` `skip_miss_w=0.08`: `8.40 tok/s`, `63.9 s` wall, `124.6 tok/s` prefill, 5/6 (`tool` FAIL).
    - **`mix-16` (`16 Q3 + 24 Q2`) — ROCK-SOLID MIXED CHAMPION (2/2 runs 6/6 PASS):**
      - `skip_miss_w=0.10`: **`8.28 tok/s`** (`8.31` med), `69.3 s` wall, `120.2 tok/s` prefill, **6/6 PASS (bit-identical)**.
      - `skip_miss_w=0.00` (new default, zero env vars): **`8.10 tok/s`** (`8.04` med, `8.54` code, `8.29` math, `7.96` tool), **`119.7 tok/s` `needle_2k` prefill (21.0× vs baseline)**, **`70.4 s` wall (9.84× vs baseline)**, `6211 MiB` peak RSS, **6/6 PASS (bit-identical)**.
    - **`R12d` (`12 Q3 + 28 Q2`) `skip_miss_w=0.00`:** hit **`8.40 tok/s` mean (`8.42` med, `8.83` code, `125.5 tok/s` prefill, `65.5 s` wall [10.57× vs baseline], 6/6 PASS)** on run 1, but `tool` oscillated on re-run (`5/6`) due to intermediate BF16 rounding sensitivity in split hit/miss accumulation on Q2 layers. `mix-16` is therefore the recommended 6/6 mixed checkpoint (with Pure Q3 at `7.62–8.08 tok/s` / `6/6 PASS` as the zero-Q2 baseline).
  - Set `xs.skip_miss_weight = checkpoint_moe_mixed_q3_q2 ? 0.0f : 0.14f` in `setup_expert_stream()` (still overridable via `WARPGRID_Q4_SKIP_MISS_WEIGHT`).
- **Round 20 — FP32 Split Hit/Miss Scratch + Vectorized Q3/Q2 Resident MoE (Diagnostic):**
  - Reused `d_moe_down_sorted` (8 KiB) as an FP32 accumulator between hits and misses in `stream_moe()` so split hit/miss has zero intermediate BF16 rounding.
  - Pure Q3 reached **`7.93 tok/s` mean (`8.21` med, `99.0 tok/s` `needle_2k` prefill, `78.9%` warm hit rate, `17.8 tok/s` 1st-prompt prefill)**, but populating `__shared__ s_e4m3[256]` + `__syncthreads()` inside short `num_groups=24` Q3/Q2 `down` loops added `+2.06 ms` (`MoE 67.04 → 69.10 ms`). Kept the FP32 split scratch and superseded `s_e4m3[256]` with pure bit-math E4M3 decode in Round 21.
- **Round 21 — Bit-Math FP8 E4M3 Decode + 1-LDS `s_e2m1_pair[256]` FP4×2→BF16×2 LUT — KEPT (NEW OVERALL CHAMPION — >10 TOK/S PURE Q3!):**
  - Replaced `<cuda_fp8.h>` software `__nv_fp8_e4m3` conversion in `q4_fp8_e4m3_to_f32()` with pure 4-instruction bit-math (eliminating software FP8 stalls across the entire CUDA codebase and removing per-block `s_e4m3[256]` + `__syncthreads()` from Q3/Q2 resident MoE kernels).
  - Replaced 16-nibble ALU E2M1 decode in `qwen4_nvfp4_w4a16_scaled_t1_kernel` (and `M > 1`) with a 1 KiB `__shared__ uint32_t s_e2m1_pair[256]` LUT that decodes 2 FP4 weights directly to `__nv_bfloat162` in 1 `LDS` instruction (~5× fewer ALU ops per group).
  - **`--bench --bench-tokens 48 --profile` (Warm Pure Q3, `MAXN_SUPER`):**
    - `LinProj`: **`21.57 → 10.08 ms (-53.3%)`**
    - `LMHead`: **`9.83 → 4.32 ms (-56.1%, 63.2 GB/s effective LPDDR5!)`**
    - `FullProj`: **`6.36 → 2.95 ms (-53.6%)`**
    - `MoE`: **`69.10 → 67.71 ms`**
    - **`total`: `122.80 → 99.93 ms/step (-22.87 ms/tok, sub-100ms!)`**, bench decode **`7.89 → 9.64 tok/s (+22.2%)`**.
  - **Full 6-gate eval (Pure Q3):** **6/6 PASS (bit-identical)**, **`9.79 tok/s` mean (`10.33` median, `10.69` determinism, `10.55` code, `10.40` utf8, `10.25` math, `9.75` `needle_2k`)**, **`63.4 s` wall (10.92× vs baseline)**, **`38.41 GiB` NVMe (-87.0% vs baseline)**, `6343 MiB` peak RSS. (`mix-16` also passed **6/6 PASS** with `10.53` code / `9.77` tool, though hit transient thermal/NVMe throttling after 4 consecutive full evals.)
- **Round 22 — 1-LDS `s_e2m1_pair[256]` LUT + Bit-Math E4M3 in Fused `HC` `_t1` Kernels — KEPT (NEW OVERALL CHAMPION — >10 TOK/S MEAN PURE Q3!):**
  - Applied the same 1 KiB `__shared__ uint32_t s_e2m1_pair[256]` LUT + inline bit-math `q4_fp8_e4m3_to_f32()` to `qwen4_hc_down_silu_inj_nvfp4_t1_kernel` and `qwen4_hc_up_mix_nvfp4_t1_kernel`.
  - **`--bench --bench-tokens 48 --profile` (Warm Pure Q3, `MAXN_SUPER`):** `HC` dropped **`10.36 → 7.04 ms (-32.0%)`**, `total` dropped **`99.93 → 96.47 ms/step`** (`9.95 tok/s` bench decode). Total non-MoE dense compute + overhead is now **`28.95 ms/tok`** (down **3.33×** from `96.34 ms/tok` at the start of v4).
  - **Full 6-gate eval (Pure Q3):** **6/6 PASS (bit-identical)**, **`10.08 tok/s` mean (`10.68` median, `11.01` determinism, `10.82` code, `10.78` utf8, `10.57` math, `10.10` `needle_2k`, `7.18` tool)**, **`63.0 s` wall (11.00× vs baseline)**, **`38.66 GiB` NVMe (-86.9% vs baseline)**, `6350 MiB` peak RSS.
- **Round 23 — 1-LDS `s_q3_pair[64]` & `s_q2_pair[16]` BF16x2 LUTs in Resident MoE Kernels — KEPT (NEW OVERALL CHAMPION — 15.16 MEAN / 19.18 PEAK TOK/S!):**
  - Eliminated `__constant__` memory serialization on `kQ4Q3LmLutDev[8]` and `kQ4Q2LmLutDev[4]` in `qwen4_moe_q{3,2}_resident_{gate_up,down}_kernel` by populating a 256-byte `__shared__ uint32_t s_q3_pair[64]` (64B `s_q2_pair[16]`) LUT mapping 2 weights directly to `__nv_bfloat162`, keeping `x`/`act_buf` in `uint4` `__ldg` BF16x2 registers, and executing native Ampere `__hfma2` with FP32 inter-group accumulation.
  - **`--bench --bench-tokens 48 --profile` (Warm Pure Q3, `MAXN_SUPER`):**
    - `MoE`: **`67.52 → 28.67 ms (-57.5%, -38.85 ms/tok!)`**
    - **`total`: `96.47 → 57.72 ms/step`**, bench decode **`9.95 → 16.26 tok/s (+63.4%)`**.
  - **Full 6-gate eval (Pure Q3):** **6/6 PASS (bit-identical)**, **`15.16 tok/s` mean (`15.02` median, `19.18` math, `18.15` utf8, `16.49` `needle_2k`, `13.55` code, `12.48` tool, `11.13` determinism)**, **`55.6 s` wall (12.46× vs baseline)**, **`38.75 GiB` NVMe (-86.9% vs baseline)**, `6322 MiB` peak RSS. (`mix-16` cold-rested R22 reference also verified **6/6 PASS** at `9.48 tok/s` mean / `10.89` code / `118.9 tok/s` prefill.)
- **Round 24 — `ROWS_PER_WARP=4` in Q3/Q2 Resident MoE + Non-cuBLAS Router GEMV — KEPT (NEW OVERALL CHAMPION — 15.78 MEAN / 16.57 MED TOK/S!):**
  - Templated `qwen4_moe_q{3,2}_resident_{gate_up,down}_kernel<4>` so each warp reuses `x`/`act_buf` `uint4` loads across 4 consecutive output rows (`4×` less activation traffic), and replaced 40 per-token `cublasGemmEx` router calls in `stream_moe(T==1)` with `launch_qwen4_bf16_gemv`.
  - **Full 6-gate eval (Pure Q3):** **6/6 PASS (bit-identical)**, **`15.78 tok/s` mean (`16.57` median, `17.94` utf8, `17.88` math, `17.22` determinism, `15.92` `needle_2k`, `14.10` code, `11.63` tool)**, **`53.5 s` wall (12.94× vs baseline)**, **`98.7 tok/s` `needle_2k` prefill (`16.5 s` wall)**, `40.06 GiB` NVMe, `6341 MiB` peak RSS.
  - **Full 6-gate eval (`mix-16`):** **6/6 PASS (bit-identical)**, **`13.01 tok/s` mean (`15.71` code)**, `54.8 s` wall, `105.9 tok/s` prefill, `6139 MiB` peak RSS — confirming Pure Q3 + R14–R24 is now strictly faster and higher quality than mixed Q3+Q2.
- **Round 25 — 2-Group `uint4` (`LDG.E.128`) `W_fp4` Loads in NVFP4 GEMV — REVERTED (PHYSICAL PLATEAU REACHED):**
  - Doubling per-iteration weight loads from `uint2` (`LDG.E.64`) to `uint4` (`LDG.E.128`) increased register pressure (`4× uint4` X + `4× uint4` W) and lowered `sm_87` warp occupancy, regressing every NVFP4 GEMV stage in `--profile` (`LinProj 10.10 → 10.71 ms`, `LMHead 4.32 → 4.75 ms`, `FullProj 2.96 → 3.10 ms`). Reverted immediately.
  - **Final v4 Hardware Plateau (`48fecdc`, Pure Q3, `MAXN_SUPER`, `sm_87`):** **`57.67 ms/step`** (`16.25 tok/s` bench, **`15.78 tok/s` mean / `16.57` median / `17.94–19.18` peak across 6 gates**, **`53.5 s` wall [12.94× vs baseline]**, **6/6 PASS bit-identical**):
    - `MoE`: `28.30 ms` (49.1% — NVMe `io_uring` `O_DIRECT` + `READ_FIXED` + streaming CQE + split hit/miss + 1-LDS Q3 pair LUT)
    - `LinProj + FullProj + LMHead + HC`: `24.41 ms` (42.3% — near Jetson Orin Nano LPDDR5 sustained ceiling)
    - `DeltaNet + PLE + FullAttn + Shared`: `4.96 ms` (8.6% — `Shared` overlapped down to `0.50 ms`)
  - **Stopping point:** both dense compute (`96.3 → 29.4 ms/tok`, **3.28× faster**) and MoE (`74.1 → 28.3 ms/tok`, **2.62× faster**) have reached the physical LPDDR5 + NVMe bandwidth ceiling of the 8 GB Jetson Orin Nano for single-token autoregressive decode. Further gains require architectural/algorithmic changes outside single-token decode (e.g., a lightweight neural draft model such as DFlash2).
- **Round 26 (Option 1) — Fused Multi-Output NVFP4 Projections (`qkv+z` & `q+k+v+idx_qk`) — KEPT (NEW OVERALL CHAMPION — 17.08 MEAN / 19.48 PEAK TOK/S, SUB-50s WALL!):**
  - Added `launch_qwen4_nvfp4_w4a16_scaled_multi_t1` sharing input `d_mixed` across up to 4 matrices with independent `global_scale` and zero extra weight RAM (`qkv+z` in 30 linear layers, `q+k+v+idx_qk` in 10 full layers; kept `gemm_bf16` on `lin_in_proj_a/b` after verifying a 1-ULP `is_prime(4)` diff with custom `bf16_gemv_pair`).
  - **`--bench --bench-tokens 48 --profile` (Warm Pure Q3, `MAXN_SUPER`):** `LinProj 10.10 → 9.84 ms`, `FullProj 2.96 → 2.69 ms`, `total 57.67 → 56.19 ms/step` (`16.65 tok/s` bench decode).
  - **Full 6-gate eval (Pure Q3):** **6/6 PASS (bit-identical)**, **`17.08 tok/s` mean (`17.96` median, `19.48` code [9/9], `18.59` math, `18.16` utf8, `17.76` determinism, `16.37` `needle_2k`, `12.12` tool)**, **`49.2 s` wall (14.08× vs baseline — sub-50s!)**, **`38.23 GiB` NVMe (-87.0% vs baseline)**, `6377 MiB` peak RSS.
- **Round 27 (Option 2) — Per-Layer CUDA Graphs (`stream_lin_pre_graphs`) on Dense Linear Pre-MoE Blocks — KEPT (NEW OVERALL CHAMPION — 17.21 MEAN / 19.98 CODE TOK/S, 48.6s WALL!):**
  - Captured the entire static dense pre-MoE block (`HC attn + LinProj + causal_conv1d + DeltaNet + rmsnorm_gated + lin_out + HC inject + HC mlp`) in 1 `cudaGraphExec_t` per layer across the 28 non-PLE linear-attention layers (`stream_experts && T == 1 && slot_id == 0`), eliminating ~350 individual kernel/cuBLAS host launches per token.
  - **Full 6-gate eval (Pure Q3):** **6/6 PASS (bit-identical)**, **`17.21 tok/s` mean (`17.99` median, `19.98` code [9/9], `18.49` math, `18.22` utf8, `17.76` determinism, `16.64` `needle_2k`, `12.13` tool)**, **`48.6 s` wall (14.25× vs baseline)**, `38.67 GiB` NVMe, `6319 MiB` peak RSS (`-58 MiB`).
- **Round 28 (Option 3) — Zero-Copy NVMe → Pool (`O_DIRECT` Bounce `memcpy` Audit) — SKIPPED (ROI < 3%):**
  - Benchmarked `1.22 MiB` `std::memcpy` directly on Jetson Orin Nano (`MAXN_SUPER`): `cudaHostAllocMapped` is already cached at **`12.67 GB/s` (`0.0940 ms/expert`)**, matching `posix_memalign` (`12.81 GB/s`) and beating `WriteCombined` (`8.28 GB/s`).
  - Because `read_fixed_batch_cb` (R17) already overlaps `cnt-1` copies with NVMe DMA and decode averages `<1` miss/layer under `77%` hit rate + `skip_miss_w=0.14`, the unhidden `memcpy` ceiling is only `~1.5–2.2 ms/tok` (~3%). Repacking 12.2 GiB into a proprietary 4 KiB-aligned AoS file + rewriting all MoE kernels does not justify breaking standard `.safetensors` compatibility.
- **Round 29 (Option 4) — Opt-in Neural Speculative Decoding (`DFlash2`) on 8 GB UMA — KEPT (OPT-IN CODE CHAMPION: 24.38 TOK/S CODE, 6/6 PASS, ZERO OOM!):**
  - Downloaded `RadixArk/Qwen4-35B-A3B-Dflash2` (`754 MiB` BF16, 5 layers, `block_size=8`, `target_layer_ids=[19,23,27,31,35]`) and implemented full UMA streaming support in `dflash2.hpp`, `dflash2.cu`, `model.cu`, and `kernels.cu`:
    1. **Zero BF16 `embed_tokens` / `lm_head` overhead:** streams `anchor_tok` (`4 KiB` `pread`) + caches `mask_id` (`4 KiB`) via `q4df_embed_block_stream_kernel` (compatible with DFlash2 CUDA Graphs), and gathers the 64K pruned `lm_head` directly from pre-quantized `lm_head_fp4` (`72 MiB`, zero BF16 copy).
    2. **Memory diet:** frees BF16 draft weights (`q/o/gate/up/down/conv_proj/sel_hproj`) immediately after on-the-fly NVFP4 quantization (`~700 MiB` saved) and sizes `verify_ssm_snaps` by `draft_k` instead of hardcoded `7`, leaving **`2,427` resident Q3 expert slots (`2.89 GiB` UMA)** in `6.06 s` load with zero OOM.
    3. **Bit-exact `qwen4_nvfp4_w4a16_scaled_smallm_kernel` (`M=2..8`):** loads `W_fp4` + `W_sc` once per row `n` and reuses decoded `BF16x2` weights across all `M` verify/draft tokens (`LinProj 47.43 → 31.33 ms`, `FullProj 13.45 → 8.95 ms`; bench `k=4`: `accept=13/16 [81.2%]`, `mean_a=4.25 tok/step`, `draft=12.32 ms`, `18.69 tok/s`).
  - **Full 6-gate eval (`--dflash2 ... --draft-k 4`, Pure Q3):** **6/6 PASS (bit-identical)**, **`24.38 tok/s` code [9/9, `7.2 s` wall, +22.0% vs R27]**, **`20.40 tok/s` determinism [+14.9% vs R27]**, `15.99` math, `15.45` `needle_2k` (`95.5` prefill), `12.73` utf8, `8.72` tool → **`16.28 tok/s` mean (`15.72` median)**, `53.7 s` wall, `49.67 GiB` NVMe, `6427 MiB` peak RSS. (`--draft-k 5` reached `43.5 s` wall / `24.25 tok/s` code but failed `tool` turn 2 `5/6`; `--draft-k 4` is the validated 6/6 opt-in config, while R27 remains the default overall 6-gate champion at `17.21` mean / `48.6 s` wall.)




