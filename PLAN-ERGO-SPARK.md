# Ergo-1.1T-EXL3-2.50bpw Optimization Plan & Experiment Log (2× DGX Spark TP=2)

**Target:** Maximize single-user (`c1`) decode `tok/s` and TTFT for `Ergo-1.1T-EXL3-2.50bpw` on 2× DGX Spark (`10.1.1.59` & `10.1.1.53`, 121.7 GiB unified RAM each, RoCE RDMA `rocep1s0f0`, `--max-seq 65536`), keeping ≥5–6 GiB OS `available` RAM on both nodes, lossless quality, and `--dashboard` enabled.

**Harness:** Standardized 6-sample warm decode benchmark (`scripts` / inline Python harness on `10.1.1.59:8888`, `temperature=0`, `max_tokens=96` across 6 coding prompts after warmup), reporting **median decode `tok/s`**, **median TTFT**, `cold_moe` VRAM hit rate, NVMe MiB/tok, and OS `available` RAM on both Sparks.

## Experiment Log

| Run | Date | Lever / Change | Median Decode (`tok/s`) | Median TTFT (`s`) | VRAM Hit % | OS Avail (`.59` / `.53`) | Verdict & Reason |
|---|---|---|---:|---:|---:|---:|---|
| **R0** | 2026-12-15 | Orig baseline (`0.35–0.38 tok/s`, `dyn=0`, `pread`) | `0.35–0.38` | `10.2–13.5` | ~53% | 8.6 / 8.8 GiB | Baseline |
| **R1** | 2026-12-15 | `origin/main` `7feb5bf` (proportional per-layer VRAM, `dyn=0`, `pread`) | `0.62` | ~10.0 | `63.9%` | 8.6 / 8.8 GiB | Pre-work baseline |
| **R2** | 2026-12-15 | Commit `f40a2ee` (NVMe→VRAM D2D promotion `dyn=779`, MemAvailable, metaspace fix) | `0.69` | `19.1` | `81.4%` | 9.0 / 9.1 GiB | Kept (cut misses 2×; exposed QD=1 `pread` bottleneck + 92% promotion thrash) |
| **R3** | 2026-12-15 | Commit `2733e32` (buffered `io_uring` 512 KiB chunks + decay-safe 2-hit filter) | **`2.08–2.14`** | **`5.79–7.48`** | **`83.2%`** | `6.7 / 8.9 GiB` | **KEPT** (6.1× vs R0; X-Ray showed ~80% of step was buffered NVMe + page-cache reclaim) |
| **L1** | 2026-12-15 | Commit `4073fd0` (`O_DIRECT` `io_uring` 512 KiB chunks in `SafetensorsFile` + `ExpertReadBatch`) | **`3.15`** (`[3.14, 3.26, 3.15, 3.04, 3.15, 3.24]`) | **`2.25`** | **`84.1%`** | **`10.0 / 10.0 GiB`** | **KEPT** (+47% decode, 2.6× TTFT, freed ~9.5 GiB `buff/cache` on both nodes) |
| **L2** | 2026-12-15 | `--vram-budget 88 --max-slots 4` (reclaiming freed `buff/cache` into +163 static + 38 dyn slots/rank) | **`3.30`** (`[3.40, 3.33, 3.27, 3.24, 3.20, 3.42]`) | **`2.22`** | **`86.1%`** | `6.2 / 6.2 GiB` | **KEPT** (+4.8% decode, -12.8% NVMe MiB/tok, ≥6 GiB OS avail) |
| **L3** | 2026-12-15 | Coding `hot_experts.json` (`WARPGRID_ERGO_HOT_MAP` / model dir auto-load, `dyn=817`) | **`4.18`** (`[4.11, 4.14, 4.26, 4.22, 4.06, 4.29]`) | **`2.07`** | **`94.9%`** | `5.8 / 6.3 GiB` | **KEPT** (+26.7% decode, NVMe dropped to `297 MiB/tok`, 11.9× vs R0) |
| **L3-OOD** | 2026-12-15 | 6 unseen OOD prompts (C++, Rust, SQL, TCP prose, math proof, Python asyncio) on L3 | **`3.79`** (`[4.12, 3.56, 3.69, 3.92, 3.79, 3.78]`) | **`2.37`** | **`91.0%`** | `5.8 / 6.3 GiB` | **VERIFIED** (+14.8% vs L2 even on 100% unseen non-Python prompts) |
| **L4** | 2026-12-15 | `WARPGRID_ERGO_DYN_SLOTS=400` (vs default `817`) with `hot_experts.json` | `4.08` (`[3.97, 4.20, 4.27, 4.15, 4.02, 3.91]`) | `2.10` | `95.1%` | `6.2 / 6.2 GiB` | **REJECTED** (-2.4% median vs `dyn=817`; keep automatic 20% `dyn=817`) |
| **QUAL** | 2026-12-15 | Final clean build (`4073fd0`, `--vram-budget 88 --max-slots 4`, auto `hot_experts.json`, `--dashboard`) | **`4.08–4.18`** (`[4.04, 4.09, 4.34, 4.20, 4.07, 4.07]`) | **`2.09`** | **`94.7%`** | **`6.0 / 6.0 GiB`** | **PASSED** (16,417-tok needle `ZETA-9482-OMEGA` exact match, `/dashboard` HTTP 200, `HAS_META=False`) |

## STATUS & Remaining Bottleneck (at 95% VRAM Hit Rate, ~240 ms / tok)

At `94.7–95.1%` VRAM hit rate (`4.08–4.18 tok/s` coding, `3.79 tok/s` OOD), the X-Ray (`WARPGRID_ERGO_PROFILE`) shows the bottleneck has shifted from NVMe I/O (80% → 25%) to **VRAM EXL3 MoE compute (50%)**:
- **VRAM EXL3 MoE compute (~245 experts/rank):** `~120 ms` (50% — EXL3 mul1 trellis decode + FWHT-128 on 48 SMs)
- **NVMe misses + Rank-1 straggler `pwait` (~12 misses/rank):** `~60 ms` (25%)
- **Attention (`qkv + kv + wo + rdma`):** `33 ms` (14%)
- **Shared expert MLP (`shmlp + rdma`):** `19 ms` (8%)
- **Router + LM head:** `7 ms` (3%)

Further gains beyond `~4.5 tok/s` require EXL3 mul1 GEMV kernel optimization (a separate kernel track) rather than Cold-MoE storage/tiering.
