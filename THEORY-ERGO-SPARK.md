# Ergo-1.1T-EXL3-2.50bpw Theoretical Ceilings on 2× DGX Spark (`sm_121a`, TP=2)

## 1. Measured Hardware (`spark-e068` `10.1.1.59` + `spark-e020` `10.1.1.53`)

| Metric | Measured (per Spark) | Aggregate (2× Spark TP=2) | Source |
|---|---:|---:|---|
| Device | NVIDIA GB10 (`sm_121a`, 48 SMs, 24 MB L2) | 2× GB10 | `nvidia-smi` / `THEORY.md` |
| Unified Memory | 121.69 GiB LPDDR5X | 243.38 GiB | `free -h` |
| Measured DRAM BW (`float4` D2D / `cudaMemcpy`) | **222.3 GB/s** (`218.3` memcpy) | **444.6 GB/s** | `bench_hw/hw_probe.cu` |
| Measured BF16 GEMM peak | **95.74 TFLOPS** (~47.9 practical @ 50%) | **191.5 TFLOPS** | `bench_hw/hw_probe.cu` |
| Interconnect | Direct RoCE RDMA (`rocep1s0f0`, gid=3) | ~200 Gbps | `warpgrid-tp` |
| NVMe (`SAMSUNG MZALC4T0HBL1-00B07`, 20 MB read) | `pread`: **871 MB/s** (`22.97 ms`)<br>`io_uring` buffered 512 KiB: **4,598 MB/s** (`4.35 ms`)<br>`io_uring` `O_DIRECT` 512 KiB: **11,304 MB/s** (`1.77 ms`) | 2× independent NVMe drives | `/tmp/bench_nvme` |

## 2. Exact Model Footprint (`Ergo-1.1T-EXL3-2.50bpw`, 337 GiB total / 168.5 GiB per rank)

- **Architecture:** `ErgoForCausalLM`, `L = 64` layers (1 dense L0 + 63 MoE L1–L63), `D = 8192`, `n_q = 64` (32/rank), `n_kv = 8` (4/rank), `head_dim = 128`, `global_attention_every_n_layers = 4` (16 global KV layers + 48 local SWA-512 layers), `vocab = 262,144` (131,072/rank).
- **MoE:** `E = 256` experts (128 local/rank), `K = 8` active/token (**4.0 local active/layer/rank** = **252 local expert calls/token/rank**), `moe_inter = 4096`, `shared_inter = 8192` (4096/rank), `first_dense_inter = 32768` (16384/rank).
- **EXL3 Quantization:** `dense_bits = 5`, `head_bits = 6`, routed experts `~2.50 bpw` (~`21.02 MB`/expert blob).

### Active Bytes Read per Emitted Token per Rank (TP=2, Short Context)

| Component | Per layer (rank) | Layers | Bytes / token / rank |
|---|---:|---:|---:|
| Attention (`Q, K, V, O`, 5 bpw, TP=2) | 47.19 MB | 64 | **3,020 MB (3.02 GB)** |
| Dense FFN (L0, 5 bpw, TP=2) | 167.77 MB | 1 | **168 MB (0.17 GB)** |
| Shared Expert MLP (L1–L63, 5 bpw, TP=2) | 41.94 MB | 63 | **2,642 MB (2.64 GB)** |
| Router gate (`256 × 8192` BF16) | 4.19 MB | 63 | **264 MB (0.26 GB)** |
| Routed MoE Experts (4 local/layer avg, ~2.50 bpw) | 84.08 MB | 63 | **5,297 MB (5.30 GB)** |
| LM Head (`131,072 × 8192`, 6 bpw, vocab-parallel) | 805.31 MB | 1 | **805 MB (0.81 GB)** |
| **Grand Total (100% VRAM resident)** | | | **12,196 MB (12.20 GB)** |

## 3. Decode Ceilings (c1, Short Context, TP=2)

- **100% VRAM-resident DRAM Ceiling** (`12.20 GB / 222.3 GB/s`): **`54.9 ms/tok` = `18.2 tok/s`** (unreachable on 2× 121 GiB because 168.5 GiB/rank > 121 GiB).
- **Cold-MoE NVMe-Limited Ceilings** (`252` local expert calls/tok/rank × `21.02 MB/expert`, plus `~90 ms` non-NVMe compute+RDMA measured below):

| VRAM Hit Rate | Misses / tok / rank | NVMe GB / tok / rank | Buffered `io_uring` (4.6 GB/s) | `O_DIRECT` `io_uring` (11.3 GB/s) |
|---:|---:|---:|---:|---:|
| **83%** (current) | 42.8 | 0.90 GB | ~3.5 tok/s (286 ms) | **~5.9 tok/s** (170 ms) |
| **90%** | 25.2 | 0.53 GB | ~4.9 tok/s (205 ms) | **~7.3 tok/s** (137 ms) |
| **95%** | 12.6 | 0.27 GB | ~6.8 tok/s (148 ms) | **~8.8 tok/s** (114 ms) |

*(Note: TP=2 AllReduce waits for `max(rank0, rank1)` misses per layer, adding ~15–25% straggler overhead to the NVMe term.)*

## 4. 100% Wall-Time X-Ray of Current Baseline (`2.14–2.45 tok/s`, `WARPGRID_ERGO_PROFILE=40`)

Measured on `spark-e068` (`10.1.1.59`, commit `2733e32`, `--vram-budget 84 --max-slots 4`, `GPU0_VRAM=3421`, `dyn=779`, `NVMe_overflow=4643`):

| Component | Median ms / tok | Share of Step | Notes |
|---|---:|---:|---|
| `attn` (`qkv=11.9`, `kv=2.4`, `wo+rdma=18.9`) | **33.3 ms** | 8.2% | 64 layers |
| `shared` (router + host sync) | **3.3 ms** | 0.8% | 63 layers |
| `moe.shmlp` (shared expert + rdma) | **19.7 ms** | 4.8% | 63 layers |
| `lm_head` (vocab-parallel 6-bpw EXL3) | **3.7 ms** | 0.9% | 1 layer |
| `moe.g0` (VRAM experts + **buffered `io_uring` NVMe reads**) | **314.0 ms** | **76.8%** | `vram0=223–247`, `nvme=23–44` (~8–10 ms/miss due to page-cache reclaim under 4.8 GiB free RAM!) |
| `moe.pwait` (Rank 1 straggler wait at MoE AllReduce) | **36.4 ms** | **8.9%** | Rank 0 waiting on Rank 1's NVMe misses |
| **Total Step Wall Time** | **~409 ms (`2.45 tok/s`)** | **100%** | **~80% of wall time is NVMe I/O!** |

**Constraint Conclusion:** Non-NVMe GPU compute + RDMA is only `~90 ms` (`~11 tok/s`). **~320 ms (~80%) is NVMe I/O + page-cache reclaim + cross-rank NVMe stragglers.** Highest-payoff levers in order:
1. **`O_DIRECT` `io_uring`** in `SafetensorsFile` + `ExpertReadBatch` (11.3 GB/s vs 4.6 GB/s, eliminates page-cache reclaim stalls and frees ~8–10 GiB `buff/cache`!).
2. **VRAM capacity expansion** (`--vram-budget 84 → 90–94 GiB` + `--max-slots 2`, enabled by `O_DIRECT` freeing `buff/cache`).
3. **Coding `hot_experts.json` + `WARPGRID_ERGO_DYN_SLOTS` sweep** (push hit rate from `83%` → `90%+`).
4. **NVMe concurrency / prefetch tuning** (`kNvmeThreads`, `kDecodeNvmeAhead`).
