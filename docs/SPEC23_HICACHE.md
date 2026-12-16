# SPEC-23 — Native 3-Tier HiCache (Tier-2 Host RAM + Tier-3 NVMe SSD)

## 1. Motivation & Multi-Tier Symmetry

WarpGrid's Qwen4 CUDA engine already implements a 3-tier hierarchy for **model weights** (`Tier-1 VRAM hot slots` → `Tier-2 DDR5 RAM preloaded experts` → `Tier-3 NVMe io_uring`), enabling `Qwen4-35B-A3B-Q3` to decode at `38–43 tok/s` (4K–64K) and `~28–31 tok/s` (131K) on a **6 GiB discrete GPU**.

Prior to SPEC-23, **prefix cache state** (paged KV blocks + DeltaNet/PLE boundary snapshots) remained **1-tier (VRAM-only)**:
- On discrete GPUs with `<= 16.5 GiB` VRAM (`low_mem`), `enable_prefix_cache` defaulted to `false` (`num_snapshots = 0`) because storing `kv_pool_*` and `snapshots[]` in VRAM would steal hundreds of Tier-1 MoE expert slots and regress decode throughput.
- As a result, every multi-turn request on 6–16 GiB GPUs experienced `cached_tokens = 0`, repeating full prefill on every turn (`6.1 s` at 2.2K, `18.4 s` at 13.3K, `82.6 s` at 64K, `167.9 s` at 130K on RTX 4050 6 GiB).
- Unlike pure-attention architectures, Qwen4 has **30/40 recurrent Gated DeltaNet layers** whose causal state (`lin_ssm_state`, `lin_conv_state`) cannot be spliced from arbitrary non-prefix chunks (ruling out CacheBlend-style schemes). Exact prefix trees with boundary snapshots (`RadixPrefixCache`) are required.

SPEC-23 completes the **3-tier symmetry for inference state** in pure C++20/CUDA with **zero external dependencies** and **0 B extra VRAM**:

| Tier | Weights (Existing) | State — SPEC-23 Native HiCache |
| --- | --- | --- |
| **Tier-1 (VRAM)** | Hot MoE expert slots (`1,584` @ 64K, `967` @ 131K) | Active slot contiguous KV + DeltaNet/PLE state (**0 B extra VRAM** for cross-request cache) |
| **Tier-2 (Host DDR5 RAM)** | Preloaded Q3 MoE expert pool (`preload=on`) | Pinned (with pageable fallback) `RadixPrefixCache` FP8/BF16 KV block pool + DeltaNet/PLE boundary snapshots |
| **Tier-3 (NVMe SSD)** | `ExpertReadBatch` + `io_uring` cold weights | Persistent `SsdPrefixCacheStore` (`src/ssd_prefix_cache.hpp`, `--ssd-cache`) surviving process restarts |

---

## 2. Core Design & Zero-Kernel-Change Data Path

In Qwen4 CUDA, active inference kernels exclusively read/write contiguous per-slot VRAM buffers (`slots[slot_id].k_cache_fp8`, `v_cache_fp8`, `k_scale`, `v_scale`, `idx_comp_k`, `lin_conv_state`, `lin_ssm_state`, `idx_k_tail`, `ple_tok_hist`, `ple_conv_state`). The prefix-cache backing pools (`kv_pool_*` and `snapshots[]`) are **only** touched by `Qwen4Model::save_boundary_snapshot()` and `Qwen4Model::restore_boundary_snapshot()` via `cudaMemcpyAsync`.

Therefore:
- Placing `kv_pool_*` and `snapshots[]` in Host DDR5 RAM (`cudaHostAlloc` pinned DMA, falling back cleanly to zero-initialized `std::calloc` if `RLIMIT_MEMLOCK` rejects pinning) requires **zero CUDA kernel changes**, **0 B extra VRAM**, and preserves **100% bit-exact parity** for both FP8 E4M3 and BF16 KV caches.
- `save_boundary_snapshot()` issues async `cudaMemcpyDeviceToHost` copies on `stream` (copying only newly completed blocks `slot_saved_blocks..n_blocks-1` plus the boundary snapshot).
- `restore_boundary_snapshot()` issues async `cudaMemcpyHostToDevice` copies on `stream` (~12–14 GB/s over PCIe Gen4: ~20 ms for 16K FP8 KV + 62 MiB DeltaNet snapshot).
- On `> 16.5 GiB` GPUs without `--hicache-ram-gb`, existing Tier-1 VRAM `RadixPrefixCache` behavior is completely unchanged.

---

## 3. Memory Budgeting & Safety Invariants (`src/hicache_policy.hpp`)

All sizing, container-aware cgroup probing, UMA bypass, and generic KV-block + opaque snapshot blob serialization live in the shared pure C++20 header (`src/hicache_policy.hpp`, zero GPU SDK dependencies, unit-tested on Linux/macOS/ASan/UBSan). Qwen4-specific DeltaNet/PLE layout descriptors (`Qwen4CudaSsdLayout`, `Qwen4CudaHostPoolView`) layer thinly on top in `src/models/qwen4/hicache_policy.hpp` with zero duplicated policy code.

Backend coverage:
- **Qwen4 CUDA & Qwen4 ROCm:** Full 3-tier HiCache (Tier-1 VRAM, Tier-2 pinned/pageable Host RAM via `cudaHostAlloc`/`hipHostMalloc`, Tier-3 NVMe `SsdPrefixCacheStore`).
- **Inkling-2-Mini CUDA & Inkling-2-Mini ROCm:** Shared Tier-2 Host RAM boundary snapshot budgeting (`--hicache-ram-gb` / `WARPGRID_HICACHE_RAM_GB`) + Tier-3 NVMe SSD on CUDA.
- **Qwen4 Metal & Inkling-2-Mini Metal (and CUDA/ROCm UMA APUs):** Automatic Tier-2 Host RAM bypass (`unified_memory = true`, zero wasted unified-memory copy) while honoring Tier-3 `--ssd-cache` / `--ssd-cache-gb` via `hicache_should_use_tier3_ssd()`.

1. **Post-Preload Allocation Priority:** On Tier-2 Host RAM paths, HiCache allocation is **deferred until after `moe_tier_pool.init()` / `tier_mgr.init()` finishes**. MoE weights always get first priority on both VRAM slots and DDR5 `preload_all_ram`.
2. **Unified OS Headroom Guard (`4.0 GiB` default, container cgroup-aware):** Reads Linux `MemAvailable` clamped against active cgroup v2 (`memory.max`/`memory.current`) or cgroup v1 (`memory.limit_in_bytes`/`memory.usage_in_bytes`) container limits, subtracts `os_headroom_gb` (default `4.0 GiB`, respecting `WARPGRID_Q4_PRELOAD_HEADROOM_GB` clamped `[2.0, 1024.0] GiB`), and applies this reserve consistently to both auto (`min(safe_avail * 0.5, 4.0)` GiB) and explicit (`min(requested, safe_avail)`) budgets — never pushing preloaded MoE weights into swap or OOM-killing a GPU container.
3. **Fail-Closed Unknown Memory Guard:** If host/container available memory cannot be measured (`host_mem_known == false`) or is `<= 0`, Tier-2 Host RAM HiCache fails closed (`enabled = false`) even under explicit `--hicache-ram-gb`.
4. **`OpenAIServer` Logical Block Floor:** Enabled Tier-2 plans guarantee `num_kv_blocks >= max_slots * blocks_per_seq` and `num_snapshots` in `[2, 16]` (reserving up to 35% of budget for snapshots). If safe RAM cannot cover `min_blocks + 2 * snapshot_bytes`, HiCache cleanly skips allocation and preserves logical `num_kv_blocks` with `num_snapshots = 0`.
5. **Jetson `stream_experts` & Legacy Preservation:**
   - When `stream_experts == true` (PR `#118`), prefix cache stays disabled (`prefix_cache_env = 0`).
   - `WARPGRID_Q4_PREFIX_CACHE=0` always disables prefix cache; `WARPGRID_Q4_PREFIX_GB` preserves its legacy `0.5 GiB` lower clamp when explicitly set.
   - All block/byte calculations use checked `uint64_t` arithmetic (`hicache_checked_mul_u64`, `hicache_checked_add_u64`) and `std::isfinite()` guards before narrowing conversions.

---

## 4. Stream Synchronization, Ownership & Exception Safety

- **Unified Host-Pool DMA Fence (`hicache_io_ev`):** Both `save_boundary_snapshot()` (D2H writes) and `restore_boundary_snapshot()` (H2D reads) record `hicache_io_ev` on `stream`. Before any CPU read (`export_prefix_to_ssd`) or CPU mutation of recycled host buffers (`import_prefix_from_ssd`), Qwen4 synchronizes `hicache_io_ev`, preventing CPU/DMA races.
- **Exception-Safe Allocation Registration:** `hicache_host_alloc()` wraps newly allocated pinned (`cudaFreeHost`) or pageable (`std::free`) memory in RAII guards across `owned_host_allocs` / `owned_pageable_host_allocs` `push_back()`.
- **Transactional SSD Import Rollback:** `RadixPrefixCache::recycle_unused_snapshot(int32_t)` + split `BlocksGuard` and `SnapGuard` in `import_prefix_from_ssd()` ensure neither KV blocks nor snapshot slots leak if validation, unpacking, or `publish_prefix()` fails or throws; `snap_guard` is disarmed strictly after `publish_prefix()` succeeds.

---

## 5. Tier-3 NVMe SSD Persistence (`--ssd-cache`)

- Reuses WarpGrid's existing crash-safe `SsdPrefixCacheStore` (`src/ssd_prefix_cache.hpp`: atomic write-to-tmp + `fsync` + rename, 64-bit payload checksum, parallel multi-dir striping).
- Adds strict format isolation flags:
  - `kSsdKvFlagQwen4CudaBf16 = 8u`
  - `kSsdKvFlagQwen4CudaFp8 = 16u`
- **Model Fingerprint (SHA-256):** Hashes architecture dimensions, `kv_dtype`, quantization flags (`checkpoint_moe_q3`, `dense_nvfp4_prequant`, `fast_fp8`, `tc_dtype`), `config.json`, `tokenizer.json`, `model.safetensors.index.json`, and sorted `*.safetensors` weight shards (filename, size, mtime, full safetensors JSON header up to 4 MiB, and 8 multi-point 4 KiB payload samples) for fast startup fingerprinting without reading 15+ GiB on boot.
- **Full Host-State Restoration:** On SSD import, restores both GPU/host KV + DeltaNet/PLE tensors **and** host-side `h_snap_ple_tok_hist[sid]` and `h_snap_ngram_toks[sid]` (so PLE lookup and `--spec-ngram` stay synchronized after NVMe rehydration).
- Works for both Tier-2 Host RAM (direct `std::memcpy` pack/unpack, zero extra GPU copy) and Tier-1 VRAM (D2H/H2D staging), gated to `tp_size == 1`.

---

## 6. CLI & Environment Interface

| Flag / Env | Default | Behavior |
| --- | --- | --- |
| `--hicache-ram-gb <GB>` | `auto` (`-1`) | Auto-enables Tier-2 Host RAM HiCache on `<= 16.5 GiB` discrete GPUs (up to `min(50% safe RAM, 4 GiB)`). Bypassed automatically on UMA (Apple Silicon Metal, integrated GPUs/APUs). `0` disables host RAM HiCache. `> 0` sets explicit host RAM cap (clamped to `safe_avail = MemAvailable - os_headroom_gb`). |
| `WARPGRID_HICACHE_RAM_GB` | *(unset)* | Generic Tier-2 Host RAM HiCache budget in GiB when `--hicache-ram-gb` is not passed on the CLI (takes precedence over `WARPGRID_Q4_HICACHE_RAM_GB`). |
| `WARPGRID_Q4_HICACHE_RAM_GB` | *(unset)* | Legacy Qwen4 backward-compatible fallback when neither `--hicache-ram-gb` nor `WARPGRID_HICACHE_RAM_GB` is set. |
| `WARPGRID_HICACHE_HEADROOM_GB` / `WARPGRID_Q4_PRELOAD_HEADROOM_GB` | `4.0` | Shared OS RAM reserve (clamped `[2.0, 1024.0]` GiB) respected by both MoE preload and HiCache (`WARPGRID_HICACHE_HEADROOM_GB` takes precedence). |
| `--ssd-cache <dir>` / `--ssd-cache-gb <GB>` | *(off)* / `8.0` | Enables Tier-3 NVMe SSD persistent prefix cache across supported backends (`tp_size == 1`). |

---

## 7. Measured Results (RTX 4050 Laptop 6 GiB, `Qwen4-35B-A3B-Q3`, FP8 KV, 64K)

Flags: `--max-seq-len 65536 --kv-dtype fp8 --head-screen-offload --hybrid-cpu-miss --ssd-cache <dir> --ssd-cache-gb 4`
- **VRAM MoE Slots:** `1,584 / 1,584` (**0 slots lost**, `preload=on`, peak VRAM `4,865–4,875 MiB`).
- **Auto Tier-2 Pool:** `4,617` FP8 KV blocks (`3.04 GiB`, capacity `295K` tokens) + `16` DeltaNet/PLE snapshots (`0.96 GiB`) — **`[0 B VRAM]`**.

| Scenario | Prompt | Cached (Hit) | TTFT | TTFT Speedup | Turn Wall | Decode | Greedy Parity |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| **2.2K** Cold Turn 1 (no HiCache) | 2,203 | `0` (0%) | `6,094.8 ms` | baseline | `6.95 s` | `27.15 tok/s` | — |
| **2.2K** Warm Turn 2 (**Tier-2 RAM**) | 2,221 | `2,176` (98.0%) | **`519.0 ms`** | **`11.7×`** | **`1.28 s` (`5.4×`)** | `30.28 tok/s` | exact |
| **13.3K** Cold Turn 1 (no HiCache) | 13,290 | `0` (0%) | `18,360.8 ms` | baseline | `19.80 s` | `27.16 tok/s` | — |
| **13.3K** Warm Turn 2 (**Tier-2 RAM**) | 13,319 | `13,248` (99.5%) | **`1,198.5 ms`** | **`15.3×`** | **`2.40 s` (`8.3×`)** | `32.56 tok/s` | exact |
| **13.3K** Post-Restart (**Tier-3 NVMe**) | 13,319 | `13,312` (99.95%) | **`598.7 ms`** (`344.8 ms` SSD) | **`30.7×`** | **`1.98 s` (`10.0×`)** | `28.57 tok/s` | **bit-exact** |

---

## 8. Validation Protocol

1. `make test-spec23-host` and `make test-spec23-host-asan` — verifies auto 6 GiB 64K/128K sizing, tight-RAM headroom guard, fail-closed unknown memory, explicit clamping, legacy `WARPGRID_Q4_PREFIX_GB` clamp, overflow guards, `recycle_unused_snapshot`, and bit-exact Tier-2 ↔ Tier-3 `SsdPrefixCacheStore` roundtrips for both FP8 and BF16 (wired into `linux-nocuda`, `macos-host`, and `linux-asan` CI).
2. `make NO_CUDA=1 test-nocuda` — full host regression suite.
3. Live CUDA `sm_89` multi-turn Tier-2 RAM + hard-restart Tier-3 NVMe rehydration check verifying 0 VRAM slot regression and exact greedy output parity.
