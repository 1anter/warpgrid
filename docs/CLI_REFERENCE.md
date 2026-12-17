# `warpgrid` CLI Reference

Complete, source-verified reference for every command-line flag, daemon lifecycle subcommand, and environment variable respected by `warpgrid`.

> All flags, argument types, and defaults below are verified directly against [`src/main.cpp`](../src/main.cpp), [`src/ds_cold_moe.hpp`](../src/ds_cold_moe.hpp), and their backing headers.

## Quick-Reference Index

1. [Core & HTTP Server](#1-core--http-server) — Model path, port, auth, dashboard, sampling defaults, reasoning budgets, and 2-tier loop defense
2. [Context, Batching & KV Cache](#2-context-batching--kv-cache) — Slots, context length, prefill chunking/modes, KV precision, and persistent NVMe prefix cache
3. [Memory, Cold-MoE & Rank Cache](#3-memory-cold-moe--rank-cache) — DeepSeek NVMe cold-MoE offload, TP rank cache, 3-tier hybrid MoE, and memory budgets
4. [Speculative Decoding](#4-speculative-decoding) — DFlash 2, DSpark, GGUF draft models, and prompt-lookup N-gram drafting
5. [Distributed Serving (TP / Multi-GPU / RoCE RDMA)](#5-distributed-serving-tp--multi-gpu--roce-rdma) — Multi-node CUDA tensor parallelism and heterogeneous Vulkan TP
6. [DeepSeek, Engram, Router Pruning & Adaptive-Looped Qwen4](#6-deepseek-engram-router-pruning--adaptive-looped-qwen4) — Engram/PLE sidecar, MoE router pruning, and Qwen4 adaptive looping
7. [Platform Backends (CUDA, Apple Metal, ROCm, Vulkan, CPU & Plugins)](#7-platform-backends-cuda-apple-metal-rocm-vulkan-cpu--plugins) — Precision tiers, graph/kernel toggles, Metal `imatrix`, Vulkan offload, CPU ISA/threading, Windows Turbo Max, and NPU plugins
8. [Lifecycle, Benchmarking, Inspection & Observability](#8-lifecycle-benchmarking-inspection--observability) — `--version`, `--help`, OTLP traces, standalone `--bench`, and daemon subcommands (`start`/`stop`/`restart`/`status`/`list`/`ps`/`logs`)
9. [Environment Variables](#9-environment-variables) — `WARPGRID_*`, `NCCL_*`, and OS state-directory variables

---

## 1. Core & HTTP Server

### Server & Model Selection

| Flag | Arg Type | Default | Description |
|---|---|---|---|
| `--model` | `<path>` | *(required)* | Model snapshot directory (safetensors / EXL3) or `.gguf` file. May be omitted only on DeepSeek-V4.1 TP worker ranks (`--tp-size > 1 --tp-rank > 0`). |
| `--served-model-name` | `<string>` | Auto (`Inkling-2-Mini` base) | Model ID advertised on `/v1/models` and chat responses. Defaults to `"DeepSeek-V4.1-Flash"`, `"Qwen4-35B-A3B"`, `"Amazon-Ergo"`, GGUF model name, or `"Inkling-2-Mini"` when not set explicitly. |
| `--port` | `<int>` | `8888` | HTTP server listen port. |
| `--api-key` | `<string>` | *(off)* | Require `Authorization: Bearer <key>` or `X-API-Key: <key>` on HTTP endpoints. `GET /health` is always public; when `--dashboard` is enabled, the dashboard HTML shell (`GET /`, `GET /dashboard`) and CORS preflight `OPTIONS` for `/status`, `/metrics`, `/health`, and `/v1/models` are also public while telemetry/API data endpoints remain authenticated. Must be non-empty when passed; falls back to `WARPGRID_API_KEY`. |
| `--dashboard` | *(bool)* | `false` | Serve the built-in live telemetry UI at `GET /dashboard` (and `GET /`). |
| `--dashboard-cors-origin` | `<string>` | *(empty)* | Allowed `Access-Control-Allow-Origin` header value for dashboard/telemetry endpoints. |
| `--no-vision` | *(bool)* | `false` | Skip loading the multimodal vision tower (Inkling-2 CUDA & Metal). |
| `--auto`, `--auto-optimize` | *(bool)* | `false` | Probe local hardware (GPUs/unified RAM, OS memory, NVMe free space, CPU ISA, RDMA NICs) and target model (architecture, weight size, drafters, Engram sidecar, `expert-profile.txt`) at startup and automatically select optimal safe serving switches. Explicit CLI flags always override auto-selected values. |
| `--auto-dry-run` | *(bool)* | `false` | Run the `--auto` hardware/model probe, print the `[warpgrid-auto]` summary and equivalent CLI command, and exit `0` without loading the model. |
| `--verbose`, `-v` | *(bool)* | `false` | Enable verbose per-request server logging. |

### Sampling, DRY Penalty & Reasoning Defaults

Per-request OpenAI API parameters override these server-wide defaults.

| Flag | Arg Type | Default | Description |
|---|---|---|---|
| `--default-temp` | `<float>` | `0.6` *(generic)* / `1.0` *(Qwen4, Inkling-2, Ergo)* | Default sampling temperature (`kDefaultTemperature = 0.6f`; overridden to `1.0` for Qwen4, Inkling-2, and Ergo unless set explicitly). |
| `--default-top-p` | `<float>` | `0.95` *(generic, Qwen4)* / `1.0` *(Inkling-2)* / `0.99` *(Ergo)* | Default nucleus sampling `top_p` (`kDefaultTopP = 0.95f`). |
| `--default-top-k` | `<int>` | `0` *(generic, Inkling-2, Ergo)* / `20` *(Qwen4)* | Default `top_k` (`0` = disabled; clamped `>= 0`). |
| `--default-min-p` | `<float>` | `0.0` | Default `min_p` relative probability threshold (`0.0` = disabled). |
| `--dry-multiplier` | `<float>` | `0.0` | Opt-in DRY repetition penalty multiplier (`0.0` = off; auto-disabled at `temperature=0`). |
| `--dry-base` | `<float>` | `1.75` | Exponential penalty base for DRY repetition penalty. |
| `--dry-allowed-length` | `<int>` | `3` | Minimum repeated n-gram length before DRY triggers (use `8` for prose). |
| `--dry-penalty-last-n` | `<int>` | `1024` | Trailing token window scanned by the DRY repetition penalty. |
| `--default-thinking-budget` | `<int>` | `0` | Soft token cap on `<think>` / reasoning blocks (`0` = unlimited). |
| `--reserve-answer-tokens` | `<int>` | `0` | Reserve `N` tokens inside the completion window for final answer content after reasoning (clamped `>= 0`). |

### 2-Tier Loop Defense

| Flag | Arg Type | Default | Description |
|---|---|---|---|
| `--no-loop-guard`, `--no-loop-stop` | *(bool)* | Enabled (`true`) | Disable the 2-tier intra-generation and session loop guard. |
| `--loop-action` | `<mode>` | `stop` | Action when a loop is detected: `stop`, `compact-hint` (or `compact_hint`), or `context-error` (or `context_error`, HTTP 400 `context_length_exceeded`). |
| `--loop-nudge` | *(bool)* | `false` | Opt-in Stage-1 soft sampling nudge before halting on detected loops. |
| `--loop-tool-threshold` | `<int>` | `3` | Repeated identical tool-call count threshold before loop defense triggers (clamped `>= 2`). |

---

## 2. Context, Batching & KV Cache

| Flag | Arg Type | Default | Description |
|---|---|---|---|
| `--max-slots` | `<int>` | `8` | Maximum concurrent continuous-batching sequence slots. |
| `--max-seq-len`, `--max-seq` | `<int>` | `32768` | Maximum context length (tokens) per sequence slot. |
| `--max-chunk` | `<int>` | `512` *(generic, Inkling-2, DeepSeek, ROCm Qwen4)* / `4096` *(CUDA Qwen4, Ergo)* / `2048` *(Metal Qwen4)* | Maximum prefill chunk size in tokens. |
| `--prefill-mode` | `<mode>` | `exact` | Prefill quality/speed preset: `exact` (100% lossless), `fast` (`prefill_topk=4`, exact 64-token tail + exact decode), or `turbo` (`fast` + Prefill Scout chunk pruning with `keep_ratio=0.40`, `min_tokens=2048`). |
| `--kv-budget-gb` | `<float>` | `0.0` *(auto)* | Cap paged KV cache pool memory in GiB (Inkling-2 & GGUF generic engine). |
| `--local-kv-fp8` | *(bool)* | `true` | Store local sliding-window attention (SWA) KV cache in FP8 (Inkling-2). |
| `--no-local-kv-fp8` | *(bool)* | `false` | Disable FP8 local SWA KV cache (use BF16/FP16 local KV on Inkling-2). |
| `--kv-int4` | *(bool)* | `false` | Enable SealKV-style 4-bit (`INT4 + BMS`) paged global KV cache (Inkling-2 CUDA/Metal; Q4 KV on GGUF generic engine; ROCm falls back to FP8). |
| `--kv-q8` | *(bool)* | `false` | Enable 8-bit (`Q8`) KV cache in the GGUF generic engine. |
| `--ssd-cache` | `<dir>[,<dir2>,...]` | *(off)* | Persistent NVMe prefix/slot cache directory. A comma-separated list stripes large entries across all directories with parallel I/O. |
| `--ssd-cache-gb` | `<float>` | `8.0` | Total disk quota in GiB across all `--ssd-cache` directories. |
| `--hicache-ram-gb` | `<float>` | `auto` *(on `<=16.5 GiB` discrete GPUs)* | SPEC-23 Tier-2 Host RAM HiCache budget in GiB across discrete-GPU backends (Qwen4 CUDA/ROCm, Inkling-2 CUDA/ROCm; 0 B extra VRAM, container-aware 4 GiB OS headroom). Bypassed automatically on UMA (Apple Silicon Metal, integrated GPUs/APUs) while Tier-3 `--ssd-cache` remains active. Set `0` to disable host RAM HiCache, or `> 0` for an explicit cap. Env: `WARPGRID_HICACHE_RAM_GB` (legacy Qwen4 fallback: `WARPGRID_Q4_HICACHE_RAM_GB`). |

---

## 3. Memory, Cold-MoE & Rank Cache

| Flag | Arg Type | Default | Description |
|---|---|---|---|
| `--cold-moe-pct` | `<int>` (`0..50`) | `0` *(off)* | Offload `N%` of DeepSeek-V4.1 EXL3 MoE experts per layer to local NVMe. |
| `--moe-nvme-dir` | `<dir>` | `--rank-cache` or `/tmp/wg-ds-moe-nvme` | Backing directory for DeepSeek cold-MoE NVMe files (`cold_moe_rank<R>_<fp>.wgcm`). |
| `--hot-experts` | `<file>` | *(empty)* | Optional expert routing frequency profile file used to partition hot (resident) vs. cold (NVMe) experts. |
| `--export-expert-profile` | `<file>` | *(empty)* | Export online per-layer expert routing hit counters to `<file>` on shutdown. |
| `--rank-cache` | `<dir>` | *(empty)* | Pre-sharded per-rank weight cache directory for fast DeepSeek-V4.1 TP cold starts. |
| `--low-mem` | *(bool)* | `false` | Enable reduced-memory layout for small VRAM / 16 GB unified-memory hosts (Qwen4 CUDA/Metal, Inkling-2 CUDA/Metal). |
| `--hybrid` | *(bool)* | `false` | Force 3-tier VRAM + Host RAM + NVMe hybrid MoE (Qwen4 & Inkling-2 CUDA/Metal). |
| `--no-hybrid` | *(bool)* | `false` | Disable automatic hybrid MoE activation (keep weights resident). |
| `--vram-budget` | `<float>` | `0.0` *(auto)* | VRAM weight budget in GiB for hybrid MoE (Inkling-2/Qwen4), Ergo expert VRAM cache, and Vulkan GGUF offload. |
| `--ram-budget` | `<float>` | `0.0` *(auto)* | Host RAM budget in GiB for 3-tier hybrid MoE (CUDA Inkling-2/Qwen4) and GGUF generic engine. |
| `--prewarm-mmap` | *(bool)* | `false` | Opt-in OS page prefetch (`MADV_WILLNEED` / `PrefetchVirtualMemory`) at load time in the GGUF generic engine. |

---

## 4. Speculative Decoding

| Flag | Arg Type | Default | Description |
|---|---|---|---|
| `--dflash2` | `<dir>` | *(empty)* | Path to DFlash 2 speculative drafter directory (Inkling-2, Qwen4, and Ergo; Ergo also falls back to `WARPGRID_ERGO_DSPARK_DIR`). |
| `--dspark` | `<path>` | *(empty)* | Path to DeepSeek-V4.1 DSpark speculative drafter checkpoint. |
| `--draft-k` | `<int>` | `0` *(auto: `7` Inkling-2 w/ `--dflash2`, `5` DeepSeek w/ `--dspark`, `5` w/ `--spec-ngram`)* | Speculative draft width (number of drafted tokens per verify step). |
| `--draft-model` | `<path>` | *(empty)* | Smaller `.gguf` draft model for lossless speculative decoding in the GGUF generic engine. |
| `--spec-ngram` | *(bool)* | `false` | Zero-RAM prompt-lookup N-gram speculative decoding (no drafter weights): drafts are copied from the slot's own token history and checked by the target model. Lossless in the GGUF generic engine. Also wired for Qwen4 safetensors on CUDA and on Apple Metal (Qwen4 ROCm warns and ignores it). On Apple Metal, drafts are checked by the same multi-token verify forward `--dflash2` uses. Guarantee there: every emitted token is the target model's own greedy (or sampled) choice given the tokens before it, as computed by that forward; rejected drafts are rolled back exactly. It is **not** guaranteed token-identical to a run without the flag: the multi-token forward and the `T=1` decode forward do not round identically, so when the top two logits are nearly tied (differences of up to about one logit have been observed) the other candidate can win and the text diverges from there. `--dflash2` gives the same guarantee. Qwen4 Metal details: <br>• Width is `--draft-k` (default `5`, max `7`) for a lone request on slot 0; with more than one active request, or on another slot, the batched verify path caps it at `3`. <br>• Drafting pauses inside `<think>` blocks and after a run of rejected drafts. On a step with no draft the server still runs a one-token verify, which costs about 2% tok/s against a run without the flag (measured 78.6 vs 80.5 tok/s at temperature 0, 73.6 vs 75.2 at temperature 1). <br>• Verify rollback snapshots reserve about 0.48 GiB per slot in the memory plan; on a tight budget this can lower the slot count or context, or switch KV to NVMe for contexts above 131072. Works under Cold-MoE / `--low-mem`. <br>• With `--dflash2`, DFlash 2 drafts whenever it loads (the memory plan is then the plain `--dflash2` one) and the N-gram drafter is used only when it does not (Cold-MoE skips DFlash 2); the startup log names the active drafter. `--auto` adds `--dflash2` when it finds a sibling DFlash 2 directory, so `--auto --spec-ngram` then runs DFlash 2. <br>• Prefix-cache hits (in-place, snapshot, and `--ssd-cache` imports) keep drafting: the server hands the cached prompt tokens to the drafter. |
| `--draft-vocab-file` | `<path>` | *(empty)* | Optional pruned frequency-ranked draft vocabulary binary (Inkling-2 DSpark / DFlash 2). |
| `--draft-nvfp4` | *(bool)* | `false` | Opt-in: quantize DFlash 2 drafter + draft LM head to NVFP4 while keeping target model weights unchanged (CUDA Qwen4 & Inkling-2). |

---

## 5. Distributed Serving (TP / Multi-GPU / RoCE RDMA)

| Flag | Arg Type | Default | Description |
|---|---|---|---|
| `--tp-size` | `<int>` | `1` | Tensor-parallel world size (CUDA backend only; `> 1` is rejected on Metal, ROCm, and generic CPU builds). |
| `--tp-rank` | `<int>` | `0` | Tensor-parallel rank (`0` = HTTP server master, `1..tp-size-1` = worker ranks). |
| `--tp-master` | `<host:port>` | `127.0.0.1:29500` | TCP control bootstrap address for Rank 0 and workers. |
| `--tp-force` | *(bool)* | `false` | Override the anti-straggler guard for heterogeneous multi-GPU Vulkan TP (`--vulkan-devices`). |

> RoCE RDMA, InfiniBand HCA/GID selection, TP handshake timeouts, and NCCL transport settings are configured via environment variables in [Section 9](#distributed-serving-rdma--nccl).

---

## 6. DeepSeek, Engram, Router Pruning & Adaptive-Looped Qwen4

| Flag | Arg Type | Default | Description |
|---|---|---|---|
| `--engram`, `--ple` | `<path>` | *(empty)* | DeepSeek-V4.1 Engram / PLE sidecar GGUF path. |
| `--router-top-p` | `<float>` (`(0.0, 1.0]`) | `1.0` *(off)* | DeepSeek-V4.1 MoE router top-p expert pruning threshold. |
| `--router-min-k` | `<int>` (`>= 0`) | `0` | DeepSeek-V4.1 MoE router minimum active experts per token when pruning is enabled. |
| `--loop-sidecar` | `<path>` | *(empty)* | Qwen4 Adaptive-Loop sidecar (`.safetensors` file or directory; CUDA & Metal 4). |
| `--loop-mode` | `<mode>` | `auto` | Qwen4 Adaptive-Loop execution mode: `auto`, `t1`, `t2`, or `t3`. |

---

## 7. Platform Backends (CUDA, Apple Metal, ROCm, Vulkan, CPU & Plugins)

### Precision & GPU Kernel Controls (CUDA / Metal / ROCm)

| Flag | Arg Type | Default | Description |
|---|---|---|---|
| `--fast-fp8` | *(bool preset)* | `false` | Opt-in speed preset: enables `--head-nvfp4`, `--draft-nvfp4`, `--dense-nvfp4`, `--moe-nvfp4`, and `--local-kv-fp8`. |
| `--head-nvfp4` | *(bool)* | `false` | Quantize the LM head to NVFP4 (Inkling-2 & Qwen4). |
| `--dense-nvfp4` | *(bool)* | `false` | Quantize dense projections to NVFP4 (Inkling-2; also enables `fast_fp8` on Qwen4). |
| `--moe-nvfp4` | *(bool)* | `false` | Quantize MoE weights to NVFP4 (Inkling-2). |
| `--no-gemv` | *(bool)* | `false` | Disable the BF16 GEMV fast path on Inkling-2. |
| `--no-graph` | *(bool)* | `false` | Disable CUDA Graph / HIP Graph capture (Qwen4 & Inkling-2). |
| `--moe-group-thresh` | `<int>` | `64` | Token batch threshold `T` for grouped `cuBLASLt` NVFP4 MoE (Inkling-2). |

### Apple Metal Calibration

| Flag | Arg Type | Default | Description |
|---|---|---|---|
| `--dump-imatrix` | `<path>` | *(empty)* | Metal-only (Inkling-2): capture activation importance matrix on calibration text and write it to `<path>`, then exit. |
| `--calib-file` | `<path>` | *(empty)* | Text file used as calibration input for `--dump-imatrix` (falls back to `--prompt` when omitted). |

### Vulkan Backend (GGUF Generic Engine, built with `NO_CUDA=1 VULKAN=1`)

| Flag | Arg Type | Default | Description |
|---|---|---|---|
| `--vulkan` | *(bool)* | `false` | Offload GGUF projections to a Vulkan GPU. Requires a Vulkan-enabled binary. |
| `--vulkan-device` | `<spec>` | *(auto: discrete > integrated)* | Vulkan device index or case-insensitive name/vendor substring (e.g. `0`, `rtx`, `amd`, `intel`, `llvmpipe`). Implies `--vulkan`. |
| `--vulkan-devices` | `<spec>` | *(empty)* | Multi-GPU heterogeneous Vulkan TP selector (`auto`, `all`, `0,1`, `amd,intel`, `nvidia,intel`). Implies `--vulkan`. |
| `--vk-prefill-min-t` | `<int>` | `0` *(auto: `16` dGPU, `64` UMA iGPU)* | Minimum prefill token count required to dispatch prefill to Vulkan. |

### CPU ISA, Threading, Windows & NPU Plugins

| Flag | Arg Type | Default | Description |
|---|---|---|---|
| `--cpu-isa` | `<isa>` | `auto` | GGUF CPU kernel ISA override: `auto`, `scalar`, `avx2`, `vnni` (`avx-vnni`, `avxvnni`), `avx512` (`avx512-vnni`, `avx512vnni`), `sdot` (`neon`, `neon-sdot`), `i8mm` (`neon-i8mm`), `sve2` (`arm-sve2`), `sme2` (`arm-sme2`), or `rvv` (`riscv-rvv`, `rvv1`). |
| `--cpu-threads` | `<int>` | `0` *(auto)* | CPU worker threads for prefill (GGUF engine) and hybrid CPU MoE (CUDA Inkling-2/Qwen4). |
| `--decode-threads` | `<int>` | `0` *(auto)* | Dedicated CPU worker threads for `T=1` decode in the GGUF generic engine. |
| `--cpu-pin` | *(bool)* | `true` | Pin GGUF CPU worker threads to P-cores and NUMA-interleaved topology. |
| `--no-cpu-pin` | *(bool)* | `false` | Disable CPU worker thread pinning in the GGUF generic engine. |
| `--cpu-moe-max-m` | `<int>` | `-1` *(auto)* | Maximum token batch `M` routed to CPU in CUDA 3-tier hybrid MoE (Inkling-2). |
| `--turbo-max` | *(bool)* | `false` | Windows only: enable HIGH process priority, disable EcoQoS throttling, and set 1 ms timer resolution (also enabled by `WARPGRID_TURBO_MAX=1`). |
| `--plugin` | `<path>` | *(empty)* | Load a C99 Accelerator / NPU plugin (`.so` / `.dll`) via WarpGrid Plugin ABI v1 (GGUF generic engine). |
| `--plugin-config` | `<string>` | *(empty)* | Optional configuration string passed to the `--plugin` `init()` entry point. |

---

## 8. Lifecycle, Benchmarking, Inspection & Observability

### Inspection, Help & Observability

| Flag | Arg Type | Default | Description |
|---|---|---|---|
| `--version`, `-V` | *(bool)* | — | Print `warpgrid <version>` and exit (recognized as `argv[1]`). |
| `--help`, `-h` | *(bool)* | — | Print usage summary and exit (works on both server invocation and lifecycle subcommands). |
| `--otlp-endpoint` | `<url>` | *(off)* | Optional OTLP/HTTP JSON trace exporter endpoint (e.g. `http://127.0.0.1:4318`). |

### Standalone Benchmarking & Profiling

| Flag | Arg Type | Default | Description |
|---|---|---|---|
| `--bench` | *(bool)* | `false` | Run a standalone single-request decode benchmark and exit (no HTTP server started). |
| `--bench-tokens` | `<int>` | `128` | Number of tokens to generate in `--bench` mode. |
| `--bench-prefill` | `<int>` | `0` *(off)* | Run a synthetic `N`-token prefill benchmark and exit. |
| `--prompt` | `<text>` | `"What is 17 * 19? Reply with just the number."` | Prompt text for `--bench` mode (and fallback calibration text for `--dump-imatrix`). |
| `--profile` | *(bool)* | `false` | Print per-stage timing breakdown during `--bench` or `--bench-prefill`. |

### Daemon Lifecycle Subcommands

Invoke as `warpgrid <subcommand> [options...]`:

| Subcommand | Description |
|---|---|
| `start` | Launch `warpgrid` as a background daemon (POSIX), write PID/state files, and wait until `"Listening on"` appears in the log. Requires `--model`. Any unrecognized server flags are forwarded to the daemon (with path flags normalized to absolute paths). |
| `stop` | Gracefully stop a running daemon instance (verifies PID start-time identity; escalates to force-kill if needed). |
| `restart` | Stop and relaunch an instance using its saved state file. Re-validates `--api-key` / `WARPGRID_API_KEY` if the instance was started with authentication. |
| `status` | Show running status, PID, port, and model for `--instance` (or all instances with `--all`). Exits non-zero if stopped. |
| `list`, `ps` | List all recorded instances in `--state-dir` with status, PID, port, and model. |
| `logs` | Print trailing lines from the instance log file (optionally streaming with `-f`). |

### Daemon Lifecycle Flags

| Flag | Arg Type | Default | Description |
|---|---|---|---|
| `--state-dir` | `<dir>` | `$HOME/.warpgrid` *(POSIX)* / `%USERPROFILE%\.warpgrid` *(Windows)* | Directory storing `<instance>.pid`, `<instance>.state.json`, and `<instance>.log`. |
| `--instance` | `<name>` | `default` | Logical instance name for daemon management. |
| `--all`, `-a` | *(bool)* | `false` | Show all instances in `status`. |
| `--start-timeout-ms` | `<int>` | `30000` | Maximum milliseconds `start` / `restart` waits for `"Listening on"` in the daemon log. |
| `--tail` | `<int>` | `50` | Number of trailing log lines printed by `logs`. |
| `--follow`, `-f` | *(bool)* | `false` | Continuously stream new log lines in `logs`. |

*(Lifecycle subcommands also accept `--model`, `--served-model-name`, `--port`, `--api-key`, and `--help`/`-h`.)*

---

## 9. Environment Variables

### Core, Server & Lifecycle

| Variable | Default | Description |
|---|---|---|
| `WARPGRID_API_KEY` | *(unset)* | Fallback API key when `--api-key` is not passed; exported to daemon child processes on `start`/`restart`. |
| `WARPGRID_MAX_CONNECTIONS` | `256` | Maximum concurrent HTTP connections (`src/http_server_common.hpp`; clamped to `[1, kMaxConfigurableConnections]`). |
| `WARPGRID_TURBO_MAX` | `0` | Set to `1` to enable `--turbo-max` on Windows. |
| `HOME` | *(OS)* | Base directory for default daemon `--state-dir` (`$HOME/.warpgrid`). |
| `USERPROFILE` | *(OS, Windows)* | Fallback base directory for default `--state-dir` (`%USERPROFILE%\.warpgrid`). |
| `LOCALAPPDATA` | *(OS, Windows)* | Secondary fallback for default `--state-dir` (`%LOCALAPPDATA%\warpgrid`). |

### Distributed Serving, RDMA & NCCL

| Variable | Default | Description |
|---|---|---|
| `WARPGRID_RDMA` | `1` *(enabled)* | Set to `0` to disable direct `libibverbs` RoCE RDMA in DeepSeek `TP=2` (`src/ds_tp_comm.hpp`). |
| `WARPGRID_RDMA_SINGLE_RAIL` | `0` | Set to `1` to limit DeepSeek direct RDMA to a single active rail instead of dual-rail. |
| `WARPGRID_RDMA_BIG` | `1` *(enabled)* | Set to `0` to disable the large-message RDMA buffer pool in DeepSeek `TP=2`. |
| `WARPGRID_IB_DEV` | *(auto)* | Pin DeepSeek direct RDMA to a specific InfiniBand/RoCE device name (e.g. `rocep1s0f0`). |
| `WARPGRID_IB_GID_IDX` | *(auto RoCEv2 IPv4)* | Explicit InfiniBand/RoCE GID index for DeepSeek direct RDMA. |
| `WARPGRID_RDMA_DIRECT` | `1` *(enabled)* | Set to `0` to disable direct `libibverbs` RoCE RDMA in generic/Inkling/Qwen4 TP (`src/tp_comm.hpp`). |
| `WARPGRID_RDMA_GPU_DRIVEN` | `1` *(enabled)* | Set to `0` to disable GPU-driven RDMA AllReduce polling in `src/tp_comm.hpp`. |
| `WARPGRID_NCCL_LIB` | `libnccl.so.2` / `libnccl.so` | Explicit path to the NCCL shared library loaded via `dlopen`. |
| `WARPGRID_TP_ACCEPT_TIMEOUT_MS` | `60000` | Rank-0 TCP accept timeout (ms) waiting for TP workers (`src/tp_comm.hpp`). |
| `WARPGRID_TP_STARTUP_TIMEOUT_MS` | `600000` | TP startup handshake timeout (ms) (`src/tp_comm.hpp`). |
| `NCCL_IB_HCA` | *(auto)* | InfiniBand/RoCE HCA device name read by `src/tp_comm.hpp` (and `libnccl.so.2`). |
| `NCCL_IB_GID_INDEX` | `3` | InfiniBand/RoCE GID index read by `src/tp_comm.hpp` (and `libnccl.so.2`). |

> **Pass-through NCCL variables:** When NCCL is loaded via `dlopen("libnccl.so.2")`, standard NCCL environment variables such as `NCCL_SOCKET_IFNAME` are consumed directly by NCCL itself even though `warpgrid` does not call `getenv()` on them.

### Prefill, Speculative Decoding & Caching

| Variable | Default | Description |
|---|---|---|
| `WARPGRID_PREFILL_TOPK` | *(from `--prefill-mode`)* | Override MoE active experts during prefill (`0` = full model top-k). |
| `WARPGRID_PREFILL_EXACT_TAIL` | `64` | Trailing prefill tokens always evaluated with exact full top-k. |
| `WARPGRID_PREFILL_SCOUT` | *(empty / `fast` in `turbo`)* | Override Prefill Scout pruning mode. |
| `WARPGRID_PREFILL_SCOUT_KEEP` | `0.40` *(in `turbo`)* | Override Prefill Scout chunk keep ratio (`float`). |
| `WARPGRID_PREFILL_SCOUT_MIN_TOKENS` | `2048` *(in `turbo`)* | Minimum prompt length before Prefill Scout engages. |
| `WARPGRID_DFLASH2_VCAP` | `1` *(enabled)* | Set to `0` to disable adaptive verify-width capping (`vcap`) in batched DFlash 2 (`src/server.hpp`). |
| `WARPGRID_BATCH_K` | `0` *(auto)* | Force a fixed speculative verify width `k` in batched DFlash 2 (`src/server.hpp`). |
| `WARPGRID_DFLASH2_HOT_VOCAB` | *(model auto)* | Override DFlash 2 hot-vocab size (`Inkling-2` CUDA & `Qwen4` Metal). |
| `WARPGRID_DF2_KV_FP8` | `1` *(enabled w/ NVFP4)* | Set to `0` to disable FP8 KV cache inside Inkling-2 CUDA DFlash 2. |
| `WARPGRID_EXPERT_FREQ_PROFILE` | *(unset)* | Path to expert frequency profile for cold-MoE caching, or `0`/`off`/`false` to disable (`src/cold_moe_cache.hpp`). |
| `WARPGRID_UVA_ZEROCOPY` | *(auto)* | Force (`1`) or disable (`0`) CUDA UVA zero-copy expert reads in `src/tier_manager.hpp`. |
| `WARPGRID_HOST_SNAPSHOTS` | `1` *(enabled)* | Set to `0` to disable host-RAM prefix cache snapshots on Inkling-2 CUDA. |
| `WARPGRID_PREFIX_CACHE` | `1` *(enabled)* | Set to `0` or `false` to disable prefix cache snapshots on Inkling-2 ROCm. |

### DeepSeek-V4.1 Server & CUDA Tuning

| Variable | Default | Description |
|---|---|---|
| `WARPGRID_DS_MAX_BATCH_GRAPHS` | `4` | Maximum dynamic batched CUDA Graphs cached in DeepSeek-V4.1. |
| `WARPGRID_L2_PREFETCH` | `0` | Set to `1` to enable L2 cache prefetching hints in DeepSeek-V4.1 CUDA kernels. |
| `WARPGRID_DRAFT_Q4` | `0` | Set to `1` to enable 4-bit quantized DSpark draft weights in DeepSeek-V4.1. |
| `WARPGRID_SKIP_WARMUP` | `0` | Set to `1` to skip startup decode/speculative CUDA Graph warmup in DeepSeek server. |
| `WARPGRID_SPEC_TIMING` | `0` | Set to `1` to log detailed speculative draft/verify timing breakdowns in DeepSeek server. |
| `WARPGRID_DECODE_BURST_MS` | `0` | Decode burst scheduling budget in milliseconds (`src/deepseek_server.hpp`). |

### Qwen4 Tuning (CUDA, ROCm & Metal)

| Variable | Default | Description |
|---|---|---|
| `WARPGRID_Q4_QSA_BUDGET` | *(model config)* | Override QSA sparse attention indexer token budget (`>= 256`; CUDA/ROCm/Metal). |
| `WARPGRID_Q4_TAP_MODE` | *(auto)* | Override DFlash 2 hidden-state tap mode (`int`; CUDA/ROCm/Metal). |
| `WARPGRID_Q4_BATCH_SPEC` | *(auto)* | Enable (`1`) or disable (`0`) batched speculative verify on Qwen4 (CUDA/ROCm). |
| `WARPGRID_Q4_BATCH_SPEC_MAX_B` | `1` | Maximum concurrent batch size for batched speculative verify on Qwen4 CUDA. |
| `WARPGRID_Q4_MOE_TC` | `1` *(enabled)* | Set to `0` to disable Tensor Core MoE kernels on Qwen4 CUDA. |
| `WARPGRID_Q4_PREFIX_CACHE` | *(auto)* | Force (`1`) or disable (`0`) prefix cache on Qwen4 (CUDA/ROCm). |
| `WARPGRID_Q4_PREFIX_GB` | `8.0` (`1.0` w/ `--low-mem`) | Prefix cache RAM/VRAM cap in GiB (`>= 0.5`; CUDA/ROCm/Metal). |
| `WARPGRID_HICACHE_RAM_GB` | *(auto)* | Generic SPEC-23 Tier-2 Host RAM HiCache budget in GiB across discrete-GPU backends when `--hicache-ram-gb` is not specified on the CLI (`0` disables; `> 0` explicit cap; bypassed on UMA). Takes precedence over `WARPGRID_Q4_HICACHE_RAM_GB`. |
| `WARPGRID_HICACHE_HEADROOM_GB` | `4.0` | Shared OS RAM headroom reserve in GiB (clamped `[2.0, 1024.0]`) for SPEC-23 Tier-2 Host RAM HiCache across backends. Takes precedence over `WARPGRID_Q4_PRELOAD_HEADROOM_GB`. |
| `WARPGRID_Q4_HICACHE_RAM_GB` | *(auto)* | Legacy backward-compatible fallback for `WARPGRID_HICACHE_RAM_GB` on Qwen4 CUDA/ROCm when neither `--hicache-ram-gb` nor `WARPGRID_HICACHE_RAM_GB` is set. |
| `WARPGRID_Q4_LOW_MEM` | `0` | Set to `1` to enable `--low-mem` on Qwen4 Metal. |
| `WARPGRID_Q4_FP8_DENSE` | *(auto)* | Force (`1`) or disable (`0`) FP8 dense weights on Qwen4 Metal. |
| `WARPGRID_Q4_NVFP4_DENSE` | *(from `--dense-nvfp4`)* | Force (`1`) or disable (`0`) NVFP4 dense weights on Qwen4 Metal. |
| `WARPGRID_Q4_NVFP4_HEAD` | *(from `--head-nvfp4`)* | Force (`1`) or disable (`0`) NVFP4 LM head on Qwen4 Metal. |
| `WARPGRID_Q4_NVME_PLE` | *(auto)* | Force (`1`) or disable (`0`) NVMe-backed PLE table on Qwen4 Metal. |
| `WARPGRID_Q4_NVME_EMBED` | *(auto)* | Force (`1`) or disable (`0`) NVMe-backed embeddings on Qwen4 Metal. |
| `WARPGRID_Q4_KV_NVME` | *(auto)* | Force (`1`) or disable (`0`) NVMe KV spill on Qwen4 Metal. |
| `WARPGRID_Q4_NO_MTLIO` | `0` | Set to `1` to disable Metal `MTLIOCommandQueue` async weight loading. |
| `WARPGRID_Q4_COLD_MOE_NOCACHE` | `0` | Set to `1` to disable OS page caching (`F_NOCACHE`) for Qwen4 Metal cold-MoE reads. |
| `WARPGRID_Q4_NO_DEPTH_FIRST` | `0` | Set to `1` to disable depth-first expert scheduling in Qwen4 Metal cold-MoE. |
| `WARPGRID_Q4_COLD_MOE_SLOTS` | *(auto)* | Override wired cold-MoE cache slot count (`>= 16`) on Qwen4 Metal. |
| `WARPGRID_Q4_SNAPSHOTS` | *(auto)* | Override prefix snapshot slot count (`>= 0`) on Qwen4 Metal. |
| `WARPGRID_Q4_CHUNK_DN` | `1` *(enabled)* | Set to `0` to disable chunked DeltaNet on Qwen4 Metal. |
| `WARPGRID_Q4_NO_CHUNK_DN` | `0` | Set to `1` to disable chunked DeltaNet on Qwen4 Metal. |
| `WARPGRID_Q4_NO_TILED_QSA` | `0` | Set to `1` to disable tiled QSA attention on Qwen4 Metal. |

### Inkling-2 CUDA Kernel Overrides

| Variable | Default | Description |
|---|---|---|
| `WARPGRID_BATCH_ATTN_NO_TC` | `0` | Set to `1` to disable FP8 Tensor Core batched global attention. |
| `WARPGRID_BATCH_LOCAL_ATTN_NO_TC` | `0` | Set to `1` to disable FP8 Tensor Core batched local SWA attention. |
| `WARPGRID_BATCH_DENSE_NO_FP4` | `0` | Set to `1` to disable NVFP4 batched dense projections. |
| `WARPGRID_CUDA_NO_DEPTH_FIRST` | `0` | Set to `1` to disable depth-first MoE execution on CUDA. |
| `WARPGRID_GLOBAL_SPLITS` | `18` | Override split-K partition count for global decode attention. |
| `WARPGRID_HEAD_BF16X` | `1` *(enabled)* | Set to `0` to disable BF16x LM head fast path. |
| `WARPGRID_MOE_NO_FUSED_TC` | `0` | Set to `1` to disable fused Tensor Core MoE kernels. |
| `WARPGRID_MOE_BM128` | *(unset)* | Set (any value) to enable `BM=128` MoE TC tiling. |
| `WARPGRID_MOE_K256` | `1` *(enabled)* | Set to `0` to disable `K_STEP=256` MoE TC tiling. |
| `WARPGRID_MOE_BN` | `64` | Override `BN` tile width for NVFP4 MoE TC kernels. |
| `WARPGRID_MOE_BM16_MIN_T` | *(auto)* | Minimum token count `T` for `BM=16` MoE TC dispatch. |
| `WARPGRID_MOE_BM16_MAX_T` | `128` | Maximum token count `T` for `BM=16` MoE TC dispatch. |
| `WARPGRID_MOE_BM32_MAX_T` | *(auto)* | Maximum token count `T` for `BM=32` MoE TC dispatch. |
| `WARPGRID_MOE_TC_T8` | `0` | Set to `1` to enable Tensor Core MoE at `T=8`. |
| `WARPGRID_MOE_WORKLIST` | `0` | Set to `1` to force worklist-scheduled MoE kernel dispatch. |
| `WARPGRID_NO_CASCADE_ATTN` | `0` | Set to `1` to disable cascade shared-prefix batched attention. |
| `WARPGRID_NO_INLINE_VERIFY_REL` | `0` | Set to `1` to disable inline relative-position logits during verify attention. |
| `WARPGRID_NO_NVFP4_W4A4` | `0` | Set to `1` to disable Blackwell NVFP4 `W4A4` Tensor Core GEMM. |

### Ergo CUDA Tuning

| Variable | Default | Description |
|---|---|---|
| `WARPGRID_ERGO_DSPARK_DIR` | *(unset)* | Fallback drafter directory when `--dflash2` is not passed on Ergo. |
| `WARPGRID_ERGO_DRAFT_K` | *(max drafter `k`)* | Override speculative draft width `k` (`1..max_dk`). |
| `WARPGRID_ERGO_DRAFT_NVFP4` | `0` | Set to `1` to enable NVFP4 drafter weights on Ergo. |
| `WARPGRID_ERGO_DRAFT_VOCAB` | `65536` | Override Ergo drafter hot-vocab size (`16384..vocab_size`). |
| `WARPGRID_ERGO_DRAFT_INTERLEAVED_ROPE` | `0` | Set to `1` to use interleaved RoPE in Ergo DSpark drafter. |
| `WARPGRID_ERGO_NO_MARKOV` | `0` | Set to `1` to disable Markov transition bias in Ergo DSpark drafter. |
| `WARPGRID_ERGO_SWAP_MARKOV` | `0` | Set to `1` to swap Markov transition axes in Ergo DSpark drafter. |
| `WARPGRID_ERGO_TAP_OFFSET` | `0` | Layer offset for hidden-state tap extraction in Ergo. |
| `WARPGRID_ERGO_KV_FP8` | `1` *(enabled)* | Set to `0` to disable FP8 global KV cache in Ergo. |
| `WARPGRID_ERGO_NUM_GPUS` | `1` *(when `tp_size=1`)* | Number of local GPUs used for single-process multi-GPU Ergo execution. |
| `WARPGRID_ERGO_PINNED_GB` | `0` *(unified GPU)* / `RAM - 40 GiB` *(discrete > 40 GiB)* / `75% RAM` *(discrete <= 40 GiB)* | Pinned host RAM budget in GiB for offloaded Ergo experts. |
| `WARPGRID_ERGO_DYN_SLOTS` | `64` (`0` if no pinned RAM) | Dynamic VRAM expert cache slot count in Ergo. |
| `WARPGRID_ERGO_GPU1_RAM_DMA` | `1` *(enabled)* | Set to `0` to disable GPU 1 host-RAM DMA streaming in Ergo. |
| `WARPGRID_ERGO_CPU_DRAIN` | `1` (`0` if `tp_size>1` or EXL3) | Set to `0` to disable CPU overlap draining for cold Ergo experts. |
| `WARPGRID_ERGO_CPU_EXPERTS` | `4` *(when drain enabled)* | Max experts per token offloaded to CPU drain (`0..num_experts_per_tok`). |
| `WARPGRID_ERGO_CPU_THREADS` | `clamp(hw-4, 1, 32)` | CPU worker threads for Ergo CPU expert drain. |
| `WARPGRID_ERGO_CPU_VNNI` | `1` *(enabled)* | Set to `0` to disable AVX-VNNI in Ergo CPU expert kernels. |
| `WARPGRID_ERGO_HOT_MAP` | *(auto)* | Path to precomputed Ergo hot-expert placement map. |
| `WARPGRID_ERGO_HOT_LOG` | *(unset)* | Output path to record Ergo expert routing frequencies. |
| `WARPGRID_ERGO_PROFILE` | `0` | Non-zero integer: log per-layer profiling for the first `N` Ergo steps. |
| `WARPGRID_ERGO_DEBUG` | `0` | Set to `1` to enable verbose per-layer debug dumps in Ergo. |

### CPU ISA Feature Disables & Vulkan Diagnostics

| Variable | Default | Description |
|---|---|---|
| `WARPGRID_NO_AVXVNNI` | *(unset)* | Set (any value) to disable AVX-VNNI in the GGUF CPU engine (`src/gguf_loader.hpp`). |
| `WARPGRID_NO_AVX512` | *(unset)* | Set (any value) to disable AVX-512 VNNI in the GGUF CPU engine. |
| `WARPGRID_NO_NEON_DOT` | *(unset)* | Set (any value) to disable ARM NEON `SDOT` in the GGUF CPU engine. |
| `WARPGRID_NO_I8MM` | *(unset)* | Set (any value) to disable ARM NEON `I8MM` in the GGUF CPU engine. |
| `WARPGRID_NO_SVE2` | *(unset)* | Set (any value) to disable ARM `SVE2` in the GGUF CPU engine. |
| `WARPGRID_NO_SME2` | *(unset)* | Set (any value) to disable ARM `SME2` in the GGUF CPU engine. |
| `WARPGRID_NO_FP16` | *(unset)* | Set (any value) to disable ARM NEON `FP16` in the GGUF CPU engine. |
| `WARPGRID_NO_BF16` | *(unset)* | Set (any value) to disable ARM NEON `BF16` in the GGUF CPU engine. |
| `WARPGRID_NO_RVV` | *(unset)* | Set (any value) to disable RISC-V `RVV` in the GGUF CPU engine. |
| `WARPGRID_VK_VALIDATION` | `0` | Set to `1` to enable Vulkan validation layers (`VK_LAYER_KHRONOS_validation`) in `src/vulkan/vulkan_runtime.hpp`. |
