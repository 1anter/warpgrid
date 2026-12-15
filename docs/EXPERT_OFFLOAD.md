# Expert offloading across Warpgrid models

The model selects the experts. The shared code moves their bytes and protects staging buffers. Only the model knows how to unpack those bytes, run its kernels and accumulate the result. Cache state must never change which experts execute.

## Current paths

| Caller | Input to the shared reader | What stays local |
| --- | --- | --- |
| Inkling CUDA | Up to eight strided components per expert, from a mapping or a tensor slice | Packed offsets, the CPU zero-copy view, frequency profiles, indexed eviction and CUDA completion events |
| Qwen4 CUDA | Six NVFP4 components (`Qwen4TierManager`) or nine Q3 components / PLE shard rows via `ExpertReadBatch::execute_batched` + Linux `io_uring` (`Qwen4MoeTierPool` / `Qwen4PleOffload`) | CPU versus PCIe routing, Belady/TinyLFU cache policy, 2-bank async H2D waves, L2-hot TC/SIMT kernels and GPU completion events |
| Qwen4 ROCm | Nine resolved NVFP4 slices per expert into a 32-slot pinned async DMA ring via `ExpertReadQueue` | Wave32 WMMA kernels, L2 host RAM tier, HIP completion events and VRAM pool layout |
| DeepSeek CUDA | Validated EXL3 records from the per-rank cold store | Hot partition, parity groups, layer ordering, rank coordination and graph recovery |
| Ergo CUDA | Packed slices or six EXL3 components | Quantization layout, peer placement, prefetch order and GPU transfer events |
| Inkling and Qwen4 Metal | Shared slot sizing in the existing unified-memory planners | The existing mapped pools and MetalColdExpertLru remain in place |

## Reader and buffer ownership

Use [ExpertReadBatch](../src/expert_offload.hpp) for non-overlapping byte ranges in one destination. Construct the batch with the actual destination capacity. A tensor range is relative to its tensor. A file range is absolute and its source extent must have been validated by the model. Mappings, file descriptors and destination bytes must remain valid until execution completes. Mapped sources must be disjoint from the destination.

An identical request to the same destination is idempotent. A second destination for the same source receives a copy of the first result. Zero-length components do no work. The default reader retries interrupted reads and completes short reads. A failed batch can have partially written bytes. Publish its cache entry only after success.

The synchronous implementation executes each distinct file range in order. `ExpertReadBatch::execute_batched` adds a batched/vectored transport hook (such as `AsyncBlockReader::batch_transport()` using Linux `io_uring` in [async_io.hpp](../src/async_io.hpp)) strictly below bounds checks, overlap checks, and duplicate handling. Short completions and non-cancellation transport errors (such as `-ENOSYS`/`-EPERM`) fall back to the synchronous reader, while `-ECANCELED` throws `std::system_error(ECANCELED)` without running fallback. Test short completions, unsupported kernels, cancellation and fallback before measuring throughput. A read callback returns the number of bytes completed and must finish using its destination before returning.

[ExpertReadQueue](../src/expert_offload.hpp) has a single coordinating caller and bounded worker slots. Start workers before submission. The ordered pipeline also works synchronously without workers and for one request. A worker may fill another slot while the caller consumes a completed one. The consumer must finish using the bytes before returning. The queue drains outstanding reads on callback failure before releasing borrowed state. A GPU copy that outlives that callback requires a backend event before the next write to that slot. Ergo uses its staging events for this purpose. DeepSeek stages validated cold records synchronously inline through `ExpertReadBatch` into a single reusable host buffer to avoid cross-thread wakeups and cache-line bouncing on unified-memory and page-cache hits.

## Memory, eviction and metrics

Calculate available capacity after backend-specific reservations. Use the same units for the budget and stride. A mapped unified-memory slot consumes the physical budget once. Discrete staging and resident storage are separate allocations. Keep model-specific minimums explicit. The common victim scan considers free slots first, then eligible slots ordered by frequency and age. An exhausted pool must wait, use a safe staging path or fail before overwriting protected data.

The existing cold_moe fields in /status and /metrics are logical counters. Inkling includes bounded RAM fills from file mappings. Qwen4 counts explicit expert file reads. Ergo counts VRAM hits, peer-GPU executions, CPU-drain executions, and NVMe payloads consumed by the transfer path. DeepSeek executes hot experts inside CUDA graphs without host-side per-expert accounting, so `total_expert_calls`, `pcie_streams`, and `nvme_bytes_read` count cold records staged locally on this rank. A mapped page fault or cached pread is invisible to device-level accounting here. Use OS disk counters to verify physical reads.

## Validation protocol

1. Run make test-host for the common reader, memory planners, queue failures, EXL3 record parity and telemetry. Run make test on supported hardware. For a compile-only Spark check use make -j1 CUDA_ARCH=sm_121a warpgrid.
2. Compare the base and candidate with identical checkpoints, precision, prompt token IDs, greedy sampling, context, chunk size, slot count, topology and memory caps. Record the commit, hardware, build flags and commands. Keep approximate routing off.
3. Compare packed bytes and generated token IDs. Run one fully resident case and one constrained case for each supported model. Repeat cold and warm runs on a dedicated machine. Confirm storage traffic with disk counters and check that peak host and device allocations match the intended topology.
4. Report prefill and decode tokens per second, median and p95 first-token latency, peak memory, logical expert bytes and physical reads. For DeepSeek record cold misses and forward replays per rank. For Ergo include prefetch failures and peer placement. Reject unexpected output drift, stale buffer reuse or unexplained regressions in the resident path.

A compiler pass alone cannot establish GPU parity or an inference speedup. Use a dedicated test window for model runs.
