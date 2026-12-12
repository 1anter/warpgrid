# Contributing to WarpGrid

Thank you for your interest in contributing to WarpGrid! WarpGrid is a standalone, zero-Python C++20/GPU inference engine (CUDA, Apple Metal, ROCm, and Vulkan) built around a clean, dependency-minimal `Makefile`.

## Before You Start

- **Check existing issues and PRs** before opening a new one so we don't duplicate work.
- For larger features or architectural changes, open an issue first to align on design and scope.
- Keep PRs focused on a single concern (one bug fix, one optimization, or one feature per PR).

## Development Setup & Building

WarpGrid requires only a C++20 compiler, `make`, and the native GPU toolchain for your platform (CUDA Toolkit on Linux/NVIDIA, Xcode Command Line Tools on Apple Silicon, or ROCm/HIP on AMD Linux):

```bash
# Build warpgrid for the current platform (auto-detects macOS Metal / Linux CUDA / Linux ROCm)
make

# Run the platform test suite (host tests + GPU kernel tests)
make test

# Run host-only tests on machines without a GPU toolchain
make test-nocuda

# Run benchmark tooling tests
make bench-test
```

### Platform Notes

- **NVIDIA CUDA:** Override GPU architecture if needed, e.g. `make CUDA_ARCH=sm_121a` (DGX Spark GB10) or `CUDA_ARCH=sm_89`.
- **Apple Silicon:** Builds natively with Apple Metal (`make` and `make test`).
- **AMD ROCm:** Builds via `hipcc` (`make` and `make test`).

## Pull Request Process

1. **Fork and branch from `main`** (`git checkout -b fix/short-description` or `feat/short-description`).
2. **Keep runtime dependencies zero:** Do not introduce Python runtime dependencies or heavy build systems (CMake/Bazel) into the core inference binary.
3. **Add tests for your change:**
   - Logic, parsing, scheduling, and server changes belong in `tests/test_host.cpp`.
   - GPU kernel changes should include numerical parity / unit tests in the corresponding backend test target (`tests/test_metal_kernels`, `tests/test_cuda_gguf_kernels`, `tests/test_rocm_kernels`, etc.).
   - Verify `make test` (or `make test-nocuda` if you don't have local GPU hardware) passes cleanly before opening the PR.
4. **Open a Pull Request against `main`** with:
   - What changed and why.
   - Hardware, OS, and toolchain used to test (e.g., `Ubuntu 24.04, CUDA 13.5, RTX 5090` or `macOS 15, M4 Max`).
   - Standardized quality + throughput evidence from `make bench-pr` (or before/after `--baseline` delta for kernel / performance PRs).
5. **Review:** All pull requests to `main` require maintainer approval (`@dpolistwm` or `@cglab-public`).

## Standardized PR Benchmarks & Quality Gate

Use `make bench-pr` (`python3 -m bench.pr_check`) against a live WarpGrid server so external contributors (e.g., 6 GB laptop GPUs) and workstation / datacenter contributors (Apple Silicon, DGX Spark, RTX PRO 6000) report throughput and quality in one apples-to-apples format:

```bash
# Quick profile (~2 min; fits 6 GB GPUs & 16 GB M4 Mac mini):
# p512 + p2048 prefill/decode (c=1, 3 repeats -> p50/mean/min & TTFT p50) + quality checks
make bench-pr URL=http://127.0.0.1:8080 PROFILE=quick LABEL="RTX 4050 6GB / Q4_K_M"

# Full profile (workstations, M5 Max, DGX Spark, RTX PRO 6000):
# adds p4096 prefill/decode and c=4 concurrent batching
make bench-pr URL=http://127.0.0.1:8080 PROFILE=full LABEL="DGX Spark / NVFP4"
```

### A/B Regression Check for Kernel & Performance PRs

Record a baseline on `main` (before your change), then compare your PR branch against it:

```bash
# 1. On main:
make bench-pr URL=http://127.0.0.1:8080 PROFILE=full LABEL="M5 Max / Q4" OUT=/tmp/base.json

# 2. On your PR branch (exits non-zero if any p50 throughput/TTFT regresses >5% or quality regresses):
make bench-pr URL=http://127.0.0.1:8080 PROFILE=full LABEL="M5 Max / Q4" BASELINE=/tmp/base.json
```

Paste the generated Markdown PR evidence block directly into your PR description. Always report `p50`, `mean`, and `min` (never cherry-pick max).

### Full Release & Quantization Quality Gate

For releases, new quantization formats, or sampler / attention kernel changes that can affect logits, maintainers additionally run the full quality gate before tagging:

- **Code & reasoning accuracy:** `HumanEval` / `HumanEval+` and `gbench` (`avg@3`).
- **Quantization / kernel numerical fidelity:** `KL(BF16 || Q)` divergence and perplexity (`PPL`) against the reference `BF16` weights.

## Reporting Issues

When filing a bug report, please include:
- OS, CPU/GPU model, and driver / CUDA / ROCm / macOS version.
- Exact `make` command or binary release version.
- Model / quantization format and exact CLI flags used to reproduce.
- Full compiler output or runtime log snippet.

## License

By contributing to WarpGrid, you agree that your contributions will be licensed under the [Apache License 2.0](LICENSE).
