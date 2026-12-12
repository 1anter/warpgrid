## Summary

<!-- What does this PR change and why? Link any related issues. -->

## Changes

-
-

## Verification

<!-- Check all that apply and include test counts / hardware details where relevant. -->

- [ ] `make test-host`
- [ ] `make asan`
- [ ] `make bench-test`
- [ ] `make NO_CUDA=1 test-nocuda` (Linux / CPU-only)
- [ ] `make bench-pr` (`PROFILE=quick` or `PROFILE=full`; include `--baseline` delta for kernel / perf PRs)
- [ ] Hardware / GPU kernel verification (specify GPU, backend, and model if applicable)

### PR Benchmark Evidence

<!-- Paste the Markdown output from `make bench-pr` (or `python3 -m bench.pr_check`) below when changing inference, server, or kernel code. For release / quantization PRs, also include HumanEval / HumanEval+, gbench avg@3, and KL(BF16 || Q) + PPL results. -->

## Risk & Compatibility

- **Breaking changes:** None / Describe
- **OpenAI API / CLI compatibility:** Preserved / Describe
