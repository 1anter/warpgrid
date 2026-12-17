# Repeating short BF16 prompts

For A/B checks on a fixed ROCm installation, set `WARPGRID_Q4_BF16_AUTOTUNE=0`
before loading the model. This selects the first hipBLASLt heuristic for
BF16 GEMMs with 8–128 rows. The default still times the candidates.
Different reduction orders can change rounding. This switch only removes
timing variance from plan selection. FP8 plans are unaffected.

Run the following from the repository root with the same model and GPU
settings for both processes. Each invocation checks all logits for finiteness.

```sh
set -e
dir=$(mktemp -d)
trap 'rm -f "$dir/a" "$dir/b" && rmdir "$dir"' EXIT
export WARPGRID_Q4_BF16_AUTOTUNE=0
for run in a b; do
    ./tests/test_qwen4_rocm_prefill /models/qwen4-nvfp4 --short-logits "$dir/$run"
done
cmp "$dir/a" "$dir/b"
```
