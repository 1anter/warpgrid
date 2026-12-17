# Qwen4 prefix reuse with streamed KV

Streamed KV keeps prefix caching off by default. On a discrete GPU set
`WARPGRID_Q4_KV_STREAM=1`, `WARPGRID_Q4_PREFIX_CACHE=1` and
`WARPGRID_Q4_PREFIX_GB=12` to request a 12 GiB host pool. A positive
prefix cap also opts in on its own. Either prefix setting at zero disables
the cache. An explicit HiCache RAM budget overrides the cap and a zero
RAM budget disables streamed snapshots.

HiCache checks host headroom after model loading. The pool must cover at
least the configured context across all slots and two state snapshots.
Check for the HiCache host pool and block count at startup. Live K/V and
saved K/V both reside in host memory. The compressed index and recurrent
state are transferred between the GPU and the host pool on save and restore.

With the settings above, run `tests/test_qwen4_rocm_prefill /models/qwen4-nvfp4`.
The test overwrites the live mirror before restoring a fragmented prefix
and compares every continuation logit. Repeat with the cache disabled to
exercise the default path.

For long contexts, run `python3 tests/test_qwen4_chat.py --prefix-long` with
the Qwen4 NVFP4 tokenizer. It sends two different questions per archive and
checks both the retrieved codes and the exact cached-token counts. Increase
the RAM budget if the pool cannot cover 524,304 tokens.
