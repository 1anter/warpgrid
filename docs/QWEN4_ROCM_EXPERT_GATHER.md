# Qwen4 mapped expert reads on gfx1100

Set `WARPGRID_Q4_EXPERT_GATHER=1` with Cold-MoE, the RAM tier and a
single slot to try this decode path. It pins the entire routed expert
tier in host RAM. Leave it off on machines with limited host memory.
Look for `mapped expert gather` in the RAM tier startup log.

For one token, each layer can load up to eight missing experts into the VRAM
pool in one launch. Each record contains the original NVFP4 weights, block
scales and global scales. Direct RAM slots are immutable after a successful
read. Other batches, bounded RAM caches and hosts without mapped memory
keep the asynchronous DMA path. A failed mapping falls back to pageable RAM.

Run `tests/test_host` for publication, rollback and DMA interoperability.
Run `tests/test_rocm_kernels` on gfx1100 to check all three projections and
their scales against the packed records.
