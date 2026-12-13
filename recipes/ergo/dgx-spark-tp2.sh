#!/usr/bin/env bash
# Amazon Ergo 1.1T Quant A (~281 GiB) on 2x NVIDIA DGX Spark (GB10, sm_121a, 243.4 GiB total unified memory)
# with TP=2 / EP=2 over 200GbE RoCE RDMA + Cold-MoE NVMe tiering.
#
# Memory budget per DGX Spark (121.7 GiB usable unified memory each):
#   - Sharded dense/embed/lm_head + KV + scratch: ~18 GiB/Spark
#   - Hot routed experts in unified RAM (tier_pool VRAM): ~97 GiB/Spark (~84% of this rank's 8,064 experts)
#   - Cold routed experts on NVMe (async 4-thread pread prefetch): ~22 GiB/Spark (~16% of local experts)
#   - Unified memory auto-detection sets pinned host RAM budget to 0 so cold overflow goes straight to NVMe
#     without double-allocating unified LPDDR5X.
#
# Build (on both nodes):
#   make -j ARCH=sm_121a
#
# Usage (start TP_RANK=0 first, then TP_RANK=1):
#   # On Master (Rank 0, serves OpenAI API on :8888):
#   TP_RANK=0 TP_MASTER=192.168.100.1:29500 MODEL_DIR=/path/to/ergo-quant-a ./recipes/ergo/dgx-spark-tp2.sh
#
#   # On Worker (Rank 1):
#   TP_RANK=1 TP_MASTER=192.168.100.1:29500 MODEL_DIR=/path/to/ergo-quant-a ./recipes/ergo/dgx-spark-tp2.sh
set -euo pipefail

WARPGRID_BIN="${WARPGRID_BIN:-./warpgrid}"
MODEL_DIR="${MODEL_DIR:-./ergo-1.1t-quant-a}"
TP_RANK="${TP_RANK:-0}"
TP_MASTER="${TP_MASTER:-192.168.100.1:29500}"
PORT="${PORT:-8888}"
MAX_SLOTS="${MAX_SLOTS:-1}"
MAX_SEQ_LEN="${MAX_SEQ_LEN:-32768}"
MAX_CHUNK="${MAX_CHUNK:-4096}"
DEFAULT_TEMP="${DEFAULT_TEMP:-1.0}"
DEFAULT_TOP_P="${DEFAULT_TOP_P:-0.99}"

# Optional: pass a routing histogram profile (hot_experts.json) so the hottest ~84% experts stay RAM-resident:
# export WARPGRID_ERGO_HOT_MAP=/path/to/hot_experts.json

# RoCE / NCCL transport (direct back-to-back 200GbE QSFP or switch)
export NCCL_SOCKET_IFNAME="${NCCL_SOCKET_IFNAME:-enp1s0f0np0}"
export NCCL_IB_HCA="${NCCL_IB_HCA:-rocep1s0f0}"
export NCCL_IB_GID_INDEX="${NCCL_IB_GID_INDEX:-3}"
if [[ -n "${WARPGRID_NCCL_LIB:-}" ]]; then
    export WARPGRID_NCCL_LIB
fi

ARGS=(
    --model "${MODEL_DIR}"
    --served-model-name "${SERVED_MODEL_NAME:-Amazon-Ergo-1.1T}"
    --tp-size 2
    --tp-rank "${TP_RANK}"
    --tp-master "${TP_MASTER}"
    --max-slots "${MAX_SLOTS}"
    --max-seq-len "${MAX_SEQ_LEN}"
    --max-chunk "${MAX_CHUNK}"
    --default-temp "${DEFAULT_TEMP}"
    --default-top-p "${DEFAULT_TOP_P}"
)

if [[ -n "${VRAM_BUDGET_GB:-}" ]]; then
    ARGS+=(--vram-budget "${VRAM_BUDGET_GB}")
fi

if [[ "${TP_RANK}" == "0" ]]; then
    ARGS+=(--port "${PORT}" --dashboard)
fi

exec "${WARPGRID_BIN}" "${ARGS[@]}" "$@"
