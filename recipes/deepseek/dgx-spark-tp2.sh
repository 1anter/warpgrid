#!/usr/bin/env bash
# DeepSeek-V4.1-Flash (EXL3 2.9 bpw) on 2x NVIDIA DGX Spark (GB10, sm_121a) with TP=2
# over Dual-Rail 400GbE RoCE RDMA.
#
# Build (on both nodes):
#   make -j CUDA_ARCH=sm_121a
#
# Usage (always start Rank 0 first so it binds TP_MASTER before Rank 1 connects):
#   # 1. On Master (Rank 0, serves OpenAI API + /dashboard on :8000):
#   TP_RANK=0 TP_MASTER=192.168.100.59:29500 \
#     MODEL_DIR=/path/to/DeepSeek-V4.1-Flash-EXL3-2.9bpw \
#     ENGRAM_DIR=/path/to/engram \
#     ./recipes/deepseek/dgx-spark-tp2.sh
#
#   # 2. On Worker (Rank 1):
#   TP_RANK=1 TP_MASTER=192.168.100.59:29500 ./recipes/deepseek/dgx-spark-tp2.sh
#
# Notes:
#   - Defaults to 8 resident 300K KV slots + 64 GiB NVMe prefix spill (--ssd-cache) for 9+ devs.
#   - EXL3 checkpoints include embedded DSpark draft weights; omit --dspark.
#   - Opt-in router pruning: ROUTER_TOP_P=0.85 ROUTER_MIN_K=3 (set ROUTER_TOP_P=1.0 to disable).
set -euo pipefail

WARPGRID_BIN="${WARPGRID_BIN:-./warpgrid}"
MODEL_DIR="${MODEL_DIR:-./DeepSeek-V4.1-Flash-1017-EXL3-EAQ-v1-2.9-bpw}"
ENGRAM_DIR="${ENGRAM_DIR:-}"
TP_RANK="${TP_RANK:-0}"
TP_MASTER="${TP_MASTER:-192.168.100.59:29500}"
PORT="${PORT:-8000}"
MAX_SLOTS="${MAX_SLOTS:-8}"
MAX_SEQ_LEN="${MAX_SEQ_LEN:-300000}"
DRAFT_K="${DRAFT_K:-5}"
ROUTER_TOP_P="${ROUTER_TOP_P:-0.85}"
ROUTER_MIN_K="${ROUTER_MIN_K:-3}"
SSD_CACHE_DIR="${SSD_CACHE_DIR:-/tmp/wg-ds-ssd-cache}"
SSD_CACHE_GB="${SSD_CACHE_GB:-64}"

# RoCE / NCCL transport (adjust interface/HCA names to match `ip -br a` and `ibv_devinfo`)
export NCCL_SOCKET_IFNAME="${NCCL_SOCKET_IFNAME:-enp1s0f0np0}"
if [[ -n "${WARPGRID_NCCL_LIB:-}" ]]; then
    export WARPGRID_NCCL_LIB
fi

ARGS=(
    --tp-size 2
    --tp-rank "${TP_RANK}"
    --tp-master "${TP_MASTER}"
    --max-slots "${MAX_SLOTS}"
    --max-seq-len "${MAX_SEQ_LEN}"
    --draft-k "${DRAFT_K}"
)

if [[ -n "${ROUTER_TOP_P}" && "${ROUTER_TOP_P}" != "1.0" ]]; then
    ARGS+=(--router-top-p "${ROUTER_TOP_P}" --router-min-k "${ROUTER_MIN_K}")
fi

if [[ "${TP_RANK}" == "0" ]]; then
    ARGS+=(
        --model "${MODEL_DIR}"
        --port "${PORT}"
        --dashboard
    )
    if [[ -n "${ENGRAM_DIR}" ]]; then
        ARGS+=(--engram "${ENGRAM_DIR}")
    fi
    if [[ -n "${SSD_CACHE_DIR}" && "${SSD_CACHE_GB}" != "0" ]]; then
        mkdir -p "${SSD_CACHE_DIR}"
        ARGS+=(--ssd-cache "${SSD_CACHE_DIR}" --ssd-cache-gb "${SSD_CACHE_GB}")
    fi
fi

exec "${WARPGRID_BIN}" "${ARGS[@]}" "$@"
