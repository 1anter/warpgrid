#!/usr/bin/env bash
# Amazon Ergo 1.1T on 4x NVIDIA DGX Spark (GB10, sm_121a, 486.8 GiB total unified memory)
# with TP=4 / EP=4 over 200GbE/400GbE RoCE RDMA (100% RAM-resident, zero NVMe spill).
#
# Memory budget per DGX Spark (121.7 GiB usable unified memory each):
#   - Quant B (~378 GiB): ~88.4 GiB routed experts (64/256 per layer) + ~9.3 GiB sharded dense/embed/lm_head
#                         + ~0.5 GiB sharded KV + ~2.5 GiB scratch = ~100.7 GiB/Spark (>=20 GiB free!)
#   - Quant A (~281 GiB): ~64.1 GiB routed experts (64/256 per layer) + ~9.3 GiB sharded dense/embed/lm_head
#                         + ~0.5 GiB sharded KV + ~2.5 GiB scratch = ~76.4 GiB/Spark (>=45 GiB free!)
#
# Build (on all 4 nodes):
#   make -j ARCH=sm_121a
#
# Network cabling options:
#   Option A — 200/400GbE RoCE switch (recommended):
#     All 4 Sparks connect port 0 (enp1s0f0np0 / rocep1s0f0) to the switch on the same subnet
#     (e.g. 192.168.100.1..4/24). NCCL uses default Ring/Tree over RoCE.
#
#   Option B — Switchless 4-node dual-QSFP ring (zero switch required):
#     Connect each Spark's two 200GbE QSFP ports in a closed ring:
#       Spark 0 port1 <-> Spark 1 port0
#       Spark 1 port1 <-> Spark 2 port0
#       Spark 2 port1 <-> Spark 3 port0
#       Spark 3 port1 <-> Spark 0 port0
#     Set NCCL_ALGO=Ring, list both HCAs (NCCL_IB_HCA="rocep1s0f0,rocep1s0f1"),
#     and point NCCL_SOCKET_IFNAME at the management/ring interface reachable by all 4 nodes.
#
# Usage (start TP_RANK=0 first, then Ranks 1, 2, 3):
#   # On Master (Rank 0, serves OpenAI API on :8888):
#   TP_RANK=0 TP_MASTER=192.168.100.1:29500 MODEL_DIR=/path/to/ergo-quant-b ./recipes/ergo/dgx-spark-tp4.sh
#
#   # On Workers (Ranks 1, 2, 3):
#   TP_RANK=1 TP_MASTER=192.168.100.1:29500 MODEL_DIR=/path/to/ergo-quant-b ./recipes/ergo/dgx-spark-tp4.sh
#   TP_RANK=2 TP_MASTER=192.168.100.1:29500 MODEL_DIR=/path/to/ergo-quant-b ./recipes/ergo/dgx-spark-tp4.sh
#   TP_RANK=3 TP_MASTER=192.168.100.1:29500 MODEL_DIR=/path/to/ergo-quant-b ./recipes/ergo/dgx-spark-tp4.sh
set -euo pipefail

WARPGRID_BIN="${WARPGRID_BIN:-./warpgrid}"
MODEL_DIR="${MODEL_DIR:-./ergo-1.1t-quant-b}"
TP_RANK="${TP_RANK:-0}"
TP_MASTER="${TP_MASTER:-192.168.100.1:29500}"
PORT="${PORT:-8888}"
MAX_SLOTS="${MAX_SLOTS:-1}"
MAX_SEQ_LEN="${MAX_SEQ_LEN:-32768}"
MAX_CHUNK="${MAX_CHUNK:-4096}"
DEFAULT_TEMP="${DEFAULT_TEMP:-1.0}"
DEFAULT_TOP_P="${DEFAULT_TOP_P:-0.99}"
TOPOLOGY="${TOPOLOGY:-switch}" # switch | ring

# RoCE / NCCL transport (adjust interface/HCA names to match `ip -br a` and `ibv_devinfo`)
export NCCL_SOCKET_IFNAME="${NCCL_SOCKET_IFNAME:-enp1s0f0np0}"
export NCCL_IB_GID_INDEX="${NCCL_IB_GID_INDEX:-3}"
if [[ "${TOPOLOGY}" == "ring" ]]; then
    export NCCL_ALGO="${NCCL_ALGO:-Ring}"
    export NCCL_IB_HCA="${NCCL_IB_HCA:-rocep1s0f0,rocep1s0f1}"
else
    export NCCL_IB_HCA="${NCCL_IB_HCA:-rocep1s0f0}"
fi

# If libnccl.so.2 is not on default linker paths, point WARPGRID_NCCL_LIB directly at it:
# export WARPGRID_NCCL_LIB=/usr/lib/aarch64-linux-gnu/libnccl.so.2
if [[ -n "${WARPGRID_NCCL_LIB:-}" ]]; then
    export WARPGRID_NCCL_LIB
fi

ARGS=(
    --model "${MODEL_DIR}"
    --served-model-name "${SERVED_MODEL_NAME:-Amazon-Ergo-1.1T}"
    --tp-size 4
    --tp-rank "${TP_RANK}"
    --tp-master "${TP_MASTER}"
    --max-slots "${MAX_SLOTS}"
    --max-seq-len "${MAX_SEQ_LEN}"
    --max-chunk "${MAX_CHUNK}"
    --default-temp "${DEFAULT_TEMP}"
    --default-top-p "${DEFAULT_TOP_P}"
)

if [[ "${TP_RANK}" == "0" ]]; then
    ARGS+=(--port "${PORT}" --dashboard)
fi

exec "${WARPGRID_BIN}" "${ARGS[@]}" "$@"
