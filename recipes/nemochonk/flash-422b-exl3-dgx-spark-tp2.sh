#!/usr/bin/env bash
set -euo pipefail

WARPGRID_BIN="${WARPGRID_BIN:-./warpgrid}"
MODEL_DIR="${MODEL_DIR:-./NemoChonk-Flash-422B-A24B-Preview-EXL3-3.0bpw}"
DFLASH2_DIR="${DFLASH2_DIR:-}"
DRAFT_K="${DRAFT_K:-3}"
TP_RANK="${TP_RANK:-0}"
TP_MASTER="${TP_MASTER:-192.168.100.1:29500}"
HOST="${HOST:-0.0.0.0}"
PORT="${PORT:-8888}"
MAX_SLOTS="${MAX_SLOTS:-4}"
MAX_SEQ_LEN="${MAX_SEQ_LEN:-263000}"
MAX_CHUNK="${MAX_CHUNK:-2048}"
DEFAULT_TEMP="${DEFAULT_TEMP:-1.0}"
DEFAULT_TOP_P="${DEFAULT_TOP_P:-1.0}"
DEFAULT_MIN_P="${DEFAULT_MIN_P:-0.005}"
DRY_MULTIPLIER="${DRY_MULTIPLIER:-0.0}"
LOOP_ACTION="${LOOP_ACTION:-compact-hint}"
RANK_CACHE_DIR="${RANK_CACHE_DIR:-}"
MODE="${MODE:-lossless}"

export NCCL_SOCKET_IFNAME="${NCCL_SOCKET_IFNAME:-enp1s0f0np0}"
export NCCL_IB_HCA="${NCCL_IB_HCA:-rocep1s0f0,rocep1s0f1}"
export NCCL_IB_GID_INDEX="${NCCL_IB_GID_INDEX:-3}"
if [[ -n "${WARPGRID_NCCL_LIB:-}" ]]; then
    export WARPGRID_NCCL_LIB
fi

ARGS=(
    --model "${MODEL_DIR}"
    --served-model-name "${SERVED_MODEL_NAME:-NemoChonk-Flash-422B}"
    --tp-size 2
    --tp-rank "${TP_RANK}"
    --tp-master "${TP_MASTER}"
    --max-slots "${MAX_SLOTS}"
    --max-seq-len "${MAX_SEQ_LEN}"
    --max-chunk "${MAX_CHUNK}"
    --default-temp "${DEFAULT_TEMP}"
    --default-top-p "${DEFAULT_TOP_P}"
    --default-min-p "${DEFAULT_MIN_P}"
    --dry-multiplier "${DRY_MULTIPLIER}"
    --loop-action "${LOOP_ACTION}"
)

if [[ -n "${RANK_CACHE_DIR}" ]]; then
    mkdir -p "${RANK_CACHE_DIR}"
    ARGS+=(--rank-cache "${RANK_CACHE_DIR}")
fi

if [[ "${DRAFT_K}" == "0" ]]; then
    ARGS+=(--draft-k 0)
elif [[ "${DRAFT_K}" -gt 0 && -n "${DFLASH2_DIR}" && -d "${DFLASH2_DIR}" ]]; then
    ARGS+=(--dflash2 "${DFLASH2_DIR}" --draft-k "${DRAFT_K}")
fi

case "${MODE}" in
    lossless) ;;
    dense-nvfp4) ARGS+=(--dense-nvfp4) ;;
    fast-fp8) ARGS+=(--fast-fp8) ;;
    *)
        echo "Error: unknown MODE='${MODE}' (expected: lossless | dense-nvfp4 | fast-fp8)" >&2
        exit 1
        ;;
esac

if [[ "${TP_RANK}" == "0" ]]; then
    ARGS+=(
        --host "${HOST}"
        --port "${PORT}"
        --dashboard
    )
fi

exec "${WARPGRID_BIN}" "${ARGS[@]}" "$@"
