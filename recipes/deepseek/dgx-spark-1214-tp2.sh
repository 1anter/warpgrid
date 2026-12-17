#!/usr/bin/env bash
set -euo pipefail

WARPGRID_BIN="${WARPGRID_BIN:-./warpgrid}"
MODEL_DIR="${MODEL_DIR:-./DeepSeek-V4.1-Flash-1214-EXL3-3.07bpw}"
ENGRAM_DIR="${ENGRAM_DIR:-}"
TP_RANK="${TP_RANK:-0}"
TP_MASTER="${TP_MASTER:-192.168.100.1:29500}"
HOST="${HOST:-0.0.0.0}"
PORT="${PORT:-8000}"
MAX_SLOTS="${MAX_SLOTS:-8}"
MAX_SEQ_LEN="${MAX_SEQ_LEN:-262144}"
MAX_CHUNK="${MAX_CHUNK:-4096}"
DRAFT_K="${DRAFT_K:-5}"
KV_BUDGET_GB="${KV_BUDGET_GB:-0}"
ROUTER_TOP_P="${ROUTER_TOP_P:-1.0}"
ROUTER_MIN_K="${ROUTER_MIN_K:-3}"
SSD_CACHE_DIR="${SSD_CACHE_DIR:-/tmp/wg-ds1214-ssd-cache}"
SSD_CACHE_GB="${SSD_CACHE_GB:-64}"
RANK_CACHE_DIR="${RANK_CACHE_DIR:-}"
COLD_MOE_PCT="${COLD_MOE_PCT:-0}"
MOE_NVME_DIR="${MOE_NVME_DIR:-${RANK_CACHE_DIR:-/tmp/wg-ds1214-cold-moe}}"
EXPERT_PROFILE="${EXPERT_PROFILE:-${MOE_NVME_DIR}/expert-profile.txt}"
REFRESH_EXPERT_PROFILE="${REFRESH_EXPERT_PROFILE:-0}"
COMPACT_MEM="${COMPACT_MEM:-1}"

if [[ "${COMPACT_MEM}" == "1" ]]; then
    if [[ "$(id -u)" == "0" ]]; then
        sync || true
        echo 3 > /proc/sys/vm/drop_caches 2>/dev/null || true
        echo 1 > /proc/sys/vm/compact_memory 2>/dev/null || true
    elif command -v sudo >/dev/null 2>&1 && sudo -n true 2>/dev/null; then
        sync || true
        sudo -n sh -c 'echo 3 > /proc/sys/vm/drop_caches; echo 1 > /proc/sys/vm/compact_memory' 2>/dev/null || true
    fi
fi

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
    --max-chunk "${MAX_CHUNK}"
    --draft-k "${DRAFT_K}"
)

if [[ -n "${KV_BUDGET_GB}" && "${KV_BUDGET_GB}" != "0" ]]; then
    ARGS+=(--kv-budget-gb "${KV_BUDGET_GB}")
fi

if [[ -n "${ROUTER_TOP_P}" && "${ROUTER_TOP_P}" != "1.0" ]]; then
    ARGS+=(--router-top-p "${ROUTER_TOP_P}" --router-min-k "${ROUTER_MIN_K}")
fi

if [[ -n "${RANK_CACHE_DIR}" ]]; then
    mkdir -p "${RANK_CACHE_DIR}"
    ARGS+=(--rank-cache "${RANK_CACHE_DIR}")
fi

if [[ -n "${COLD_MOE_PCT}" && "${COLD_MOE_PCT}" != "0" ]]; then
    mkdir -p "${MOE_NVME_DIR}"
    if command -v df >/dev/null 2>&1; then
        MOE_FSTYPE="$(df -T "${MOE_NVME_DIR}" 2>/dev/null | awk 'NR==2 {print $2}' || true)"
        if [[ "${MOE_FSTYPE}" == "tmpfs" || "${MOE_FSTYPE}" == "ramfs" ]]; then
            echo "[dgx-spark-1214-tp2] WARNING: MOE_NVME_DIR (${MOE_NVME_DIR}) is on ${MOE_FSTYPE} (RAM-backed); point MOE_NVME_DIR at an NVMe mount to realize Cold-MoE RAM savings." >&2
        fi
    fi
    ARGS+=(--cold-moe-pct "${COLD_MOE_PCT}" --moe-nvme-dir "${MOE_NVME_DIR}")
fi

if [[ "${TP_RANK}" == "0" ]]; then
    ARGS+=(
        --model "${MODEL_DIR}"
        --host "${HOST}"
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
    if [[ -n "${COLD_MOE_PCT}" && "${COLD_MOE_PCT}" != "0" && -n "${EXPERT_PROFILE}" ]]; then
        if [[ -f "${EXPERT_PROFILE}" ]] && grep -qE '^[[:space:]]*[0-9]+[[:space:]]+[0-9]+[[:space:]]+[1-9][0-9]*' "${EXPERT_PROFILE}"; then
            ARGS+=(--hot-experts "${EXPERT_PROFILE}")
            if [[ "${REFRESH_EXPERT_PROFILE}" == "1" ]]; then
                ARGS+=(--export-expert-profile "${EXPERT_PROFILE}")
            fi
        else
            ARGS+=(--export-expert-profile "${EXPERT_PROFILE}")
        fi
    fi
fi

exec "${WARPGRID_BIN}" "${ARGS[@]}" "$@"
