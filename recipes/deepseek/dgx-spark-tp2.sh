#!/usr/bin/env bash
# DeepSeek-V4.1-Flash (EXL3 3.07 bpw: cglab-org/DeepSeek-V4.1-Flash-1017-EXL3-3.07bpw)
# on 2x NVIDIA DGX Spark (GB10, sm_121a) with TP=2 over Dual-Rail 400GbE RoCE RDMA.
#
# Build (on both nodes):
#   make -j CUDA_ARCH=sm_121a
#
# Usage (always start Rank 0 first so it binds TP_MASTER before Rank 1 connects):
#   # 1. On Master (Rank 0, serves OpenAI API + /dashboard on :8000):
#   TP_RANK=0 TP_MASTER=192.168.100.1:29500 \
#     MODEL_DIR=/path/to/DeepSeek-V4.1-Flash-1017-EXL3-3.07bpw \
#     ENGRAM_DIR=/path/to/engram \
#     ./recipes/deepseek/dgx-spark-tp2.sh
#
#   # 2. On Worker (Rank 1):
#   TP_RANK=1 TP_MASTER=192.168.100.1:29500 ./recipes/deepseek/dgx-spark-tp2.sh
#
# Notes:
#   - Defaults to 8 resident 300K KV slots + 64 GiB NVMe prefix spill (--ssd-cache) for 9+ devs.
#   - Defaults to COLD_MOE_PCT=10 (~9.5 GiB/rank freed via NVMe offload) for >=8-10 GiB OS headroom;
#     set COLD_MOE_PCT=0 to keep 100% of routed experts resident in RAM.
#   - On first run (no EXPERT_PROFILE yet), Rank 0 exports live expert routing hits to
#     EXPERT_PROFILE; subsequent restarts automatically load it via --hot-experts with a stable
#     partition so .wgcm / .wgrc caches warm-boot without accumulating obsolete generations
#     (set REFRESH_EXPERT_PROFILE=1 or delete EXPERT_PROFILE to re-collect).
#   - Set RANK_CACHE_DIR=/path/to/cache on both nodes for fast warm boots (reuses .wgrc + .wgcm).
#   - EXL3 checkpoints include embedded DSpark draft weights; omit --dspark.
#   - Opt-in router pruning: ROUTER_TOP_P=0.85 ROUTER_MIN_K=3 (set ROUTER_TOP_P=1.0 to disable).
set -euo pipefail

WARPGRID_BIN="${WARPGRID_BIN:-./warpgrid}"
MODEL_DIR="${MODEL_DIR:-./DeepSeek-V4.1-Flash-1017-EXL3-3.07bpw}"
ENGRAM_DIR="${ENGRAM_DIR:-}"
TP_RANK="${TP_RANK:-0}"
TP_MASTER="${TP_MASTER:-192.168.100.1:29500}"
PORT="${PORT:-8000}"
MAX_SLOTS="${MAX_SLOTS:-8}"
MAX_SEQ_LEN="${MAX_SEQ_LEN:-300000}"
DRAFT_K="${DRAFT_K:-5}"
ROUTER_TOP_P="${ROUTER_TOP_P:-0.85}"
ROUTER_MIN_K="${ROUTER_MIN_K:-3}"
SSD_CACHE_DIR="${SSD_CACHE_DIR:-/tmp/wg-ds-ssd-cache}"
SSD_CACHE_GB="${SSD_CACHE_GB:-64}"
RANK_CACHE_DIR="${RANK_CACHE_DIR:-}"
COLD_MOE_PCT="${COLD_MOE_PCT:-10}"
MOE_NVME_DIR="${MOE_NVME_DIR:-${RANK_CACHE_DIR:-/tmp/wg-ds-cold-moe}}"
EXPERT_PROFILE="${EXPERT_PROFILE:-${MOE_NVME_DIR}/expert-profile.txt}"
REFRESH_EXPERT_PROFILE="${REFRESH_EXPERT_PROFILE:-0}"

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

if [[ -n "${RANK_CACHE_DIR}" ]]; then
    mkdir -p "${RANK_CACHE_DIR}"
    ARGS+=(--rank-cache "${RANK_CACHE_DIR}")
fi

if [[ -n "${COLD_MOE_PCT}" && "${COLD_MOE_PCT}" != "0" ]]; then
    mkdir -p "${MOE_NVME_DIR}"
    if command -v df >/dev/null 2>&1; then
        MOE_FSTYPE="$(df -T "${MOE_NVME_DIR}" 2>/dev/null | awk 'NR==2 {print $2}' || true)"
        if [[ "${MOE_FSTYPE}" == "tmpfs" || "${MOE_FSTYPE}" == "ramfs" ]]; then
            echo "[dgx-spark-tp2] WARNING: MOE_NVME_DIR (${MOE_NVME_DIR}) is on ${MOE_FSTYPE} (RAM-backed); point MOE_NVME_DIR at an NVMe mount to realize Cold-MoE RAM savings." >&2
        fi
    fi
    ARGS+=(--cold-moe-pct "${COLD_MOE_PCT}" --moe-nvme-dir "${MOE_NVME_DIR}")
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
