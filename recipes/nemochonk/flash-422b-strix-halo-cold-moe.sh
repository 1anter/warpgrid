#!/usr/bin/env bash
set -euo pipefail

WARPGRID_BIN="${WARPGRID_BIN:-./warpgrid}"
MODEL_DIR="${MODEL_DIR:-./NemoChonk-Flash-422B-A24B-Preview}"
DFLASH2_DIR="${DFLASH2_DIR:-}"
DRAFT_K="${DRAFT_K:-3}"
PORT="${PORT:-8888}"
MAX_SLOTS="${MAX_SLOTS:-2}"
MAX_SEQ_LEN="${MAX_SEQ_LEN:-263000}"
DEFAULT_TEMP="${DEFAULT_TEMP:-1.0}"
DEFAULT_TOP_P="${DEFAULT_TOP_P:-1.0}"
DEFAULT_MIN_P="${DEFAULT_MIN_P:-0.005}"
DRY_MULTIPLIER="${DRY_MULTIPLIER:-0.0}"
LOOP_ACTION="${LOOP_ACTION:-compact-hint}"
MAX_CHUNK="${MAX_CHUNK:-2048}"
COLD_MOE_PCT="${COLD_MOE_PCT:-0}"
MODE="${MODE:-lossless}"

if [[ -n "${HSA_OVERRIDE_GFX_VERSION:-}" ]]; then
    export HSA_OVERRIDE_GFX_VERSION
fi

ARGS=(
    --model "${MODEL_DIR}"
    --served-model-name "${SERVED_MODEL_NAME:-NemoChonk-Flash-422B}"
    --port "${PORT}"
    --dashboard
    --max-slots "${MAX_SLOTS}"
    --max-seq-len "${MAX_SEQ_LEN}"
    --default-temp "${DEFAULT_TEMP}"
    --default-top-p "${DEFAULT_TOP_P}"
    --default-min-p "${DEFAULT_MIN_P}"
    --dry-multiplier "${DRY_MULTIPLIER}"
    --loop-action "${LOOP_ACTION}"
    --max-chunk "${MAX_CHUNK}"
)

if [[ -n "${COLD_MOE_PCT}" && "${COLD_MOE_PCT}" != "0" ]]; then
    ARGS+=(--cold-moe-pct "${COLD_MOE_PCT}")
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

exec "${WARPGRID_BIN}" "${ARGS[@]}" "$@"
