#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
source "$ROOT/env.sh"
export PYTHONPATH="${NAVSIM_V2_ROOT:?Set NAVSIM_V2_ROOT}:$ROOT:${PYTHONPATH:-}"
python -m tools.eval.navhard --config-path "$ROOT/config/eval/spanvla.yaml" \
  --checkpoint "$SPANVLA_CKPT_ROOT/spanvla_navhard.ckpt" \
  --json-root "$SPANVLA_JSON_ROOT/navhard" --metric-cache "$SPANVLA_METRIC_CACHE_ROOT/navhard_two_stage" \
  --out-dir "$NAVSIM_EXP_ROOT/navhard" "$@"
