#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
source "$ROOT/env.sh"
python -m tools.eval.navtest --checkpoint "$SPANVLA_CKPT_ROOT/spanvla_navtest.ckpt" \
  --json-root "$SPANVLA_JSON_ROOT/navtest" --sensor-root "$SPANVLA_SENSOR_ROOT/test" \
  --metric-cache "$SPANVLA_METRIC_CACHE_ROOT/navtest" "$@"
