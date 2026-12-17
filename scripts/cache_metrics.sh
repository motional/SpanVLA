#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
source "$ROOT/env.sh"
python -c 'from models.utils import check_numpy_runtime; check_numpy_runtime()'
SPLIT="${SPLIT:-navtrain}"
CACHE_ARGS=("cache.cache_path=$SPANVLA_METRIC_CACHE_ROOT/$SPLIT")
if [[ "$SPLIT" == navhard_two_stage ]]; then
  export PYTHONPATH="${NAVSIM_V2_ROOT:?Set NAVSIM_V2_ROOT}:$ROOT:${PYTHONPATH:-}"
  NAVSIM_CACHE_PATCH="$ROOT/tools/preprocessing/navsim_v2.patch"
  if git -C "$NAVSIM_V2_ROOT" apply --check "$NAVSIM_CACHE_PATCH" 2>/dev/null; then
    git -C "$NAVSIM_V2_ROOT" apply "$NAVSIM_CACHE_PATCH"
  elif ! git -C "$NAVSIM_V2_ROOT" apply --reverse --check "$NAVSIM_CACHE_PATCH" 2>/dev/null; then
    echo "Use the pinned NAVSIM v2 devkit; the cache fix could not be applied." >&2
    exit 1
  fi
  CACHE_ARGS=("metric_cache_path=$SPANVLA_METRIC_CACHE_ROOT/$SPLIT" "force_feature_computation=false"
    "original_sensor_path=$NAVSIM_ORIGINAL_SENSOR_PATH" "synthetic_sensor_path=$NAVSIM_SYNTHETIC_SENSOR_PATH"
    "synthetic_scenes_path=$NAVSIM_SYNTHETIC_SCENES_PATH")
fi
python -m navsim.planning.script.run_metric_caching \
  train_test_split="$SPLIT" worker="${WORKER:-sequential}" "${CACHE_ARGS[@]}" "$@"
