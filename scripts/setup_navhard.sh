#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
source env.sh
revision=0a380a9063d7162ec93d0f51e9990ebac585f720
target="${NAVSIM_V2_ROOT:?Set NAVSIM_V2_ROOT in env.sh}"
if [[ -e "$target" ]]; then
  if [[ -e "$target/.git" && "$(git -C "$target" rev-parse HEAD)" == "$revision" ]]; then
    echo "NAVSIM v2 is ready in $target"
    exit 0
  fi
  echo "Existing directory left unchanged. Set NAVSIM_V2_ROOT to a new path in env.sh." >&2
  exit 1
fi
git clone --no-checkout https://github.com/autonomousvision/navsim.git "$target"
git -C "$target" checkout --detach "$revision"
