#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."

if ! command -v conda >/dev/null; then
  echo "Install Conda and make it available on PATH first." >&2
  exit 1
fi

case "${1:-}" in
  --system)
    sudo apt-get update
    sudo apt-get install -y build-essential git libgl1 libglib2.0-0
    ;;
  "") ;;
  *) echo "Usage: bash scripts/install.sh [--system]" >&2; exit 2 ;;
esac

if ! conda run -n spanvla python -V >/dev/null 2>&1; then
  conda env create -f environment.yml
fi
conda run -n spanvla python -c 'import sys; sys.exit(0 if sys.version_info[:2] == (3, 9) else "The spanvla environment must use Python 3.9")'
pip_install() {
  conda run --no-capture-output -n spanvla python -m pip install "$@"
}
pip_install torch==2.4.0 torchvision==0.19.0 --index-url https://download.pytorch.org/whl/cu121
pip_install -r requirements.txt
pip_install -e navsim --no-deps
pip_install -e .
if [[ ! -e env.sh ]]; then
  cp env.sh.example env.sh
fi
echo "Set OPENSCENE_DATA_ROOT in env.sh, then run 'conda activate spanvla' and 'source env.sh'."
