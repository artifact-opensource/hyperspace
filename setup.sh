#!/bin/bash
# Usage: bash setup.sh [--gpu] [--quantum]
set -euo pipefail

[ -d venv ] || python3 -m venv venv
# shellcheck disable=SC1091
source venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
for arg in "$@"; do
  case "$arg" in
    --gpu)     python -m pip install -r requirements-gpu.txt ;;
    --quantum) python -m pip install -r requirements-quantum.txt ;;
    *) echo "unknown option: $arg" >&2; exit 2 ;;
  esac
done
python -m unittest discover tests
echo "Hyperspace environment ready."
