#!/bin/bash
# Deploy GaC to a remote Windows host running WSL2, optionally run the cross-substrate benchmark.
# Usage: bash deploy_victus.sh [benchmark]
#
# Configuration (environment variables, no machine-specific values are hard-coded):
#   GAC_REMOTE_HOST   ssh alias of the Windows host         (default: victus)
#   GAC_WSL_DISTRO    WSL distro name                       (default: Ubuntu)
#   GAC_REMOTE_DIR    target directory inside WSL           (default: ~/gac)
#   GAC_VENV          venv to activate before benchmarking  (default: ~/ml-env/bin/activate)
set -euo pipefail

HOST="${GAC_REMOTE_HOST:-victus}"
DISTRO="${GAC_WSL_DISTRO:-Ubuntu}"
REMOTE_DIR="${GAC_REMOTE_DIR:-\$HOME/gac}"
VENV="${GAC_VENV:-\$HOME/ml-env/bin/activate}"
GAC_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

wsl() { ssh "$HOST" "wsl -d $DISTRO -e bash -c \"$1\""; }

echo "GPU as Code - deploying to $HOST ($DISTRO)"
echo "[1/4] Checking connectivity..."
ssh -o BatchMode=yes -o ConnectTimeout=10 "$HOST" "echo ok" >/dev/null || { echo "Cannot reach $HOST (check ssh config)."; exit 1; }
echo "[2/4] Checking WSL..."
wsl "echo wsl-ok" >/dev/null || { echo "WSL distro '$DISTRO' not responding."; exit 1; }

echo "[3/4] Copying files to $REMOTE_DIR ..."
wsl "mkdir -p $REMOTE_DIR"
# Ship EVERYTHING the package needs (the old script copied only 4 files, leaving
# planner/runtime/calibrator/kernels_triton behind).
for f in "$GAC_DIR"/*.py "$GAC_DIR"/*.md "$GAC_DIR"/*.json; do
    [ -f "$f" ] || continue
    ssh "$HOST" "wsl -d $DISTRO -e bash -c \"cat > $REMOTE_DIR/$(basename "$f")\"" < "$f"
    echo "  $(basename "$f")"
done

if [ "${1:-}" = "benchmark" ]; then
    echo "[4/4] Running calibration on the remote GPU..."
    wsl "cd $REMOTE_DIR && source $VENV && python3 calibrator.py calibration_remote.json"
    echo "Fetch results with:  scp \$HOST:... or:  ssh $HOST 'wsl -d $DISTRO -e cat $REMOTE_DIR/calibration_remote.json' > calibration_remote.json"
else
    echo "[4/4] Skipping benchmarks (pass 'benchmark' to run calibration)."
fi
echo "Done."
