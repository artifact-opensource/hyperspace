#!/bin/bash
# Deploy GaC code to Victus WSL2 and run benchmarks
# Usage: bash deploy_victus.sh [benchmark]

set -e

GAC_DIR="/home/adam/workspace/gladius_v2/gac"
REMOTE_DIR="/home/ava/gac"

echo "🐉 GPU as Code — Deploying to Victus"
echo "======================================"

# Check Victus is reachable
echo "[1/4] Checking Victus connectivity..."
if ! ssh victus "echo ok" 2>/dev/null; then
    echo "❌ Cannot reach Victus. Check SSH."
    exit 1
fi
echo "  ✅ Victus reachable"

# Check WSL2
echo "[2/4] Checking WSL2..."
WSL_IP=$(ssh victus 'wsl -d Ubuntu -e bash -c "hostname -I"' 2>/dev/null | tr -d '[:space:]')
if [ -z "$WSL_IP" ]; then
    echo "❌ WSL2 not responding"
    exit 1
fi
echo "  ✅ WSL2 at $WSL_IP"

# Deploy code
echo "[3/4] Deploying GaC to Victus WSL2..."
ssh victus "wsl -d Ubuntu -e bash -c \"mkdir -p $REMOTE_DIR\"" 2>/dev/null

# SCP via ProxyJump
scp -o ProxyJump=victus "$GAC_DIR/__init__.py" "ava@$WSL_IP:$REMOTE_DIR/" 2>/dev/null || \
    ssh victus "wsl -d Ubuntu -e bash -c \"cat > $REMOTE_DIR/__init__.py\"" < "$GAC_DIR/__init__.py"

for f in kernels.py kernels_torch.py README.md; do
    if [ -f "$GAC_DIR/$f" ]; then
        ssh victus "wsl -d Ubuntu -e bash -c \"cat > $REMOTE_DIR/$f\"" < "$GAC_DIR/$f" 2>/dev/null
        echo "  📄 $f"
    fi
done
echo "  ✅ Code deployed"

# Run benchmarks if requested
if [ "$1" = "benchmark" ]; then
    echo "[4/4] Running cross-substrate benchmarks..."
    ssh victus "wsl -d Ubuntu -e bash -c \"cd $REMOTE_DIR && source ~/ml-env/bin/activate && python3 kernels_torch.py\"" 2>&1
else
    echo "[4/4] Skipping benchmarks (run with 'benchmark' arg)"
    echo ""
    echo "To run manually:"
    echo "  ssh victus-wsl"
    echo "  cd $REMOTE_DIR && source ~/ml-env/bin/activate"
    echo "  python3 kernels_torch.py"
fi

echo ""
echo "🐉 GaC deployment complete."
