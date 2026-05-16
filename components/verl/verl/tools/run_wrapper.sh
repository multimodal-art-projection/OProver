#!/bin/bash
# Verl Wrapper Script - initialize env inside rlaunch container
# Exact mirror of steptron/playground/pretrain/run_wrapper.sh

set -e

SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
OPROVER_VERL_ROOT=${OPROVER_VERL_ROOT:-$(cd "${SCRIPT_DIR}/../.." && pwd)}
OPROVER_ROOT=${OPROVER_ROOT:-$(cd "${OPROVER_VERL_ROOT}/../.." && pwd)}
if [ -f "${OPROVER_ROOT}/scripts/oprover_env.sh" ]; then
    source "${OPROVER_ROOT}/scripts/oprover_env.sh"
fi

echo "=========================================="
echo "🚀 Verl Wrapper Script Started"
echo "=========================================="
echo "Received arguments: $@"
echo ""

# ============================================================================
# 1. Initialize and activate Conda env
# ============================================================================
echo "--- Initializing Conda ---"
if declare -f oprover_source_env >/dev/null 2>&1; then
    oprover_source_env "${OPROVER_CUDA124_ENV_SCRIPT:-}" "${OPROVER_VERL_CONDA_ENV:-verlnew}"
fi
if declare -f oprover_activate_conda >/dev/null 2>&1; then
    oprover_activate_conda "${OPROVER_VERL_CONDA_ENV:-verlnew}"
elif command -v conda >/dev/null 2>&1; then
    eval "$(conda shell.bash hook)"
    conda activate "${OPROVER_VERL_CONDA_ENV:-verlnew}"
else
    echo "Warning: conda not found; continuing without activating ${OPROVER_VERL_CONDA_ENV:-verlnew}." >&2
fi

# ============================================================================
# 2. NCCL Network config (fix multi-node communication)
# ============================================================================
echo "--- Configuring NCCL for Multi-node Training ---"
export TORCH_COMPILE_DISABLE=1
# Force IPv4 to avoid IPv6 comm issues
export NCCL_SOCKET_FAMILY=AF_INET
export NCCL_COMM_ID_IPv6_DISABLE=1

# H100/A100 Hardware compat (fix errno 22)
export NCCL_IB_PCI_RELAXED_ORDERING=0

# Network config - auto-detect main NIC
# Auto-detect subnet from default route IP
NODE_IP=$(python3 -c "
import socket
for t in ['8.8.8.8','1.1.1.1']:
    try:
        s=socket.socket(socket.AF_INET,socket.SOCK_DGRAM);s.settimeout(0);s.connect((t,1))
        ip=s.getsockname()[0];s.close()
        if ip and ip!='127.0.0.1': print(ip);exit()
    except: pass
try:
    ip=socket.gethostbyname(socket.gethostname())
    if ip and ip!='127.0.0.1': print(ip)
except: pass
" 2>/dev/null)
if [ -n "$NODE_IP" ]; then
    # Extract first two octets as subnet prefix (e.g., 10.204)
    IP_PREFIX=$(echo "$NODE_IP" | cut -d'.' -f1,2)
    DETECTED_IFACE=$(ip -o -4 addr show | grep "inet ${IP_PREFIX}\." | awk '{print $2}' | head -1)
fi
if [ -n "${NCCL_SOCKET_IFNAME:-}" ] || [ -n "${GLOO_SOCKET_IFNAME:-}" ] || [ -n "${TP_SOCKET_IFNAME:-}" ]; then
    export NCCL_SOCKET_IFNAME="${NCCL_SOCKET_IFNAME:-${DETECTED_IFACE:-}}"
    export GLOO_SOCKET_IFNAME="${GLOO_SOCKET_IFNAME:-${NCCL_SOCKET_IFNAME:-}}"
    export TP_SOCKET_IFNAME="${TP_SOCKET_IFNAME:-${NCCL_SOCKET_IFNAME:-}}"
    echo "🎯 Using provided network interface: NCCL=${NCCL_SOCKET_IFNAME:-unset}, GLOO=${GLOO_SOCKET_IFNAME:-unset}, TP=${TP_SOCKET_IFNAME:-unset}"
elif [ -n "$DETECTED_IFACE" ]; then
    export NCCL_SOCKET_IFNAME=$DETECTED_IFACE
    export GLOO_SOCKET_IFNAME=$DETECTED_IFACE
    export TP_SOCKET_IFNAME=$DETECTED_IFACE
    echo "🎯 Auto-detected Network Interface: $DETECTED_IFACE (Node IP: $NODE_IP, Prefix: $IP_PREFIX)"
else
    # Fallback: use exclusion list
    export NCCL_SOCKET_IFNAME="^lo,docker,virbr,vmnet,veth,kube,cali,flannel,cni,tun,tap"
    echo "⚠️  Could not auto-detect network interface, using fallback exclusion"
fi

# RoCE v2 auto-detection: force set if RoCEv2 GIDs in sysfs
# Critical for H800/IB networks; ibv_modify_qp fails without
if ls /sys/class/infiniband/mlx5_*/ports/1/gid_attrs/types/* >/dev/null 2>&1; then
    if grep -rlq "RoCE v2\|RoCE V2\|rocev2" /sys/class/infiniband/mlx5_*/ports/1/gid_attrs/types/ 2>/dev/null; then
        export NCCL_IB_ROCE_VERSION_NUM=2
        echo "🔧 RoCEv2 detected in sysfs, set NCCL_IB_ROCE_VERSION_NUM=2"
    else
        echo "ℹ️  No RoCEv2 GIDs found, leaving NCCL_IB_ROCE_VERSION_NUM unset"
    fi
fi

# NCCL performance and stability config
export NCCL_NET_GDR_LEVEL=0
export NCCL_IB_QPS_PER_CONNECTION=1
export NCCL_IB_TIMEOUT=23
export NCCL_IB_RETRY_CNT=7
# Note: NCCL_ASYNC_ERROR_HANDLING is deprecated, use TORCH_NCCL_ASYNC_ERROR_HANDLING (see below)

# Disable potentially unstable features
export NCCL_SHARP_DISABLE=1
export NCCL_COLLNET_ENABLE=0

# IB/RDMA config
export NCCL_IB_DISABLE=0
export NCCL_P2P_DISABLE=0

# Debug level
export NCCL_DEBUG=WARN
export NCCL_DEBUG_SUBSYS=INIT,NET

# ============================================================================
# NCCL Timeout config (critical! fix long-seq multi-node timeout)
# ============================================================================
# PyTorch NCCL Watchdog timeout
# Default: 600s (10min)
# Set: 3600s (60min) - for large-scale all-to-all
export TORCH_NCCL_BLOCKING_WAIT=0        # Non-blocking wait
export TORCH_NCCL_ASYNC_ERROR_HANDLING=1 # Async error handling
export TORCH_NCCL_HEARTBEAT_TIMEOUT_SEC=3600  # Heartbeat timeout: 1 hour
# Note: from PyTorch 2.0+, use TORCH_NCCL_* prefix

echo "✅ NCCL configuration completed"
echo "   - Timeout: 3600s (1 hour) for large-scale communication"
echo ""

# ============================================================================
# 3. Set WandB (fully offline)
# ============================================================================
# Set offline mode, disable all network
export WANDB_MODE=offline

# Disable all possible network requests
export WANDB_DISABLE_CODE=true           # Disable code collection
export WANDB_DISABLE_GIT=true            # Disable git info
export WANDB_SILENT=true                 # Silent mode
export WANDB__DISABLE_STATS=true         # Disable system stats
export WANDB__DISABLE_META=true          # Disable metadata

# API config (set even offline to avoid init lookup)
if [ -z "$WANDB_API_KEY" ]; then
    export WANDB_API_KEY=${WANDB_API_KEY:-}
fi
if [ -z "$WANDB_BASE_URL" ]; then
    export WANDB_BASE_URL=https://api.wandb.ai
fi

echo "✅ WandB configured in OFFLINE mode"
echo "   - All network requests disabled"
echo "   - Logs will be saved locally only"
echo ""


# ============================================================================
# 5. Switch to working directory
# ============================================================================
echo "--- Changing directory to: ${OPROVER_VERL_ROOT} ---"
cd "${OPROVER_VERL_ROOT}"

# ============================================================================
# 6. Verify environment
# ============================================================================
echo ""
echo "--- Verifying Environment ---"
echo "Python path: $(which python)"
echo "Conda environment: $CONDA_DEFAULT_ENV"
echo "Python version: $(python --version 2>&1)"
echo "CUDA version: $(nvcc --version 2>&1 | grep release || echo 'nvcc not found')"
echo "PyTorch version: $(python -c 'import torch; print(torch.__version__)' 2>&1 || echo 'PyTorch not found')"
echo ""

# ============================================================================
# 7. Execute main command
# ============================================================================
# Verl passes full command as args to this script
# Example: run_wrapper.sh python verl/tools/smartrun.py config.py
echo "=========================================="
echo "🎯 Executing Command:"
echo "  $@"
echo "=========================================="
echo ""

exec "$@"
