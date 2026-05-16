#!/usr/bin/env bash
# Sync wandb offline runs to wandb cloud
# Usage:
#   export WANDB_API_KEY="your_key"
#   ./scripts/wandb_sync_offline.sh /path/to/offline-run-xxx
#   ./scripts/wandb_sync_offline.sh /path/to/wandb/dir --sync-all

set -e

if [[ -z "$WANDB_API_KEY" ]]; then
  echo "Error: WANDB_API_KEY is not set. Export it first:"
  echo "  export WANDB_API_KEY=\"your_api_key\""
  exit 1
fi

if [[ $# -lt 1 ]]; then
  echo "Usage: $0 <path_to_offline_run_or_wandb_dir> [--sync-all]"
  echo "  Single run:  $0 \$HOME/wandb_logs/wandb/offline-run-20260212_034654-jaem3yw5"
  echo "  All runs:    $0 \$HOME/wandb_logs/wandb --sync-all"
  exit 1
fi

PATH_DIR="$1"
SYNC_ALL=""
if [[ "${2:-}" == "--sync-all" ]]; then
  SYNC_ALL="--sync-all"
fi

if [[ ! -d "$PATH_DIR" ]]; then
  echo "Error: Directory does not exist: $PATH_DIR"
  exit 1
fi

# If HTTP/HTTPS proxy is set, wandb may throw ProxyError. Bypass proxy for wandb.
NO_PROXY_EXTRA="api.wandb.ai,wandb.ai"
export NO_PROXY="${NO_PROXY:+$NO_PROXY,}$NO_PROXY_EXTRA"
export no_proxy="${no_proxy:+$no_proxy,}$NO_PROXY_EXTRA"
unset HTTP_PROXY HTTPS_PROXY http_proxy https_proxy 2>/dev/null || true

echo "Syncing wandb offline runs from: $PATH_DIR"
if [[ -n "$SYNC_ALL" ]]; then
  wandb sync "$PATH_DIR" --sync-all
else
  wandb sync "$PATH_DIR"
fi
echo "Done."
