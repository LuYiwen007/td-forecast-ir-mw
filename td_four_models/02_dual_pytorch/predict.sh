#!/usr/bin/env bash
set -euo pipefail
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/_common.sh"
exec "$TD_PYTHON" -m tdforecast.cli predict     --manifest "$PROJECT_DIR/manifests/val.jsonl"     --output "$PROJECT_DIR/runs/predictions" "$@"
