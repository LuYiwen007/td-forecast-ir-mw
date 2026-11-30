#!/bin/bash
set -euo pipefail
source "$(cd "$(dirname "$0")" && pwd)/scripts/common.sh"
cd "$PROJECT_DIR"
if [ "${1:-}" = '--help' ]; then
    echo 'Usage: bash predict.sh --checkpoint runs/train_seed1010/best.json [--input PATH] [--output PATH]'
    echo 'Default input is the first prepared/full/val sample, never test.'
    exit 0
fi
require_binary
shopt -s nullglob
SAMPLES=("$PROJECT_DIR/prepared/full/val"/*/manifest.json)
DEFAULT_INPUT="${SAMPLES[0]:-$PROJECT_DIR/prepared/full/val/SAMPLE_ID/manifest.json}"
"$TASK_BINARY" predict --checkpoint "$PROJECT_DIR/runs/formal/best.json" \
    --input "$DEFAULT_INPUT" --output "$PROJECT_DIR/runs/prediction" "$@"
