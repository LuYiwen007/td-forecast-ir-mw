#!/usr/bin/env bash
set -euo pipefail
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/_common.sh"
exec "$TD_PYTHON" -m tdforecast.cli train \
    --train-manifest "$PROJECT_DIR/manifests/train.jsonl" \
    --val-manifest "$PROJECT_DIR/manifests/val.jsonl" \
    --output "$PROJECT_DIR/runs/round2_leaky_seed1010" \
    --image-size 640 --width 32 --batch-size 2 --epochs 50 --seed 1010 "$@"
