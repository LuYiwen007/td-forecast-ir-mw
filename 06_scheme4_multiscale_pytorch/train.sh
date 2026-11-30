#!/usr/bin/env bash
set -euo pipefail
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/_common.sh"
exec "$TD_PYTHON" -m tdforecast.cli compare-training --arms joint --checkpoint "$PROJECT_DIR/checkpoints/start_round2_seed1010.pt" --train-manifest "$PROJECT_DIR/manifests/train.jsonl" --val-manifest "$PROJECT_DIR/manifests/val.jsonl" --steps 1900 --eval-every 190 --threshold 0.12 --output "$PROJECT_DIR/runs/scheme4_multiscale_seed1010" "$@"
