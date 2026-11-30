#!/usr/bin/env bash
set -euo pipefail
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/_common.sh"
exec "$TD_PYTHON" -m tdforecast.cli staged-train --checkpoint "$PROJECT_DIR/checkpoints/start_round2_seed1010.pt" --train-manifest "$PROJECT_DIR/manifests/train.jsonl" --val-manifest "$PROJECT_DIR/manifests/val.jsonl" --output "$PROJECT_DIR/runs/scheme3_staged_seed1010" "$@"
