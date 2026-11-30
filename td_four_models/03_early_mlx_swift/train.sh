#!/bin/bash
set -euo pipefail
source "$(cd "$(dirname "$0")" && pwd)/scripts/common.sh"
cd "$PROJECT_DIR"
if [ "${1:-}" = '--help' ]; then
    echo 'Usage: bash train.sh [--seed 1010] [--output runs/train_seed1010] [other td-mlx train options]'
    echo 'Defaults: prepared/full, 640px, width32, 50 epochs, batch2, lr0.001.'
    exit 0
fi
require_binary
"$TASK_BINARY" train --data "$PROJECT_DIR/prepared/full" --output "$PROJECT_DIR/runs/formal" \
    --seed "${SEED:-1010}" --width 32 --epochs 50 --batch-size 2 --learning-rate 0.001 "$@"
