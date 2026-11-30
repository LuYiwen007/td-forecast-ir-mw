#!/bin/bash
set -euo pipefail
source "$(cd "$(dirname "$0")" && pwd)/scripts/common.sh"
select_python
require_binary
cd "$PROJECT_DIR"
SEED_VALUE="${SEED:-1010}"
OUTPUT_DIR="$PROJECT_DIR/runs/smoke"
while [ "$#" -gt 0 ]; do
    case "$1" in
        --seed) SEED_VALUE="$2"; shift 2 ;;
        --output) OUTPUT_DIR="$2"; shift 2 ;;
        --help) echo 'Usage: bash smoke_test.sh [--seed 1010] [--output runs/my_smoke]'; exit 0 ;;
        *) echo "Unknown smoke option: $1" >&2; exit 1 ;;
    esac
done
if [ ! -d "$PROJECT_DIR/prepared/smoke/train" ]; then
    bash "$PROJECT_DIR/prepare.sh" --smoke
fi
"$TASK_BINARY" train --data "$PROJECT_DIR/prepared/smoke" --output "$OUTPUT_DIR" \
    --width 8 --epochs 1 --batch-size 2 --max-steps 2 --smoke --seed "$SEED_VALUE"
shopt -s nullglob
SAMPLES=("$PROJECT_DIR/prepared/smoke/train"/*/manifest.json)
if [ "${#SAMPLES[@]}" -eq 0 ]; then echo 'No smoke input manifest.' >&2; exit 1; fi
"$TASK_BINARY" predict --checkpoint "$OUTPUT_DIR/last.json" --input "${SAMPLES[0]}" \
    --output "$OUTPUT_DIR/prediction" --allow-smoke-checkpoint
echo "Pipeline check finished: $OUTPUT_DIR (no forecasting accuracy claim)."
