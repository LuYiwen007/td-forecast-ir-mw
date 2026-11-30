#!/bin/bash
set -euo pipefail
source "$(cd "$(dirname "$0")" && pwd)/scripts/common.sh"
select_python
cd "$PROJECT_DIR"
DATA_PATH="${DATA_ROOT:-$DEFAULT_DATA_ROOT}"
HISTORY="${HISTORY_HOURS:-12}"
SMOKE=0
while [ "$#" -gt 0 ]; do
    case "$1" in
        --smoke) SMOKE=1; shift ;;
        --data-root) DATA_PATH="$2"; shift 2 ;;
        --history-hours) HISTORY="$2"; shift 2 ;;
        --help) echo 'Usage: bash prepare.sh [--smoke] [--data-root PATH] [--history-hours 12]'; exit 0 ;;
        *) echo "Unknown prepare option: $1" >&2; exit 1 ;;
    esac
done
"$TASK_PYTHON" "$PROJECT_DIR/scripts/prepare_data.py" --data-root "$DATA_PATH" \
    --output-dir "$PROJECT_DIR/manifests" --history-hours "$HISTORY"
if [ "$SMOKE" -eq 1 ]; then
    "$TASK_PYTHON" "$PROJECT_DIR/apple/prepare_input.py" --manifest "$PROJECT_DIR/manifests/train.jsonl" \
        --output "$PROJECT_DIR/prepared/smoke" --image-size 64 --max-samples 4
    echo 'Prepared four real training samples only (64px). No validation/test samples used for this smoke run.'
else
    echo 'Preparing complete 640px train+val binary bundles: approximately 26.2 GiB in this project.'
    "$TASK_PYTHON" "$PROJECT_DIR/apple/prepare_input.py" --manifest "$PROJECT_DIR/manifests/train.jsonl" \
        --output "$PROJECT_DIR/prepared/full" --image-size 640
    "$TASK_PYTHON" "$PROJECT_DIR/apple/prepare_input.py" --manifest "$PROJECT_DIR/manifests/val.jsonl" \
        --output "$PROJECT_DIR/prepared/full" --image-size 640
fi
