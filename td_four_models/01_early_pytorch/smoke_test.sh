#!/usr/bin/env bash
set -euo pipefail
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/_common.sh"
OUTPUT_DIR="$PROJECT_DIR/runs/smoke"
TRAIN_ARGS=(
    --train-manifest "$PROJECT_DIR/manifests/train.jsonl"
    --image-size 64 --width 8 --batch-size 2
    --epochs 1 --max-samples 4 --max-steps 2 --seed 1010
    --device cpu --smoke --resident-only
)
while [[ $# -gt 0 ]]; do
    case "$1" in
        --output)
            [[ $# -ge 2 ]] || { echo "--output需要目录" >&2; exit 2; }
            OUTPUT_DIR="$2"; shift 2 ;;
        --output=*) OUTPUT_DIR="${1#*=}"; shift ;;
        *) TRAIN_ARGS+=("$1"); shift ;;
    esac
done
"$TD_PYTHON" -m tdforecast.cli train "${TRAIN_ARGS[@]}" --output "$OUTPUT_DIR"
"$TD_PYTHON" "$PROJECT_DIR/scripts/prepare_smoke_input.py" \
    --training-config "$OUTPUT_DIR/config.json" --output "$OUTPUT_DIR/smoke_input.jsonl"
"$TD_PYTHON" -m tdforecast.cli predict \
    --checkpoint "$OUTPUT_DIR/last.pt" --manifest "$OUTPUT_DIR/smoke_input.jsonl" \
    --output "$OUTPUT_DIR/predictions" --limit 1 --device cpu --allow-smoke
printf '%s\n' "两步训练与预测闭环完成：$OUTPUT_DIR"
