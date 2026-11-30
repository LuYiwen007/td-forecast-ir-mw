#!/usr/bin/env bash
# Shared shell setup, copied into this standalone project.
set -euo pipefail
PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$PROJECT_DIR"
if [[ -n "${PYTHON_BIN:-}" ]]; then
    TD_PYTHON="$PYTHON_BIN"
elif [[ -x "$PROJECT_DIR/.venv/bin/python" ]]; then
    TD_PYTHON="$PROJECT_DIR/.venv/bin/python"
elif [[ -x "$PROJECT_DIR/../td_four_models/01_early_pytorch/.venv/bin/python" ]]; then
    TD_PYTHON="$PROJECT_DIR/../td_four_models/01_early_pytorch/.venv/bin/python"
else
    echo "缺少本工程的Python环境。先运行 ./setup.sh，或显式指定 PYTHON_BIN=/path/to/python。" >&2
    exit 1
fi
# Resolve this package locally even when an outside interpreter is explicitly used.
export PYTHONPATH="$PROJECT_DIR"
export PYTHONNOUSERSITE=1
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-2}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-2}"
