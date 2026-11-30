#!/bin/bash
set -euo pipefail
PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DEFAULT_DATA_ROOT='/Users/luyiwen/Library/Mobile Documents/com~apple~CloudDocs/大三上/随机信号分析/Project/data'
select_python() {
    if [ -n "${PYTHON_BIN:-}" ]; then
        TASK_PYTHON="$PYTHON_BIN"
    elif [ -x "$PROJECT_DIR/.venv/bin/python" ]; then
        TASK_PYTHON="$PROJECT_DIR/.venv/bin/python"
    else
        echo 'Run bash setup.sh first, or explicitly set PYTHON_BIN to an installed Python environment.' >&2
        return 1
    fi
    if ! command -v "$TASK_PYTHON" >/dev/null 2>&1; then
        echo "Python interpreter not found: $TASK_PYTHON" >&2
        return 1
    fi
    export PYTHONNOUSERSITE=1
    export PYTHONPATH="$PROJECT_DIR"
}
require_binary() {
    TASK_BINARY="$PROJECT_DIR/apple/.build/debug/td-mlx"
    if [ ! -x "$TASK_BINARY" ]; then
        echo 'Run bash setup.sh to build this project before training or prediction.' >&2
        return 1
    fi
}
