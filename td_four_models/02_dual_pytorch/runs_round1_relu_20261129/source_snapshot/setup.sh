#!/usr/bin/env bash
set -euo pipefail
PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$PROJECT_DIR"
BASE_PYTHON="${PYTHON_BIN:-python3}"
"$BASE_PYTHON" -c 'import sys; assert sys.version_info >= (3,10), "需要Python 3.10或更新版本"'
if [[ ! -x "$PROJECT_DIR/.venv/bin/python" ]]; then
    "$BASE_PYTHON" -m venv "$PROJECT_DIR/.venv"
fi
"$PROJECT_DIR/.venv/bin/python" -m pip install --upgrade pip
"$PROJECT_DIR/.venv/bin/python" -m pip install -r "$PROJECT_DIR/requirements.txt"
echo "环境已准备好：$PROJECT_DIR/.venv/bin/python"
