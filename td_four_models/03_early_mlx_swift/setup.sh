#!/bin/bash
set -euo pipefail
source "$(cd "$(dirname "$0")" && pwd)/scripts/common.sh"
if [ "${1:-}" = '--help' ]; then
    echo 'Usage: bash setup.sh [--skip-build]'
    echo 'Optional: PYTHON_BIN=/absolute/python BUILD_JOBS=4 bash setup.sh'
    exit 0
fi
if [ -z "${PYTHON_BIN:-}" ]; then
    if [ ! -x "$PROJECT_DIR/.venv/bin/python" ]; then
        python3 -m venv "$PROJECT_DIR/.venv"
    fi
fi
select_python
if ! "$TASK_PYTHON" -c 'import numpy, PIL' >/dev/null 2>&1; then
    "$TASK_PYTHON" -m pip install -r "$PROJECT_DIR/requirements.txt"
fi
"$TASK_PYTHON" -c 'import numpy,PIL; print("Python dependencies ready:",numpy.__version__,PIL.__version__)'
bash "$PROJECT_DIR/apple/bootstrap_dependencies.sh"
if [ "${1:-}" != '--skip-build' ]; then
    if [ "$#" -gt 0 ]; then echo 'Only --skip-build is supported.' >&2; exit 1; fi
    bash "$PROJECT_DIR/apple/build.sh" --product td-mlx -j "${BUILD_JOBS:-4}"
fi
echo "Project ready: $PROJECT_DIR"
