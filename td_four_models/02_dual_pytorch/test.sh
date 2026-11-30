#!/usr/bin/env bash
set -euo pipefail
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/_common.sh"
exec "$TD_PYTHON" -m unittest discover -s "$PROJECT_DIR/tests" -v "$@"
