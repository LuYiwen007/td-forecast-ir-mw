#!/usr/bin/env bash
set -euo pipefail
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/_common.sh"
exec "$TD_PYTHON" "$PROJECT_DIR/scripts/prepare_data.py" "$@"
