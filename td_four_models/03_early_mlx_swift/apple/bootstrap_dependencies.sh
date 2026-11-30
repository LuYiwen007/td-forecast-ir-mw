#!/bin/bash
set -euo pipefail
APPLE_DIR="$(cd "$(dirname "$0")" && pwd)"
VENDOR_DIR="$APPLE_DIR/third_party"
mkdir -p "$VENDOR_DIR"
# Complete pinned sources are shipped locally. They need no network or Git metadata.
if [ -f "$VENDOR_DIR/PINNED_VERSIONS.json" ]; then
    /usr/bin/python3 - "$VENDOR_DIR" <<'CHECK'
from pathlib import Path
import json,sys
root=Path(sys.argv[1]); data=json.loads((root/'PINNED_VERSIONS.json').read_text())
assert data['mlx-swift']['version']=='0.33.0'
assert data['swift-numerics']['version']=='1.1.1'
for rel in ['mlx-swift/Package.swift','mlx-swift/Source/Cmlx/mlx/mlx/array.cpp',
            'mlx-swift/Source/Cmlx/mlx-c/mlx/c/array.cpp','swift-numerics/Package.swift']:
    if not (root/rel).is_file(): raise SystemExit('Missing bundled dependency file: '+rel)
print('Bundled MLX Swift 0.33.0 and Swift Numerics 1.1.1 sources ready.')
CHECK
else
    if [ -e "$VENDOR_DIR/mlx-swift" ] || [ -e "$VENDOR_DIR/swift-numerics" ]; then
        echo 'Existing unverified dependency paths preserved. Restore the bundled third_party sources.' >&2
        exit 1
    fi
    git clone --depth 1 --branch 0.33.0 https://github.com/ml-explore/mlx-swift.git "$VENDOR_DIR/mlx-swift"
    git -C "$VENDOR_DIR/mlx-swift" submodule update --init --recursive --depth 1
    git clone --depth 1 --branch 1.1.1 https://github.com/apple/swift-numerics.git "$VENDOR_DIR/swift-numerics"
fi
/usr/bin/python3 - "$VENDOR_DIR/mlx-swift/Package.swift" <<'PATCH'
from pathlib import Path
import sys
path=Path(sys.argv[1]); text=path.read_text()
upstream='.package(url: "https://github.com/apple/swift-numerics", from: "1.0.0")'
local='.package(path: "../swift-numerics")'
if upstream in text: path.write_text(text.replace(upstream,local))
elif local not in text: raise SystemExit('Unrecognized MLX dependency manifest')
PATCH
