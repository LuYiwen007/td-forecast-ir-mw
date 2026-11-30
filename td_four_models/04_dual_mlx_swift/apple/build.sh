#!/bin/bash
set -euo pipefail
APPLE_DIR="$(cd "$(dirname "$0")" && pwd)"
export CLANG_MODULE_CACHE_PATH="$APPLE_DIR/.build/module-cache"
export SWIFTPM_MODULECACHE_OVERRIDE="$APPLE_DIR/.build/module-cache"
mkdir -p "$APPLE_DIR/.build/module-cache" "$APPLE_DIR/.build/cache" "$APPLE_DIR/.build/config" "$APPLE_DIR/.build/security"
# Some Xcode releases leave the default metal launcher stale after component
# installation. Select the installed Apple toolchain explicitly when necessary.
if ! xcrun metal --version >/dev/null 2>&1; then
    METAL_COMPONENT_INFO="$(xcodebuild -showComponent MetalToolchain -json 2>/dev/null || true)"
    METAL_COMPONENT_ID="$(printf '%s' "$METAL_COMPONENT_INFO" | /usr/bin/python3 -c 'import json,sys
try:
    data=json.load(sys.stdin)
    print(data.get("toolchainIdentifier", "") if data.get("status")=="installed" else "")
except (ValueError, TypeError):
    print("")')"
    if [ -n "$METAL_COMPONENT_ID" ]; then
        export TOOLCHAINS="$METAL_COMPONENT_ID${TOOLCHAINS:+,$TOOLCHAINS}"
    fi
fi
# Build the executable with native SwiftPM, then compile the 14 upstream Metal
# source files explicitly. The newer Swift Build engine signs its resource bundle,
# which fails when FileProvider reattaches FinderInfo metadata inside Documents.
swift build --build-system native --package-path "$APPLE_DIR" --cache-path "$APPLE_DIR/.build/cache" \
    --config-path "$APPLE_DIR/.build/config" --security-path "$APPLE_DIR/.build/security" \
    --disable-sandbox "$@"
APPLE_BINARY_DIR="$(swift build --build-system native --package-path "$APPLE_DIR" \
    --cache-path "$APPLE_DIR/.build/cache" --config-path "$APPLE_DIR/.build/config" \
    --security-path "$APPLE_DIR/.build/security" --disable-sandbox --show-bin-path)"
/usr/bin/python3 "$APPLE_DIR/build_metallib.py" --output "$APPLE_BINARY_DIR/mlx.metallib"
