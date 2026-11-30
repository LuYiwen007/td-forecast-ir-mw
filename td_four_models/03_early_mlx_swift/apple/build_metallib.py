"""Compile the pinned upstream MLX Metal kernels beside a native SwiftPM binary.

MLX loads a colocated mlx.metallib before searching resource bundles. This avoids
resource-bundle codesigning failures in FileProvider-managed Documents folders.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import subprocess


def command(*args):
    return subprocess.check_output(args, text=True).strip()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--jobs", type=int, default=4)
    args = parser.parse_args()
    if args.jobs < 1:
        parser.error("jobs must be positive")
    apple = Path(__file__).resolve().parent
    sources = sorted((apple / "third_party/mlx-swift/Source/Cmlx/mlx-generated/metal").rglob("*.metal"))
    if not sources:
        raise SystemExit("Missing upstream generated Metal sources; run bootstrap_dependencies.sh")
    compiler = command("xcrun", "--find", "metal")
    linker = command("xcrun", "--find", "metallib")
    sdk = command("xcrun", "--sdk", "macosx", "--show-sdk-path")
    intermediate = apple / ".build/standalone-metal"
    intermediate.mkdir(parents=True, exist_ok=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)

    def compile_one(item):
        index, source = item
        destination = intermediate / f"{index:02d}-{source.stem}.air"
        if destination.exists() and destination.stat().st_mtime >= source.stat().st_mtime:
            return destination
        subprocess.run([compiler, "-c", "-target", "air64-apple-macos14.0", "-isysroot", sdk,
                        "-fmetal-math-mode=fast", "-fmetal-math-fp32-functions=fast",
                        "-Wno-c++17-extensions", str(source), "-o", str(destination)], check=True)
        return destination

    with ThreadPoolExecutor(max_workers=args.jobs) as pool:
        objects = list(pool.map(compile_one, enumerate(sources)))
    if not args.output.exists() or any(path.stat().st_mtime > args.output.stat().st_mtime for path in objects):
        subprocess.run([linker, *map(str, objects), "-o", str(args.output)], check=True)
    print(f"MLX Metal library: {args.output} ({len(sources)} upstream kernels)")


if __name__ == "__main__":
    main()
