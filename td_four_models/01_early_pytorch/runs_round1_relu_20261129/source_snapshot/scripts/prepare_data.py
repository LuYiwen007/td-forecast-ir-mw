#!/usr/bin/env python3
"""Generate paired manifests without modifying or downloading original data."""
from pathlib import Path
import argparse
import json
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tdforecast.manifest import prepare_manifests
from tdforecast.data import compute_train_statistics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=Path(
        "/Users/luyiwen/Library/Mobile Documents/com~apple~CloudDocs/大三上/随机信号分析/Project/data"))
    parser.add_argument("--output-dir", type=Path, default=Path(__file__).resolve().parents[1] / "manifests")
    parser.add_argument("--history-hours", type=int, choices=(6, 12, 18), default=12)
    parser.add_argument("--allow-unpaired", action="store_true",
                        help="Include IR-only rows; missing MW becomes zeros with an all-invalid mask")
    parser.add_argument("--compute-stats", action="store_true",
                        help="Read training samples and save optional train-only channel statistics")
    parser.add_argument("--stats-max-samples", type=int)
    args = parser.parse_args()
    summary = prepare_manifests(args.data_root, args.output_dir,
                                args.history_hours, not args.allow_unpaired)
    if args.compute_stats:
        compute_train_statistics(args.output_dir / "train.jsonl",
                                 args.output_dir / "normalization.json",
                                 max_samples=args.stats_max_samples)
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
