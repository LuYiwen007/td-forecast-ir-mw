#!/usr/bin/env python3
"""Pick an actually resident training example from the bounded smoke subset."""
from pathlib import Path
import argparse
import json
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tdforecast.data import TDForecastDataset

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--training-config", type=Path, required=True)
parser.add_argument("--output", type=Path, required=True)
args = parser.parse_args()
config = json.loads(args.training_config.read_text())
dataset = TDForecastDataset(config["train_manifest"], image_size=config["image_size"],
                            resident_only=config["resident_only"])
if not dataset.rows:
    raise SystemExit("没有可用于smoke预测的驻留样本")
args.output.parent.mkdir(parents=True, exist_ok=True)
args.output.write_text(json.dumps(dataset.rows[0], ensure_ascii=False) + "\n", encoding="utf-8")
