"""Run with ``python -m tdforecast.cli --help`` from the project root."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from .config import SEED_MAX, SEED_MIN, validate_seed
from .models import ARCHITECTURE


def make_parser():
    parser = argparse.ArgumentParser(description="early: standalone IR/MW TD detection and 24h forecast")
    commands = parser.add_subparsers(dest="command", required=True)
    training = commands.add_parser("train")
    training.set_defaults(architecture=ARCHITECTURE)
    training.add_argument("--train-manifest", default="manifests/train.jsonl")
    training.add_argument("--val-manifest")
    training.add_argument("--output", required=True)
    training.add_argument("--seed", type=validate_seed, default=1010)
    training.add_argument("--image-size", type=int, default=640)
    training.add_argument("--width", type=int, default=32)
    training.add_argument("--batch-size", type=int, default=2)
    training.add_argument("--epochs", type=int, default=50)
    training.add_argument("--lr", type=float, default=1e-3)
    training.add_argument("--device", choices=["auto", "cpu", "mps", "cuda"], default="auto")
    training.add_argument("--normalization")
    training.add_argument("--white-threshold", type=int, default=255)
    training.add_argument("--no-cbam", action="store_true")
    training.add_argument("--smoke", action="store_true", help="marks partial/debug weights explicitly")
    training.add_argument("--resident-only", action="store_true")
    training.add_argument("--max-steps", type=int)
    training.add_argument("--max-samples", type=int)
    comparison = commands.add_parser("compare-training", help="paired warm-start: joint vs frozen delta head")
    comparison.add_argument("--checkpoint", required=True)
    comparison.add_argument("--arms", choices=["both", "joint", "delta"], default="both",
                            help="both arms, A joint only, or B delta only")
    comparison.add_argument("--train-manifest", default="manifests/train.jsonl")
    comparison.add_argument("--val-manifest")
    comparison.add_argument("--output", required=True)
    comparison.add_argument("--steps", type=int, default=400, help="additional optimizer updates PER arm")
    comparison.add_argument("--eval-every", type=int, default=100)
    comparison.add_argument("--batch-size", type=int, default=2)
    comparison.add_argument("--lr", type=float, default=1e-4)
    comparison.add_argument("--seed", type=validate_seed, default=1010)
    comparison.add_argument("--delta-scope", choices=["last", "all"], default="last")
    comparison.add_argument("--threshold", type=float, default=0.3)
    comparison.add_argument("--device", choices=["auto", "cpu", "mps", "cuda"], default="auto")
    comparison.add_argument("--cpu-threads", type=int, default=4)
    comparison.add_argument("--smoke", action="store_true", help="mark training-subset diagnostic weights")
    staged = commands.add_parser("staged-train", help="scheme 3: detection, forecasting, joint fine-tuning")
    staged.add_argument("--checkpoint", required=True)
    staged.add_argument("--train-manifest", default="manifests/train.jsonl")
    staged.add_argument("--val-manifest")
    staged.add_argument("--output", required=True)
    staged.add_argument("--detection-steps", type=int, default=950)
    staged.add_argument("--forecast-steps", type=int, default=570)
    staged.add_argument("--joint-steps", type=int, default=380)
    staged.add_argument("--eval-every", type=int, default=190)
    staged.add_argument("--batch-size", type=int, default=2)
    staged.add_argument("--lr", type=float, default=1e-4)
    staged.add_argument("--backbone-lr", type=float, default=1e-5)
    staged.add_argument("--seed", type=validate_seed, default=1010)
    staged.add_argument("--threshold", type=float, default=0.12)
    staged.add_argument("--device", choices=["auto", "cpu", "mps", "cuda"], default="auto")
    staged.add_argument("--cpu-threads", type=int, default=4)
    staged.add_argument("--smoke", action="store_true")
    staged.add_argument("--train-limit", type=int)
    for name in ("predict", "evaluate"):
        sub = commands.add_parser(name)
        sub.add_argument("--checkpoint", required=True)
        sub.add_argument("--manifest", required=True)
        sub.add_argument("--output", required=True)
        sub.add_argument("--device", choices=["auto", "cpu", "mps", "cuda"], default="auto")
        sub.add_argument("--threshold", type=float, default=0.3)
        sub.add_argument("--limit", type=int)
        sub.add_argument("--allow-smoke", action="store_true")
        if name == "predict":
            sub.add_argument("--sample-id")
            sub.add_argument("--save-maps", action="store_true")
    sweep = commands.add_parser("sweep", help="print or run the inclusive seed sweep; never auto-starts")
    sweep.add_argument("--start", type=validate_seed, default=SEED_MIN)
    sweep.add_argument("--end", type=validate_seed, default=SEED_MAX)
    sweep.set_defaults(architecture=ARCHITECTURE)
    sweep.add_argument("--output-root", default="runs/seeds")
    sweep.add_argument("--execute", action="store_true")
    sweep.add_argument("--train-manifest", default="manifests/train.jsonl")
    sweep.add_argument("--val-manifest", default="manifests/val.jsonl")
    sweep.add_argument("--epochs", type=int, default=50)
    return parser


def inference(args):
    import numpy as np
    import torch
    from .data import TDForecastDataset
    from .engine import choose_device, evaluate, load_checkpoint, make_loader, preflight
    from .prediction import decode_predictions, save_prediction
    device = choose_device(args.device)
    model, checkpoint = load_checkpoint(args.checkpoint, device)
    metadata = checkpoint["metadata"]
    if (metadata.get("smoke") or not metadata.get("training_steps")) and not args.allow_smoke:
        raise ValueError("Smoke/untrained checkpoint. Add --allow-smoke only for a labeled pipeline demo.")
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    stats = metadata.get("normalization")
    norm_path = None
    if stats:
        norm_path = output / "normalization_used.json"
        norm_path.write_text(json.dumps(stats, indent=2))
    dataset = TDForecastDataset(args.manifest, image_size=model.image_size,
                               normalization_path=norm_path,
                               white_threshold=metadata.get("white_threshold", 255))
    if args.command == "predict" and args.sample_id:
        dataset.rows = [r for r in dataset.rows if r["sample_id"] == args.sample_id]
    if args.limit is not None:
        if args.limit < 1:
            raise ValueError("--limit must be positive")
        dataset.rows = dataset.rows[:args.limit]
    preflight(dataset)
    if args.command == "evaluate":
        metrics = evaluate(model, make_loader(dataset), device, args.threshold)
        metrics.update({"checkpoint": str(args.checkpoint), "smoke": metadata.get("smoke", False)})
        (output / "metrics.json").write_text(json.dumps(metrics, indent=2))
        print(json.dumps(metrics, indent=2))
        return
    with torch.no_grad():
        for index in range(len(dataset)):
            sample = dataset[index]
            inputs = {k: torch.from_numpy(sample[k][None]).to(device) for k in ("ir", "mw", "mw_mask")}
            result = model(**inputs)
            objects = decode_predictions(result, args.threshold, geo=sample["metadata"]["geo"])[0]
            # Always render the ORIGINAL 640x640 current frame, including for
            # deliberately reduced-size smoke models.
            sample["current_ir"] = np.load(sample["metadata"]["ir_path"], allow_pickle=False)[0]
            paths = save_prediction(sample, objects, output, metadata)
            if args.save_maps:
                np.savez_compressed(output / f"{sample['metadata']['sample_id']}_maps.npz",
                                    **{k: v.cpu().numpy()[0] for k, v in result.items()})
            print(str(paths[1]), flush=True)


def main(argv=None):
    parser = make_parser()
    args = parser.parse_args(argv)
    if args.command == "train":
        from .engine import train
        print(train(args))
    elif args.command == "compare-training":
        from .refinement import compare_training
        print(compare_training(args))
    elif args.command == "staged-train":
        from .staged_training import staged_train
        print(staged_train(args))
    elif args.command in ("predict", "evaluate"):
        if not 0 <= args.threshold <= 1:
            parser.error("threshold must be in [0,1]")
        inference(args)
    elif args.command == "sweep":
        import shlex
        import subprocess
        import sys
        if args.start > args.end:
            parser.error("start must be <= end")
        architectures = (ARCHITECTURE,)
        for architecture in architectures:
            for seed in range(args.start, args.end + 1):
                command = [sys.executable, "-m", "tdforecast.cli", "train",
                           "--seed", str(seed), "--train-manifest", args.train_manifest,
                           "--val-manifest", args.val_manifest, "--epochs", str(args.epochs),
                           "--output", str(Path(args.output_root) / architecture / str(seed))]
                print(shlex.join(command), flush=True)
                if args.execute:
                    subprocess.run(command, check=True)


if __name__ == "__main__":
    main()
