"""Training, checkpointing and transparent validation for the two baselines."""
from __future__ import annotations

import json
import math
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset

from .config import GRADE_NAMES, set_seed, xy_to_lonlat
from .data import TDForecastDataset
from .losses import TDLoss
from .models import build_model
from .prediction import decode_predictions
from .targets import collate_samples


def choose_device(name="auto"):
    if name == "auto":
        name = "cuda" if torch.cuda.is_available() else (
            "mps" if torch.backends.mps.is_available() else "cpu")
    return torch.device(name)


def move_batch(batch, device):
    inputs, targets, samples = batch
    return ({k: v.to(device) for k, v in inputs.items()},
            {k: v.to(device) for k, v in targets.items()}, samples)


def preflight(dataset, expected_split=None):
    if not len(dataset):
        raise ValueError("Empty dataset. Check paired IR/MW selection and manifest.")
    if expected_split and any(r["split"] != expected_split for r in dataset.rows):
        raise ValueError(f"Expected only {expected_split} samples")
    missing = [r["sample_id"] for r in dataset.rows if not dataset._resident(r)]
    if missing and not dataset.allow_cloud_download:
        raise RuntimeError(f"{len(missing)} iCloud placeholder samples; first: {missing[:3]}. "
                           "Use Finder Download Now / Keep Downloaded before a full run. "
                           "--resident-only is for explicitly partial smoke runs.")


def make_loader(dataset, batch_size=2, shuffle=False, max_samples=None):
    subset = Subset(dataset, range(min(max_samples, len(dataset)))) if max_samples else dataset
    return DataLoader(subset, batch_size=batch_size, shuffle=shuffle,
                      num_workers=0, collate_fn=collate_samples)


def load_checkpoint(path, device="cpu"):
    checkpoint = torch.load(path, map_location=device, weights_only=True)
    # Legacy round-one checkpoints used ReLU. Preserve their predictions.
    model_config = dict(checkpoint["model_config"])
    model_config.setdefault("future_delta_activation", "relu")
    model = build_model(**model_config)
    model.load_state_dict(checkpoint["model_state"])
    model.to(device).eval()
    return model, checkpoint


def haversine_km(a, b):
    lon1, lat1, lon2, lat2 = map(math.radians, [*a, *b])
    value = math.sin((lat2-lat1)/2)**2 + math.cos(lat1)*math.cos(lat2)*math.sin((lon2-lon1)/2)**2
    return 6371.0088 * 2 * math.asin(min(1.0, math.sqrt(value)))


@torch.no_grad()
def evaluate(model, loader, device, threshold=0.3):
    model.eval()
    criterion = TDLoss()
    total_loss = 0.0
    component_sums = {key: 0.0 for key in ("heatmap", "offset", "future_delta", "future_grade")}
    batches = scenes = current_gt = matched = false_positives = 0
    position_errors, grade_correct = [], []
    teacher_positions, teacher_grades = [], []
    persistence_errors, stay_td_correct = [], []
    for batch in loader:
        inputs, targets, samples = move_batch(batch, device)
        outputs = model(**inputs)
        loss_values = criterion(outputs, targets)
        total_loss += float(loss_values["total"])
        for key in component_sums:
            component_sums[key] += float(loss_values[key])
        batches += 1
        predictions = decode_predictions(outputs, threshold=threshold)
        _, _, h, w = outputs["current_heatmap_logits"].shape
        for index, sample in enumerate(samples):
            scenes += 1
            truth = sample["targets"]
            geo = sample["metadata"]["geo"]
            for prediction in predictions[index]:
                prediction["current_lonlat"] = xy_to_lonlat(prediction["current_xy_norm"], geo)
                prediction["future_lonlat"] = xy_to_lonlat(prediction["future_xy_norm"], geo)
            current_gt += len(truth)
            # Forecast quality at known current centers is reported separately
            # from the full detection+forecast pipeline.
            for obj in truth:
                xy = obj["current_xy_norm"]
                gx, gy = min(int(xy[0]*w), w-1), min(int(xy[1]*h), h-1)
                if obj["future_position_valid"]:
                    delta = outputs["future_delta"][index, :, gy, gx].cpu().numpy()
                    future = np.asarray(xy) + delta
                    target_ll = xy_to_lonlat(obj["future_xy_norm"], geo)
                    teacher_positions.append(haversine_km(xy_to_lonlat(future, geo), target_ll))
                    persistence_errors.append(haversine_km(xy_to_lonlat(xy, geo), target_ll))
                if obj["future_grade_valid"]:
                    teacher_grades.append(int(outputs["future_grade_logits"][index, :, gy, gx].argmax())
                                          == obj["future_grade_index"])
                    stay_td_correct.append(obj["future_grade_index"] == 0)
            # Greedy score-ordered matching within 3 angular degrees; this is a
            # center recall diagnostic, not COCO AP or official challenge AP.
            available = set(range(len(truth)))
            for pred in predictions[index]:
                candidates = []
                for j in available:
                    target_ll = xy_to_lonlat(truth[j]["current_xy_norm"], geo)
                    angular = np.linalg.norm(np.asarray(pred["current_lonlat"]) - target_ll)
                    candidates.append((float(angular), j))
                distance, j = min(candidates) if candidates else (float("inf"), -1)
                if distance > 3:
                    false_positives += 1
                    continue
                matched += 1
                available.remove(j)
                obj = truth[j]
                if obj["future_position_valid"]:
                    position_errors.append(haversine_km(pred["future_lonlat"],
                                                       xy_to_lonlat(obj["future_xy_norm"], geo)))
                if obj["future_grade_valid"]:
                    grade_correct.append(pred["future_grade_index"] == obj["future_grade_index"])
    mean = lambda xs: float(np.mean(xs)) if xs else None
    return {"scenes": scenes, "loss": total_loss / max(batches, 1),
            "loss_components": {key: value / max(batches, 1) for key, value in component_sums.items()},
            "current_td_ground_truth": current_gt, "current_td_matched_3deg": matched,
            "current_td_false_positives": false_positives,
            "current_td_recall_3deg": matched/current_gt if current_gt else None,
            "current_td_precision_3deg": matched/(matched+false_positives) if matched+false_positives else None,
            "future_position_mae_km_given_gt_center": mean(teacher_positions),
            "future_grade_accuracy_given_gt_center": mean(teacher_grades),
            "future_position_mae_km_on_matched_detections": mean(position_errors),
            "future_grade_accuracy_on_matched_detections": mean(grade_correct),
            "matched_future_position_count": len(position_errors),
            "matched_future_grade_count": len(grade_correct),
            "persistence_position_mae_km_given_gt_center": mean(persistence_errors),
            "stay_td_grade_accuracy_given_gt_center": mean(stay_td_correct),
            "threshold": threshold,
            "note": "Center diagnostics only; official AP/AR requires the course evaluation protocol."}


def train(args):
    set_seed(args.seed)
    if args.epochs < 1 or args.batch_size < 1 or args.lr <= 0:
        raise ValueError("epochs, batch_size and learning rate must be positive")
    if any(value is not None and value < 1 for value in (args.max_steps, args.max_samples)):
        raise ValueError("max_steps and max_samples must be positive when specified")
    if args.resident_only and not args.smoke:
        raise ValueError("--resident-only requires --smoke; formal runs must preserve the split")
    if not args.val_manifest and not args.smoke:
        raise ValueError("Formal training requires --val-manifest. Use --smoke for a pipeline check.")
    if (args.max_steps or args.max_samples) and not args.smoke:
        raise ValueError("Bounded partial runs require --smoke so checkpoints cannot be mistaken for full training")
    output = Path(args.output)
    if (output / "last.pt").exists():
        raise FileExistsError(f"{output}/last.pt exists. Choose a new output directory.")
    output.mkdir(parents=True, exist_ok=True)
    device = choose_device(args.device)
    dataset_options = {"image_size": args.image_size, "normalization_path": args.normalization,
                       "white_threshold": args.white_threshold,
                       "resident_only": args.resident_only}
    training = TDForecastDataset(args.train_manifest, **dataset_options)
    preflight(training, "train")
    validation = None
    if args.val_manifest:
        validation = TDForecastDataset(args.val_manifest, **dataset_options)
        preflight(validation, "val")
    loader = make_loader(training, args.batch_size, True, args.max_samples)
    val_loader = make_loader(validation, args.batch_size) if validation else None
    model_config = {"architecture": args.architecture, "num_grades": len(GRADE_NAMES),
                    "image_size": args.image_size, "width": args.width,
                    "use_cbam": not args.no_cbam,
                    "future_delta_activation": "leaky_relu"}
    model = build_model(**model_config).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    criterion = TDLoss()
    stats = json.loads(Path(args.normalization).read_text()) if args.normalization else None
    metadata = {"architecture": args.architecture, "seed": args.seed,
                "experiment_variant": "round2_delta_leakyrelu_a0.1_only",
                "future_delta_activation": "leaky_relu",
                "future_delta_negative_slope": 0.1,
                "grade_names": GRADE_NAMES, "forecast_hours": 24,
                "smoke": args.smoke, "training_steps": 0,
                "training_samples_available": len(training),
                "training_samples_selected": min(args.max_samples or len(training), len(training)),
                "validation_samples": len(validation) if validation else 0,
                "image_size": args.image_size,
                "geo": training.rows[0]["geo"], "white_threshold": args.white_threshold,
                "normalization": stats, "current_frame_index": 0,
                "history_hours": training.rows[0]["history_hours"],
                "input_channel_semantics": "7 IR history + 8 pseudo-color RGB MW products",
                "output_semantics": "current TD centers; per-current-target T+24h position and JMA grade/state",
                "future_image_synthesis": False,
                "device": str(device), "torch_version": str(torch.__version__),
                "parameter_count": sum(p.numel() for p in model.parameters())}
    used_rows = training.rows[:metadata["training_samples_selected"]]
    grade_counts = {name: 0 for name in GRADE_NAMES}
    for row in used_rows:
        for obj in row["targets"]:
            if obj["future_grade_valid"]:
                grade_counts[GRADE_NAMES[obj["future_grade_index"]]] += 1
    metadata["training_future_grade_counts_selected"] = grade_counts
    metadata["unsupported_future_grades"] = [name for name, n in grade_counts.items() if not n]
    (output / "config.json").write_text(json.dumps({**vars(args), "model": model_config,
                                                  "metadata": metadata}, ensure_ascii=False, indent=2))
    step, best, started = 0, float("inf"), time.monotonic()
    seen_samples = {}
    for epoch in range(args.epochs):
        model.train()
        running, n_batches = 0.0, 0
        for batch in loader:
            inputs, labels, batch_samples = move_batch(batch, device)
            optimizer.zero_grad(set_to_none=True)
            losses = criterion(model(**inputs), labels)
            if not torch.isfinite(losses["total"]):
                raise FloatingPointError("nonfinite loss; inspect input/label values")
            losses["total"].backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()
            for sample in batch_samples:
                seen_samples[sample["metadata"]["sample_id"]] = sample["targets"]
            running += float(losses["total"].detach())
            n_batches += 1
            step += 1
            if args.max_steps and step >= args.max_steps:
                break
        metrics = {"epoch": epoch + 1, "step": step,
                   "train_loss": running/max(n_batches, 1),
                   "elapsed_seconds": time.monotonic() - started}
        if val_loader:
            metrics["validation"] = evaluate(model, val_loader, device)
        metadata["training_steps"] = step
        metadata["training_unique_samples_seen"] = len(seen_samples)
        seen_counts = {name: 0 for name in GRADE_NAMES}
        for objects in seen_samples.values():
            for obj in objects:
                if obj["future_grade_valid"]:
                    seen_counts[GRADE_NAMES[obj["future_grade_index"]]] += 1
        metadata["training_future_grade_counts_seen"] = seen_counts
        metadata["unsupported_future_grades"] = [name for name, n in seen_counts.items() if not n]
        metadata["epochs_completed"] = epoch + 1
        metadata["has_validation"] = val_loader is not None
        checkpoint = {"model_state": model.state_dict(), "model_config": model_config,
                      "metadata": dict(metadata), "optimizer_state": optimizer.state_dict(),
                      "metrics": metrics}
        torch.save(checkpoint, output / "last.pt")
        if val_loader and metrics["validation"]["loss"] < best:
            best = metrics["validation"]["loss"]
            torch.save(checkpoint, output / "best.pt")
        with (output / "history.jsonl").open("a") as handle:
            handle.write(json.dumps(metrics) + "\n")
        print(json.dumps(metrics), flush=True)
        if args.max_steps and step >= args.max_steps:
            break
    (output / "config.json").write_text(json.dumps({**vars(args), "model": model_config,
                                                  "metadata": metadata}, ensure_ascii=False, indent=2))
    return output / "last.pt"
