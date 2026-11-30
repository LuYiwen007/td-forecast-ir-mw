"""Paired warm-start experiment: joint optimization vs frozen delta head.

Both arms load identical model weights, reset AdamW, keep BN statistics fixed,
and use an independent, identically seeded data-order generator. This is not
an exact optimizer-state resume. Train-set diagnostics stay marked as smoke.
"""
from __future__ import annotations

import copy
import hashlib
import json
import math
import time
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from .config import set_seed
from .data import TDForecastDataset
from .engine import choose_device, evaluate, move_batch, preflight
from .experiment_utils import load_starting_checkpoint as load_checkpoint
from .losses import TDLoss
from .models import ARCHITECTURE
from .targets import collate_samples


LOSS_KEYS = ("total", "heatmap", "offset", "future_delta", "future_grade")


def configure_arm(model, arm, scope="last"):
    if arm not in {"joint", "delta"} or scope not in {"last", "all"}:
        raise ValueError("arm must be joint/delta; delta scope must be last/all")
    for parameter in model.parameters():
        parameter.requires_grad_(arm == "joint")
    if arm == "delta":
        head = model.future_delta_head[-1] if scope == "last" else model.future_delta_head
        for parameter in head.parameters():
            parameter.requires_grad_(True)
    for parameter in model.parameters():
        parameter.grad = None
    # eval() only fixes normalization/dropout behavior; it does not disable grads.
    # Using it for BOTH arms avoids confounding freezing with BN-statistics drift.
    model.eval()
    return [parameter for parameter in model.parameters() if parameter.requires_grad]


def _json(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")


def _f1(metrics):
    tp = metrics["current_td_matched_3deg"]
    return 2 * tp / max(1, metrics["current_td_ground_truth"] + tp
                        + metrics["current_td_false_positives"])


def _manifest_ids(dataset):
    return [row["sample_id"] for row in dataset.rows]


def compare_training(args):
    if args.steps < 1 or args.batch_size < 1 or args.eval_every < 1:
        raise ValueError("steps, batch-size and eval-every must be positive")
    if not math.isfinite(args.lr) or args.lr <= 0:
        raise ValueError("learning rate must be finite and positive")
    if not 0 <= args.threshold <= 1:
        raise ValueError("threshold must be in [0,1]")
    if not args.smoke and not args.val_manifest:
        raise ValueError("Formal comparison requires --val-manifest; use --smoke for train-set diagnostics")
    if args.cpu_threads < 1:
        raise ValueError("cpu-threads must be positive")
    torch.set_num_threads(args.cpu_threads)
    set_seed(args.seed)
    device = choose_device(args.device)
    source_path = Path(args.checkpoint).resolve()
    model, source = load_checkpoint(source_path, device)
    if model.architecture != ARCHITECTURE:
        raise ValueError("checkpoint architecture differs from this standalone project")
    source_meta = source.get("metadata", {})
    if (source_meta.get("smoke") or not source_meta.get("training_steps")) and not args.smoke:
        raise ValueError("Smoke/untrained source weights require --smoke for a diagnostic comparison")
    if not args.smoke and source_meta.get("unsupported_future_grades"):
        print("Note: some future grades were unsupported in the source training; see checkpoint metadata", flush=True)
    output = Path(args.output).resolve()
    # Refuse overwriting any earlier experiment, including incomplete runs.
    if output.exists():
        raise FileExistsError(f"{output} exists. Choose a new output directory.")
    # Validation/data preflight runs before creating a new experiment directory.
    options = dict(image_size=model.image_size,
                   white_threshold=source_meta.get("white_threshold", 255))
    training = TDForecastDataset(args.train_manifest, **options)
    preflight(training, "train")
    if not any(t.get("future_position_valid") for row in training.rows for t in row["targets"]):
        raise ValueError("Training subset has no valid future-position targets")
    evaluation = TDForecastDataset(args.val_manifest or args.train_manifest, **options)
    preflight(evaluation, "val" if args.val_manifest else "train")
    if args.val_manifest and set(_manifest_ids(training)) & set(_manifest_ids(evaluation)):
        raise ValueError("Training and validation contain overlapping sample IDs")
    output.mkdir(parents=True)
    if source_meta.get("normalization"):
        norm = output / "normalization_used.json"
        _json(norm, source_meta["normalization"])
        training.stats = copy.deepcopy(source_meta["normalization"])
        evaluation.stats = copy.deepcopy(source_meta["normalization"])
        if training.stats.get("source_split") != "train":
            raise ValueError("Checkpoint normalization must come from train split")
    source_hash = hashlib.sha256(source_path.read_bytes()).hexdigest()
    baseline = evaluate(model, DataLoader(evaluation, batch_size=args.batch_size,
                        collate_fn=collate_samples, num_workers=0), device, args.threshold)
    _json(output / "baseline_metrics.json", baseline)
    settings = {**vars(args), "source_checkpoint_sha256": source_hash,
                "optimizer_state": "reset independently for both arms",
                "bn_statistics": "frozen in both arms",
                "evaluation_scope": "validation" if args.val_manifest else "training-subset diagnostic",
                "training_sample_ids": _manifest_ids(training),
                "evaluation_sample_ids": _manifest_ids(evaluation),
                "source_epoch": source.get("metrics", {}).get("epoch"),
                "loss_weights": {"heatmap": 1.0, "offset": 1.0, "future_delta": 10.0, "future_grade": 1.0},
                "device_used": str(device)}
    _json(output / "comparison_config.json", settings)
    print(json.dumps({"phase": "baseline", "metrics": baseline}), flush=True)
    # Retain the identical source state on CPU; no mutation of the source file.
    original = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    arms = {}
    jobs = [("A_joint", "joint"), ("B_delta_" + args.delta_scope, "delta")]
    if args.arms != "both":
        jobs = [(label, mode) for label, mode in jobs if mode == args.arms]
    for label, mode in jobs:
        model.load_state_dict(original)
        set_seed(args.seed)
        parameters = configure_arm(model, mode, args.delta_scope)
        optimizer = torch.optim.AdamW(parameters, lr=args.lr, weight_decay=1e-4)
        # A dedicated generator keeps order identical despite evaluation RNG use.
        generator = torch.Generator().manual_seed(args.seed)
        loader = DataLoader(training, batch_size=args.batch_size, shuffle=True,
                            generator=generator, collate_fn=collate_samples, num_workers=0)
        eval_loader = DataLoader(evaluation, batch_size=args.batch_size,
                                 collate_fn=collate_samples, num_workers=0)
        criterion = TDLoss()
        folder = output / label
        folder.mkdir()
        metadata = copy.deepcopy(source_meta)
        metadata.update({"smoke": bool(args.smoke), "experiment_variant": "paired_warm_start_" + label,
                         "parent_checkpoint": str(source_path), "parent_checkpoint_sha256": source_hash,
                         "parent_training_steps": int(source_meta.get("training_steps", 0)),
                         "refinement_steps": 0, "refinement_mode": mode,
                         "delta_scope": args.delta_scope if mode == "delta" else None,
                         "bn_statistics_frozen": True, "optimizer_reset": True,
                         "refinement_training_samples": len(training),
                         "refinement_validation_samples": len(evaluation) if args.val_manifest else 0,
                         "evaluation_scope": settings["evaluation_scope"],
                         "device": str(device), "refinement_seed": args.seed,
                         "refinement_lr": args.lr,
                         "trainable_parameter_count": sum(p.numel() for p in parameters)})
        _json(folder / "config.json", {**settings, "arm": label, "metadata": metadata})
        best_position = baseline["future_position_mae_km_given_gt_center"]
        best_position = float("inf") if best_position is None else best_position
        best_f1 = _f1(baseline)
        baseline_record = {"step": 0, "epoch_in_refinement": 0,
                           "training_loss_components": None, "evaluation": copy.deepcopy(baseline),
                           "elapsed_seconds": 0.0}
        best_position_metrics = copy.deepcopy(baseline_record)
        best_detection_metrics = copy.deepcopy(baseline_record)
        baseline_saved = {"model_state": model.state_dict(), "model_config": copy.deepcopy(source["model_config"]),
                          "metadata": dict(metadata), "optimizer_state": optimizer.state_dict(), "metrics": baseline_record}
        # Step zero remains selectable if every subsequent update gets worse.
        torch.save(baseline_saved, folder / "best_position.pt")
        torch.save(baseline_saved, folder / "best_detection.pt")
        sums = {k: 0.0 for k in LOSS_KEYS}
        epoch, step, n = 0, 0, 0
        started = time.monotonic()
        while step < args.steps:
            epoch += 1
            for batch in loader:
                model.eval()
                inputs, targets, _ = move_batch(batch, device)
                optimizer.zero_grad(set_to_none=True)
                losses = criterion(model(**inputs), targets)
                if not torch.isfinite(losses["total"]):
                    raise FloatingPointError("Nonfinite loss in " + label)
                losses["total"].backward()
                torch.nn.utils.clip_grad_norm_(parameters, 5.0)
                optimizer.step()
                step += 1
                n += 1
                for key in sums:
                    sums[key] += float(losses[key].detach())
                if step % args.eval_every == 0 or step == args.steps:
                    metrics = {"step": step, "epoch_in_refinement": epoch,
                               "training_loss_components": {k: v / n for k, v in sums.items()},
                               "evaluation": evaluate(model, eval_loader, device, args.threshold),
                               "elapsed_seconds": time.monotonic() - started}
                    metadata["refinement_steps"] = step
                    metadata["training_steps"] = metadata["parent_training_steps"] + step
                    saved = {"model_state": model.state_dict(), "model_config": copy.deepcopy(source["model_config"]),
                             "metadata": dict(metadata), "optimizer_state": optimizer.state_dict(), "metrics": metrics}
                    torch.save(saved, folder / "last.pt")
                    measured = metrics["evaluation"]
                    position = measured["future_position_mae_km_given_gt_center"]
                    if position is not None and position < best_position:
                        best_position = position
                        best_position_metrics = copy.deepcopy(metrics)
                        torch.save(saved, folder / "best_position.pt")
                    f1 = _f1(measured)
                    if f1 > best_f1:
                        best_f1 = f1
                        best_detection_metrics = copy.deepcopy(metrics)
                        torch.save(saved, folder / "best_detection.pt")
                    with (folder / "history.jsonl").open("a", encoding="utf-8") as handle:
                        handle.write(json.dumps(metrics, ensure_ascii=False) + "\n")
                    print(json.dumps({"arm": label, **metrics}), flush=True)
                    sums, n = {k: 0.0 for k in LOSS_KEYS}, 0
                if step == args.steps:
                    break
        # Verify a frozen-arm run cannot silently change another head or BN.
        trainable_names = {name for name, p in model.named_parameters() if p.requires_grad}
        frozen_changed = [name for name, value in model.state_dict().items()
                          if name not in trainable_names
                          and not torch.equal(value.detach().cpu(), original[name])]
        if frozen_changed:
            raise AssertionError("Frozen state changed: " + repr(frozen_changed))
        arms[label] = {"last": metrics, "best_position": best_position_metrics,
                       "best_detection": best_detection_metrics,
                       "trainable_parameters": [name for name, p in model.named_parameters() if p.requires_grad],
                       "frozen_state_changed": frozen_changed,
                       "last_checkpoint": str(folder / "last.pt")}
        _json(folder / "config.json", {**settings, "arm": label, "metadata": metadata})
        # CPU cache is small; avoid retaining the last backward graph on MPS.
        del inputs, targets, losses, optimizer
    report = {"baseline": baseline, "arms": arms, "settings": settings,
              "note": "Train-subset fitting is diagnostic only. Compare detection and grade preservation alongside position error; no held-out test set is used."}
    _json(output / "comparison.json", report)
    return output / "comparison.json"
