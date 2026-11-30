"""Scheme 3: detection -> frozen-feature forecasting -> joint fine-tuning."""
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
from .experiment_utils import load_starting_checkpoint
from .losses import TDLoss
from .models import ARCHITECTURE
from .targets import collate_samples

FUTURE_PREFIXES = ("context_projection.", "future_delta_head.", "future_grade_head.")
HEAD_PREFIXES = FUTURE_PREFIXES + ("current_heatmap_head.", "current_offset_head.")
LOSS_KEYS = ("total", "heatmap", "offset", "future_delta", "future_grade")


def configure_stage(model, phase, head_lr, backbone_lr):
    if phase not in {"detection", "forecast", "joint"}:
        raise ValueError("Unknown training phase")
    for name, parameter in model.named_parameters():
        trainable = (not name.startswith(FUTURE_PREFIXES) if phase == "detection" else
                     name.startswith(FUTURE_PREFIXES) if phase == "forecast" else True)
        parameter.requires_grad_(trainable)
        parameter.grad = None
    model.eval()  # Keep inherited BN running statistics fixed in every phase.
    fast, slow = [], []
    for name, parameter in model.named_parameters():
        if not parameter.requires_grad:
            continue
        (fast if name.startswith(HEAD_PREFIXES) else slow).append(parameter)
    groups = []
    if fast:
        groups.append({"params": fast, "lr": head_lr, "role": "heads"})
    if slow:
        groups.append({"params": slow, "lr": backbone_lr if phase == "joint" else head_lr,
                       "role": "backbone"})
    return groups


def optimized_loss(losses, phase):
    if phase == "detection":
        return losses["heatmap"] + losses["offset"]
    if phase == "forecast":
        return 10.0 * losses["future_delta"] + losses["future_grade"]
    return losses["total"]


def detection_f1(metrics):
    tp = metrics["current_td_matched_3deg"]
    return 2 * tp / max(1, metrics["current_td_ground_truth"] + tp + metrics["current_td_false_positives"])


def selection_key(metrics, phase):
    position = metrics["future_position_mae_km_given_gt_center"]
    position = math.inf if position is None else position
    grade = metrics["future_grade_accuracy_given_gt_center"] or 0.0
    if phase == "detection":
        parts = metrics["loss_components"]
        return detection_f1(metrics), -(parts["heatmap"] + parts["offset"])
    if phase == "forecast":
        return -position, grade
    return detection_f1(metrics), -position, grade


def _write(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")


def staged_train(args):
    budgets = [("detection", args.detection_steps), ("forecast", args.forecast_steps), ("joint", args.joint_steps)]
    if any(n < 1 for _, n in budgets) or args.eval_every < 1 or args.batch_size < 1 or args.cpu_threads < 1:
        raise ValueError("All stage budgets, eval-every, batch-size and cpu-threads must be positive")
    if any(not math.isfinite(x) or x <= 0 for x in [args.lr, args.backbone_lr]):
        raise ValueError("Learning rates must be positive and finite")
    if not 0 <= args.threshold <= 1:
        raise ValueError("threshold must be in [0,1]")
    if not args.smoke and not args.val_manifest:
        raise ValueError("Formal staged training requires --val-manifest")
    if not args.smoke and args.train_limit is not None:
        raise ValueError("Partial training subsets require --smoke")
    if args.train_limit is not None and args.train_limit < 1:
        raise ValueError("train-limit must be positive")
    torch.set_num_threads(args.cpu_threads)
    set_seed(args.seed)
    device = choose_device(args.device)
    source_path = Path(args.checkpoint).resolve()
    model, source = load_starting_checkpoint(source_path, device)
    original_meta = copy.deepcopy(source.get("metadata", {}))
    if (original_meta.get("smoke") or not original_meta.get("training_steps")) and not args.smoke:
        raise ValueError("Smoke/untrained source cannot be relabelled as formal training")
    output = Path(args.output).resolve()
    if output.exists():
        raise FileExistsError(f"{output} exists; choose a new experiment directory")
    options = dict(image_size=model.image_size, white_threshold=original_meta.get("white_threshold", 255))
    training = TDForecastDataset(args.train_manifest, **options)
    if args.train_limit is not None:
        training.rows = training.rows[:args.train_limit]
    evaluation = TDForecastDataset(args.val_manifest or args.train_manifest, **options)
    if not args.val_manifest and args.train_limit is not None:
        evaluation.rows = evaluation.rows[:args.train_limit]
    preflight(training, "train")
    preflight(evaluation, "val" if args.val_manifest else "train")
    if args.val_manifest and {r["sample_id"] for r in training.rows} & {r["sample_id"] for r in evaluation.rows}:
        raise ValueError("Train/validation sample IDs overlap")
    if not any(t.get("future_position_valid") for row in training.rows for t in row["targets"]):
        raise ValueError("No valid future-position labels in training subset")
    stats = original_meta.get("normalization")
    if stats:
        if stats.get("source_split") != "train":
            raise ValueError("Normalization must originate in training split")
        training.stats = copy.deepcopy(stats)
        evaluation.stats = copy.deepcopy(stats)
    output.mkdir(parents=True)
    source_hash = hashlib.sha256(source_path.read_bytes()).hexdigest()
    generator = torch.Generator().manual_seed(args.seed)
    loader = DataLoader(training, batch_size=args.batch_size, shuffle=True, generator=generator,
                        collate_fn=collate_samples, num_workers=0)
    eval_loader = DataLoader(evaluation, batch_size=args.batch_size, collate_fn=collate_samples, num_workers=0)
    settings = {**vars(args), "architecture": ARCHITECTURE, "source_checkpoint_sha256": source_hash,
                "training_scenes": len(training), "evaluation_scenes": len(evaluation),
                "evaluation_scope": "validation" if args.val_manifest else "training-subset diagnostic",
                "bn_running_statistics": "frozen throughout", "optimizer_state": "reset at each phase",
                "phase_handoff": "phase-specific best checkpoint, including step zero",
                "device_used": str(device), "planned_optimizer_updates": sum(n for _, n in budgets)}
    _write(output / "config.json", settings)
    criterion = TDLoss()
    initial = evaluate(model, eval_loader, device, args.threshold)
    _write(output / "baseline_metrics.json", initial)
    print(json.dumps({"phase": "baseline", "evaluation": initial}), flush=True)
    global_step, summaries = 0, {}
    active_meta = original_meta
    active_checkpoint_path = source_path
    started = time.monotonic()
    for phase, steps in budgets:
        folder = output / phase
        folder.mkdir()
        frozen_reference = {name: value.detach().cpu().clone() for name, value in model.state_dict().items()}
        groups = configure_stage(model, phase, args.lr, args.backbone_lr)
        trainable = [parameter for group in groups for parameter in group["params"]]
        trainable_names = {name for name, parameter in model.named_parameters() if parameter.requires_grad}
        optimizer = torch.optim.AdamW(groups, weight_decay=1e-4)
        input_training_steps = int(active_meta.get("training_steps", 0))
        metadata = copy.deepcopy(active_meta)
        metadata.update({"architecture": ARCHITECTURE, "smoke": bool(args.smoke),
                         "experiment_variant": "scheme3_staged", "training_phase": phase,
                         "original_source_checkpoint": str(source_path), "original_source_sha256": source_hash,
                         "phase_input_checkpoint": str(active_checkpoint_path), "phase_input_training_steps": input_training_steps,
                         "bn_statistics_frozen": True, "optimizer_reset": True, "seed": args.seed,
                         "training_samples_selected": len(training), "validation_samples": len(evaluation) if args.val_manifest else 0,
                         "device": str(device), "trainable_parameter_count": sum(p.numel() for p in trainable),
                         "evaluation_scope": settings["evaluation_scope"]})
        baseline = evaluate(model, eval_loader, device, args.threshold)
        record = {"phase": phase, "phase_step": 0, "executed_optimizer_updates": global_step,
                  "optimized_training_loss": None, "training_loss_components": None, "evaluation": baseline}

        def checkpoint(record):
            saved_meta = dict(metadata)
            saved_meta.update({"phase_step": record["phase_step"],
                               "training_steps": input_training_steps + record["phase_step"],
                               "executed_optimizer_updates": record["executed_optimizer_updates"]})
            return {"model_state": model.state_dict(), "model_config": copy.deepcopy(source["model_config"]),
                    "metadata": saved_meta, "optimizer_state": optimizer.state_dict(), "metrics": record}

        best_key = selection_key(baseline, phase)
        best_record = copy.deepcopy(record)
        best_position = baseline["future_position_mae_km_given_gt_center"]
        best_position = math.inf if best_position is None else best_position
        best_f1 = detection_f1(baseline)
        for filename in ["best.pt", "best_position.pt", "best_detection.pt"]:
            torch.save(checkpoint(record), folder / filename)
        sums, optimized_sum, count, local_step = {key: 0.0 for key in LOSS_KEYS}, 0.0, 0, 0
        while local_step < steps:
            for batch in loader:
                model.eval()
                inputs, targets, _ = move_batch(batch, device)
                optimizer.zero_grad(set_to_none=True)
                losses = criterion(model(**inputs), targets)
                active_loss = optimized_loss(losses, phase)
                if not torch.isfinite(active_loss):
                    raise FloatingPointError("Nonfinite optimized loss in " + phase)
                active_loss.backward()
                torch.nn.utils.clip_grad_norm_(trainable, 5.0)
                optimizer.step()
                local_step += 1
                global_step += 1
                count += 1
                optimized_sum += float(active_loss.detach())
                for key in sums:
                    sums[key] += float(losses[key].detach())
                if local_step % args.eval_every == 0 or local_step == steps:
                    measured = evaluate(model, eval_loader, device, args.threshold)
                    record = {"phase": phase, "phase_step": local_step, "executed_optimizer_updates": global_step,
                              "optimized_training_loss": optimized_sum / count,
                              "training_loss_components": {k: v / count for k, v in sums.items()},
                              "evaluation": measured, "elapsed_seconds": time.monotonic() - started}
                    saved = checkpoint(record)
                    torch.save(saved, folder / "last.pt")
                    key = selection_key(measured, phase)
                    if key > best_key:
                        best_key, best_record = key, copy.deepcopy(record)
                        torch.save(saved, folder / "best.pt")
                    position = measured["future_position_mae_km_given_gt_center"]
                    if position is not None and position < best_position:
                        best_position = position
                        torch.save(saved, folder / "best_position.pt")
                    f1 = detection_f1(measured)
                    if f1 > best_f1:
                        best_f1 = f1
                        torch.save(saved, folder / "best_detection.pt")
                    with (folder / "history.jsonl").open("a", encoding="utf-8") as handle:
                        handle.write(json.dumps(record, ensure_ascii=False) + "\n")
                    print(json.dumps(record, ensure_ascii=False), flush=True)
                    sums, optimized_sum, count = {key: 0.0 for key in LOSS_KEYS}, 0.0, 0
                if local_step == steps:
                    break
        changed_frozen = [name for name, value in model.state_dict().items() if name not in trainable_names
                          and not torch.equal(value.detach().cpu(), frozen_reference[name])]
        if changed_frozen:
            raise AssertionError("Frozen parameters or BN buffers changed: " + repr(changed_frozen))
        summaries[phase] = {"updates_executed": steps, "last": record, "selected": best_record,
                            "selected_checkpoint": str(folder / "best.pt"), "frozen_state_changed": changed_frozen,
                            "trainable_names": sorted(trainable_names),
                            "learning_rates": [{"role": g["role"], "lr": g["lr"]} for g in groups]}
        selected = torch.load(folder / "best.pt", map_location=device, weights_only=True)
        model.load_state_dict(selected["model_state"])
        active_meta = selected["metadata"]
        active_checkpoint_path = folder / "best.pt"
        print(json.dumps({"event": "phase_handoff", "phase": phase,
                          "selected_phase_step": best_record["phase_step"], "evaluation": best_record["evaluation"]}), flush=True)
        del inputs, targets, losses, active_loss, optimizer
    torch.save(selected, output / "best_pipeline.pt")
    summary = {"settings": settings, "baseline": initial, "stages": summaries,
               "executed_optimizer_updates": global_step, "final_metrics": selected["metrics"],
               "final_checkpoint": str(output / "best_pipeline.pt"),
               "note": "Stage winners use validation only (or explicitly marked smoke subset). No test split used."}
    _write(output / "summary.json", summary)
    return output / "summary.json"
