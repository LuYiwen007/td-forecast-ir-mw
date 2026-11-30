"""Decode multiple detections and render future annotations on CURRENT IR."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from .config import GRADE_NAMES, xy_to_lonlat


def decode_predictions(outputs, threshold=0.3, max_objects=20, geo=None):
    import torch
    from torch.nn import functional as F
    scores = outputs["current_heatmap_logits"].sigmoid()
    maxima = F.max_pool2d(scores, 3, stride=1, padding=1)
    offset = outputs["current_offset"]
    delta = outputs["future_delta"]
    grade_probs = outputs["future_grade_logits"].softmax(1)
    b, _, h, w = scores.shape
    decoded = []
    for index in range(b):
        valid = (scores[index, 0] == maxima[index, 0]) & (scores[index, 0] >= threshold)
        points = torch.nonzero(valid, as_tuple=False)
        ranking = scores[index, 0, points[:, 0], points[:, 1]].argsort(descending=True)
        objects = []
        for y, x in points[ranking[:max_objects]].tolist():
            current = [(x + float(offset[index, 0, y, x])) / w,
                       (y + float(offset[index, 1, y, x])) / h]
            future = [current[i] + float(delta[index, i, y, x]) for i in (0, 1)]
            probabilities = grade_probs[index, :, y, x].detach().cpu().tolist()
            grade = int(np.argmax(probabilities))
            objects.append({
                "current_xy_norm": current, "future_xy_norm": future,
                "current_lonlat": xy_to_lonlat(current, geo),
                "future_lonlat": xy_to_lonlat(future, geo),
                "current_td_score": float(scores[index, 0, y, x]),
                "future_grade": GRADE_NAMES[grade], "future_grade_index": grade,
                "future_grade_probabilities": dict(zip(GRADE_NAMES, probabilities)),
                "future_outside_view": any(v < 0 or v >= 1 for v in future),
            })
        decoded.append(objects)
    return decoded


def render_forecast(current_ir, objects, path, sample_id="", is_demo=False):
    """RGB PNG keeps the original H/W; it is NOT a generated future IR array."""
    array = np.asarray(current_ir, np.float32)
    if array.ndim != 2:
        raise ValueError("current_ir must be a single HxW frame")
    # The supplied IR arrays are already scaled to [0,1].
    gray = np.uint8(np.clip(np.nan_to_num(array), 0, 1) * 255)
    image = Image.fromarray(gray).convert("RGB")
    draw = ImageDraw.Draw(image)
    w, h = image.size
    for i, obj in enumerate(objects):
        cx, cy = [v * size for v, size in zip(obj["current_xy_norm"], (w, h))]
        fx, fy = [v * size for v, size in zip(obj["future_xy_norm"], (w, h))]
        draw.ellipse((cx-4, cy-4, cx+4, cy+4), outline=(80, 220, 255), width=2)
        # Bound graphics only; preserve the original out-of-view coordinates in JSON.
        dx, dy = fx-cx, fy-cy
        scale = 1.0
        for p, d, bound in ((cx, dx, w-1), (cy, dy, h-1)):
            if d > 0: scale = min(scale, (bound-p)/d)
            elif d < 0: scale = min(scale, -p/d)
        tx, ty = cx+max(0, scale)*dx, cy+max(0, scale)*dy
        draw.line((cx, cy, tx, ty), fill=(255, 210, 30), width=2)
        draw.ellipse((tx-5, ty-5, tx+5, ty+5), outline=(255, 110, 80), width=2)
        label = f"{i+1}: +24h {obj['future_grade']}"
        if obj["future_outside_view"]: label += " (outside)"
        draw.text((min(max(tx+6, 2), max(w-150, 2)), min(max(ty, 50), h-15)),
                  label, fill=(255, 230, 100))
    # Draw the legend last so off-view arrows cannot obscure its meaning.
    draw.rectangle((0, 0, w, min(48, h)), fill=(0, 0, 0))
    draw.text((5, 4), "CURRENT IR background | arrows: T -> T+24h", fill="white")
    draw.text((5, 19), str(sample_id)[:85], fill="white")
    if is_demo:
        draw.text((5, 33), "SMOKE / UNVALIDATED MODEL - NOT A WEATHER FORECAST", fill=(255, 90, 90))
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    image.save(path)


def save_prediction(sample, objects, output_dir, checkpoint_metadata):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    sample_id = sample.get("sample_id", sample.get("metadata", {}).get("sample_id", "sample"))
    demo = bool(checkpoint_metadata.get("smoke") or not checkpoint_metadata.get("training_steps"))
    unsupported = checkpoint_metadata.get("unsupported_future_grades", [])
    for obj in objects:
        obj["future_grade_supported_by_training"] = obj["future_grade"] not in unsupported
    record = {"sample_id": sample_id, "forecast_hours": 24,
              "image_background": "current IR, not predicted future IR",
              "model_metadata": checkpoint_metadata, "objects": objects}
    json_path = output_dir / f"{sample_id}.json"
    json_path.write_text(json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8")
    background = sample.get("current_ir", sample["ir"][0])
    image_path = output_dir / f"{sample_id}.png"
    render_forecast(background, objects, image_path, sample_id, demo)
    return json_path, image_path
