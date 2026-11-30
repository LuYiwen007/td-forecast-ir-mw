"""Encode object lists as /4 CenterNet-like targets in normalized coordinates."""
from __future__ import annotations

import numpy as np


def build_dense_targets(objects, height: int, width: int, stride: int = 4):
    if height % stride or width % stride:
        raise ValueError("image dimensions must be divisible by output stride")
    h, w = height // stride, width // stride
    result = {
        "heatmap": np.zeros((1, h, w), np.float32),
        "offset": np.zeros((2, h, w), np.float32),
        "future_delta": np.zeros((2, h, w), np.float32),
        "grade": np.full((h, w), -100, np.int64),
        "center_mask": np.zeros((1, h, w), bool),
        "future_valid_mask": np.zeros((1, h, w), bool),
        "future_position_valid_mask": np.zeros((1, h, w), bool),
        "grade_valid_mask": np.zeros((1, h, w), bool),
    }
    # Small, fixed Gaussian for center detection, not a physical TD radius.
    radius, sigma = 2, 1.0
    yy, xx = np.mgrid[-radius:radius + 1, -radius:radius + 1]
    gaussian = np.exp(-(xx * xx + yy * yy) / (2 * sigma * sigma))
    for obj in objects:
        xy = np.asarray(obj.get("current_xy", obj.get("current_xy_norm")), np.float64)
        if xy.shape != (2,) or not np.isfinite(xy).all():
            raise ValueError("every object must have finite current_xy [x,y]")
        if np.any(xy < 0) or np.any(xy > 1):
            raise ValueError("current target outside input field of view")
        gx, gy = np.minimum(xy * [w, h], [w - 1e-5, h - 1e-5])
        x, y = int(gx), int(gy)
        if result["center_mask"][0, y, x]:
            raise ValueError("two TD centers share one output cell; increase resolution")
        left, right = min(x, radius), min(w - x - 1, radius)
        top, bottom = min(y, radius), min(h - y - 1, radius)
        patch = result["heatmap"][0, y-top:y+bottom+1, x-left:x+right+1]
        np.maximum(patch, gaussian[radius-top:radius+bottom+1,
                                  radius-left:radius+right+1], out=patch)
        result["center_mask"][0, y, x] = True
        result["offset"][:, y, x] = [gx - x, gy - y]
        pos_valid = bool(obj.get("position_valid", obj.get("future_position_valid", False)))
        grade_valid = bool(obj.get("grade_valid", obj.get("future_grade_valid", False)))
        if pos_valid:
            future = np.asarray(obj.get("future_xy", obj.get("future_xy_norm")), np.float32)
            if future.shape != (2,) or not np.isfinite(future).all():
                raise ValueError("valid future position requires finite future_xy")
            result["future_delta"][:, y, x] = future - xy
            result["future_position_valid_mask"][0, y, x] = True
        if grade_valid:
            grade = int(obj.get("grade_index", obj.get("future_grade_index", -100)))
            if not 0 <= grade < 5:
                raise ValueError("future grade_index must be in [0,4]")
            result["grade"][y, x] = grade
            result["grade_valid_mask"][0, y, x] = True
        result["future_valid_mask"][0, y, x] = pos_valid and grade_valid
    return result


def collate_samples(samples):
    """Keep per-object metadata; stack only inputs and numeric dense maps."""
    import torch
    inputs = {name: torch.from_numpy(np.stack([s[name] for s in samples]))
              for name in ("ir", "mw", "mw_mask")}
    dense = [build_dense_targets(s["targets"], *s["ir"].shape[-2:]) for s in samples]
    labels = {name: torch.from_numpy(np.stack([item[name] for item in dense]))
              for name in dense[0]}
    return inputs, labels, samples
