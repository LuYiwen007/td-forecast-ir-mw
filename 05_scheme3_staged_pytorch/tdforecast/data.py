"""NumPy/Pillow data loader shared by the PyTorch and Swift preparation paths."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from .manifest import is_cloud_placeholder


def read_jsonl(path: str | Path) -> list[dict]:
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines()
            if line.strip()]


def _resize_chw(array: np.ndarray, size: int, nearest: bool = False) -> np.ndarray:
    if array.shape[-2:] == (size, size):
        return np.ascontiguousarray(array, dtype=np.float32)
    method = Image.Resampling.NEAREST if nearest else Image.Resampling.BILINEAR
    return np.stack([np.asarray(Image.fromarray(channel.astype(np.float32)).resize(
        (size, size), method), dtype=np.float32) for channel in array])


class TDForecastDataset:
    """Returns arrays and per-system targets; dense encoding belongs to training.

    IR is kept in its supplied normalized numeric range. MW RGB bytes are scaled
    by 255. Optional train-only channel statistics standardize the two separately.
    """

    def __init__(self, manifest_path: str | Path, image_size: int = 640,
                 normalization_path: str | Path | None = None,
                 white_threshold: int = 255, resident_only: bool = False,
                 allow_cloud_download: bool = False):
        if image_size < 32 or image_size % 16:
            raise ValueError("image_size must be at least 32 and divisible by 16")
        if not 0 <= white_threshold <= 255:
            raise ValueError("white_threshold must be in [0,255]")
        self.rows = read_jsonl(manifest_path)
        self.image_size, self.white_threshold = image_size, white_threshold
        self.allow_cloud_download = allow_cloud_download
        if resident_only:
            self.rows = [row for row in self.rows if self._resident(row)]
        self.stats = None
        if normalization_path:
            self.stats = json.loads(Path(normalization_path).read_text())
            if self.stats.get("source_split") != "train":
                raise ValueError("Normalization statistics must come from the training split")

    @staticmethod
    def _resident(row: dict) -> bool:
        return all(not is_cloud_placeholder(p) for p in [row["ir_path"], *row["mw_paths"]])

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int) -> dict[str, Any]:
        row = self.rows[index]
        if not self.allow_cloud_download and not self._resident(row):
            raise RuntimeError(
                f"iCloud placeholder in sample {row['sample_id']}. In Finder choose "
                "Download Now / Keep Downloaded for the data folder before training, "
                "or use resident_only=True only for an explicitly partial smoke test.")
        ir = np.load(row["ir_path"], allow_pickle=False).astype(np.float32)
        if ir.shape != (7, 640, 640):
            raise ValueError(f"Expected IR (7,640,640), got {ir.shape}: {row['ir_path']}")
        ir = _resize_chw(np.nan_to_num(ir), self.image_size)
        current_ir = ir[row.get("current_frame_index", 0)].copy()
        mw_channels, masks = [], []
        for path in row["mw_paths"]:
            with Image.open(path) as image:
                rgb = np.asarray(image.convert("RGB"), dtype=np.uint8)
            if rgb.shape != (640, 640, 3):
                raise ValueError(f"Expected MW RGB (640,640,3), got {rgb.shape}: {path}")
            valid = (~np.all(rgb >= self.white_threshold, axis=2)).astype(np.float32)
            values = rgb.transpose(2, 0, 1).astype(np.float32) / 255.0
            # Explicitly remove white-fill values; retain a separate mask.
            values *= valid[None]
            mw_channels.append(_resize_chw(values, self.image_size))
            masks.append(_resize_chw(valid[None], self.image_size, nearest=True)[0])
        if mw_channels:
            if len(mw_channels) != 8:
                raise ValueError("Exactly eight ordered MW products are required")
            mw, mask = np.concatenate(mw_channels), np.stack(masks)
        else:
            mw = np.zeros((24, self.image_size, self.image_size), np.float32)
            mask = np.zeros((8, self.image_size, self.image_size), np.float32)
        if self.stats:
            ir = (ir - np.asarray(self.stats["ir_mean"], np.float32)[:, None, None]) / np.maximum(
                np.asarray(self.stats["ir_std"], np.float32)[:, None, None], 1e-6)
            mw = (mw - np.asarray(self.stats["mw_mean"], np.float32)[:, None, None]) / np.maximum(
                np.asarray(self.stats["mw_std"], np.float32)[:, None, None], 1e-6)
            mw *= np.repeat(mask, 3, axis=0)
        metadata = {key: row[key] for key in
                    ("sample_id", "split", "timestamp", "future_timestamp", "geo",
                     "history_hours", "current_frame_index", "mw_product_ids")}
        metadata["image_size"] = self.image_size
        metadata["original_image_size"] = row.get("original_image_size", [640, 640])
        metadata["ir_path"] = row["ir_path"]
        metadata["mw_mask_semantics"] = f"RGB >= {self.white_threshold} in all channels is invalid (heuristic)"
        metadata["mw_time_offset_hours"] = row.get("mw_time_offset_hours")
        metadata["mw_time_note"] = row.get("mw_time_note")
        return {"ir": np.ascontiguousarray(ir, dtype=np.float32),
                "mw": np.ascontiguousarray(mw, dtype=np.float32),
                "mw_mask": np.ascontiguousarray(mask, dtype=np.float32),
                "current_ir": current_ir,
                "targets": row["targets"], "metadata": metadata}


def collate_samples(samples: list[dict]) -> dict:
    """NumPy batch; caller converts arrays to its chosen framework."""
    return {"ir": np.stack([s["ir"] for s in samples]),
            "mw": np.stack([s["mw"] for s in samples]),
            "mw_mask": np.stack([s["mw_mask"] for s in samples]),
            "current_ir": np.stack([s["current_ir"] for s in samples]),
            "targets": [s["targets"] for s in samples],
            "metadata": [s["metadata"] for s in samples]}


def compute_train_statistics(manifest_path: str | Path, output_path: str | Path,
                             image_size: int = 160,
                             max_samples: int | None = None) -> dict:
    """Stream train-only moments; MW excludes white-fill pixels.

    This is optional: the default loader already uses supplied IR values and
    MW/255. A max_samples value makes statistics explicitly approximate.
    """
    dataset = TDForecastDataset(manifest_path, image_size=image_size)
    if not dataset.rows or any(row["split"] != "train" for row in dataset.rows):
        raise ValueError("Statistics require a nonempty training-only manifest")
    limit = len(dataset) if max_samples is None else min(max_samples, len(dataset))
    if limit < 1:
        raise ValueError("max_samples must be positive")
    sums = {"ir": np.zeros(7), "mw": np.zeros(24)}
    squares = {"ir": np.zeros(7), "mw": np.zeros(24)}
    counts = {"ir": np.zeros(7), "mw": np.zeros(24)}
    for index in range(limit):
        sample = dataset[index]
        for key in ("ir", "mw"):
            values = sample[key].astype(np.float64)
            valid = np.ones_like(values) if key == "ir" else np.repeat(sample["mw_mask"], 3, axis=0)
            sums[key] += (values * valid).sum((1, 2))
            squares[key] += (values ** 2 * valid).sum((1, 2))
            counts[key] += valid.sum((1, 2))
    result = {"source_split": "train", "samples_used": limit,
              "training_samples": len(dataset), "image_size": image_size,
              "approximate": limit < len(dataset), "white_threshold": 255}
    for key in ("ir", "mw"):
        mean = sums[key] / np.maximum(counts[key], 1)
        std = np.sqrt(np.maximum(squares[key] / np.maximum(counts[key], 1) - mean ** 2, 1e-12))
        result[f"{key}_mean"], result[f"{key}_std"] = mean.tolist(), std.tolist()
        result[f"{key}_valid_counts"] = counts[key].tolist()
    Path(output_path).write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result
