"""Shared task constants. ET is a future lifecycle state, not a TC intensity."""
from __future__ import annotations

import random
from pathlib import Path

import numpy as np

DATA_ROOT = Path("/Users/luyiwen/Library/Mobile Documents/com~apple~CloudDocs/大三上/随机信号分析/Project/data")
GRADE_NAMES = ["TD", "TS", "STS", "TY", "ET"]
JMA_GRADES = [2, 3, 4, 5, 6]
GEO = {"lon_min": 109.0, "lon_max": 179.0, "lat_min": -15.0, "lat_max": 55.0}
SEED_MIN, SEED_MAX = 1010, 1100


def validate_seed(seed: int) -> int:
    seed = int(seed)
    if not SEED_MIN <= seed <= SEED_MAX:
        raise ValueError(f"seed must be in inclusive [{SEED_MIN}, {SEED_MAX}]")
    return seed


def set_seed(seed: int) -> None:
    """Reproducible initialization; GPU kernels are not guaranteed bit-identical."""
    validate_seed(seed)
    random.seed(seed)
    np.random.seed(seed)
    import torch
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False


def xy_to_lonlat(xy, geo=None):
    geo = geo or GEO
    return [float(geo["lon_min"] + xy[0] * (geo["lon_max"] - geo["lon_min"])),
            float(geo["lat_max"] - xy[1] * (geo["lat_max"] - geo["lat_min"]))]
