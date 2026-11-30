"""Explicit, validated warm-start loading for isolated experiment projects."""
from __future__ import annotations

import copy
import torch

from .models import ARCHITECTURE, build_model


def load_starting_checkpoint(path, device="cpu"):
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    config = dict(checkpoint["model_config"])
    state = checkpoint["model_state"]
    inferred = "early_multiscale" if "middle_lateral.weight" in state else "early"
    source_architecture = config.get("architecture", inferred)
    transfer = ARCHITECTURE == "early_multiscale" and source_architecture == "early"
    if source_architecture != ARCHITECTURE and not transfer:
        raise ValueError(f"Cannot initialize {ARCHITECTURE} from {source_architecture}")
    config["architecture"] = ARCHITECTURE
    config.setdefault("future_delta_activation", "relu")
    model = build_model(**config)
    incompatible = model.load_state_dict(state, strict=False)
    expected_missing = ["middle_lateral.weight"] if transfer else []
    if sorted(incompatible.missing_keys) != expected_missing or incompatible.unexpected_keys:
        raise ValueError(f"Unexpected checkpoint layout: missing={incompatible.missing_keys}, "
                         f"unexpected={incompatible.unexpected_keys}")
    result = dict(checkpoint)
    result["model_config"] = config
    result["metadata"] = copy.deepcopy(checkpoint.get("metadata", {}))
    result["metadata"].update({"architecture": ARCHITECTURE,
                              "starting_architecture": source_architecture,
                              "starting_parameter_count": checkpoint.get("metadata", {}).get("parameter_count"),
                              "parameter_count": sum(p.numel() for p in model.parameters()),
                              "spatial_fusion_scales": [4, 8, 16] if ARCHITECTURE == "early_multiscale" else [4, 16]})
    if transfer:
        assert torch.count_nonzero(model.middle_lateral.weight) == 0
        result["metadata"]["transfer_new_parameters"] = expected_missing
        result["metadata"]["transfer_initialization"] = "zero linear middle lateral; baseline outputs preserved"
    model.to(device).eval()
    return model, result
