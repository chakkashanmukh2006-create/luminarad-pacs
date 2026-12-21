"""DenseNet-121 binary classifier and checkpoint utilities (Phase DL-2).

Architecture:
    torchvision DenseNet-121 backbone (ImageNet-1K pretrained) with the final
    1024-d linear classifier replaced by Dropout + Linear(1024, 1) outputting
    a single raw logit for PNEUMONIA (1) vs NORMAL (0).
"""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any, Dict, Tuple

import torch
import torch.nn as nn
from torchvision import models


def build_densenet121(
    *,
    pretrained: bool = True,
    dropout: float = 0.2,
) -> nn.Module:
    """Construct DenseNet-121 with a single binary classification logit."""
    weights = models.DenseNet121_Weights.IMAGENET1K_V1 if pretrained else None
    model = models.densenet121(weights=weights)
    in_features = model.classifier.in_features
    model.classifier = nn.Sequential(
        nn.Dropout(p=dropout),
        nn.Linear(in_features, 1),
    )
    return model


def set_trainable_stage(model: nn.Module, stage: str) -> Dict[str, int]:
    """Configure layer freezing for two-stage transfer learning.

    - `head`: freeze entire backbone, train classifier head only.
    - `finetune`: unfreeze `features.denseblock4`, `features.norm5`, and classifier.
    """
    if stage not in ("head", "finetune"):
        raise ValueError(f"Unsupported stage '{stage}'. Expected 'head' or 'finetune'.")

    for param in model.parameters():
        param.requires_grad = False

    if hasattr(model, "classifier"):
        for param in model.classifier.parameters():
            param.requires_grad = True

    if stage == "finetune" and hasattr(model, "features"):
        for block_name in ("denseblock4", "norm5"):
            block = getattr(model.features, block_name, None)
            if block is not None:
                for param in block.parameters():
                    param.requires_grad = True

    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return {"total_params": total_params, "trainable_params": trainable_params}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def save_checkpoint(
    path: Path,
    model: nn.Module,
    *,
    epoch: int,
    stage: str,
    val_auroc: float,
    dropout: float = 0.2,
    extra: Dict[str, Any] | None = None,
) -> str:
    """Save model state dict + lightweight metadata and return SHA-256 hex digest."""
    path.parent.mkdir(parents=True, exist_ok=True)
    payload: Dict[str, Any] = {
        "architecture": "densenet121",
        "num_classes": 1,
        "classes": ["NORMAL", "PNEUMONIA"],
        "dropout": dropout,
        "epoch": epoch,
        "stage": stage,
        "val_auroc": float(val_auroc),
        "state_dict": model.state_dict(),
    }
    if extra:
        payload["extra"] = extra
    torch.save(payload, str(path))
    return sha256_file(path)


def load_checkpoint(
    path: Path,
    *,
    device: torch.device | str = "cpu",
) -> Tuple[nn.Module, Dict[str, Any]]:
    """Rebuild DenseNet-121 architecture (without downloading ImageNet weights) and load state."""
    ckpt = torch.load(str(path), map_location=device, weights_only=False)
    dropout = float(ckpt.get("dropout", 0.2))
    model = build_densenet121(pretrained=False, dropout=dropout)
    model.load_state_dict(ckpt["state_dict"])
    model.to(device)
    model.eval()
    meta = {k: v for k, v in ckpt.items() if k != "state_dict"}
    return model, meta
