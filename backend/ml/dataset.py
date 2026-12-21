"""PyTorch Dataset and shared image preprocessing for LuminaRad CXR (Phase DL-2).

Reads the reproducible `manifest.json` created by `backend/ml/prepare_data.py`
and keeps preprocessing identical between validation, test, and future inference.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Tuple

from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms

from backend.ml.prepare_data import CLASSES, PROJECT_ROOT

IMAGE_SIZE = 224
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def build_eval_transform(image_size: int = IMAGE_SIZE) -> transforms.Compose:
    """Deterministic preprocessing shared by validation, test, and inference."""
    return transforms.Compose(
        [
            transforms.Grayscale(num_output_channels=3),
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ]
    )


def build_train_transform(image_size: int = IMAGE_SIZE) -> transforms.Compose:
    """Mild, clinically reasonable training-only augmentation (no vertical flips)."""
    return transforms.Compose(
        [
            transforms.Grayscale(num_output_channels=3),
            transforms.RandomResizedCrop(
                size=(image_size, image_size),
                scale=(0.90, 1.0),
                ratio=(0.92, 1.08),
            ),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomRotation(degrees=7),
            transforms.ColorJitter(brightness=0.10, contrast=0.10),
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ]
    )


class ChestXRayManifestDataset(Dataset):
    """Loads `(image_tensor, float_label, rel_path)` tuples from a manifest split."""

    def __init__(
        self,
        records: List[Dict[str, Any]],
        *,
        transform: transforms.Compose | None = None,
        root_dir: Path = PROJECT_ROOT,
    ) -> None:
        self.records = records
        self.transform = transform or build_eval_transform()
        self.root_dir = Path(root_dir)

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int) -> Tuple[Any, float, str]:
        rec = self.records[idx]
        img_path = self.root_dir / rec["path"]
        with Image.open(img_path) as img:
            rgb = img.convert("RGB")
            tensor = self.transform(rgb)
        label = float(rec["label"])
        return tensor, label, str(rec["path"])


def load_manifest_splits(manifest_path: Path) -> Tuple[Dict[str, Any], Dict[str, List[Dict[str, Any]]]]:
    """Read manifest metadata and split lists (`train`, `val`, `test`)."""
    data = json.loads(manifest_path.read_text(encoding="utf-8"))
    if data.get("classes") != CLASSES:
        raise ValueError(f"Unexpected classes in manifest: {data.get('classes')} != {CLASSES}")
    return data, data["splits"]


def compute_pos_weight(train_records: List[Dict[str, Any]]) -> float:
    """Compute `num_negative / num_positive` for `BCEWithLogitsLoss(pos_weight=...)`.

    In Kermany `train`, PNEUMONIA (1) outnumbers NORMAL (0) (~3080 vs ~1072), so
    `pos_weight` is < 1.0 to penalize false-positive pneumonia calls proportionately.
    """
    pos = sum(1 for r in train_records if int(r["label"]) == 1)
    neg = sum(1 for r in train_records if int(r["label"]) == 0)
    if pos == 0:
        raise ValueError("Training split contains zero positive (PNEUMONIA) examples.")
    return float(neg) / float(pos)
