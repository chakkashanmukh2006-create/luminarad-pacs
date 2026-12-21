"""Focused unit tests for the Phase DL-2 DenseNet-121 pipeline (no network needed)."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.ml.dataset import (
    IMAGENET_MEAN,
    IMAGENET_STD,
    ChestXRayManifestDataset,
    build_eval_transform,
    build_train_transform,
    compute_pos_weight,
)
from backend.ml.evaluate import compute_binary_metrics, select_threshold_youden
from backend.ml.model import (
    build_densenet121,
    load_checkpoint,
    save_checkpoint,
    set_trainable_stage,
)


def test_dataset_tensor_dimensions_normalization_and_label_mapping(tmp_path: Path):
    img_path = tmp_path / "sample.jpg"
    # Constant mid-gray image verifies exact grayscale->3ch + ImageNet normalization
    Image.new("L", (300, 200), color=128).save(img_path)

    records = [{"path": "sample.jpg", "label": 1, "class_name": "PNEUMONIA"}]
    ds_eval = ChestXRayManifestDataset(records, transform=build_eval_transform(), root_dir=tmp_path)
    x_eval, y_eval, rel = ds_eval[0]
    assert x_eval.shape == (3, 224, 224)
    assert y_eval == 1.0
    assert rel == "sample.jpg"
    # After reversing per-channel ImageNet normalization, all 3 channels must match identically
    unnorm = torch.stack(
        [x_eval[c] * IMAGENET_STD[c] + IMAGENET_MEAN[c] for c in range(3)],
        dim=0,
    )
    assert torch.allclose(unnorm[0], unnorm[1], atol=1e-4)
    assert torch.allclose(unnorm[1], unnorm[2], atol=1e-4)
    # Approximate normalized value for pixel 128/255 (~0.502)
    expected_ch0 = (128.0 / 255.0 - IMAGENET_MEAN[0]) / IMAGENET_STD[0]
    assert abs(float(x_eval[0].mean()) - expected_ch0) < 0.03

    ds_train = ChestXRayManifestDataset(records, transform=build_train_transform(), root_dir=tmp_path)
    x_train, y_train, _ = ds_train[0]
    assert x_train.shape == (3, 224, 224)
    assert y_train == 1.0

    # Positive class weight = neg / pos
    pw = compute_pos_weight(
        [{"label": 0}, {"label": 1}, {"label": 1}, {"label": 1}]
    )
    assert abs(pw - (1.0 / 3.0)) < 1e-6


def test_densenet121_forward_stages_and_checkpoint_roundtrip(tmp_path: Path):
    model = build_densenet121(pretrained=False, dropout=0.1)
    head_counts = set_trainable_stage(model, "head")
    ft_counts = set_trainable_stage(model, "finetune")
    assert head_counts["trainable_params"] < ft_counts["trainable_params"] < head_counts["total_params"]

    model.eval()
    x = torch.randn(2, 3, 224, 224)
    with torch.no_grad():
        logits = model(x)
    assert logits.shape == (2, 1)

    ckpt_path = tmp_path / "test_best.pt"
    digest = save_checkpoint(
        ckpt_path,
        model,
        epoch=3,
        stage="finetune",
        val_auroc=0.9123,
        dropout=0.1,
    )
    assert len(digest) == 64

    loaded, meta = load_checkpoint(ckpt_path, device="cpu")
    assert meta["epoch"] == 3
    assert meta["stage"] == "finetune"
    assert abs(meta["val_auroc"] - 0.9123) < 1e-6
    with torch.no_grad():
        reloaded_logits = loaded(x)
    assert torch.allclose(logits, reloaded_logits, atol=1e-5)


def test_metric_calculations_and_youden_threshold():
    y_true = np.array([0, 0, 0, 0, 1, 1, 1, 1])
    y_prob = np.array([0.05, 0.12, 0.25, 0.40, 0.55, 0.72, 0.85, 0.96])

    thresh = select_threshold_youden(y_true, y_prob)
    assert 0.40 < thresh <= 0.55

    metrics = compute_binary_metrics(y_true, y_prob, thresh)
    assert metrics["auroc"] == 1.0
    assert metrics["auprc"] == 1.0
    assert metrics["accuracy"] == 1.0
    assert metrics["sensitivity"] == 1.0
    assert metrics["specificity"] == 1.0
    assert metrics["f1"] == 1.0
    assert metrics["confusion_matrix"]["matrix"] == [[4, 0], [0, 4]]
    assert len(metrics["roc_curve"]) >= 2
