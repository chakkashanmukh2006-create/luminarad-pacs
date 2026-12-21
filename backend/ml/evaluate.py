"""Held-out evaluation, threshold selection, and binary metrics (Phase DL-2).

Rules:
- Select the classification threshold strictly on the **validation** split
  (maximizing Youden's J = sensitivity + specificity - 1 to handle class imbalance).
- Evaluate on the official **test** split only once after model selection.
- Compute real metrics with scikit-learn — never fabricate or tweak values.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from torch.utils.data import DataLoader


def predict_split(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return `(y_true, y_prob, y_logits)` arrays for a DataLoader."""
    model.eval()
    all_labels: List[float] = []
    all_logits: List[float] = []
    with torch.no_grad():
        for images, labels, _paths in loader:
            images = images.to(device)
            logits = model(images).squeeze(-1)
            all_logits.extend(logits.detach().cpu().numpy().tolist())
            all_labels.extend(labels.numpy().tolist())

    y_true = np.asarray(all_labels, dtype=np.int64)
    y_logits = np.asarray(all_logits, dtype=np.float64)
    # Numerically stable sigmoid
    y_prob = 1.0 / (1.0 + np.exp(-np.clip(y_logits, -40.0, 40.0)))
    return y_true, y_prob, y_logits


def select_threshold_youden(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    """Pick probability threshold maximizing Youden's J (`TPR - FPR`) on validation data."""
    if len(np.unique(y_true)) < 2:
        return 0.5
    fpr, tpr, thresholds = roc_curve(y_true, y_prob)
    j_scores = tpr - fpr
    # Ignore infinite threshold if present
    finite_mask = np.isfinite(thresholds)
    if not np.any(finite_mask):
        return 0.5
    best_idx = int(np.argmax(j_scores[finite_mask]))
    best_thresh = float(thresholds[finite_mask][best_idx])
    return round(best_thresh, 6)


def compute_binary_metrics(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    threshold: float,
) -> Dict[str, Any]:
    """Compute comprehensive binary metrics + confusion matrix + downsampled ROC points.

    Never invents AUROC/AUPRC when only a single class is present; returns `None` instead.
    """
    y_pred = (y_prob >= threshold).astype(np.int64)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    sensitivity = float(tp / (tp + fn)) if (tp + fn) > 0 else None
    specificity = float(tn / (tn + fp)) if (tn + fp) > 0 else None
    has_both_classes = len(np.unique(y_true)) > 1

    auroc: float | None = float(roc_auc_score(y_true, y_prob)) if has_both_classes else None
    auprc: float | None = float(average_precision_score(y_true, y_prob)) if has_both_classes else None

    roc_points: List[Dict[str, Any]] = []
    if has_both_classes:
        fpr, tpr, roc_thresholds = roc_curve(y_true, y_prob)
        # Keep ROC curve JSON compact & plottable (at most ~200 points)
        step = max(1, len(fpr) // 200)
        roc_points = [
            {
                "fpr": round(float(fpr[i]), 5),
                "tpr": round(float(tpr[i]), 5),
                "threshold": round(float(roc_thresholds[i]), 5) if np.isfinite(roc_thresholds[i]) else None,
            }
            for i in range(0, len(fpr), step)
        ]
        if roc_points[-1]["fpr"] != 1.0 or roc_points[-1]["tpr"] != 1.0:
            roc_points.append({"fpr": 1.0, "tpr": 1.0, "threshold": None})

    notes: List[str] = []
    if not has_both_classes:
        notes.append("AUROC, AUPRC, and ROC curve are not computable because only one class is present.")
    if sensitivity is None:
        notes.append("Sensitivity is not computable (zero positive examples).")
    if specificity is None:
        notes.append("Specificity is not computable (zero negative examples).")

    return {
        "threshold": float(threshold),
        "auroc": round(auroc, 6) if auroc is not None else None,
        "auprc": round(auprc, 6) if auprc is not None else None,
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 6),
        "precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 6),
        "recall": round(float(recall_score(y_true, y_pred, zero_division=0)), 6),
        "f1": round(float(f1_score(y_true, y_pred, zero_division=0)), 6),
        "sensitivity": round(sensitivity, 6) if sensitivity is not None else None,
        "specificity": round(specificity, 6) if specificity is not None else None,
        "confusion_matrix": {
            "labels": ["NORMAL", "PNEUMONIA"],
            "matrix": [[int(tn), int(fp)], [int(fn), int(tp)]],
            "tn": int(tn),
            "fp": int(fp),
            "fn": int(fn),
            "tp": int(tp),
        },
        "support": {
            "total": int(len(y_true)),
            "normal": int(np.sum(y_true == 0)),
            "pneumonia": int(np.sum(y_true == 1)),
        },
        "metric_notes": notes,
        "roc_curve": roc_points,
    }


def save_evaluation_artifacts(
    out_dir: Path,
    *,
    val_metrics: Dict[str, Any],
    test_metrics: Dict[str, Any],
    metadata: Dict[str, Any],
) -> None:
    """Write `metrics.json`, `confusion_matrix.json`, and `roc_curve.json`."""
    out_dir.mkdir(parents=True, exist_ok=True)
    # Strip large roc_curve array from main metrics summary
    val_summary = {k: v for k, v in val_metrics.items() if k != "roc_curve"}
    test_summary = {k: v for k, v in test_metrics.items() if k != "roc_curve"}

    metrics_payload = {
        **metadata,
        "validation_metrics": val_summary,
        "test_metrics": test_summary,
    }
    (out_dir / "metrics.json").write_text(
        json.dumps(metrics_payload, indent=2), encoding="utf-8"
    )
    (out_dir / "confusion_matrix.json").write_text(
        json.dumps(
            {
                "threshold_source": "validation_youden_j",
                "threshold": test_metrics["threshold"],
                "validation": val_metrics["confusion_matrix"],
                "test": test_metrics["confusion_matrix"],
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    (out_dir / "roc_curve.json").write_text(
        json.dumps(
            {
                "validation_auroc": val_metrics["auroc"],
                "validation_points": val_metrics["roc_curve"],
                "test_auroc": test_metrics["auroc"],
                "test_points": test_metrics["roc_curve"],
            },
            indent=2,
        ),
        encoding="utf-8",
    )
