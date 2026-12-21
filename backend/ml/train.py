"""Reproducible two-stage DenseNet-121 training script (Phase DL-2).

Hardware target:
    Mac M1 host (Apple Silicon MPS with graceful CPU fallback), batch size 16,
    `num_workers=0` to keep 8 GB RAM safe.

Workflow:
    1. Load `manifest.json` (`train` and `val` only during training).
    2. Build ImageNet-pretrained DenseNet-121 with binary output logit.
    3. Stage 1 (`head`): freeze backbone, train classifier head with AdamW.
    4. Stage 2 (`finetune`): unfreeze `denseblock4` + `norm5` + classifier,
       cosine LR decay, early stopping on **validation AUROC**.
    5. Reload `best_model.pt`, choose threshold on **validation** (Youden's J),
       and run final evaluation on the untouched official **test** split ONCE.
    6. Save `best_model.pt`, `training_history.json`, `model_config.json`,
       `metrics.json`, `confusion_matrix.json`, and `roc_curve.json`.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import roc_auc_score
from torch.utils.data import DataLoader

from backend.ml.dataset import (
    IMAGE_SIZE,
    IMAGENET_MEAN,
    IMAGENET_STD,
    ChestXRayManifestDataset,
    build_eval_transform,
    build_train_transform,
    compute_pos_weight,
    load_manifest_splits,
)
from backend.ml.evaluate import (
    compute_binary_metrics,
    predict_split,
    save_evaluation_artifacts,
    select_threshold_youden,
)
from backend.ml.model import (
    build_densenet121,
    load_checkpoint,
    save_checkpoint,
    set_trainable_stage,
)
from backend.ml.prepare_data import DEFAULT_OUT_DIR

DEFAULT_MANIFEST = DEFAULT_OUT_DIR / "manifest.json"


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.backends.mps.is_available():
        torch.mps.manual_seed(seed)


def select_device(requested: str = "auto") -> Tuple[torch.device, str | None]:
    """Select MPS when available and stable, otherwise fall back cleanly to CPU."""
    req = requested.lower().strip()
    if req == "cpu":
        return torch.device("cpu"), None
    if req in ("auto", "mps"):
        if torch.backends.mps.is_available():
            try:
                # Tiny sanity tensor op to verify MPS runtime before training
                _ = (torch.ones(2, 2, device="mps") * 2.0).cpu()
                return torch.device("mps"), None
            except Exception as exc:
                return torch.device("cpu"), f"MPS check failed ({type(exc).__name__}: {exc}); fell back to CPU."
        return torch.device("cpu"), "MPS unavailable; using CPU."
    return torch.device("cpu"), f"Unknown device '{requested}'; using CPU."


def _run_epoch_train(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
) -> Dict[str, float]:
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0
    for images, labels, _paths in loader:
        images = images.to(device)
        targets = labels.float().to(device)

        optimizer.zero_grad(set_to_none=True)
        logits = model(images).squeeze(-1)
        loss = criterion(logits, targets)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=2.0)
        optimizer.step()

        bs = int(targets.size(0))
        running_loss += float(loss.item()) * bs
        probs = torch.sigmoid(logits)
        preds = (probs >= 0.5).float()
        correct += int((preds == targets).sum().item())
        total += bs

    return {
        "loss": round(running_loss / max(total, 1), 6),
        "acc_at_0_5": round(correct / max(total, 1), 6),
    }


def _run_epoch_val(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
) -> Dict[str, float]:
    model.eval()
    running_loss = 0.0
    all_probs: List[float] = []
    all_labels: List[int] = []
    total = 0
    with torch.no_grad():
        for images, labels, _paths in loader:
            images = images.to(device)
            targets = labels.float().to(device)
            logits = model(images).squeeze(-1)
            loss = criterion(logits, targets)
            bs = int(targets.size(0))
            running_loss += float(loss.item()) * bs
            probs = torch.sigmoid(logits).detach().cpu().numpy().tolist()
            all_probs.extend(probs)
            all_labels.extend(labels.numpy().astype(np.int64).tolist())
            total += bs

    y_true = np.asarray(all_labels, dtype=np.int64)
    y_prob = np.asarray(all_probs, dtype=np.float64)
    auroc = float(roc_auc_score(y_true, y_prob)) if len(np.unique(y_true)) > 1 else 0.0
    acc = float(np.mean((y_prob >= 0.5).astype(np.int64) == y_true))
    return {
        "loss": round(running_loss / max(total, 1), 6),
        "acc_at_0_5": round(acc, 6),
        "auroc": round(auroc, 6),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Train DenseNet-121 on Kermany CXR (Phase DL-2).")
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--device", type=str, default="auto", choices=["auto", "mps", "cpu"])
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--head-epochs", type=int, default=3)
    parser.add_argument("--finetune-epochs", type=int, default=8)
    parser.add_argument("--head-lr", type=float, default=1e-3)
    parser.add_argument("--finetune-lr", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-2)
    parser.add_argument("--dropout", type=float, default=0.2)
    parser.add_argument("--patience", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--no-pretrained", action="store_true", help="Disable ImageNet weights (tests only).")
    args = parser.parse_args()

    t_start = time.time()
    seed_everything(args.seed)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    device, fallback_note = select_device(args.device)
    print(f"[INFO] Device: {device}" + (f" ({fallback_note})" if fallback_note else ""), flush=True)

    manifest_bytes = args.manifest.read_bytes()
    manifest_sha256 = hashlib.sha256(manifest_bytes).hexdigest()
    manifest_meta, splits = load_manifest_splits(args.manifest)

    train_ds = ChestXRayManifestDataset(splits["train"], transform=build_train_transform(IMAGE_SIZE))
    val_ds = ChestXRayManifestDataset(splits["val"], transform=build_eval_transform(IMAGE_SIZE))
    test_ds = ChestXRayManifestDataset(splits["test"], transform=build_eval_transform(IMAGE_SIZE))

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=args.num_workers)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers)
    test_loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers)

    pos_weight_val = compute_pos_weight(splits["train"])
    print(
        f"[INFO] Splits -> train={len(train_ds)}, val={len(val_ds)}, test={len(test_ds)} (held out); "
        f"pos_weight={pos_weight_val:.4f}",
        flush=True,
    )

    model = build_densenet121(pretrained=not args.no_pretrained, dropout=args.dropout).to(device)
    criterion = nn.BCEWithLogitsLoss(
        pos_weight=torch.tensor([pos_weight_val], dtype=torch.float32, device=device)
    )

    best_val_auroc = -1.0
    best_epoch = 0
    best_stage = ""
    best_ckpt_path = args.out_dir / "best_model.pt"
    best_ckpt_sha256 = ""
    history: List[Dict[str, Any]] = []
    epochs_no_improve = 0
    global_epoch = 0

    stage_plan = [
        ("head", args.head_epochs, args.head_lr),
        ("finetune", args.finetune_epochs, args.finetune_lr),
    ]

    for stage_name, n_epochs, lr in stage_plan:
        if n_epochs <= 0:
            continue
        param_counts = set_trainable_stage(model, stage_name)
        trainable = [p for p in model.parameters() if p.requires_grad]
        optimizer = torch.optim.AdamW(trainable, lr=lr, weight_decay=args.weight_decay)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=n_epochs)
        print(
            f"[STAGE] '{stage_name}' ({n_epochs} epochs, lr={lr}, "
            f"trainable={param_counts['trainable_params']:,}/{param_counts['total_params']:,})",
            flush=True,
        )

        # Reset early-stopping counter entering fine-tuning
        if stage_name == "finetune":
            epochs_no_improve = 0

        for stage_ep in range(1, n_epochs + 1):
            global_epoch += 1
            ep_t0 = time.time()
            current_lr = float(optimizer.param_groups[0]["lr"])
            train_res = _run_epoch_train(model, train_loader, criterion, optimizer, device)
            val_res = _run_epoch_val(model, val_loader, criterion, device)
            scheduler.step()
            ep_sec = round(time.time() - ep_t0, 2)

            improved = val_res["auroc"] > best_val_auroc
            if improved:
                best_val_auroc = val_res["auroc"]
                best_epoch = global_epoch
                best_stage = stage_name
                epochs_no_improve = 0
                best_ckpt_sha256 = save_checkpoint(
                    best_ckpt_path,
                    model,
                    epoch=global_epoch,
                    stage=stage_name,
                    val_auroc=best_val_auroc,
                    dropout=args.dropout,
                    extra={"manifest_sha256": manifest_sha256, "seed": args.seed},
                )
            else:
                epochs_no_improve += 1

            row = {
                "epoch": global_epoch,
                "stage": stage_name,
                "stage_epoch": stage_ep,
                "lr": current_lr,
                "train_loss": train_res["loss"],
                "train_acc_at_0_5": train_res["acc_at_0_5"],
                "val_loss": val_res["loss"],
                "val_acc_at_0_5": val_res["acc_at_0_5"],
                "val_auroc": val_res["auroc"],
                "duration_sec": ep_sec,
                "is_best": improved,
            }
            history.append(row)
            print(
                f"[EP {global_epoch:02d} | {stage_name:8s}] "
                f"train_loss={row['train_loss']:.4f} acc={row['train_acc_at_0_5']:.4f} | "
                f"val_loss={row['val_loss']:.4f} acc={row['val_acc_at_0_5']:.4f} auroc={row['val_auroc']:.4f} | "
                f"{ep_sec:.1f}s{' *BEST*' if improved else ''}",
                flush=True,
            )

            if stage_name == "finetune" and epochs_no_improve >= args.patience:
                print(f"[EARLY STOP] No val AUROC improvement for {args.patience} epochs.", flush=True)
                break

    # Save training history immediately
    (args.out_dir / "training_history.json").write_text(
        json.dumps(history, indent=2), encoding="utf-8"
    )

    # Reload best validation checkpoint and select threshold strictly on validation split
    print(f"[EVAL] Reloading best checkpoint from epoch {best_epoch} ({best_stage}, val_auroc={best_val_auroc:.4f})...", flush=True)
    best_model, ckpt_meta = load_checkpoint(best_ckpt_path, device=device)

    val_y, val_prob, _ = predict_split(best_model, val_loader, device)
    chosen_threshold = select_threshold_youden(val_y, val_prob)
    val_metrics = compute_binary_metrics(val_y, val_prob, chosen_threshold)

    # Single final evaluation on the untouched official held-out test set
    test_y, test_prob, _ = predict_split(best_model, test_loader, device)
    test_metrics = compute_binary_metrics(test_y, test_prob, chosen_threshold)

    total_sec = round(time.time() - t_start, 2)

    config_payload = {
        "architecture": "densenet121",
        "pretrained": not args.no_pretrained,
        "pretrained_weights": "ImageNet-1K (IMAGENET1K_V1)" if not args.no_pretrained else None,
        "classes": ["NORMAL", "PNEUMONIA"],
        "image_size": IMAGE_SIZE,
        "normalization": {"mean": list(IMAGENET_MEAN), "std": list(IMAGENET_STD)},
        "dropout": args.dropout,
        "pos_weight": round(pos_weight_val, 6),
        "hyperparameters": {
            "batch_size": args.batch_size,
            "num_workers": args.num_workers,
            "head_epochs": args.head_epochs,
            "finetune_epochs": args.finetune_epochs,
            "head_lr": args.head_lr,
            "finetune_lr": args.finetune_lr,
            "weight_decay": args.weight_decay,
            "patience": args.patience,
            "seed": args.seed,
            "optimizer": "AdamW",
            "scheduler": "CosineAnnealingLR",
        },
        "device_used": str(device),
        "device_fallback_note": fallback_note,
        "dataset": manifest_meta.get("dataset", {}),
        "manifest_sha256": manifest_sha256,
        "dataset_counts": manifest_meta.get("prepared_counts", {}),
        "class_distribution": manifest_meta.get("class_distribution", {}),
        "checkpoint": {
            "path": str(best_ckpt_path.relative_to(Path(__file__).resolve().parents[2])),
            "sha256": best_ckpt_sha256,
            "size_bytes": best_ckpt_path.stat().st_size,
            "best_epoch": best_epoch,
            "best_stage": best_stage,
            "best_val_auroc": best_val_auroc,
        },
        "selected_validation_threshold": chosen_threshold,
        "threshold_method": "Youden's J (TPR - FPR) on validation split only",
        "training_duration_sec": total_sec,
        "disclaimer": (
            "Educational pediatric chest X-ray classification experiment (Kermany et al., 2018). "
            "NOT clinically validated and NOT for medical diagnosis."
        ),
    }

    (args.out_dir / "model_config.json").write_text(
        json.dumps(config_payload, indent=2), encoding="utf-8"
    )
    save_evaluation_artifacts(
        args.out_dir,
        val_metrics=val_metrics,
        test_metrics=test_metrics,
        metadata={
            "architecture": "densenet121",
            "manifest_sha256": manifest_sha256,
            "checkpoint_sha256": best_ckpt_sha256,
            "device_used": str(device),
            "best_epoch": best_epoch,
            "best_stage": best_stage,
            "selected_validation_threshold": chosen_threshold,
            "training_duration_sec": total_sec,
            "disclaimer": config_payload["disclaimer"],
        },
    )

    print(
        f"[DONE] Total {total_sec:.1f}s | Best Epoch {best_epoch} ({best_stage}) | "
        f"Val AUROC={val_metrics['auroc']:.4f} | "
        f"Test AUROC={test_metrics['auroc']:.4f} AUPRC={test_metrics['auprc']:.4f} "
        f"Acc={test_metrics['accuracy']:.4f} F1={test_metrics['f1']:.4f} "
        f"Sens={test_metrics['sensitivity']:.4f} Spec={test_metrics['specificity']:.4f} "
        f"(thresh={chosen_threshold:.4f})",
        flush=True,
    )


if __name__ == "__main__":
    main()
