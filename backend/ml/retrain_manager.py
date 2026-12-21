"""Asynchronous live DenseNet-121 retraining job manager.

Reuses the existing Phase DL-2 modules directly — zero duplicated training logic:
- `build_densenet121`, `set_trainable_stage`, `save_checkpoint`, `load_checkpoint`
- `ChestXRayManifestDataset`, `build_train_transform`, `build_eval_transform`
- `select_device`, `seed_everything`, `_run_epoch_train`
- `predict_split`, `select_threshold_youden`, `compute_binary_metrics`

Safety guarantees:
- Runs in a background thread outside the FastAPI HTTP request lifecycle.
- Allows at most ONE active training job at a time (raises `TrainingConflictError`).
- Saves every newly trained checkpoint under `<artifacts_dir>/versions/<version_id>/`.
- NEVER modifies `<artifacts_dir>/best_model.pt` or `active_checkpoint.json`; activation
  is strictly an explicit user action after validation succeeds.
- Emits genuine per-epoch metrics only — zero simulated progress or fabricated numbers.
"""

from __future__ import annotations

import copy
import hashlib
import json
import logging
import os
import threading
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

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
)
from backend.ml.evaluate import (
    compute_binary_metrics,
    predict_split,
    select_threshold_youden,
)
from backend.ml.model import (
    build_densenet121,
    load_checkpoint,
    save_checkpoint,
    set_trainable_stage,
)
from backend.ml.prepare_data import DEFAULT_OUT_DIR, PROJECT_ROOT
from backend.ml.retrain_dataset import DEFAULT_UPLOAD_ROOT, load_uploaded_dataset_manifest
from backend.ml.train import _run_epoch_train, seed_everything, select_device

logger = logging.getLogger("luminarad.ml.retrain")

ACTIVE_STATUSES = {"queued", "running", "evaluating"}


class TrainingConflictError(RuntimeError):
    """Raised when attempting to start a second concurrent training job."""


class TrainingJobNotFoundError(KeyError):
    """Raised when a requested job ID does not exist."""


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _safe_pos_weight(train_records: List[Dict[str, Any]]) -> Tuple[float, Optional[str]]:
    pos = sum(1 for r in train_records if int(r["label"]) == 1)
    neg = sum(1 for r in train_records if int(r["label"]) == 0)
    if pos == 0 or neg == 0:
        return 1.0, f"Class imbalance warning: train split has NORMAL={neg}, PNEUMONIA={pos}; using pos_weight=1.0."
    return float(neg) / float(pos), None


def _run_epoch_val_safe(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
) -> Dict[str, Any]:
    """Validation pass that never invents AUROC when only a single class exists."""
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
    auroc: Optional[float] = (
        round(float(roc_auc_score(y_true, y_prob)), 6)
        if len(np.unique(y_true)) > 1
        else None
    )
    acc = float(np.mean((y_prob >= 0.5).astype(np.int64) == y_true)) if total > 0 else 0.0
    return {
        "loss": round(running_loss / max(total, 1), 6),
        "acc_at_0_5": round(acc, 6),
        "auroc": auroc,
    }


def _load_original_test_records(artifacts_dir: Path) -> Tuple[List[Dict[str, Any]], Optional[str]]:
    """Load untouched official Kermany test split if its files exist locally."""
    manifest_path = artifacts_dir / "manifest.json"
    if not manifest_path.is_file():
        return [], "Original test manifest.json is not present locally."
    try:
        data = json.loads(manifest_path.read_text(encoding="utf-8"))
        test_recs = (data.get("splits") or {}).get("test") or []
        if not test_recs:
            return [], "Original manifest.json contains no test split."
        # Verify at least one and preferably all files exist under PROJECT_ROOT
        existing = [r for r in test_recs if (PROJECT_ROOT / r["path"]).is_file()]
        if len(existing) != len(test_recs):
            return (
                [],
                f"Original test images incomplete ({len(existing)}/{len(test_recs)} found on disk).",
            )
        return existing, None
    except Exception as exc:
        return [], f"Could not load original test manifest ({type(exc).__name__})."


class RetrainingJobManager:
    """Thread-safe manager for live background DenseNet-121 retraining jobs."""

    def __init__(
        self,
        *,
        artifacts_dir: Path = DEFAULT_OUT_DIR,
        upload_root: Path = DEFAULT_UPLOAD_ROOT,
    ) -> None:
        self.artifacts_dir = Path(artifacts_dir)
        self.versions_dir = self.artifacts_dir / "versions"
        self.upload_root = Path(upload_root)
        self.jobs_file = self.artifacts_dir / "retrain_jobs.json"
        self._lock = threading.RLock()
        self._jobs: Dict[str, Dict[str, Any]] = {}
        self._threads: Dict[str, threading.Thread] = {}
        self._active_job_id: Optional[str] = None
        self._load_jobs_from_disk()

    def _load_jobs_from_disk(self) -> None:
        if not self.jobs_file.is_file():
            return
        try:
            raw = json.loads(self.jobs_file.read_text(encoding="utf-8"))
            if isinstance(raw, dict):
                for jid, jdata in raw.items():
                    if isinstance(jdata, dict):
                        # Any job left mid-flight when process exited is honestly marked failed
                        if jdata.get("status") in ACTIVE_STATUSES:
                            jdata["status"] = "failed"
                            jdata["error_message"] = "Server restarted before training job completed."
                            jdata["finished_at"] = _utc_now_iso()
                        self._jobs[jid] = jdata
        except Exception as exc:
            logger.warning("Could not load retrain_jobs.json (%s).", type(exc).__name__)

    def _persist_jobs_locked(self) -> None:
        self.artifacts_dir.mkdir(parents=True, exist_ok=True)
        tmp = self.jobs_file.with_suffix(".json.tmp")
        # Keep the latest 50 jobs so JSON stays compact
        ordered = sorted(
            self._jobs.values(),
            key=lambda j: str(j.get("created_at") or ""),
            reverse=True,
        )[:50]
        payload = {j["job_id"]: j for j in ordered}
        tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        os.replace(tmp, self.jobs_file)

    def _plan_stages(self, total_epochs: int) -> List[Tuple[str, int]]:
        if total_epochs <= 1:
            return [("head", 1)]
        head_epochs = max(1, min(3, total_epochs // 3))
        finetune_epochs = total_epochs - head_epochs
        return [("head", head_epochs), ("finetune", finetune_epochs)]

    def start_job(
        self,
        *,
        dataset_id: str,
        epochs: int = 3,
        batch_size: int = 8,
        learning_rate: float = 1e-4,
        seed: int = 42,
        use_pretrained: bool = True,
        evaluate_on_original_test: bool = True,
        device_preference: str = "auto",
        dropout: float = 0.2,
    ) -> Dict[str, Any]:
        # Validate dataset exists BEFORE acquiring slot
        dataset_dir, manifest = load_uploaded_dataset_manifest(dataset_id, self.upload_root)
        splits = manifest.get("splits") or {}
        if not splits.get("train") or not splits.get("val"):
            raise ValueError(f"Dataset '{dataset_id}' manifest is missing train/val splits.")

        with self._lock:
            if self._active_job_id is not None:
                active = self._jobs.get(self._active_job_id)
                if active and active.get("status") in ACTIVE_STATUSES:
                    raise TrainingConflictError(
                        f"Training job '{self._active_job_id}' is already {active['status']}. "
                        "Wait for it to finish before starting another job."
                    )

            ts = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
            short_id = uuid.uuid4().hex[:6]
            job_id = f"job_{ts}_{short_id}"
            version_id = f"retrain_{ts}_{short_id}"

            stage_plan = self._plan_stages(int(epochs))
            head_ep = next((n for s, n in stage_plan if s == "head"), 0)
            ft_ep = next((n for s, n in stage_plan if s == "finetune"), 0)

            job: Dict[str, Any] = {
                "job_id": job_id,
                "version_id": version_id,
                "dataset_id": dataset_id,
                "dataset_name": manifest.get("dataset_name") or dataset_id,
                "status": "queued",
                "stage": "initializing",
                "current_epoch": 0,
                "total_epochs": int(epochs),
                "progress_percent": 0.0,
                "device_requested": device_preference,
                "device_used": None,
                "device_fallback_note": None,
                "hyperparameters": {
                    "epochs": int(epochs),
                    "head_epochs": head_ep,
                    "finetune_epochs": ft_ep,
                    "batch_size": int(batch_size),
                    "learning_rate": float(learning_rate),
                    "head_lr": float(min(max(learning_rate * 10.0, learning_rate), 1e-2)),
                    "finetune_lr": float(learning_rate),
                    "weight_decay": 1e-2,
                    "dropout": float(dropout),
                    "seed": int(seed),
                    "use_pretrained": bool(use_pretrained),
                    "evaluate_on_original_test": bool(evaluate_on_original_test),
                },
                "dataset_counts": manifest.get("prepared_counts", {}),
                "class_distribution": manifest.get("class_distribution", {}),
                "warnings": [],
                "epochs": [],
                "best_epoch": None,
                "best_stage": None,
                "best_val_metric": None,
                "selected_validation_threshold": None,
                "validation_metrics": None,
                "test_metrics": None,
                "test_evaluation_source": None,
                "test_evaluation_note": None,
                "checkpoint": None,
                "validation_passed": False,
                "elapsed_sec": 0.0,
                "created_at": _utc_now_iso(),
                "started_at": None,
                "finished_at": None,
                "error_message": None,
            }

            self._jobs[job_id] = job
            self._active_job_id = job_id
            self._persist_jobs_locked()

            worker = threading.Thread(
                target=self._run_job_thread,
                args=(job_id, dataset_dir, manifest, stage_plan),
                name=f"luminarad-train-{job_id}",
                daemon=True,
            )
            self._threads[job_id] = worker
            worker.start()
            return copy.deepcopy(job)

    def get_job(self, job_id: str) -> Dict[str, Any]:
        with self._lock:
            job = self._jobs.get(job_id)
            if job is None:
                raise TrainingJobNotFoundError(f"Training job '{job_id}' not found.")
            snapshot = copy.deepcopy(job)
            if snapshot["status"] in ACTIVE_STATUSES and snapshot.get("started_at"):
                try:
                    t0 = datetime.fromisoformat(snapshot["started_at"])
                    snapshot["elapsed_sec"] = round(
                        max(0.0, (datetime.now(timezone.utc) - t0).total_seconds()), 1
                    )
                except Exception:
                    pass
            return snapshot

    def list_jobs(self) -> Dict[str, Any]:
        with self._lock:
            ordered = sorted(
                self._jobs.values(),
                key=lambda j: str(j.get("created_at") or ""),
                reverse=True,
            )
            return {
                "active_job_id": self._active_job_id
                if self._active_job_id and self._jobs.get(self._active_job_id, {}).get("status") in ACTIVE_STATUSES
                else None,
                "jobs": [copy.deepcopy(j) for j in ordered],
            }

    def wait_for_job(self, job_id: str, timeout: float = 120.0) -> Dict[str, Any]:
        thread = self._threads.get(job_id)
        if thread is not None:
            thread.join(timeout=timeout)
        return self.get_job(job_id)

    def _update_job(self, job_id: str, **updates: Any) -> None:
        with self._lock:
            job = self._jobs.get(job_id)
            if job is None:
                return
            job.update(updates)
            self._persist_jobs_locked()

    def _append_epoch(self, job_id: str, row: Dict[str, Any], total_epochs: int) -> None:
        with self._lock:
            job = self._jobs.get(job_id)
            if job is None:
                return
            job["epochs"].append(row)
            job["current_epoch"] = int(row["epoch"])
            job["stage"] = str(row["stage"])
            job["progress_percent"] = round((row["epoch"] / max(total_epochs, 1)) * 90.0, 1)
            if row.get("is_best"):
                job["best_epoch"] = int(row["epoch"])
                job["best_stage"] = str(row["stage"])
                job["best_val_metric"] = row.get("val_auroc") if row.get("val_auroc") is not None else row.get("val_loss")
            if job.get("started_at"):
                try:
                    t0 = datetime.fromisoformat(job["started_at"])
                    job["elapsed_sec"] = round((datetime.now(timezone.utc) - t0).total_seconds(), 2)
                except Exception:
                    pass
            self._persist_jobs_locked()

    def _run_job_thread(
        self,
        job_id: str,
        dataset_dir: Path,
        manifest: Dict[str, Any],
        stage_plan: List[Tuple[str, int]],
    ) -> None:
        t_start = time.time()
        try:
            with self._lock:
                job_cfg = copy.deepcopy(self._jobs[job_id])
            hp = job_cfg["hyperparameters"]
            version_id = job_cfg["version_id"]
            version_dir = self.versions_dir / version_id
            version_dir.mkdir(parents=True, exist_ok=True)
            best_ckpt_path = version_dir / "best_model.pt"

            seed_everything(int(hp["seed"]))
            device, fallback_note = select_device(str(job_cfg["device_requested"]))
            warnings: List[str] = []
            if fallback_note:
                warnings.append(fallback_note)

            self._update_job(
                job_id,
                status="running",
                stage="loading_data",
                started_at=_utc_now_iso(),
                device_used=str(device),
                device_fallback_note=fallback_note,
                warnings=warnings,
            )

            splits = manifest["splits"]
            root_for_ds = dataset_dir if manifest.get("root_relative", False) else PROJECT_ROOT
            train_ds = ChestXRayManifestDataset(
                splits["train"], transform=build_train_transform(IMAGE_SIZE), root_dir=root_for_ds
            )
            val_ds = ChestXRayManifestDataset(
                splits["val"], transform=build_eval_transform(IMAGE_SIZE), root_dir=root_for_ds
            )
            # num_workers=0 keeps memory footprint safe on 8 GB Mac M1
            train_loader = DataLoader(train_ds, batch_size=int(hp["batch_size"]), shuffle=True, num_workers=0)
            val_loader = DataLoader(val_ds, batch_size=int(hp["batch_size"]), shuffle=False, num_workers=0)

            pos_weight_val, pw_warning = _safe_pos_weight(splits["train"])
            if pw_warning:
                warnings.append(pw_warning)
                self._update_job(job_id, warnings=warnings)

            model = build_densenet121(
                pretrained=bool(hp["use_pretrained"]),
                dropout=float(hp["dropout"]),
            ).to(device)
            criterion = nn.BCEWithLogitsLoss(
                pos_weight=torch.tensor([pos_weight_val], dtype=torch.float32, device=device)
            )

            manifest_sha256 = hashlib.sha256(
                json.dumps(manifest, sort_keys=True).encode("utf-8")
            ).hexdigest()

            total_epochs = int(hp["epochs"])
            global_epoch = 0
            best_score = float("-inf")
            best_val_auroc: Optional[float] = None
            best_epoch = 0
            best_stage = ""
            best_ckpt_sha256 = ""
            history: List[Dict[str, Any]] = []

            for stage_name, n_epochs in stage_plan:
                if n_epochs <= 0:
                    continue
                lr = float(hp["head_lr"] if stage_name == "head" else hp["finetune_lr"])
                set_trainable_stage(model, stage_name)
                trainable = [p for p in model.parameters() if p.requires_grad]
                optimizer = torch.optim.AdamW(
                    trainable, lr=lr, weight_decay=float(hp["weight_decay"])
                )
                scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=n_epochs)

                for stage_ep in range(1, n_epochs + 1):
                    global_epoch += 1
                    ep_t0 = time.time()
                    current_lr = float(optimizer.param_groups[0]["lr"])
                    self._update_job(job_id, stage=stage_name)

                    train_res = _run_epoch_train(model, train_loader, criterion, optimizer, device)
                    val_res = _run_epoch_val_safe(model, val_loader, criterion, device)
                    scheduler.step()
                    ep_sec = round(time.time() - ep_t0, 2)

                    # Rank by validation AUROC when computable; otherwise by negative validation loss
                    rank_score = (
                        float(val_res["auroc"])
                        if val_res["auroc"] is not None
                        else -float(val_res["loss"])
                    )
                    improved = rank_score > best_score or not best_ckpt_path.is_file()
                    if improved:
                        best_score = rank_score
                        best_epoch = global_epoch
                        best_stage = stage_name
                        best_val_auroc = val_res["auroc"]
                        best_ckpt_sha256 = save_checkpoint(
                            best_ckpt_path,
                            model,
                            epoch=global_epoch,
                            stage=stage_name,
                            val_auroc=float(val_res["auroc"]) if val_res["auroc"] is not None else 0.0,
                            dropout=float(hp["dropout"]),
                            extra={
                                "version_id": version_id,
                                "dataset_id": job_cfg["dataset_id"],
                                "manifest_sha256": manifest_sha256,
                                "seed": int(hp["seed"]),
                            },
                        )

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
                    self._append_epoch(job_id, row, total_epochs)

            # Save real training history
            (version_dir / "training_history.json").write_text(
                json.dumps(history, indent=2), encoding="utf-8"
            )

            # Evaluation phase on validation + optional untouched original test set
            self._update_job(job_id, status="evaluating", stage="evaluating", progress_percent=94.0)

            best_model, _ckpt_meta = load_checkpoint(best_ckpt_path, device=device)
            val_y, val_prob, _ = predict_split(best_model, val_loader, device)
            chosen_threshold = select_threshold_youden(val_y, val_prob)
            val_metrics = compute_binary_metrics(val_y, val_prob, chosen_threshold)

            test_metrics: Optional[Dict[str, Any]] = None
            test_source: Optional[str] = None
            test_note: Optional[str] = None

            if hp.get("evaluate_on_original_test", True):
                test_recs, note = _load_original_test_records(self.artifacts_dir)
                if test_recs:
                    test_ds = ChestXRayManifestDataset(
                        test_recs, transform=build_eval_transform(IMAGE_SIZE), root_dir=PROJECT_ROOT
                    )
                    test_loader = DataLoader(test_ds, batch_size=int(hp["batch_size"]), shuffle=False, num_workers=0)
                    test_y, test_prob, _ = predict_split(best_model, test_loader, device)
                    test_metrics = compute_binary_metrics(test_y, test_prob, chosen_threshold)
                    test_source = "original_kermany_test"
                else:
                    test_note = note or "Held-out original test set unavailable."
            else:
                test_note = "Original held-out test evaluation was disabled for this run."

            total_sec = round(time.time() - t_start, 2)
            created_at = _utc_now_iso()
            disclaimer = (
                "Retrained educational pediatric chest X-ray classifier (NORMAL vs PNEUMONIA). "
                "NOT clinically validated and NOT for medical diagnosis."
            )

            # Validate checkpoint reloads on CPU (inference device) before marking passed
            validation_passed = False
            try:
                _check_model, _check_meta = load_checkpoint(best_ckpt_path, device="cpu")
                del _check_model
                validation_passed = True
            except Exception as exc:
                warnings.append(f"CPU reload check failed: {type(exc).__name__}: {exc}")

            rel_ckpt_path = (
                str(best_ckpt_path.relative_to(PROJECT_ROOT))
                if best_ckpt_path.is_relative_to(PROJECT_ROOT)
                else str(best_ckpt_path)
            )
            config_payload = {
                "version_id": version_id,
                "job_id": job_id,
                "created_at": created_at,
                "architecture": "densenet121",
                "pretrained": bool(hp["use_pretrained"]),
                "pretrained_weights": "ImageNet-1K (IMAGENET1K_V1)" if hp["use_pretrained"] else None,
                "classes": ["NORMAL", "PNEUMONIA"],
                "image_size": IMAGE_SIZE,
                "normalization": {"mean": list(IMAGENET_MEAN), "std": list(IMAGENET_STD)},
                "dropout": float(hp["dropout"]),
                "pos_weight": round(pos_weight_val, 6),
                "hyperparameters": hp,
                "device_used": str(device),
                "device_fallback_note": fallback_note,
                "dataset_id": job_cfg["dataset_id"],
                "dataset_name": job_cfg["dataset_name"],
                "dataset": {
                    "name": job_cfg["dataset_name"],
                    "license": "User-provided educational dataset",
                },
                "manifest_sha256": manifest_sha256,
                "dataset_counts": manifest.get("prepared_counts", {}),
                "class_distribution": manifest.get("class_distribution", {}),
                "checkpoint": {
                    "path": rel_ckpt_path,
                    "sha256": best_ckpt_sha256,
                    "size_bytes": best_ckpt_path.stat().st_size,
                    "best_epoch": best_epoch,
                    "best_stage": best_stage,
                    "best_val_auroc": best_val_auroc,
                },
                "validation_passed": validation_passed,
                "selected_validation_threshold": chosen_threshold,
                "threshold_method": (
                    "Youden's J (TPR - FPR) on validation split only"
                    if len(np.unique(val_y)) > 1
                    else "Default 0.50 (single class in validation split)"
                ),
                "training_duration_sec": total_sec,
                "disclaimer": disclaimer,
            }
            (version_dir / "model_config.json").write_text(
                json.dumps(config_payload, indent=2), encoding="utf-8"
            )
            (version_dir / "dataset_report.json").write_text(
                json.dumps(
                    {
                        "dataset": {"name": job_cfg["dataset_name"], "license": "User-provided educational dataset"},
                        "seed": int(hp["seed"]),
                        "prepared_counts": manifest.get("prepared_counts", {}),
                        "class_distribution": manifest.get("class_distribution", {}),
                        "integrity_and_deduplication": manifest.get("integrity", {}),
                    },
                    indent=2,
                ),
                encoding="utf-8",
            )

            val_summary = {k: v for k, v in val_metrics.items() if k != "roc_curve"}
            test_summary = (
                {k: v for k, v in test_metrics.items() if k != "roc_curve"}
                if test_metrics is not None
                else None
            )
            metrics_payload = {
                "version_id": version_id,
                "architecture": "densenet121",
                "manifest_sha256": manifest_sha256,
                "checkpoint_sha256": best_ckpt_sha256,
                "device_used": str(device),
                "best_epoch": best_epoch,
                "best_stage": best_stage,
                "selected_validation_threshold": chosen_threshold,
                "training_duration_sec": total_sec,
                "test_evaluation_source": test_source,
                "test_evaluation_note": test_note,
                "disclaimer": disclaimer,
                "validation_metrics": val_summary,
                "test_metrics": test_summary,
            }
            (version_dir / "metrics.json").write_text(
                json.dumps(metrics_payload, indent=2), encoding="utf-8"
            )
            (version_dir / "confusion_matrix.json").write_text(
                json.dumps(
                    {
                        "threshold_source": "validation_youden_j",
                        "threshold": chosen_threshold,
                        "validation": val_metrics["confusion_matrix"],
                        "test": test_metrics["confusion_matrix"] if test_metrics else None,
                    },
                    indent=2,
                ),
                encoding="utf-8",
            )
            (version_dir / "roc_curve.json").write_text(
                json.dumps(
                    {
                        "validation_auroc": val_metrics["auroc"],
                        "validation_points": val_metrics["roc_curve"],
                        "test_auroc": test_metrics["auroc"] if test_metrics else None,
                        "test_points": test_metrics["roc_curve"] if test_metrics else [],
                    },
                    indent=2,
                ),
                encoding="utf-8",
            )

            self._update_job(
                job_id,
                status="completed",
                stage="completed",
                progress_percent=100.0,
                selected_validation_threshold=chosen_threshold,
                validation_metrics=val_summary,
                test_metrics=test_summary,
                test_evaluation_source=test_source,
                test_evaluation_note=test_note,
                checkpoint=config_payload["checkpoint"],
                validation_passed=validation_passed,
                elapsed_sec=total_sec,
                warnings=warnings,
                finished_at=_utc_now_iso(),
            )
            logger.info(
                "Retraining job '%s' completed in %.1fs -> staged checkpoint '%s' (not yet activated).",
                job_id,
                total_sec,
                version_id,
            )

        except Exception as exc:
            total_sec = round(time.time() - t_start, 2)
            logger.exception("Retraining job '%s' failed: %s", job_id, exc)
            # Clean up partial version directory if training failed
            try:
                version_id = self._jobs.get(job_id, {}).get("version_id")
                if version_id:
                    vdir = self.versions_dir / version_id
                    if vdir.is_dir() and not (vdir / "metrics.json").is_file():
                        import shutil
                        shutil.rmtree(vdir, ignore_errors=True)
            except Exception:
                pass
            self._update_job(
                job_id,
                status="failed",
                stage="failed",
                error_message=f"{type(exc).__name__}: {exc}",
                elapsed_sec=total_sec,
                finished_at=_utc_now_iso(),
            )
        finally:
            with self._lock:
                if self._active_job_id == job_id:
                    self._active_job_id = None
            # Free MPS cache gently on Apple Silicon 8 GB RAM
            try:
                if torch.backends.mps.is_available():
                    torch.mps.empty_cache()
            except Exception:
                pass
