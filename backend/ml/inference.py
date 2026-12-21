"""Lazy-loaded DenseNet-121 inference and qualitative Grad-CAM attention (Phase DL-3).

IMPORTANT MEDICAL HONESTY:
- Predicts ONLY binary `NORMAL` vs `PNEUMONIA` on pediatric-trained weights (Kermany 2018).
- Does NOT output anatomical locations, bounding boxes, measurements, or diagnoses.
- Grad-CAM is strictly a **qualitative model attention heatmap**, NOT verified localization.
- Never fabricates outputs when weights are unavailable; returns honest `model_unavailable`.
"""

from __future__ import annotations

import base64
import io
import json
import logging
import os
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from backend.ml.dataset import IMAGE_SIZE, build_eval_transform
from backend.ml.model import load_checkpoint
from backend.ml.prepare_data import DEFAULT_OUT_DIR

logger = logging.getLogger("luminarad.ml.inference")

BASELINE_VERSION_ID = "baseline-dl2"

GRADCAM_DISCLAIMER = (
    "Qualitative model attention (Grad-CAM) — NOT verified abnormality localization, "
    "bounding-box detection, or segmentation."
)
MODEL_DISCLAIMER = (
    "Binary NORMAL/PNEUMONIA classifier trained on pediatric chest X-rays (Kermany et al., 2018). "
    "Does NOT identify specific anatomical locations, measurements, or adult pathologies. "
    "Requires clinician confirmation and review."
)


def _apply_jet_like_colormap(cam_01: np.ndarray) -> np.ndarray:
    """Map a `[0, 1]` 2D heatmap to RGBA uint8 without adding matplotlib/cv2 deps."""
    v = np.clip(cam_01, 0.0, 1.0)
    r = np.clip(1.5 - np.abs(4.0 * v - 3.0), 0.0, 1.0)
    g = np.clip(1.5 - np.abs(4.0 * v - 2.0), 0.0, 1.0)
    b = np.clip(1.5 - np.abs(4.0 * v - 1.0), 0.0, 1.0)
    alpha = np.clip(v * 0.65, 0.0, 0.65)  # Transparent background where attention is low
    rgba = np.stack([r * 255.0, g * 255.0, b * 255.0, alpha * 255.0], axis=-1)
    return rgba.astype(np.uint8)


class ChestXRayInferenceService:
    """Thread-safe lazy loader for versioned DenseNet-121 checkpoints + Grad-CAM.

    - The original Phase DL-2 checkpoint at `<artifacts_dir>/best_model.pt` is
      always preserved untouched as `baseline-dl2`.
    - Newly retrained models live under `<artifacts_dir>/versions/<version_id>/`.
    - `active_checkpoint.json` tracks the currently activated version and the
      previous version for instant, safe rollback.
    """

    def __init__(
        self,
        *,
        artifacts_dir: Path = DEFAULT_OUT_DIR,
        device: str = "cpu",
    ) -> None:
        self.artifacts_dir = Path(artifacts_dir)
        self.versions_dir = self.artifacts_dir / "versions"
        self.pointer_path = self.artifacts_dir / "active_checkpoint.json"
        self.device = torch.device(device)
        self._lock = threading.Lock()
        self._model: Optional[torch.nn.Module] = None
        self._meta: Optional[Dict[str, Any]] = None
        self._config: Optional[Dict[str, Any]] = None
        self._loaded_version_id: Optional[str] = None
        self._load_error: Optional[str] = None
        self._transform = build_eval_transform(IMAGE_SIZE)

    @property
    def checkpoint_path(self) -> Path:
        """Dynamic path to the currently active checkpoint file."""
        active_id, _prev_id = self._read_pointer()
        return self.resolve_version_dir(active_id) / "best_model.pt"

    @property
    def config_path(self) -> Path:
        """Dynamic path to the currently active model_config.json."""
        active_id, _prev_id = self._read_pointer()
        return self.resolve_version_dir(active_id) / "model_config.json"

    def resolve_version_dir(self, version_id: str) -> Path:
        if version_id == BASELINE_VERSION_ID:
            return self.artifacts_dir
        safe_id = Path(version_id).name
        if safe_id != version_id or ".." in version_id or not safe_id:
            raise ValueError(f"Invalid checkpoint version id: '{version_id}'.")
        return self.versions_dir / safe_id

    def _read_pointer(self) -> Tuple[str, Optional[str]]:
        if not self.pointer_path.is_file():
            return BASELINE_VERSION_ID, None
        try:
            data = json.loads(self.pointer_path.read_text(encoding="utf-8"))
            active_id = str(data.get("active_version_id") or BASELINE_VERSION_ID)
            prev_id = data.get("previous_version_id")
            # Ensure target checkpoint actually exists; otherwise safely fall back to baseline
            target_ckpt = self.resolve_version_dir(active_id) / "best_model.pt"
            if not target_ckpt.is_file():
                logger.warning(
                    "Active checkpoint '%s' missing; safely falling back to '%s'.",
                    active_id,
                    BASELINE_VERSION_ID,
                )
                return BASELINE_VERSION_ID, None
            return active_id, (str(prev_id) if prev_id else None)
        except Exception as exc:
            logger.warning("Could not read active_checkpoint.json (%s); using baseline.", type(exc).__name__)
            return BASELINE_VERSION_ID, None

    def _write_pointer_atomic(self, active_version_id: str, previous_version_id: Optional[str]) -> Dict[str, Any]:
        self.artifacts_dir.mkdir(parents=True, exist_ok=True)
        payload = {
            "active_version_id": active_version_id,
            "previous_version_id": previous_version_id,
            "updated_at": datetime.now(timezone.utc).isoformat(),
        }
        tmp_path = self.pointer_path.with_suffix(".json.tmp")
        tmp_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        os.replace(tmp_path, self.pointer_path)
        return payload

    def get_active_artifacts_dir(self) -> Path:
        active_id, _ = self._read_pointer()
        return self.resolve_version_dir(active_id)

    def _read_json_safe(self, path: Path) -> Dict[str, Any]:
        if not path.is_file():
            return {}
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            return data if isinstance(data, dict) else {}
        except Exception as exc:
            logger.warning("Could not parse %s (%s).", path.name, type(exc).__name__)
            return {}

    def _read_config(self) -> Dict[str, Any]:
        active_id, _ = self._read_pointer()
        if self._config is None or self._loaded_version_id != active_id:
            return self._read_json_safe(self.resolve_version_dir(active_id) / "model_config.json")
        return self._config or {}

    def list_checkpoints(self) -> Dict[str, Any]:
        """List baseline-dl2 plus all versioned retrained checkpoints."""
        active_id, prev_id = self._read_pointer()
        versions: List[Dict[str, Any]] = []

        def _describe(version_id: str, vdir: Path, is_baseline: bool) -> Optional[Dict[str, Any]]:
            ckpt = vdir / "best_model.pt"
            if not ckpt.is_file():
                return None
            cfg = self._read_json_safe(vdir / "model_config.json")
            metrics = self._read_json_safe(vdir / "metrics.json")
            ckpt_info = cfg.get("checkpoint") or {}
            return {
                "version_id": version_id,
                "is_baseline": is_baseline,
                "is_active": version_id == active_id,
                "is_previous": version_id == prev_id,
                "checkpoint_size_bytes": ckpt.stat().st_size,
                "checkpoint_sha256": ckpt_info.get("sha256"),
                "architecture": cfg.get("architecture", "densenet121"),
                "best_epoch": ckpt_info.get("best_epoch"),
                "best_stage": ckpt_info.get("best_stage"),
                "best_val_auroc": ckpt_info.get("best_val_auroc"),
                "selected_validation_threshold": cfg.get("selected_validation_threshold", 0.5),
                "device_used": cfg.get("device_used"),
                "training_duration_sec": cfg.get("training_duration_sec"),
                "dataset_name": (cfg.get("dataset") or {}).get("name") or cfg.get("dataset_name"),
                "dataset_id": cfg.get("dataset_id"),
                "created_at": cfg.get("created_at"),
                "validation_passed": bool(cfg.get("validation_passed", True)),
                "validation_metrics": metrics.get("validation_metrics"),
                "test_metrics": metrics.get("test_metrics"),
                "test_evaluation_source": metrics.get("test_evaluation_source"),
            }

        base_entry = _describe(BASELINE_VERSION_ID, self.artifacts_dir, is_baseline=True)
        if base_entry is not None:
            versions.append(base_entry)

        if self.versions_dir.is_dir():
            retrained: List[Dict[str, Any]] = []
            for sub in sorted(self.versions_dir.iterdir(), reverse=True):
                if not sub.is_dir():
                    continue
                entry = _describe(sub.name, sub, is_baseline=False)
                if entry is not None:
                    retrained.append(entry)
            retrained.sort(key=lambda item: str(item.get("created_at") or item["version_id"]), reverse=True)
            versions.extend(retrained)

        can_rollback = bool(
            prev_id and prev_id != active_id and (self.resolve_version_dir(prev_id) / "best_model.pt").is_file()
        )
        return {
            "active_version_id": active_id,
            "previous_version_id": prev_id,
            "can_rollback": can_rollback,
            "versions": versions,
        }

    def activate_checkpoint(self, version_id: str) -> Dict[str, Any]:
        """Validate target checkpoint loads cleanly, then atomically swap it into live inference."""
        vdir = self.resolve_version_dir(version_id)
        ckpt_path = vdir / "best_model.pt"
        if not ckpt_path.is_file():
            raise FileNotFoundError(f"Checkpoint version '{version_id}' not found.")

        # Validate checkpoint BEFORE modifying active pointer or in-memory model
        try:
            new_model, new_meta = load_checkpoint(ckpt_path, device=self.device)
        except Exception as exc:
            raise ValueError(
                f"Checkpoint '{version_id}' failed integrity load validation ({type(exc).__name__}: {exc}). "
                f"Active model was NOT changed."
            ) from exc

        new_cfg = self._read_json_safe(vdir / "model_config.json")
        with self._lock:
            current_active, _prev = self._read_pointer()
            new_prev = current_active if current_active != version_id else _prev
            self._write_pointer_atomic(version_id, new_prev)
            self._model = new_model
            self._meta = new_meta
            self._config = new_cfg
            self._loaded_version_id = version_id
            self._load_error = None
            logger.info(
                "Activated DenseNet-121 checkpoint '%s' (previous='%s', epoch=%s).",
                version_id,
                new_prev,
                new_meta.get("epoch"),
            )
        return self.status()

    def rollback_checkpoint(self) -> Dict[str, Any]:
        """Roll back active inference checkpoint to previous version (or baseline-dl2)."""
        active_id, prev_id = self._read_pointer()
        target_id = prev_id if prev_id and prev_id != active_id else None
        if target_id is None:
            raise ValueError("No previous checkpoint is available to roll back to.")
        return self.activate_checkpoint(target_id)

    def status(self) -> Dict[str, Any]:
        """Return honest live availability status without forcing model load."""
        active_id, prev_id = self._read_pointer()
        vdir = self.resolve_version_dir(active_id)
        ckpt_path = vdir / "best_model.pt"
        ckpt_exists = ckpt_path.is_file()
        cfg = self._read_json_safe(vdir / "model_config.json") if ckpt_exists else {}
        ckpt_info = cfg.get("checkpoint", {}) if cfg else {}
        versions_count = 1 if (self.artifacts_dir / "best_model.pt").is_file() else 0
        if self.versions_dir.is_dir():
            versions_count += sum(
                1 for sub in self.versions_dir.iterdir() if sub.is_dir() and (sub / "best_model.pt").is_file()
            )
        can_rollback = bool(
            prev_id and prev_id != active_id and (self.resolve_version_dir(prev_id) / "best_model.pt").is_file()
        )
        return {
            "inference_source": "trained_densenet121" if ckpt_exists else "model_unavailable",
            "available": ckpt_exists and self._load_error is None,
            "loaded_in_memory": self._model is not None and self._loaded_version_id == active_id,
            "active_version_id": active_id,
            "previous_version_id": prev_id,
            "can_rollback": can_rollback,
            "versions_count": versions_count,
            "architecture": cfg.get("architecture", "densenet121") if ckpt_exists else None,
            "classes": cfg.get("classes", ["NORMAL", "PNEUMONIA"]) if ckpt_exists else [],
            "checkpoint_present": ckpt_exists,
            "checkpoint_size_bytes": ckpt_path.stat().st_size if ckpt_exists else 0,
            "checkpoint_sha256": ckpt_info.get("sha256"),
            "best_epoch": ckpt_info.get("best_epoch"),
            "selected_validation_threshold": cfg.get("selected_validation_threshold", 0.5),
            "device": str(self.device),
            "load_error": self._load_error,
            "disclaimer": MODEL_DISCLAIMER,
        }

    def _ensure_loaded(self) -> Optional[torch.nn.Module]:
        with self._lock:
            active_id, _ = self._read_pointer()
            if self._model is not None and self._loaded_version_id == active_id:
                return self._model
            vdir = self.resolve_version_dir(active_id)
            ckpt_path = vdir / "best_model.pt"
            if not ckpt_path.is_file():
                self._load_error = f"Checkpoint not found at '{ckpt_path.name}'."
                return None
            try:
                model, meta = load_checkpoint(ckpt_path, device=self.device)
                self._model = model
                self._meta = meta
                self._config = self._read_json_safe(vdir / "model_config.json")
                self._loaded_version_id = active_id
                self._load_error = None
                logger.info(
                    "Loaded DenseNet-121 checkpoint '%s' (epoch=%s, device=%s).",
                    active_id,
                    meta.get("epoch"),
                    self.device,
                )
                return self._model
            except Exception as exc:
                self._load_error = f"{type(exc).__name__}: {exc}"
                logger.warning("Failed to load DenseNet-121 checkpoint '%s' (%s).", active_id, type(exc).__name__)
                self._model = None
                self._loaded_version_id = None
                return None

    def _generate_gradcam_overlay(
        self,
        model: torch.nn.Module,
        input_tensor: torch.Tensor,
        original_pil: Image.Image,
    ) -> Dict[str, Any]:
        """Compute genuine Grad-CAM from `features.norm5` for the PNEUMONIA logit."""
        target_layer = getattr(getattr(model, "features", None), "norm5", None)
        if target_layer is None:
            return {"available": False, "reason": "Target layer features.norm5 unavailable."}

        activations: list[torch.Tensor] = []
        gradients: list[torch.Tensor] = []

        def fwd_hook(_mod: Any, _inp: Any, out: torch.Tensor) -> None:
            activations.append(out.detach())
            # Register tensor-level backward hook to avoid DenseNet inplace-ReLU view conflict
            out.register_hook(lambda grad: gradients.append(grad.detach()))

        h_fwd = target_layer.register_forward_hook(fwd_hook)
        try:
            model.zero_grad(set_to_none=True)
            tensor = input_tensor.clone().detach().requires_grad_(True)
            logit = model(tensor).squeeze()
            logit.backward()

            if not activations or not gradients:
                return {"available": False, "reason": "Grad-CAM hooks captured no tensors."}

            act = activations[0][0]   # (C, H, W)
            grad = gradients[0][0]    # (C, H, W)
            weights = grad.mean(dim=(1, 2), keepdim=True)  # (C, 1, 1)
            cam = (weights * act).sum(dim=0)               # (H, W)
            cam = F.relu(cam)
            max_val = float(cam.max().item())
            if max_val > 1e-8:
                cam = cam / max_val
            else:
                cam = torch.zeros_like(cam)

            cam_np = cam.cpu().numpy()
            # Upsample to original image size for visual overlay
            orig_w, orig_h = original_pil.size
            cam_pil = Image.fromarray((cam_np * 255.0).astype(np.uint8), mode="L").resize(
                (orig_w, orig_h), resample=Image.Resampling.BILINEAR
            )
            cam_resized = np.asarray(cam_pil, dtype=np.float32) / 255.0
            overlay_rgba = _apply_jet_like_colormap(cam_resized)

            base_rgba = original_pil.convert("RGBA")
            overlay_img = Image.fromarray(overlay_rgba, mode="RGBA")
            blended = Image.alpha_composite(base_rgba, overlay_img).convert("RGB")

            # Return lightweight preview PNG (max 512 px edge) as data URL
            blended.thumbnail((512, 512))
            buf_blend = io.BytesIO()
            blended.save(buf_blend, format="PNG")
            blend_b64 = base64.b64encode(buf_blend.getvalue()).decode("ascii")

            overlay_preview = overlay_img.copy()
            overlay_preview.thumbnail((512, 512))
            buf_ov = io.BytesIO()
            overlay_preview.save(buf_ov, format="PNG")
            ov_b64 = base64.b64encode(buf_ov.getvalue()).decode("ascii")

            return {
                "available": True,
                "layer": "features.norm5",
                "target_class": "PNEUMONIA",
                "overlay_data_url": f"data:image/png;base64,{ov_b64}",
                "blended_data_url": f"data:image/png;base64,{blend_b64}",
                "mean_attention": round(float(cam_np.mean()), 4),
                "max_attention": round(float(cam_np.max()), 4),
                "disclaimer": GRADCAM_DISCLAIMER,
            }
        except Exception as exc:
            logger.warning("Grad-CAM generation failed (%s: %s).", type(exc).__name__, exc)
            return {"available": False, "reason": f"{type(exc).__name__}: {exc}"}
        finally:
            h_fwd.remove()
            model.zero_grad(set_to_none=True)

    def predict_image(
        self,
        image_path: Path | str,
        *,
        include_gradcam: bool = True,
    ) -> Dict[str, Any]:
        """Run genuine DenseNet-121 binary inference on a local chest X-ray image."""
        model = self._ensure_loaded()
        if model is None:
            return {
                "available": False,
                "inference_source": "model_unavailable",
                "reason": self._load_error or "Trained checkpoint is not available.",
                "classes": [],
                "probabilities": None,
                "predicted_label": None,
                "confidence_score": 0.0,
                "inference_time_ms": 0.0,
                "gradcam": {"available": False, "reason": "Model unavailable."},
                "disclaimer": MODEL_DISCLAIMER,
            }

        path = Path(image_path)
        if not path.is_file():
            raise FileNotFoundError(f"Image file not found: '{path}'")

        active_id, _ = self._read_pointer()
        cfg = self._read_json_safe(self.resolve_version_dir(active_id) / "model_config.json")
        threshold = float(cfg.get("selected_validation_threshold", 0.5))

        t0 = time.perf_counter()
        with Image.open(path) as img:
            orig_rgb = img.convert("RGB")
        input_tensor = self._transform(orig_rgb).unsqueeze(0).to(self.device)

        with torch.no_grad():
            logit = float(model(input_tensor).squeeze().item())
        p_pneumonia = float(1.0 / (1.0 + np.exp(-np.clip(logit, -40.0, 40.0))))
        p_normal = float(1.0 - p_pneumonia)
        predicted = "PNEUMONIA" if p_pneumonia >= threshold else "NORMAL"
        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)

        gradcam_info: Dict[str, Any] = {"available": False, "reason": "Disabled."}
        if include_gradcam:
            with self._lock:
                gradcam_info = self._generate_gradcam_overlay(model, input_tensor, orig_rgb)

        return {
            "available": True,
            "inference_source": "trained_densenet121",
            "active_version_id": active_id,
            "architecture": "densenet121",
            "checkpoint_sha256": (cfg.get("checkpoint") or {}).get("sha256"),
            "classes": ["NORMAL", "PNEUMONIA"],
            "probabilities": {
                "NORMAL": round(p_normal, 6),
                "PNEUMONIA": round(p_pneumonia, 6),
            },
            "logit": round(logit, 6),
            "threshold": threshold,
            "predicted_label": predicted,
            "confidence_score": round(p_pneumonia if predicted == "PNEUMONIA" else p_normal, 6),
            "inference_time_ms": elapsed_ms,
            "device": str(self.device),
            "gradcam": gradcam_info,
            "disclaimer": MODEL_DISCLAIMER,
        }
