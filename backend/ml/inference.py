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
import threading
import time
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from backend.ml.dataset import IMAGE_SIZE, build_eval_transform
from backend.ml.model import load_checkpoint
from backend.ml.prepare_data import DEFAULT_OUT_DIR

logger = logging.getLogger("luminarad.ml.inference")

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
    """Thread-safe lazy loader for the saved DenseNet-121 checkpoint + Grad-CAM."""

    def __init__(
        self,
        *,
        artifacts_dir: Path = DEFAULT_OUT_DIR,
        device: str = "cpu",
    ) -> None:
        self.artifacts_dir = Path(artifacts_dir)
        self.checkpoint_path = self.artifacts_dir / "best_model.pt"
        self.config_path = self.artifacts_dir / "model_config.json"
        self.device = torch.device(device)
        self._lock = threading.Lock()
        self._model: Optional[torch.nn.Module] = None
        self._meta: Optional[Dict[str, Any]] = None
        self._config: Optional[Dict[str, Any]] = None
        self._load_error: Optional[str] = None
        self._transform = build_eval_transform(IMAGE_SIZE)

    def _read_config(self) -> Dict[str, Any]:
        if self._config is None and self.config_path.is_file():
            try:
                self._config = json.loads(self.config_path.read_text(encoding="utf-8"))
            except Exception as exc:
                logger.warning("Could not parse model_config.json (%s).", type(exc).__name__)
                self._config = {}
        return self._config or {}

    def status(self) -> Dict[str, Any]:
        """Return honest live availability status without forcing model load."""
        ckpt_exists = self.checkpoint_path.is_file()
        cfg = self._read_config()
        ckpt_info = cfg.get("checkpoint", {}) if cfg else {}
        return {
            "inference_source": "trained_densenet121" if ckpt_exists else "model_unavailable",
            "available": ckpt_exists and self._load_error is None,
            "loaded_in_memory": self._model is not None,
            "architecture": cfg.get("architecture", "densenet121") if ckpt_exists else None,
            "classes": cfg.get("classes", ["NORMAL", "PNEUMONIA"]) if ckpt_exists else [],
            "checkpoint_present": ckpt_exists,
            "checkpoint_size_bytes": self.checkpoint_path.stat().st_size if ckpt_exists else 0,
            "checkpoint_sha256": ckpt_info.get("sha256"),
            "best_epoch": ckpt_info.get("best_epoch"),
            "selected_validation_threshold": cfg.get("selected_validation_threshold", 0.5),
            "device": str(self.device),
            "load_error": self._load_error,
            "disclaimer": MODEL_DISCLAIMER,
        }

    def _ensure_loaded(self) -> Optional[torch.nn.Module]:
        with self._lock:
            if self._model is not None:
                return self._model
            if not self.checkpoint_path.is_file():
                self._load_error = f"Checkpoint not found at '{self.checkpoint_path.name}'."
                return None
            try:
                model, meta = load_checkpoint(self.checkpoint_path, device=self.device)
                self._model = model
                self._meta = meta
                self._load_error = None
                logger.info("Loaded DenseNet-121 checkpoint (epoch=%s, device=%s).", meta.get("epoch"), self.device)
                return self._model
            except Exception as exc:
                self._load_error = f"{type(exc).__name__}: {exc}"
                logger.warning("Failed to load DenseNet-121 checkpoint (%s).", type(exc).__name__)
                self._model = None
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

        cfg = self._read_config()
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
