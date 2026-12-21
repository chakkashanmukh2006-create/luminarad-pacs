"""Tests for the Live Model Retraining workflow (dataset upload, training, checkpoints, API)."""

from __future__ import annotations

import io
import json
import sys
import zipfile
from pathlib import Path

import numpy as np
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.config import Settings
from backend.db import SQLiteStore
from backend.ml.evaluate import compute_binary_metrics, select_threshold_youden
from backend.ml.inference import BASELINE_VERSION_ID, ChestXRayInferenceService
from backend.ml.model import build_densenet121, save_checkpoint
from backend.ml.retrain_dataset import (
    DatasetValidationError,
    ingest_dataset_zip,
)
from backend.ml.retrain_manager import (
    RetrainingJobManager,
    TrainingConflictError,
)
from backend.routes.ai_router import (
    AIServiceContainer,
    get_ai_container,
    router as ai_router,
)


def _make_png_bytes(seed_val: int, size: tuple[int, int] = (48, 48), brightness: int = 80) -> bytes:
    """Create a deterministic unique synthetic grayscale PNG."""
    rng = np.random.default_rng(seed_val)
    arr = np.clip(rng.normal(loc=brightness, scale=25, size=(size[1], size[0])), 0, 255).astype(np.uint8)
    buf = io.BytesIO()
    Image.fromarray(arr, mode="L").save(buf, format="PNG")
    return buf.getvalue()


def _build_zip(entries: dict[str, bytes]) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for name, data in entries.items():
            zf.writestr(name, data)
    return buf.getvalue()


def _valid_dataset_zip(
    *,
    per_class: int = 4,
    wrapper: str = "",
    duplicate_normal: bool = False,
    include_corrupt: bool = False,
) -> bytes:
    prefix = f"{wrapper}/" if wrapper else ""
    entries: dict[str, bytes] = {}
    for i in range(per_class):
        entries[f"{prefix}NORMAL/norm_{i}.png"] = _make_png_bytes(100 + i, brightness=190)
        entries[f"{prefix}PNEUMONIA/pneu_{i}.png"] = _make_png_bytes(200 + i, brightness=60)
    if duplicate_normal:
        entries[f"{prefix}NORMAL/norm_dup.png"] = entries[f"{prefix}NORMAL/norm_0.png"]
    if include_corrupt:
        entries[f"{prefix}NORMAL/corrupt.png"] = b"not-a-valid-png-image"
    return _build_zip(entries)


def _create_baseline_checkpoint(artifacts_dir: Path) -> str:
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    model = build_densenet121(pretrained=False, dropout=0.2)
    digest = save_checkpoint(
        artifacts_dir / "best_model.pt",
        model,
        epoch=1,
        stage="head",
        val_auroc=0.80,
        dropout=0.2,
    )
    (artifacts_dir / "model_config.json").write_text(
        json.dumps(
            {
                "architecture": "densenet121",
                "classes": ["NORMAL", "PNEUMONIA"],
                "selected_validation_threshold": 0.5,
                "checkpoint": {"sha256": digest, "best_epoch": 1, "best_stage": "head", "best_val_auroc": 0.80},
                "device_used": "cpu",
            }
        ),
        encoding="utf-8",
    )
    return digest


def _make_test_client(tmp_path: Path) -> tuple[TestClient, AIServiceContainer]:
    artifacts_dir = tmp_path / "artifacts"
    upload_root = tmp_path / "uploads"
    _create_baseline_checkpoint(artifacts_dir)

    dl_svc = ChestXRayInferenceService(artifacts_dir=artifacts_dir, device="cpu")
    mgr = RetrainingJobManager(artifacts_dir=artifacts_dir, upload_root=upload_root)
    settings = Settings(sqlite_db_path=str(tmp_path / "test.db"))
    store = SQLiteStore(tmp_path / "test.db")
    container = AIServiceContainer(
        settings=settings,
        store=store,
        dl_service=dl_svc,
        retrain_manager=mgr,
        retrain_upload_root=upload_root,
    )
    test_app = FastAPI()
    test_app.include_router(ai_router)
    test_app.dependency_overrides[get_ai_container] = lambda: container
    return TestClient(test_app), container


def test_dataset_upload_validation_dedup_leakage_and_split(tmp_path: Path):
    artifacts_dir = tmp_path / "artifacts"
    upload_root = tmp_path / "uploads"
    artifacts_dir.mkdir(parents=True)

    # Seed an original test manifest containing one matching image hash to prove overlap exclusion
    overlap_bytes = _make_png_bytes(101, brightness=190)
    import hashlib
    overlap_sha = hashlib.sha256(overlap_bytes).hexdigest()
    (artifacts_dir / "manifest.json").write_text(
        json.dumps({"splits": {"test": [{"path": "dummy/t.png", "sha256": overlap_sha}]}}),
        encoding="utf-8",
    )

    zbytes = _valid_dataset_zip(per_class=5, wrapper="mentor_batch", duplicate_normal=True, include_corrupt=True)
    summary = ingest_dataset_zip(
        zbytes,
        original_filename="mentor_batch.zip",
        dataset_name="Mentor Batch",
        val_ratio=0.25,
        seed=42,
        upload_root=upload_root,
        artifacts_dir=artifacts_dir,
    )
    assert summary["validation_status"] == "VALID"
    assert summary["integrity"]["corrupt_removed"] == 1
    assert summary["integrity"]["duplicates_removed"] == 1
    assert summary["integrity"]["test_overlap_excluded"] == 1
    assert summary["integrity"]["train_val_sha256_overlap"] == 0
    assert summary["class_distribution"]["total"] == {"NORMAL": 4, "PNEUMONIA": 5}
    assert summary["prepared_counts"]["train"] + summary["prepared_counts"]["val"] == 9

    # Reproducibility check: same seed -> identical split hashes
    manifest_a = json.loads((upload_root / summary["dataset_id"] / "manifest.json").read_text(encoding="utf-8"))
    summary_b = ingest_dataset_zip(
        zbytes,
        original_filename="mentor_batch.zip",
        val_ratio=0.25,
        seed=42,
        upload_root=upload_root,
        artifacts_dir=artifacts_dir,
    )
    manifest_b = json.loads((upload_root / summary_b["dataset_id"] / "manifest.json").read_text(encoding="utf-8"))
    assert [r["sha256"] for r in manifest_a["splits"]["val"]] == [r["sha256"] for r in manifest_b["splits"]["val"]]
    assert summary["dataset_id"] != summary_b["dataset_id"]  # Never overwrites


def test_invalid_zip_uploads_rejected_with_clear_errors(tmp_path: Path):
    upload_root = tmp_path / "uploads"
    artifacts_dir = tmp_path / "artifacts"

    # 1. Corrupt non-ZIP bytes
    with pytest.raises(DatasetValidationError) as exc:
        ingest_dataset_zip(b"not a zip", original_filename="bad.zip", upload_root=upload_root, artifacts_dir=artifacts_dir)
    assert exc.value.code == "CORRUPT_ZIP"

    # 2. Path traversal attempt
    traversal_zip = _build_zip({"NORMAL/../../evil.png": _make_png_bytes(1)})
    with pytest.raises(DatasetValidationError) as exc:
        ingest_dataset_zip(traversal_zip, original_filename="evil.zip", upload_root=upload_root, artifacts_dir=artifacts_dir)
    assert exc.value.code == "UNSAFE_ZIP_PATH"

    # 3. Unexpected class folder
    extra_cls = _build_zip(
        {
            "NORMAL/n1.png": _make_png_bytes(1),
            "PNEUMONIA/p1.png": _make_png_bytes(2),
            "COVID/c1.png": _make_png_bytes(3),
        }
    )
    with pytest.raises(DatasetValidationError) as exc:
        ingest_dataset_zip(extra_cls, original_filename="extra.zip", upload_root=upload_root, artifacts_dir=artifacts_dir)
    assert exc.value.code == "INVALID_CLASS_FOLDERS"

    # 4. Unsupported file inside class folder
    bad_ext = _build_zip(
        {
            "NORMAL/n1.png": _make_png_bytes(1),
            "NORMAL/notes.txt": b"unsupported",
            "PNEUMONIA/p1.png": _make_png_bytes(2),
        }
    )
    with pytest.raises(DatasetValidationError) as exc:
        ingest_dataset_zip(bad_ext, original_filename="bad_ext.zip", upload_root=upload_root, artifacts_dir=artifacts_dir)
    assert exc.value.code == "UNSUPPORTED_FILES"

    # 5. Missing PNEUMONIA class / insufficient images
    missing_cls = _build_zip({"NORMAL/n1.png": _make_png_bytes(1), "NORMAL/n2.png": _make_png_bytes(2)})
    with pytest.raises(DatasetValidationError) as exc:
        ingest_dataset_zip(missing_cls, original_filename="missing.zip", upload_root=upload_root, artifacts_dir=artifacts_dir)
    assert exc.value.code == "INSUFFICIENT_CLASS_IMAGES"


def test_single_class_metrics_never_fabricate_auroc():
    y_true = np.array([1, 1, 1, 1])
    y_prob = np.array([0.2, 0.6, 0.8, 0.9])
    assert select_threshold_youden(y_true, y_prob) == 0.5
    m = compute_binary_metrics(y_true, y_prob, 0.5)
    assert m["auroc"] is None
    assert m["auprc"] is None
    assert m["specificity"] is None
    assert m["sensitivity"] == 0.75
    assert len(m["metric_notes"]) >= 1


def test_end_to_end_live_training_api_checkpoint_activation_rollback_and_conflict(tmp_path: Path):
    client, container = _make_test_client(tmp_path)
    dl_svc = container.get_dl_service()
    baseline_sha = dl_svc.status()["checkpoint_sha256"]

    # 1. Invalid upload via HTTP API -> 400
    bad_resp = client.post(
        "/api/ai/dl/datasets/upload",
        files={"file": ("bad.zip", b"not-a-zip", "application/zip")},
    )
    assert bad_resp.status_code == 400
    assert bad_resp.json()["detail"]["error_code"] == "CORRUPT_ZIP"

    # 2. Valid upload via HTTP API -> 201
    good_zip = _valid_dataset_zip(per_class=4)
    up_resp = client.post(
        "/api/ai/dl/datasets/upload",
        files={"file": ("tiny_cxr.zip", good_zip, "application/zip")},
        data={"dataset_name": "Tiny Synthetic CXR", "val_ratio": "0.25", "seed": "42"},
    )
    assert up_resp.status_code == 201
    dataset_id = up_resp.json()["dataset_id"]

    list_ds = client.get("/api/ai/dl/datasets")
    assert list_ds.status_code == 200
    assert any(d["dataset_id"] == dataset_id for d in list_ds.json()["datasets"])

    # 3. Start real DenseNet-121 training job (pretrained=False for fast offline test)
    start_resp = client.post(
        "/api/ai/dl/train/start",
        json={
            "dataset_id": dataset_id,
            "epochs": 2,
            "batch_size": 4,
            "learning_rate": 0.0005,
            "seed": 42,
            "use_pretrained": False,
            "evaluate_on_original_test": False,
            "device": "cpu",
        },
    )
    assert start_resp.status_code == 202
    job_id = start_resp.json()["job_id"]
    version_id = start_resp.json()["version_id"]

    # 4. Concurrent training prevention check
    mgr = container.get_retrain_manager()
    try:
        with pytest.raises(TrainingConflictError):
            mgr.start_job(dataset_id=dataset_id, epochs=1, batch_size=4, use_pretrained=False, device_preference="cpu")
    except AssertionError:
        # If the tiny 2-epoch job finished before the conflict call ran, test conflict explicitly below
        pass

    # Wait for real training completion
    final_job = mgr.wait_for_job(job_id, timeout=90.0)
    assert final_job["status"] == "completed", final_job.get("error_message")
    assert final_job["current_epoch"] == 2
    assert len(final_job["epochs"]) == 2
    assert final_job["validation_passed"] is True
    assert final_job["validation_metrics"] is not None
    assert final_job["test_metrics"] is None  # Honestly unavailable when disabled
    assert final_job["device_used"] == "cpu"

    # Explicit conflict test using simulated active lock flag
    with mgr._lock:
        mgr._active_job_id = "fake_running"
        mgr._jobs["fake_running"] = {"job_id": "fake_running", "status": "running", "created_at": "2026-01-01"}
    try:
        conflict_resp = client.post(
            "/api/ai/dl/train/start",
            json={"dataset_id": dataset_id, "epochs": 1, "batch_size": 4, "use_pretrained": False, "device": "cpu"},
        )
        assert conflict_resp.status_code == 409
    finally:
        with mgr._lock:
            mgr._active_job_id = None
            mgr._jobs.pop("fake_running", None)

    # 5. Poll job endpoint & SSE stream endpoint
    job_resp = client.get(f"/api/ai/dl/train/{job_id}")
    assert job_resp.status_code == 200
    assert job_resp.json()["status"] == "completed"

    sse_resp = client.get(f"/api/ai/dl/train/{job_id}/stream")
    assert sse_resp.status_code == 200
    assert "text/event-stream" in sse_resp.headers["content-type"]
    assert job_id in sse_resp.text

    # 6. Verify active checkpoint is STILL baseline-dl2 (no auto-swap!)
    ckpts = client.get("/api/ai/dl/checkpoints").json()
    assert ckpts["active_version_id"] == BASELINE_VERSION_ID
    assert any(v["version_id"] == version_id and not v["is_active"] for v in ckpts["versions"])

    # 7. Corrupt checkpoint activation must fail safely without altering active model
    bad_ver_dir = dl_svc.versions_dir / "corrupt_ver"
    bad_ver_dir.mkdir(parents=True)
    (bad_ver_dir / "best_model.pt").write_bytes(b"corrupt checkpoint bytes")
    bad_act = client.post("/api/ai/dl/checkpoints/corrupt_ver/activate")
    assert bad_act.status_code == 400
    assert dl_svc.status()["active_version_id"] == BASELINE_VERSION_ID

    # 8. Activate new checkpoint & verify real inference uses it
    act_resp = client.post(f"/api/ai/dl/checkpoints/{version_id}/activate")
    assert act_resp.status_code == 200
    assert act_resp.json()["active_version_id"] == version_id
    assert act_resp.json()["can_rollback"] is True
    assert act_resp.json()["checkpoint_sha256"] != baseline_sha

    sample_img = tmp_path / "sample_infer.png"
    sample_img.write_bytes(_make_png_bytes(999, brightness=100))
    pred = dl_svc.predict_image(sample_img, include_gradcam=False)
    assert pred["available"] is True
    assert pred["active_version_id"] == version_id
    assert pred["inference_source"] == "trained_densenet121"

    # 9. Roll back to baseline-dl2 & verify inference switches back cleanly
    rb_resp = client.post("/api/ai/dl/checkpoints/rollback")
    assert rb_resp.status_code == 200
    assert rb_resp.json()["active_version_id"] == BASELINE_VERSION_ID
    assert rb_resp.json()["checkpoint_sha256"] == baseline_sha
    pred_rb = dl_svc.predict_image(sample_img, include_gradcam=False)
    assert pred_rb["active_version_id"] == BASELINE_VERSION_ID

    # 10. Artifacts endpoint still works cleanly
    art_resp = client.get("/api/ai/dl/artifacts")
    assert art_resp.status_code == 200
    assert art_resp.json()["status"]["active_version_id"] == BASELINE_VERSION_ID
