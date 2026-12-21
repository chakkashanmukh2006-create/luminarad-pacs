"""Phase 1 foundation tests for LuminaRad PACS.

Covers:
1. Environment-based config loading, explicit CORS parsing, secret masking.
2. Structured logging setup and sensitive-data redaction.
3. SQLite persistence (report drafts, continuity items, audit logs).
4. Verified bug fixes in `backend/main.py` (`import io`, `/samples/chest_normal.jpg`, `:8008`).
5. Preservation of existing FastAPI endpoints using `TestClient`.
"""

from __future__ import annotations

import io
import json
import sys
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.config import Settings
from backend.db import SQLiteStore
from backend.logging_config import JsonLogFormatter, redact_sensitive
import backend.main as main_module


# ---------------------------------------------------------------------------
# 1. Config & Security Tests
# ---------------------------------------------------------------------------

def test_settings_blocks_wildcard_cors():
    s = Settings(allowed_origins="*, http://localhost:5173/ , http://127.0.0.1:5173")
    assert "*" not in s.allowed_origins_list
    assert s.allowed_origins_list == ["http://localhost:5173", "http://127.0.0.1:5173"]


def test_settings_wildcard_only_falls_back_to_localhost():
    s = Settings(allowed_origins="*")
    assert s.allowed_origins_list == ["http://localhost:5173", "http://127.0.0.1:5173"]


def test_settings_effective_llm_mode_and_secret_masking():
    offline_auto = Settings(llm_mode="auto", gemini_api_key=None)
    assert offline_auto.effective_llm_mode == "offline"
    assert offline_auto.has_gemini_key is False

    with_key = Settings(llm_mode="auto", gemini_api_key="AIzaSyFakeTestKey123456789012345")
    assert with_key.effective_llm_mode == "gemini"
    summary = with_key.public_summary()
    assert summary["geminiKeyConfigured"] is True
    assert "AIzaSy" not in json.dumps(summary)

    forced_offline = Settings(llm_mode="offline", gemini_api_key="AIzaSyFakeTestKey123456789012345")
    assert forced_offline.effective_llm_mode == "offline"


# ---------------------------------------------------------------------------
# 2. Logging Redaction Tests
# ---------------------------------------------------------------------------

def test_redact_sensitive_masks_api_keys():
    msg = "Calling Gemini with AIzaSyDUMMYKEY_1234567890abcdef and api_key=mysecretvalue"
    clean = redact_sensitive(msg)
    assert "AIzaSyDUMMYKEY" not in clean
    assert "mysecretvalue" not in clean
    assert "[REDACTED" in clean


def test_json_log_formatter_outputs_valid_json():
    import logging

    fmt = JsonLogFormatter()
    record = logging.LogRecord(
        name="luminarad.test",
        level=logging.INFO,
        pathname=__file__,
        lineno=1,
        msg="hello api_key=supersecret",
        args=(),
        exc_info=None,
    )
    record.request_id = "req123"
    parsed = json.loads(fmt.format(record))
    assert parsed["request_id"] == "req123"
    assert "supersecret" not in parsed["message"]


# ---------------------------------------------------------------------------
# 3. SQLite Persistence Tests
# ---------------------------------------------------------------------------

def test_sqlite_store_crud(tmp_path: Path):
    db_file = tmp_path / "test_luminarad.db"
    store = SQLiteStore(db_file)
    assert store.ping() is True

    # Report drafts CRUD
    draft = store.save_report_draft(
        study_id="STUDY-CXR-12345",
        findings_text="Clear lungs bilaterally. No pneumothorax.",
        impression_text="No acute cardiopulmonary abnormality.",
        style_profile="concise",
        generation_source="offline_hybrid",
        guardrail_status="PASS",
        guardrail_report={"laterality_ok": True},
        approval_status="PENDING_RADIOLOGIST_APPROVAL",
    )
    assert draft["id"].startswith("DRF-")
    assert draft["guardrail_report"]["laterality_ok"] is True

    loaded = store.get_report_draft(draft["id"])
    assert loaded is not None
    assert loaded["study_id"] == "STUDY-CXR-12345"

    # Update same draft to approved
    approved = store.save_report_draft(
        draft_id=draft["id"],
        study_id="STUDY-CXR-12345",
        findings_text=draft["findings_text"],
        impression_text="No acute cardiopulmonary process.",
        approval_status="APPROVED",
        clinician_name="Dr. Test Reviewer, MD",
    )
    assert approved["approval_status"] == "APPROVED"
    assert approved["approved_at"] is not None

    # Continuity items CRUD
    item = store.add_continuity_item(
        study_id="STUDY-CT-88201",
        patient_id="SYN-001",
        finding_summary="6 mm solid pulmonary nodule",
        guideline_id="fleischner_2017",
        recommendation_text="Repeat low-dose chest CT in 6-12 months.",
        due_date="2027-06-20",
        priority="HIGH",
    )
    assert item["status"] == "PENDING"
    updated = store.update_continuity_status(item["id"], "ORDERED")
    assert updated is not None and updated["status"] == "ORDERED"

    with pytest.raises(ValueError):
        store.update_continuity_status(item["id"], "INVALID_STATUS")

    # Audit log
    audit = store.log_audit_event(
        event_type="DRAFT_APPROVED",
        study_id="STUDY-CXR-12345",
        actor="Dr. Test Reviewer, MD",
        details={"draft_id": draft["id"]},
    )
    logs = store.list_audit_logs(study_id="STUDY-CXR-12345")
    assert any(log["id"] == audit["id"] for log in logs)


# ---------------------------------------------------------------------------
# 4. FastAPI Integration & Bug Fix Tests
# ---------------------------------------------------------------------------

def test_health_reports_port_8008_and_sqlite_and_request_id():
    client = TestClient(main_module.app)
    res = client.get("/api/health")
    assert res.status_code == 200
    assert "X-Request-ID" in res.headers
    data = res.json()
    assert data["status"] == "online"
    assert data["environment"] == f"localhost:{main_module.settings.port}"
    assert "8000" not in data["environment"]
    assert data["sqliteConnected"] is True
    assert "aiConfig" in data
    assert data["aiConfig"]["vectorStore"] == "chroma"


def test_existing_endpoints_preserved():
    client = TestClient(main_module.app)
    studies_res = client.get("/api/studies")
    assert studies_res.status_code == 200
    studies = studies_res.json()
    assert len(studies) >= 1

    first_id = studies[0]["id"]
    single_res = client.get(f"/api/studies/{first_id}")
    assert single_res.status_code == 200

    analyze_res = client.post("/api/analyze", json={"studyId": first_id})
    assert analyze_res.status_code == 200
    assert analyze_res.json()["success"] is True

    kaggle_res = client.get("/api/kaggle/datasets")
    assert kaggle_res.status_code == 200


def test_analyze_fallback_uses_existing_chest_image():
    client = TestClient(main_module.app)
    # Request a synthetic body part not in STUDIES_DB to trigger fallback profile path
    res = client.post("/api/analyze", json={"studyId": "NONEXISTENT-XYZ", "bodyPart": "SKULL"})
    assert res.status_code == 200
    body = res.json()
    assert body["success"] is True
    # Confirm no broken /samples/chest.png path exists in source code
    src = (PROJECT_ROOT / "backend" / "main.py").read_text(encoding="utf-8")
    assert "/samples/chest.png" not in src


def test_upload_image_uses_real_dimensions_not_blank_fallback(tmp_path: Path):
    """Verifies the `import io` bug fix: uploading a 321x234 PNG must preserve real dimensions."""
    client = TestClient(main_module.app)
    img = Image.new("RGB", (321, 234), color=(100, 120, 140))
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    buf.seek(0)

    res = client.post(
        "/api/upload",
        files={"file": ("test_chest_xray.png", buf, "image/png")},
        data={"patientName": "SYNTH^TEST", "bodyPart": "CHEST"},
    )
    assert res.status_code == 200
    study = res.json()
    created_id = study["id"]
    created_file = PROJECT_ROOT / "public" / study["imageUrl"].lstrip("/")

    try:
        assert created_file.exists()
        saved = Image.open(created_file)
        assert saved.size == (321, 234)  # Would have been (1024, 1024) before `import io` fix!
    finally:
        # Clean up synthetic test artifact from disk, memory, and SQLite
        if created_file.exists():
            created_file.unlink()
        main_module.STUDIES_DB.pop(created_id, None)
        main_module.DB_STORE.delete_study(created_id)


def test_acceleration_device_detection_arm64_and_aarch64():
    assert "Apple Silicon" in main_module._detect_acceleration_device(machine="arm64", system="Darwin")
    assert "ARM64" in main_module._detect_acceleration_device(machine="aarch64", system="Linux")
    assert "x86_64" in main_module._detect_acceleration_device(machine="x86_64", system="Linux")
    assert "unknown" in main_module._detect_acceleration_device(machine="", system="Linux")


def test_upload_sanitizes_path_traversal_and_logs_corrupt_image(caplog):
    """Covers previous sprint fix: safe_filename + logger.warning (no print)."""
    client = TestClient(main_module.app)
    with caplog.at_level("WARNING"):
        res = client.post(
            "/api/upload",
            files={"file": ("../../evil_corrupt.png", io.BytesIO(b"not-an-image"), "image/png")},
            data={"patientName": "SYNTH^BAD", "bodyPart": "CHEST"},
        )
    assert res.status_code == 200
    study = res.json()
    created_id = study["id"]
    created_file = PROJECT_ROOT / "public" / study["imageUrl"].lstrip("/")
    try:
        # Directory traversal stripped from study title
        assert "../" not in study["title"]
        assert "evil_corrupt.png" in study["title"]
        assert any("Failed to decode uploaded image" in rec.message for rec in caplog.records)
    finally:
        if created_file.exists():
            created_file.unlink()
        main_module.STUDIES_DB.pop(created_id, None)
        main_module.DB_STORE.delete_study(created_id)


def test_uploaded_and_updated_study_persists_across_registry_reload():
    """Verifies studies saved to SQLite survive clearing STUDIES_DB and reloading."""
    client = TestClient(main_module.app)
    img = Image.new("RGB", (200, 150), color=(90, 90, 90))
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    buf.seek(0)

    res = client.post(
        "/api/upload",
        files={"file": ("persist_check.png", buf, "image/png")},
        data={"patientName": "SYNTH^PERSIST", "bodyPart": "CHEST"},
    )
    assert res.status_code == 200
    study_id = res.json()["id"]
    created_file = PROJECT_ROOT / "public" / res.json()["imageUrl"].lstrip("/")
    try:
        upd = client.post(f"/api/studies/{study_id}/update-anatomy", json={"bodyPart": "KNEE"})
        assert upd.status_code == 200
        assert upd.json()["bodyPart"] == "KNEE"

        # Simulate backend restart: wipe in-memory STUDIES_DB and reload from disk + SQLite
        main_module.STUDIES_DB.clear()
        main_module.load_initial_data()

        reloaded = client.get(f"/api/studies/{study_id}")
        assert reloaded.status_code == 200
        assert reloaded.json()["bodyPart"] == "KNEE"
        assert reloaded.json()["metadata"]["patientName"] == "SYNTH^PERSIST"
    finally:
        if created_file.exists():
            created_file.unlink()
        main_module.STUDIES_DB.pop(study_id, None)
        main_module.DB_STORE.delete_study(study_id)


def test_main_block_uses_configured_port_not_8000():
    src = (PROJECT_ROOT / "backend" / "main.py").read_text(encoding="utf-8")
    assert "port=8000" not in src
    assert "port=settings.port" in src


def test_cors_allows_configured_origin_and_blocks_unknown_origin():
    client = TestClient(main_module.app)
    ok = client.options(
        "/api/health",
        headers={
            "Origin": "http://localhost:5173",
            "Access-Control-Request-Method": "GET",
        },
    )
    assert ok.headers.get("access-control-allow-origin") == "http://localhost:5173"

    blocked = client.options(
        "/api/health",
        headers={
            "Origin": "https://evil.example.com",
            "Access-Control-Request-Method": "GET",
        },
    )
    assert blocked.headers.get("access-control-allow-origin") is None
