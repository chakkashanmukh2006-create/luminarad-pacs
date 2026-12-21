"""Phase 6 FastAPI AI Router integration & security tests.

Uses isolated temp SQLite + ChromaDB + TF-IDF fallback and mocked Gemini so
every test runs deterministically offline with zero real patient data or secrets.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from langchain_core.runnables import RunnableLambda

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import backend.main as main_module
from backend.ai.graph import RadiologyWorkflowService
from backend.ai.llm import LLMProviderRouter, StructuredImpressionOutput
from backend.ai.rag import (
    ChromaVectorStore,
    KnowledgeBaseIngestor,
    MedicalRAGRetriever,
    TfidfFallbackEmbeddingProvider,
)
from backend.config import Settings, get_settings
from backend.db import SQLiteStore
from backend.routes.ai_router import AIServiceContainer, get_ai_container

ATTENDING_TOKEN = "test-attending-tok-001"
RESIDENT_TOKEN = "test-resident-tok-002"
VIEWER_TOKEN = "test-viewer-tok-003"
TEST_REGISTRY = (
    f"{ATTENDING_TOKEN}:Dr. A. Attending, MD:attending;"
    f"{RESIDENT_TOKEN}:Dr. R. Resident, MD:resident;"
    f"{VIEWER_TOKEN}:Ms. V. Viewer:viewer"
)


class _FakeGeminiModel:
    def with_structured_output(self, _schema):
        return RunnableLambda(lambda _inp: StructuredImpressionOutput(
            impression_lines=[
                "Right upper lobe solitary solid pulmonary nodule measuring 7.2 mm.",
                "No pleural effusion or pneumothorax.",
            ]
        ))


@pytest.fixture
def api_client(tmp_path: Path):
    """Return isolated TestClient with overridden AI container & auth tokens."""
    test_settings = Settings(
        llm_mode="auto",
        gemini_api_key="AIzaSyFakeTestKey000000000000000",
        sqlite_db_path=str(tmp_path / "api_test.db"),
        clinician_auth_tokens=TEST_REGISTRY,
    )
    store = SQLiteStore(tmp_path / "api_test.db")
    emb = TfidfFallbackEmbeddingProvider(state_path=tmp_path / "tfidf.pkl")
    vs = ChromaVectorStore(persist_dir=tmp_path / "chroma", collection_name="api_kb")
    KnowledgeBaseIngestor(vs, emb).ingest_directory(PROJECT_ROOT / "backend" / "knowledge_base")
    retriever = MedicalRAGRetriever(vs, emb)
    llm_router = LLMProviderRouter(
        settings=test_settings,
        chat_model=_FakeGeminiModel(),
        retriever=retriever,
    )
    wf_svc = RadiologyWorkflowService(
        settings=test_settings,
        store=store,
        checkpoint_db_path=tmp_path / "checkpoints.db",
        llm_router=llm_router,
        retriever=retriever,
    )
    container = AIServiceContainer(
        settings=test_settings,
        store=store,
        study_lookup=lambda sid: main_module.STUDIES_DB.get(sid),
        retriever=retriever,
        llm_router=llm_router,
        workflow_service=wf_svc,
    )

    main_module.app.dependency_overrides[get_settings] = lambda: test_settings
    main_module.app.dependency_overrides[get_ai_container] = lambda: container

    try:
        yield TestClient(main_module.app)
    finally:
        main_module.app.dependency_overrides.clear()
        wf_svc.close()


# ---------------------------------------------------------------------------
# 1. OpenAPI & Route Preservation
# ---------------------------------------------------------------------------

def test_openapi_documents_all_ai_and_existing_routes(api_client: TestClient):
    schema = api_client.get("/openapi.json").json()
    paths = schema["paths"]

    # Existing routes preserved
    for existing in ("/api/health", "/api/studies", "/api/analyze", "/api/upload", "/api/reports/generate"):
        assert existing in paths

    # New Phase 6 AI routes documented
    for route in (
        "/api/ai/impression/generate",
        "/api/ai/workflow/start",
        "/api/ai/workflow/{thread_id}",
        "/api/ai/workflow/{thread_id}/review",
        "/api/ai/workflow/{thread_id}/approve",
        "/api/ai/workflow/{thread_id}/reject",
        "/api/ai/assistant/refine",
        "/api/ai/rag/query",
        "/api/ai/compare",
        "/api/ai/audit",
        "/api/ai/continuity",
        "/api/ai/continuity/{item_id}",
        "/api/ai/styles",
        "/api/ai/styles/learn",
        "/api/ai/evaluation",
    ):
        assert route in paths, f"Missing OpenAPI route: {route}"


# ---------------------------------------------------------------------------
# 2. Impression Generation (Offline & Mocked Gemini), Invalid & Unknown Study
# ---------------------------------------------------------------------------

def test_impression_generate_offline_and_gemini_and_validation(api_client: TestClient):
    payload = {
        "study_id": "STUDY-CT-88201",
        "study_body_part": "CHEST",
        "study_modality": "CT",
        "findings": [
            "Right upper lobe solitary solid pulmonary nodule measuring 7.2 mm.",
            "No pleural effusion or pneumothorax.",
        ],
        "measurements": [
            {"label": "Right upper lobe pulmonary nodule", "laterality": "right", "diameter_mm": 7.2}
        ],
        "style_profile": "concise",
    }

    # Offline mode
    r_off = api_client.post("/api/ai/impression/generate", json={**payload, "llm_mode": "offline"})
    assert r_off.status_code == 200
    d_off = r_off.json()
    assert d_off["generation_source"] == "offline_hybrid"
    assert d_off["is_draft"] is True
    assert d_off["guardrail_audit"]["overall_status"] == "PASS"
    assert d_off["draft_id"].startswith("DRF-")

    # Gemini mode (mocked)
    r_gem = api_client.post("/api/ai/impression/generate", json={**payload, "llm_mode": "gemini"})
    assert r_gem.status_code == 200
    assert r_gem.json()["generation_source"] == "gemini"
    assert r_gem.json()["guardrail_audit"]["overall_status"] == "PASS"

    # Unknown study ID -> 404
    r_404 = api_client.post(
        "/api/ai/impression/generate",
        json={**payload, "study_id": "DOES-NOT-EXIST-999"},
    )
    assert r_404.status_code == 404

    # Invalid payload -> 422
    r_422 = api_client.post("/api/ai/impression/generate", json={"study_body_part": "CHEST"})
    assert r_422.status_code == 422


# ---------------------------------------------------------------------------
# 3. Workflow Lifecycle + Fail-Closed Auth / RBAC + Duplicate Approval
# ---------------------------------------------------------------------------

def test_workflow_auth_rbac_edit_approve_reject_and_duplicates(api_client: TestClient):
    start_res = api_client.post(
        "/api/ai/workflow/start",
        json={
            "study_id": "STUDY-CT-88201",
            "patient_id": "SYNTH-001",
            "study_body_part": "CHEST",
            "study_modality": "CT",
            "findings": [
                "Right upper lobe solitary solid pulmonary nodule measuring 7.2 mm.",
                "No pleural effusion or pneumothorax.",
            ],
            "measurements": [{"label": "Right upper lobe pulmonary nodule", "laterality": "right", "diameter_mm": 7.2}],
            "llm_mode": "offline",
        },
    )
    assert start_res.status_code == 201
    wf = start_res.json()
    tid = wf["thread_id"]
    assert wf["is_paused"] is True
    assert wf["approval_status"] == "PENDING_RADIOLOGIST_APPROVAL"

    # Status retrieval works & never exposes raw keys
    st_res = api_client.get(f"/api/ai/workflow/{tid}")
    assert st_res.status_code == 200
    assert "AIzaSy" not in st_res.text

    # Unknown workflow -> 404
    assert api_client.get("/api/ai/workflow/WF-UNKNOWN").status_code == 404

    # Missing Bearer token -> 401
    assert api_client.post(f"/api/ai/workflow/{tid}/approve", json={}).status_code == 401

    # Invalid token -> 401
    assert api_client.post(
        f"/api/ai/workflow/{tid}/approve",
        headers={"Authorization": "Bearer wrong-token"},
        json={},
    ).status_code == 401

    # Resident can edit & re-audit, but CANNOT approve (403)!
    edit_res = api_client.post(
        f"/api/ai/workflow/{tid}/review",
        headers={"Authorization": f"Bearer {RESIDENT_TOKEN}"},
        json={
            "edited_impression": (
                "IMPRESSION:\n"
                "1. Right upper lobe solitary solid pulmonary nodule measuring 7.2 mm.\n"
                "2. No pleural effusion or pneumothorax."
            )
        },
    )
    assert edit_res.status_code == 200
    assert edit_res.json()["is_paused"] is True
    assert edit_res.json()["clinician_name"] == "Dr. R. Resident, MD"

    assert api_client.post(
        f"/api/ai/workflow/{tid}/approve",
        headers={"Authorization": f"Bearer {RESIDENT_TOKEN}"},
        json={},
    ).status_code == 403

    # Viewer cannot edit or approve (403)
    assert api_client.post(
        f"/api/ai/workflow/{tid}/review",
        headers={"Authorization": f"Bearer {VIEWER_TOKEN}"},
        json={"edited_impression": "Attempted viewer edit text."},
    ).status_code == 403

    # Attending approves -> uses authenticated identity (ignores any spoofed body name!)
    app_res = api_client.post(
        f"/api/ai/workflow/{tid}/approve",
        headers={"Authorization": f"Bearer {ATTENDING_TOKEN}"},
        json={"clinician_name": "SPOOFED^FAKE_DOCTOR"},
    )
    assert app_res.status_code == 200
    assert app_res.json()["approval_status"] == "APPROVED"
    assert app_res.json()["clinician_name"] == "Dr. A. Attending, MD"

    # Duplicate approval -> 409 Conflict
    dup_res = api_client.post(
        f"/api/ai/workflow/{tid}/approve",
        headers={"Authorization": f"Bearer {ATTENDING_TOKEN}"},
        json={},
    )
    assert dup_res.status_code == 409

    # Reject second workflow test
    wf2 = api_client.post(
        "/api/ai/workflow/start",
        json={
            "study_id": "STUDY-CXR-12345",
            "patient_id": "SYNTH-002",
            "study_body_part": "CHEST",
            "study_modality": "DX",
            "findings": ["Clear lungs bilaterally.", "No pneumothorax."],
            "llm_mode": "offline",
        },
    ).json()
    rej = api_client.post(
        f"/api/ai/workflow/{wf2['thread_id']}/reject",
        headers={"Authorization": f"Bearer {ATTENDING_TOKEN}"},
        json={"reason": "Wrong comparison study linked."},
    )
    assert rej.status_code == 200
    assert rej.json()["approval_status"] == "REJECTED"


def test_fail_closed_auth_returns_503_when_tokens_unconfigured(tmp_path: Path):
    unconf_settings = Settings(
        llm_mode="offline",
        sqlite_db_path=str(tmp_path / "unconf.db"),
        clinician_auth_tokens=None,
    )
    main_module.app.dependency_overrides[get_settings] = lambda: unconf_settings
    try:
        client = TestClient(main_module.app)
        res = client.post("/api/ai/workflow/WF-ANY/approve", json={})
        assert res.status_code == 503
        assert res.json()["detail"]["error_code"] == "CLINICIAN_AUTH_NOT_CONFIGURED"
    finally:
        main_module.app.dependency_overrides.clear()


# ---------------------------------------------------------------------------
# 4. Assistant, RAG, Compare, Audit, Continuity, Styles & Evaluation Endpoints
# ---------------------------------------------------------------------------

def test_assistant_rag_compare_audit_continuity_styles_and_eval(api_client: TestClient):
    # Report Assistant
    ref = api_client.post(
        "/api/ai/assistant/refine",
        json={
            "study_body_part": "CHEST",
            "study_modality": "CT",
            "findings_text": "Right upper lobe solid pulmonary nodule measuring 7.2 mm.\nNo pneumothorax.",
            "current_draft": "1. Right upper lobe solid pulmonary nodule measuring 7.2 mm.",
            "instruction": "Format action-first.",
            "llm_mode": "offline",
        },
    )
    assert ref.status_code == 200
    assert ref.json()["blocked"] is False

    # Medical RAG Q&A
    rag = api_client.post(
        "/api/ai/rag/query",
        json={
            "question": "What is the Fleischner 2017 follow-up interval for a 7 mm solid pulmonary nodule?",
            "study_body_part": "CHEST",
            "study_modality": "CT",
            "top_k": 2,
            "llm_mode": "offline",
        },
    )
    assert rag.status_code == 200
    assert len(rag.json()["citations"]) >= 1
    assert any(c["guideline_id"] == "fleischner_2017" for c in rag.json()["citations"])

    # Previous-study comparison
    cmp_res = api_client.post(
        "/api/ai/compare",
        json={
            "current_body_part": "CHEST",
            "current_date": "2026-12-01",
            "current_findings": ["Right upper lobe nodule 7.2 mm."],
            "current_measurements": [{"label": "Right upper lobe nodule", "laterality": "right", "diameter_mm": 7.2}],
            "prior_study": {
                "id": "PRIOR-1",
                "bodyPart": "CHEST",
                "studyDate": "2026-06-01",
                "findings": ["Right upper lobe nodule 5.6 mm."],
                "measurements": [{"label": "Right upper lobe nodule", "laterality": "right", "diameter_mm": 5.6}],
            },
        },
    )
    assert cmp_res.status_code == 200
    assert cmp_res.json()["comparison_status"] == "COMPARED"
    assert cmp_res.json()["measurement_deltas"][0]["delta_mm"] == 1.6

    # Direct 5-layer guardrail audit catches laterality drift
    aud = api_client.post(
        "/api/ai/audit",
        json={
            "study_body_part": "CHEST",
            "study_modality": "CT",
            "input_findings_text": "Left lower lobe solid pulmonary nodule measuring 8.0 mm.",
            "impression_text": "1. Right lower lobe solid pulmonary nodule measuring 8.0 mm.",
        },
    )
    assert aud.status_code == 200
    assert aud.json()["overall_status"] == "BLOCK"
    assert "LATERALITY_DRIFT" in aud.json()["blocked_codes"]

    # Continuity Queue CRUD + pagination + auth
    c1 = api_client.post(
        "/api/ai/continuity",
        json={
            "study_id": "STUDY-CT-88201",
            "patient_id": "SYNTH-001",
            "finding_summary": "7.2 mm RUL solid nodule",
            "recommendation_text": "Repeat CT at 6-12 months per Fleischner 2017.",
            "guideline_id": "fleischner_2017",
            "priority": "HIGH",
        },
    )
    assert c1.status_code == 201
    item_id = c1.json()["id"]

    lst = api_client.get("/api/ai/continuity?limit=10&offset=0")
    assert lst.status_code == 200
    assert lst.json()["total"] >= 1

    # PATCH requires auth
    assert api_client.patch(f"/api/ai/continuity/{item_id}", json={"status": "ORDERED"}).status_code == 401
    upd = api_client.patch(
        f"/api/ai/continuity/{item_id}",
        headers={"Authorization": f"Bearer {RESIDENT_TOKEN}"},
        json={"status": "ORDERED"},
    )
    assert upd.status_code == 200
    assert upd.json()["status"] == "ORDERED"
    assert api_client.patch(
        "/api/ai/continuity/CNT-MISSING",
        headers={"Authorization": f"Bearer {RESIDENT_TOKEN}"},
        json={"status": "CLOSED"},
    ).status_code == 404

    # Styles
    assert len(api_client.get("/api/ai/styles").json()) == 3
    learned = api_client.post(
        "/api/ai/styles/learn",
        json={"samples": ["IMPRESSION:\n1. Recommend CT in 6 months.\n2. No pneumothorax."]},
    )
    assert learned.status_code == 200
    assert learned.json()["action_first"] is True

    # Live synthetic evaluation benchmarks
    ev = api_client.get("/api/ai/evaluation")
    assert ev.status_code == 200
    ev_data = ev.json()
    assert ev_data["benchmark_type"] == "synthetic_benchmark_not_clinical_validation"
    assert ev_data["metrics"]["guardrail_trap_detection_percent"] == 100.0
    assert ev_data["metrics"]["groundedness_percent"] == 100.0


def test_workflows_list_endpoint_safe_pagination_and_filtering(api_client):
    started = api_client.post(
        "/api/ai/workflow/start",
        json={
            "study_id": "STUDY-CT-88201",
            "patient_id": "SYNTH-LIST-01",
            "study_body_part": "CHEST",
            "study_modality": "CT",
            "findings": ["Right upper lobe solid pulmonary nodule measuring 7.2 mm."],
            "measurements": [{"label": "RUL nodule", "laterality": "right", "diameter_mm": 7.2}],
            "style_profile": "concise",
            "llm_mode": "offline",
            "use_rag": True,
        },
    )
    assert started.status_code == 201
    tid = started.json()["thread_id"]

    lst = api_client.get("/api/ai/workflows?limit=10&offset=0&approval_status=PENDING_RADIOLOGIST_APPROVAL")
    assert lst.status_code == 200
    body = lst.json()
    assert body["total"] >= 1
    assert any(item["thread_id"] == tid for item in body["items"])

    # Safe projection must never expose raw checkpoint internals or secrets
    raw_json = str(body)
    assert "checkpoint_ns" not in raw_json
    assert "CLINICIAN_AUTH_TOKENS" not in raw_json

    # RBAC remains enforced on mutating workflow endpoints
    assert api_client.post(f"/api/ai/workflow/{tid}/approve", json={}).status_code == 401
    filtered_empty = api_client.get("/api/ai/workflows?study_id=STUDY-DOES-NOT-EXIST")
    assert filtered_empty.status_code == 200
    assert filtered_empty.json()["total"] == 0
