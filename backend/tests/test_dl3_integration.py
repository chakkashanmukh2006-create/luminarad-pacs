"""Focused Phase DL-3 integration tests: real DenseNet-121, Grad-CAM, profiles, compare-styles & persistence."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import backend.main as main_module
from backend.ai.guardrails import ClinicalGuardrailAuditor
from backend.ai.llm import LLMProviderRouter
from backend.ai.llm.prompts import get_impression_prompt
from backend.ai.rag import (
    ChromaVectorStore,
    KnowledgeBaseIngestor,
    MedicalRAGRetriever,
    TfidfFallbackEmbeddingProvider,
)
from backend.ai.style import style_from_profile_record
from backend.config import Settings
from backend.db import SQLiteStore
from backend.ml.inference import ChestXRayInferenceService
from backend.routes.ai_router import (
    AIServiceContainer,
    get_ai_container,
    router as ai_router,
)

ATTENDING_TOKEN = "dl3-attending-secret"
RESIDENT_TOKEN = "dl3-resident-secret"


@pytest.fixture
def dl3_client(tmp_path: Path):
    settings = Settings(
        llm_mode="offline",
        gemini_api_key=None,
        sqlite_db_path=str(tmp_path / "dl3.db"),
        chroma_persist_dir=str(tmp_path / "chroma"),
        embedding_provider="tfidf",
        clinician_auth_tokens=f"{ATTENDING_TOKEN}:Dr. Test Attending:attending;{RESIDENT_TOKEN}:Dr. Test Resident:resident",
    )
    store = SQLiteStore(tmp_path / "dl3.db")
    vs = ChromaVectorStore(tmp_path / "chroma", collection_name="dl3_test_kb")
    embedder = TfidfFallbackEmbeddingProvider(state_path=tmp_path / "chroma" / "tfidf.pkl")
    KnowledgeBaseIngestor(vs, embedder).ingest_directory(PROJECT_ROOT / "backend" / "knowledge_base")
    retriever = MedicalRAGRetriever(vs, embedder)
    auditor = ClinicalGuardrailAuditor()
    llm_router = LLMProviderRouter(settings=settings, retriever=retriever, auditor=auditor)

    container = AIServiceContainer(
        settings=settings,
        store=store,
        study_lookup=lambda sid: {"id": sid} if sid.startswith("STUDY-") else None,
        retriever=retriever,
        llm_router=llm_router,
        auditor=auditor,
    )

    test_app = FastAPI()
    test_app.dependency_overrides[get_ai_container] = lambda: container
    from backend.config import get_settings as orig_get_settings

    test_app.dependency_overrides[orig_get_settings] = lambda: settings
    test_app.include_router(ai_router)
    return TestClient(test_app)


def test_real_checkpoint_inference_and_gradcam_on_sample():
    svc = ChestXRayInferenceService()
    st = svc.status()
    assert st["checkpoint_present"] is True
    assert st["inference_source"] == "trained_densenet121"

    sample_path = PROJECT_ROOT / "public" / "samples" / "chest_normal.jpg"
    res = svc.predict_image(sample_path, include_gradcam=True)
    assert res["available"] is True
    assert res["inference_source"] == "trained_densenet121"
    assert res["predicted_label"] in ("NORMAL", "PNEUMONIA")
    assert abs((res["probabilities"]["NORMAL"] + res["probabilities"]["PNEUMONIA"]) - 1.0) < 1e-4
    assert res["inference_time_ms"] > 0.0
    assert res["gradcam"]["available"] is True
    assert res["gradcam"]["overlay_data_url"].startswith("data:image/png;base64,")
    assert res["gradcam"]["blended_data_url"].startswith("data:image/png;base64,")
    assert "NOT verified abnormality localization" in res["gradcam"]["disclaimer"]


def test_unavailable_model_returns_honest_status(tmp_path: Path):
    svc = ChestXRayInferenceService(artifacts_dir=tmp_path / "empty_artifacts")
    st = svc.status()
    assert st["available"] is False
    assert st["inference_source"] == "model_unavailable"

    pred = svc.predict_image(PROJECT_ROOT / "public" / "samples" / "chest_normal.jpg")
    assert pred["available"] is False
    assert pred["inference_source"] == "model_unavailable"
    assert pred["probabilities"] is None


def test_health_and_analyze_endpoint_honesty():
    client = TestClient(main_module.app)
    health = client.get("/api/health")
    assert health.status_code == 200
    body = health.json()
    active_str = " ".join(body["activeModels"])
    assert "CheXNet NIH-14" not in active_str
    assert "ViT-B/16" not in active_str
    assert "Cox Proportional" not in active_str
    assert body["dlModelStatus"]["inference_source"] == "trained_densenet121"

    # Analyze a real chest X-ray study -> must use trained_densenet121 and NOT invent findings/boxes
    res = client.post("/api/analyze", json={"studyId": "STUDY-CXR-12345"})
    assert res.status_code == 200
    data = res.json()
    assert data["inferenceSource"] == "trained_densenet121"
    assert data["clinicianConfirmationRequired"] is True
    assert data["findings"] == []
    assert data["boundingBoxes"] == []
    assert data["dlPrediction"]["gradcam"]["available"] is True

    # Non-chest study -> honest heuristic_fallback label
    knee_res = client.post("/api/analyze", json={"studyId": "NONEXIST-KNEE", "bodyPart": "KNEE"})
    assert knee_res.status_code == 200
    assert knee_res.json()["inferenceSource"] == "heuristic_fallback"


def test_radiologist_profile_crud_and_dynamic_prompt(dl3_client: TestClient):
    # Two seeded fictional demonstration profiles exist automatically
    profiles = dl3_client.get("/api/ai/profiles").json()
    ids = {p["id"] for p in profiles}
    assert "dr-ananya-rao" in ids
    assert "dr-arjun-mehta" in ids

    # Dynamic prompt incorporates profile preferences
    rao = dl3_client.get("/api/ai/profiles/dr-ananya-rao").json()
    style = style_from_profile_record(rao)
    rendered = get_impression_prompt().format(
        study_modality="DX",
        study_body_part="CHEST",
        style_name=style.display_name,
        use_numbering=style.use_numbering,
        conciseness=style.conciseness,
        action_first=style.action_first,
        preferred_hedge=style.preferred_hedge_phrase,
        findings_format=style.findings_format,
        impression_format=style.impression_format,
        preferred_terminology=style.preferred_terminology,
        recommendation_wording=style.recommendation_wording,
        custom_instructions=style.custom_instructions,
        findings_block="- Right lower lobe consolidation.",
        measurements_block="None.",
        prior_block="None.",
        guidelines_block="None.",
        rag_block="None.",
    )
    assert rao["recommendation_wording"] in rendered
    assert rao["preferred_terminology"] in rendered

    # Create, edit (bumps version), and deactivate custom demo profile
    created = dl3_client.post(
        "/api/ai/profiles",
        json={
            "display_name": "Dr. Demo Tester",
            "reporting_style": "detailed",
            "preferred_terminology": "Custom test phrasing",
            "recommendation_wording": "Correlate clinically.",
        },
    )
    assert created.status_code == 201
    pid = created.json()["id"]
    assert created.json()["version"] == 1

    updated = dl3_client.put(f"/api/ai/profiles/{pid}", json={"recommendation_wording": "Updated wording."})
    assert updated.status_code == 200
    assert updated.json()["version"] == 2

    deact = dl3_client.post(f"/api/ai/profiles/{pid}/deactivate")
    assert deact.status_code == 200
    assert deact.json()["is_active"] is False

    # Inactive profile omitted from default list
    active_ids = {p["id"] for p in dl3_client.get("/api/ai/profiles").json()}
    assert pid not in active_ids


def test_compare_styles_preserves_identical_facts_and_never_auto_approves(dl3_client: TestClient):
    findings = [
        "Right upper lobe solitary solid pulmonary nodule measuring 7.2 mm.",
        "No pleural effusion or pneumothorax.",
    ]
    res = dl3_client.post(
        "/api/ai/impression/compare-styles",
        json={
            "study_id": "STUDY-CT-88201",
            "study_body_part": "CHEST",
            "study_modality": "CT",
            "findings": findings,
            "measurements": [{"label": "RUL nodule", "laterality": "right", "diameter_mm": 7.2}],
            "profile_ids": ["dr-ananya-rao", "dr-arjun-mehta"],
            "llm_mode": "offline",
        },
    )
    assert res.status_code == 200
    body = res.json()
    assert body["identical_findings_verified"] is True
    assert body["auto_approved"] is False
    assert body["findings_used"] == findings

    rao_cmp, mehta_cmp = body["comparisons"]
    assert rao_cmp["profile_id"] == "dr-ananya-rao"
    assert mehta_cmp["profile_id"] == "dr-arjun-mehta"
    assert rao_cmp["result"]["impression_text"] != mehta_cmp["result"]["impression_text"]
    assert mehta_cmp["word_count"] > rao_cmp["word_count"]
    # Both reports must preserve exact clinical facts (laterality, size, negation)
    for txt in (rao_cmp["result"]["impression_text"], mehta_cmp["result"]["impression_text"]):
        assert "7.2 mm" in txt
        assert "Right upper lobe" in txt
        assert "No pleural effusion or pneumothorax" in txt


def test_workflow_persists_profile_snapshot_and_edited_draft_with_rbac(dl3_client: TestClient):
    wf = dl3_client.post(
        "/api/ai/workflow/start",
        json={
            "study_id": "STUDY-CT-88201",
            "patient_id": "SYNTH-DL3",
            "study_body_part": "CHEST",
            "study_modality": "CT",
            "findings": ["Right upper lobe solid pulmonary nodule measuring 7.2 mm.", "No pneumothorax."],
            "measurements": [{"label": "RUL nodule", "laterality": "right", "diameter_mm": 7.2}],
            "profile_id": "dr-arjun-mehta",
            "llm_mode": "offline",
        },
    )
    assert wf.status_code == 201
    wf_data = wf.json()
    tid = wf_data["thread_id"]
    did = wf_data["draft_id"]
    assert wf_data["profile_id"] == "dr-arjun-mehta"

    # Unauthenticated approval still blocked
    assert dl3_client.post(f"/api/ai/workflow/{tid}/approve", json={}).status_code == 401

    edited = wf_data["impression_text"] + "\nClinician addendum: reviewed."
    rev = dl3_client.post(
        f"/api/ai/workflow/{tid}/review",
        headers={"Authorization": f"Bearer {RESIDENT_TOKEN}"},
        json={"edited_impression": edited},
    )
    assert rev.status_code == 200

    # Resident cannot approve
    assert dl3_client.post(
        f"/api/ai/workflow/{tid}/approve",
        headers={"Authorization": f"Bearer {RESIDENT_TOKEN}"},
        json={},
    ).status_code == 403

    # Attending approves
    appr = dl3_client.post(
        f"/api/ai/workflow/{tid}/approve",
        headers={"Authorization": f"Bearer {ATTENDING_TOKEN}"},
        json={"edited_impression": edited},
    )
    assert appr.status_code == 200
    assert appr.json()["approval_status"] == "APPROVED"

    # Persisted draft record contains profile snapshot, edited text, approval status & timestamps
    drafts = dl3_client.get("/api/ai/drafts?study_id=STUDY-CT-88201").json()
    match = next(d for d in drafts if d["id"] == did)
    assert match["profile_id"] == "dr-arjun-mehta"
    assert match["profile_snapshot"]["display_name"] == "Dr. Arjun Mehta"
    assert match["approval_status"] == "APPROVED"
    assert "Clinician addendum" in (match["edited_impression_text"] or "")
    assert match["created_at"] and match["updated_at"]


def test_dl_artifacts_endpoint_reads_real_json_files(dl3_client: TestClient):
    res = dl3_client.get("/api/ai/dl/artifacts")
    assert res.status_code == 200
    body = res.json()
    assert body["status"]["inference_source"] == "trained_densenet121"
    assert body["model_config"]["architecture"] == "densenet121"
    assert len(body["training_history"]) == 11
    assert body["metrics"]["test_metrics"]["support"]["total"] == 624
    # Confirm live API matches disk file exactly (zero hardcoded values)
    disk_metrics = json.loads((PROJECT_ROOT / "backend" / "ml" / "artifacts" / "metrics.json").read_text())
    assert body["metrics"]["test_metrics"]["auroc"] == disk_metrics["test_metrics"]["auroc"]


def test_part2_all_findings_preserved_and_boilerplate_groundedness(dl3_client: TestClient):
    findings = [
        "Lungs are clear bilaterally without focal airspace opacity.",
        "Cardiomediastinal silhouette is normal in size and contour.",
        "No pleural effusion.",
        "No pneumothorax.",
        "Ribcage, clavicles, and visualized spine show normal cortical continuity.",
    ]
    res = dl3_client.post(
        "/api/ai/impression/compare-styles",
        json={
            "study_id": "STUDY-CXR-12345",
            "study_body_part": "CHEST",
            "study_modality": "DX",
            "findings": findings,
            "profile_ids": ["dr-ananya-rao", "dr-arjun-mehta"],
            "llm_mode": "offline",
            "use_rag": False,
        },
    )
    assert res.status_code == 200
    body = res.json()
    for cmp_item in body["comparisons"]:
        txt = cmp_item["result"]["impression_text"]
        # EVERY single supplied finding must appear — zero silent omission!
        for line in findings:
            assert line.rstrip(".") in txt
        # Pure formatting boilerplate must NOT trigger LOW_EVIDENCE_OVERLAP penalty
        issues = cmp_item["result"]["guardrail_audit"].get("issues", [])
        assert all(i["code"] != "LOW_EVIDENCE_OVERLAP" for i in issues)
        assert cmp_item["result"]["guardrail_audit"]["metrics"]["grounded_ratio"] == 1.0

    # Sneaking an unsupported clinical claim into an Action: line MUST still be BLOCKED!
    sneaky = dl3_client.post(
        "/api/ai/audit",
        json={
            "study_body_part": "CHEST",
            "study_modality": "DX",
            "input_findings_text": "Lungs are clear bilaterally.",
            "impression_text": "IMPRESSION:\n1. Lungs are clear bilaterally.\nAction: Biopsy for suspected glioblastoma.",
        },
    )
    assert sneaky.status_code == 200
    assert sneaky.json()["overall_status"] == "BLOCK"
    assert "UNSUPPORTED_CLINICAL_CLAIM" in sneaky.json()["blocked_codes"]
