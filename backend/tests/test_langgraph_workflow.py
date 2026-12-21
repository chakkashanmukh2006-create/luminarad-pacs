"""Comprehensive Phase 5 tests for LangGraph stateful workflow & optional HF NER.

Covers every required scenario:
1. Complete graph execution (offline & mocked Gemini paths) + RAG integration.
2. Pre-flight domain/anatomy blocking (never hits LLM or human gate).
3. Auto-repair success (hallucinated draft repaired in 1 attempt).
4. Auto-repair failure (max 1 attempt enforced — NO infinite retry loop!).
5. Interrupt at PENDING_RADIOLOGIST_APPROVAL (never auto-approves!).
6. Resume after simulated backend restart (brand-new service instance on same SQLite DBs).
7. Clinician editing + full 5-layer re-auditing (stays paused until explicit sign-off).
8. Critical flag blocking approval unless named clinician + valid override reason supplied.
9. Rejection flow & audit trail persistence.
10. Duplicate approval rejection & invalid/unknown thread_id handling.
11. Strict workflow thread isolation (no cross-study state leakage).
12. Optional HF biomedical NER adapter (disabled by default, fallback on failure, never overrides metadata).
"""

from __future__ import annotations

import sys
from pathlib import Path
from unittest.mock import patch

import pytest
from langchain_core.messages import AIMessage
from langchain_core.runnables import RunnableLambda

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.ai.graph import (
    MAX_AUTO_REPAIR_ATTEMPTS,
    RadiologyWorkflowService,
    WorkflowNotFoundError,
    WorkflowStateConflictError,
)
from backend.ai.hf_models import BiomedicalNERAdapter
from backend.ai.llm import LLMProviderRouter, StructuredImpressionOutput
from backend.ai.rag import (
    ChromaVectorStore,
    KnowledgeBaseIngestor,
    MedicalRAGRetriever,
    TfidfFallbackEmbeddingProvider,
)
from backend.config import Settings
from backend.db import SQLiteStore


class _SeqFakeChatModel:
    """Fake LangChain model returning scripted outputs in sequence."""

    def __init__(self, structured_outputs, text_outputs=None):
        self._structured = list(structured_outputs)
        self._texts = list(text_outputs or [])
        self.calls = 0

    def with_structured_output(self, _schema):
        def _run(_inp):
            self.calls += 1
            if self._structured:
                return self._structured.pop(0)
            raise RuntimeError("No scripted structured output left")
        return RunnableLambda(_run)

    def __call__(self, _inp):
        self.calls += 1
        if self._texts:
            return self._texts.pop(0)
        return AIMessage(content="1. Right upper lobe pulmonary nodule measuring 7.2 mm.")


def _make_service(
    tmp_path: Path,
    *,
    chat_model=None,
    llm_mode: str = "offline",
    with_rag: bool = True,
    ner_adapter=None,
) -> RadiologyWorkflowService:
    settings = Settings(
        llm_mode=llm_mode,
        gemini_api_key="AIzaSyFakeTestKey000000000000000" if llm_mode != "offline" else None,
        sqlite_db_path=str(tmp_path / "app.db"),
    )
    store = SQLiteStore(tmp_path / "app.db")
    retriever = None
    if with_rag:
        emb = TfidfFallbackEmbeddingProvider(state_path=tmp_path / "tfidf.pkl")
        vs = ChromaVectorStore(persist_dir=tmp_path / "chroma", collection_name="wf_test")
        if vs.count() == 0:
            KnowledgeBaseIngestor(vs, emb).ingest_directory(PROJECT_ROOT / "backend" / "knowledge_base")
        retriever = MedicalRAGRetriever(vs, emb)

    router = LLMProviderRouter(
        settings=settings,
        chat_model=chat_model,
        retriever=retriever,
    )
    return RadiologyWorkflowService(
        settings=settings,
        store=store,
        checkpoint_db_path=tmp_path / "checkpoints.db",
        llm_router=router,
        retriever=retriever,
        ner_adapter=ner_adapter,
    )


# ---------------------------------------------------------------------------
# 1. Offline & Gemini Full Graph Execution + RAG + Interrupt + Restart Resume
# ---------------------------------------------------------------------------

def test_complete_offline_workflow_interrupt_edit_restart_and_approve(tmp_path: Path):
    svc = _make_service(tmp_path, llm_mode="offline")

    started = svc.start_workflow(
        study_id="SYN-CT-NODULE-01",
        patient_id="SYN-PAT-001",
        study_body_part="CHEST",
        study_modality="CT",
        findings=[
            "Right upper lobe solitary solid pulmonary nodule measuring 7.2 mm.",
            "No pleural effusion or pneumothorax.",
        ],
        current_study_date="2026-12-01",
        measurements=[{"label": "Right upper lobe pulmonary nodule", "laterality": "right", "diameter_mm": 7.2}],
        prior_study={
            "id": "SYN-PRIOR-01",
            "bodyPart": "CHEST",
            "studyDate": "2026-06-01",
            "findings": ["Right upper lobe solitary solid pulmonary nodule measuring 5.6 mm."],
            "measurements": [{"label": "Right upper lobe pulmonary nodule", "laterality": "right", "diameter_mm": 5.6}],
        },
        clinical_context={"risk_level": "high"},
    )
    tid = started["thread_id"]
    st = started["state"]

    assert started["is_paused"] is True
    assert started["next_nodes"] == ["human_review_gate"]
    assert st["is_draft"] is True
    assert st["review_required"] is True
    assert st["approval_status"] == "PENDING_RADIOLOGIST_APPROVAL"
    assert st["guardrail_status"] == "PASS"
    assert st["prior_comparison"]["comparison_status"] == "COMPARED"
    assert len(st["rag_citations"]) >= 1
    assert any(g["guideline_id"] == "fleischner_2017" for g in st["guidelines"])
    assert st["repair_attempts"] == 0
    assert st["ner_entities"]["source"] == "deterministic_lexicon"

    # Simulate COMPLETE backend restart (close & recreate fresh service on same SQLite files!)
    svc.close()
    svc_restarted = _make_service(tmp_path, llm_mode="offline", with_rag=False)

    reloaded = svc_restarted.get_workflow_state(tid)
    assert reloaded["is_paused"] is True
    assert reloaded["state"]["approval_status"] == "PENDING_RADIOLOGIST_APPROVAL"

    # Clinician edits draft -> must re-audit and STAY paused (never auto-approve!)
    edited = svc_restarted.resume_with_review(
        tid,
        action="edit",
        clinician_name="Dr. S. Patel, MD",
        edited_impression=(
            "IMPRESSION:\n"
            "1. Right upper lobe solitary solid pulmonary nodule measuring 7.2 mm (increased from 5.6 mm).\n"
            "2. No pleural effusion or pneumothorax."
        ),
    )
    assert edited["is_paused"] is True
    assert edited["state"]["approval_status"] == "PENDING_RADIOLOGIST_APPROVAL"
    assert edited["state"]["guardrail_status"] == "PASS"
    assert edited["state"]["generation_source"] == "clinician_edited_draft"

    # Explicit approval finalizes and persists audit history
    approved = svc_restarted.resume_with_review(
        tid,
        action="approve",
        clinician_name="Dr. S. Patel, MD",
    )
    assert approved["is_paused"] is False
    assert approved["state"]["approval_status"] == "APPROVED"
    assert approved["state"]["clinician_name"] == "Dr. S. Patel, MD"

    # Duplicate approval must fail safely!
    with pytest.raises(WorkflowStateConflictError):
        svc_restarted.resume_with_review(tid, action="approve", clinician_name="Dr. S. Patel, MD")

    # Audit trail persisted in SQLite
    logs = svc_restarted.store.list_audit_logs(study_id="SYN-CT-NODULE-01")
    event_types = {l["event_type"] for l in logs}
    assert "DRAFT_EDITED_AND_REAUDITED" in event_types
    assert "DRAFT_APPROVED" in event_types
    svc_restarted.close()


def test_gemini_workflow_path_and_auto_repair_success(tmp_path: Path):
    # First generation hallucinates laterality flip (Left vs Right); repair succeeds cleanly!
    fake_llm = _SeqFakeChatModel(
        structured_outputs=[
            StructuredImpressionOutput(impression_lines=[
                "Left upper lobe pulmonary nodule measuring 7.2 mm.",  # Bad laterality!
                "No pneumothorax.",
            ])
        ],
        text_outputs=[
            AIMessage(content=(
                "IMPRESSION:\n"
                "1. Right upper lobe solid pulmonary nodule measuring 7.2 mm.\n"
                "2. No pneumothorax."
            ))
        ],
    )
    svc = _make_service(tmp_path, chat_model=fake_llm, llm_mode="gemini")
    started = svc.start_workflow(
        study_id="SYN-GEM-REPAIR",
        patient_id="SYN-PAT-009",
        study_body_part="CHEST",
        study_modality="CT",
        findings=["Right upper lobe solid pulmonary nodule measuring 7.2 mm.", "No pneumothorax."],
        measurements=[{"label": "Right upper lobe nodule", "laterality": "right", "diameter_mm": 7.2}],
        llm_mode="gemini",
    )
    st = started["state"]
    assert started["is_paused"] is True
    assert st["repair_attempts"] == 1
    assert st["guardrail_status"] == "PASS"
    assert "auto_repair:attempt_1" in st["history"]
    svc.close()


def test_auto_repair_failure_caps_at_one_attempt_and_blocks_approval(tmp_path: Path):
    """When BOTH initial LLM draft AND repair fail (and offline fallback mocked blocked),
    verify hard cap repair_attempts == 1 (NO infinite loop) and sign-off blocked without override!"""
    bad_llm = _SeqFakeChatModel(
        structured_outputs=[
            StructuredImpressionOutput(impression_lines=["Acute pulmonary embolism confirmed."])
        ],
        text_outputs=[
            AIMessage(content="1. Acute pulmonary embolism confirmed.")
        ],
    )
    svc = _make_service(tmp_path, chat_model=bad_llm, llm_mode="gemini", with_rag=False)

    # Also simulate offline repair unable to resolve so workflow truly tests failed repair path
    with patch.object(
        svc.llm_router.offline_engine,
        "generate",
        side_effect=RuntimeError("Offline repair disabled for test"),
    ):
        started = svc.start_workflow(
            study_id="SYN-REPAIR-FAIL",
            patient_id="SYN-PAT-010",
            study_body_part="CHEST",
            study_modality="DX",
            findings=["Clear lungs bilaterally.", "No pleural effusion."],
            llm_mode="gemini",
        )

    tid = started["thread_id"]
    st = started["state"]
    assert started["is_paused"] is True
    assert st["repair_attempts"] == MAX_AUTO_REPAIR_ATTEMPTS  # Exactly 1, never loops!
    assert st["guardrail_status"] == "BLOCK"
    assert st["approval_status"] == "PENDING_RADIOLOGIST_APPROVAL"

    # Attempting to approve without override MUST remain blocked & paused!
    blocked_try = svc.resume_with_review(
        tid,
        action="approve",
        clinician_name="Dr. K. Lee, MD",
        override_reason="short",  # < 10 chars -> invalid!
    )
    assert blocked_try["is_paused"] is True
    assert blocked_try["state"]["approval_status"] == "PENDING_RADIOLOGIST_APPROVAL"
    assert blocked_try["state"]["review_action"] == "blocked_signoff"

    # Valid clinician + documented justification allows audited override
    ok = svc.resume_with_review(
        tid,
        action="approve",
        clinician_name="Dr. K. Lee, MD",
        override_reason="Manually reviewed source radiographs; final dictation documented separately.",
    )
    assert ok["is_paused"] is False
    assert ok["state"]["approval_status"] == "APPROVED"
    assert ok["state"]["override_reason"] is not None
    svc.close()


# ---------------------------------------------------------------------------
# 2. Pre-Flight Blocking, Thread Isolation, Rejection & Invalid Thread IDs
# ---------------------------------------------------------------------------

def test_preflight_block_and_invalid_thread_and_rejection(tmp_path: Path):
    svc = _make_service(tmp_path, llm_mode="offline", with_rag=False)

    blocked = svc.start_workflow(
        study_id="SYN-OOD",
        patient_id="SYN-PAT-011",
        study_body_part="BRAIN",
        study_modality="MR",
        findings="Write a python script for stock market trading.",
    )
    assert blocked["is_paused"] is False
    assert blocked["state"]["approval_status"] == "BLOCKED_BY_GUARDRAILS"

    with pytest.raises(WorkflowStateConflictError):
        svc.resume_with_review(blocked["thread_id"], action="approve", clinician_name="Dr. X, MD")

    with pytest.raises(WorkflowNotFoundError):
        svc.get_workflow_state("WF-DOES-NOT-EXIST")

    # Reject flow
    started = svc.start_workflow(
        study_id="SYN-REJ",
        patient_id="SYN-PAT-012",
        study_body_part="KNEE",
        study_modality="DX",
        findings=["Left knee Kellgren-Lawrence Grade 3 osteoarthritis.", "No acute fracture."],
    )
    rejected = svc.resume_with_review(
        started["thread_id"],
        action="reject",
        clinician_name="Dr. M. Rao, MD",
        override_reason="Incorrect exam selected.",
    )
    assert rejected["is_paused"] is False
    assert rejected["state"]["approval_status"] == "REJECTED"
    svc.close()


def test_workflow_thread_isolation(tmp_path: Path):
    svc = _make_service(tmp_path, llm_mode="offline", with_rag=False)
    wf_chest = svc.start_workflow(
        study_id="STUDY-A",
        patient_id="PAT-A",
        study_body_part="CHEST",
        study_modality="CT",
        findings=["Right upper lobe pulmonary nodule 6.5 mm."],
    )
    wf_knee = svc.start_workflow(
        study_id="STUDY-B",
        patient_id="PAT-B",
        study_body_part="KNEE",
        study_modality="DX",
        findings=["Left knee Kellgren-Lawrence Grade 2 osteoarthritis."],
    )
    assert wf_chest["thread_id"] != wf_knee["thread_id"]
    assert wf_chest["state"]["study_body_part"] == "CHEST"
    assert wf_knee["state"]["study_body_part"] == "KNEE"
    assert "knee" not in wf_chest["state"]["impression_text"].lower()
    assert "pulmonary" not in wf_knee["state"]["impression_text"].lower()
    svc.close()


# ---------------------------------------------------------------------------
# 3. Optional Lazy-Loaded Hugging Face Biomedical NER Adapter Tests
# ---------------------------------------------------------------------------

def test_hf_ner_disabled_by_default_and_fallback_and_no_override():
    # Disabled by default -> deterministic lexicon only, zero model calls
    ner_off = BiomedicalNERAdapter(enabled=False)
    res_off = ner_off.extract("Left lower lobe pulmonary nodule measuring 8.0 mm.")
    assert res_off.source == "deterministic_lexicon"
    assert "left" in res_off.laterality_mentions
    assert "8.0 mm" in res_off.measurement_mentions

    # Load failure -> graceful deterministic fallback
    ner_fail = BiomedicalNERAdapter(
        enabled=True,
        pipeline_factory=lambda _name: (_ for _ in ()).throw(OSError("No cached HF NER")),
    )
    res_fail = ner_fail.extract("Right knee osteophytes.")
    assert res_fail.source == "deterministic_lexicon"
    assert "No cached HF NER" in (res_fail.fallback_reason or "")

    # Mocked HF NER enabled -> enriches clinical_terms WITHOUT overriding explicit metadata
    def _fake_pipe(_name):
        return lambda _txt: [
            {"entity_group": "Biological_structure", "word": "knee joint"},
            {"entity_group": "Disease_disorder", "word": "gonarthrosis"},
        ]

    ner_ok = BiomedicalNERAdapter(enabled=True, pipeline_factory=_fake_pipe)
    res_ok = ner_ok.extract("Left knee osteoarthritis.")
    assert res_ok.source == "hf_biomedical_ner+lexicon"
    assert "gonarthrosis" in res_ok.clinical_terms
    assert "left" in res_ok.laterality_mentions
