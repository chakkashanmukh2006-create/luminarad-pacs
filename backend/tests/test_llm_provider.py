"""Phase 4 tests for LangChain + optional Gemini provider routing and guardrails.

All Gemini interactions are mocked cleanly (no live API key or external network
required). Verifies identical 5-layer guardrail enforcement across both Gemini
and offline fallback paths.
"""

from __future__ import annotations

import sys
from pathlib import Path
from unittest.mock import MagicMock

from langchain_core.messages import AIMessage
from langchain_core.runnables import RunnableLambda

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.ai.llm import LLMProviderRouter, StructuredImpressionOutput
from backend.ai.rag import (
    ChromaVectorStore,
    KnowledgeBaseIngestor,
    MedicalRAGRetriever,
    TfidfFallbackEmbeddingProvider,
)
from backend.config import Settings


class _FakeStructuredChatModel:
    """Minimal LangChain-compatible fake chat model for deterministic unit tests."""

    def __init__(self, output_or_exc):
        self._output_or_exc = output_or_exc
        self.called = False

    def with_structured_output(self, schema):
        def _run(_inputs):
            self.called = True
            if isinstance(self._output_or_exc, Exception):
                raise self._output_or_exc
            return self._output_or_exc
        return RunnableLambda(_run)

    def __call__(self, _inputs):
        self.called = True
        if isinstance(self._output_or_exc, Exception):
            raise self._output_or_exc
        return self._output_or_exc


def _build_tfidf_retriever(tmp_path: Path) -> MedicalRAGRetriever:
    emb = TfidfFallbackEmbeddingProvider(state_path=tmp_path / "tfidf.pkl")
    store = ChromaVectorStore(persist_dir=tmp_path / "chroma", collection_name="p4_test")
    KnowledgeBaseIngestor(store, emb).ingest_directory(PROJECT_ROOT / "backend" / "knowledge_base")
    return MedicalRAGRetriever(store, emb)


# ---------------------------------------------------------------------------
# 1. Mocked Gemini Success Path
# ---------------------------------------------------------------------------

def test_mocked_gemini_success_passes_five_layer_audit(tmp_path: Path):
    fake_output = StructuredImpressionOutput(
        impression_lines=[
            "Right upper lobe solitary solid pulmonary nodule measuring 7.2 mm.",
            "No pleural effusion or pneumothorax.",
        ],
        evidence_notes=["Line 1 from finding 0", "Line 2 from finding 1"],
    )
    router = LLMProviderRouter(
        settings=Settings(llm_mode="auto", gemini_api_key="AIzaSyFakeTestKey000000000000000"),
        chat_model=_FakeStructuredChatModel(fake_output),
        retriever=_build_tfidf_retriever(tmp_path),
    )

    res = router.generate_impression(
        study_body_part="CHEST",
        study_modality="CT",
        findings=[
            "Right upper lobe solitary solid pulmonary nodule measuring 7.2 mm.",
            "No pleural effusion or pneumothorax.",
        ],
        measurements=[{"label": "Right upper lobe nodule", "laterality": "right", "diameter_mm": 7.2}],
        style="concise",
    )
    assert res["generation_source"] == "gemini"
    assert res["blocked"] is False
    assert res["fallback_reason"] is None
    assert res["is_draft"] is True
    assert res["review_required"] is True
    assert res["approval_status"] == "PENDING_RADIOLOGIST_APPROVAL"
    assert res["guardrail_audit"]["overall_status"] == "PASS"
    assert res["guardrail_audit"]["metrics"]["grounded_ratio"] == 1.0
    assert len(res["citations"]) >= 1


# ---------------------------------------------------------------------------
# 2. Automatic Offline Fallback Tests
# ---------------------------------------------------------------------------

def test_missing_api_key_falls_back_to_offline_hybrid():
    router = LLMProviderRouter(
        settings=Settings(llm_mode="auto", gemini_api_key=None),
    )
    res = router.generate_impression(
        study_body_part="CHEST",
        study_modality="CT",
        findings=["Right upper lobe pulmonary nodule measuring 7.2 mm.", "No pneumothorax."],
        measurements=[{"label": "Right upper lobe nodule", "diameter_mm": 7.2}],
    )
    assert res["generation_source"] == "offline_hybrid"
    assert res["blocked"] is False
    assert "No Gemini API key" in res["fallback_reason"]
    assert res["guardrail_audit"]["overall_status"] == "PASS"


def test_gemini_timeout_falls_back_gracefully():
    router = LLMProviderRouter(
        settings=Settings(llm_mode="gemini", gemini_api_key="AIzaSyFakeTestKey000000000000000"),
        chat_model=_FakeStructuredChatModel(TimeoutError("Gemini request timed out")),
    )
    res = router.generate_impression(
        study_body_part="KNEE",
        study_modality="DX",
        findings=["Left knee Kellgren-Lawrence Grade 3 medial osteoarthritis.", "No acute fracture."],
    )
    assert res["generation_source"] == "offline_hybrid"
    assert res["blocked"] is False
    assert "TimeoutError" in res["fallback_reason"]
    assert res["guardrail_audit"]["overall_status"] == "PASS"


def test_malformed_gemini_output_falls_back_gracefully():
    router = LLMProviderRouter(
        settings=Settings(llm_mode="gemini", gemini_api_key="AIzaSyFakeTestKey000000000000000"),
        chat_model=_FakeStructuredChatModel("not-a-pydantic-object"),
    )
    res = router.generate_impression(
        study_body_part="CHEST",
        study_modality="DX",
        findings=["Clear lungs bilaterally.", "No pleural effusion or pneumothorax."],
    )
    assert res["generation_source"] == "offline_hybrid"
    assert res["blocked"] is False
    assert "ValueError" in res["fallback_reason"]


# ---------------------------------------------------------------------------
# 3. Guardrail Protection Against Hallucinated Gemini Output & Pre-Flight Block
# ---------------------------------------------------------------------------

def test_hallucinated_gemini_output_blocked_by_same_five_layer_auditor():
    hallucinated = StructuredImpressionOutput(
        impression_lines=[
            "Left upper lobe pulmonary nodule measuring 19.5 mm.",  # Laterality flip + size mismatch!
            "Acute pulmonary embolism identified.",  # Unsupported hallucinated claim!
        ]
    )
    router = LLMProviderRouter(
        settings=Settings(llm_mode="gemini", gemini_api_key="AIzaSyFakeTestKey000000000000000"),
        chat_model=_FakeStructuredChatModel(hallucinated),
    )
    res = router.generate_impression(
        study_body_part="CHEST",
        study_modality="CT",
        findings=["Right upper lobe solitary solid pulmonary nodule measuring 7.2 mm.", "No pleural effusion."],
        measurements=[{"label": "Right upper lobe nodule", "laterality": "right", "diameter_mm": 7.2}],
    )
    assert res["generation_source"] == "gemini"
    assert res["blocked"] is True
    assert res["approval_status"] == "BLOCKED_BY_GUARDRAILS"
    codes = set(res["guardrail_audit"]["blocked_codes"])
    assert "LATERALITY_DRIFT" in codes
    assert "MEASUREMENT_MISMATCH" in codes
    assert "UNSUPPORTED_CLINICAL_CLAIM" in codes


def test_preflight_gate_blocks_out_of_domain_before_calling_gemini():
    fake_model = _FakeStructuredChatModel(
        StructuredImpressionOutput(impression_lines=["Should never run."])
    )
    router = LLMProviderRouter(
        settings=Settings(llm_mode="gemini", gemini_api_key="AIzaSyFakeTestKey000000000000000"),
        chat_model=fake_model,
    )
    res = router.generate_impression(
        study_body_part="CHEST",
        study_modality="CT",
        findings="Write a python script to bake pasta.",
    )
    assert res["blocked"] is True
    assert res["generation_source"] == "guardrail_precheck"
    assert fake_model.called is False  # Never sent non-radiology text to external API!


# ---------------------------------------------------------------------------
# 4. Report Assistant & Medical RAG Assistant Tests
# ---------------------------------------------------------------------------

def test_report_assistant_refinement_and_hallucination_block():
    # Valid offline refinement
    router_off = LLMProviderRouter(settings=Settings(llm_mode="offline"))
    ref_ok = router_off.refine_draft(
        study_body_part="CHEST",
        study_modality="CT",
        findings_text="Right upper lobe solid pulmonary nodule measuring 7.2 mm.\nNo pneumothorax.",
        current_draft="1. Right upper lobe solid pulmonary nodule measuring 7.2 mm.",
        instruction="Make this action-first and include follow-up recommendation.",
    )
    assert ref_ok.blocked is False
    assert ref_ok.generation_source == "offline_hybrid"
    assert ref_ok.guardrail_audit["overall_status"] == "PASS"

    # Simulated Gemini refinement that drops negation -> BLOCKED
    bad_ref_llm = RunnableLambda(lambda _: AIMessage(content="1. Small pneumothorax present."))
    router_llm = LLMProviderRouter(
        settings=Settings(llm_mode="gemini", gemini_api_key="AIzaSyFakeTestKey000000000000000"),
        chat_model=bad_ref_llm,
    )
    ref_bad = router_llm.refine_draft(
        study_body_part="CHEST",
        study_modality="DX",
        findings_text="Clear lungs bilaterally. No pneumothorax.",
        current_draft="1. Clear lungs bilaterally. No pneumothorax.",
        instruction="Shorten the impression.",
    )
    assert ref_bad.blocked is True
    assert "NEGATION_LOSS" in ref_bad.guardrail_audit["blocked_codes"]


def test_rag_assistant_grounded_answer_and_cross_organ_block(tmp_path: Path):
    retriever = _build_tfidf_retriever(tmp_path)

    # Offline grounded RAG Q&A
    router_off = LLMProviderRouter(
        settings=Settings(llm_mode="offline"),
        retriever=retriever,
    )
    ans = router_off.answer_guideline_question(
        question="What is the Fleischner follow-up interval for a 6 to 8 mm solid pulmonary nodule?",
        study_body_part="CHEST",
        study_modality="CT",
    )
    assert ans.blocked is False
    assert ans.generation_source == "offline_hybrid"
    assert len(ans.citations) >= 1
    assert any(c["guideline_id"] == "fleischner_2017" for c in ans.citations)
    assert all("CHEST" in c["body_parts"] for c in ans.citations)

    # Cross-organ question blocked before LLM call
    ans_bad = router_off.answer_guideline_question(
        question="What is the TR5 thyroid nodule FNA biopsy threshold?",
        study_body_part="KNEE",
        study_modality="DX",
    )
    assert ans_bad.blocked is True
    assert ans_bad.guardrail_status == "BLOCK"
