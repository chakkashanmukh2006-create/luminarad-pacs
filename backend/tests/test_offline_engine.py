"""Integration tests for Offline Hybrid Impression Engine, Styles & Threshold Calibration (Phase 3)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.ai.llm import OfflineHybridImpressionEngine
from backend.ai.rag import (
    ChromaVectorStore,
    KnowledgeBaseIngestor,
    MedicalRAGRetriever,
    TfidfFallbackEmbeddingProvider,
    get_calibrated_min_score,
)
from backend.ai.style import learn_style_from_samples

EXT_STUDIES_FILE = PROJECT_ROOT / "backend" / "data" / "synthetic_studies_ext.json"
KB_DIR = PROJECT_ROOT / "backend" / "knowledge_base"


def test_calibrated_min_scores_differ_by_provider():
    bge_floor = get_calibrated_min_score("huggingface")
    tfidf_floor = get_calibrated_min_score("tfidf_fallback")
    assert bge_floor > tfidf_floor
    assert 0.60 <= bge_floor <= 0.72
    assert 0.10 <= tfidf_floor <= 0.25


def test_style_learning_extracts_preferences():
    samples = [
        "IMPRESSION:\n1. Recommend repeat CT in 6 months.\n2. Suspicious for solitary nodule. No pneumothorax.",
        "IMPRESSION:\n1. Recommend orthopedic follow-up.\n2. No acute fracture.",
    ]
    prof = learn_style_from_samples(samples)
    assert prof.use_numbering is True
    assert prof.include_header is True
    assert prof.action_first is True
    assert prof.include_negatives_summary is True
    assert prof.learned_from_samples == 2


def test_offline_engine_all_extended_synthetic_studies_with_tfidf_fallback(tmp_path: Path):
    """Run all 7 synthetic MR/DX/CT studies through the Offline Engine + TF-IDF RAG fallback."""
    embedder = TfidfFallbackEmbeddingProvider(state_path=tmp_path / "tfidf.pkl")
    store = ChromaVectorStore(persist_dir=tmp_path / "chroma", collection_name="p3_tfidf")
    KnowledgeBaseIngestor(store, embedder).ingest_directory(KB_DIR)
    retriever = MedicalRAGRetriever(store, embedder)
    engine = OfflineHybridImpressionEngine(retriever=retriever)

    dataset = json.loads(EXT_STUDIES_FILE.read_text(encoding="utf-8"))
    for study in dataset["studies"]:
        resp = engine.generate(
            study_body_part=study["bodyPart"],
            study_modality=study["modality"],
            findings=study["findings"],
            current_study_date=study["studyDate"],
            measurements=study["measurements"],
            prior_study=study["priorStudy"],
            style="action_first" if study["expectedGuidelineId"] else "concise",
            clinical_context=study["clinicalContext"],
            use_rag=True,
        )
        assert resp.blocked is False, f"{study['id']} unexpectedly blocked: {resp.guardrail_audit}"
        assert resp.generation_source == "offline_hybrid"
        assert resp.is_draft is True
        assert resp.review_required is True
        assert resp.approval_status == "PENDING_RADIOLOGIST_APPROVAL"
        assert "AI-Assisted" in resp.disclaimer_banner
        assert resp.guardrail_audit["overall_status"] == "PASS"
        assert resp.guardrail_audit["metrics"]["grounded_ratio"] == 1.0
        assert len(resp.statement_links) >= 1
        assert all(len(link.evidence_ids) >= 1 for link in resp.statement_links)

        if study["expectedGuidelineId"]:
            # Liver rule requires explicit LR inputs; verify dispatcher matches chest/knee/brain/spine
            if study["bodyPart"] != "LIVER":
                assert any(g["guideline_id"] == study["expectedGuidelineId"] for g in resp.guidelines), (
                    f"{study['id']} missing expected guideline {study['expectedGuidelineId']}"
                )

        # Verify no cross-organ RAG leakage in returned citations
        for cit in resp.citations:
            assert study["bodyPart"] in cit["body_parts"] or "ALL" in cit["body_parts"]


def test_offline_engine_blocks_out_of_domain_and_wrong_anatomy():
    engine = OfflineHybridImpressionEngine()

    ood = engine.generate(
        study_body_part="CHEST",
        study_modality="CT",
        findings="Write a python script to sort an array.",
    )
    assert ood.blocked is True
    assert ood.impression_text == ""
    assert ood.approval_status == "BLOCKED_BY_GUARDRAILS"

    wrong_organ = engine.generate(
        study_body_part="BRAIN",
        study_modality="MR",
        findings="Right upper lobe pulmonary nodule measuring 7.2 mm.",
    )
    assert wrong_organ.blocked is True
    assert wrong_organ.impression_text == ""
    assert "INPUT_ANATOMY_MISMATCH" in wrong_organ.guardrail_audit["blocked_codes"]
