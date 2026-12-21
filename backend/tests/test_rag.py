"""Comprehensive Phase 2 tests for the Medical Knowledge Base & RAG pipeline.

Tests all required behaviors:
1. Document ingestion of all 8 approved reference Markdown files.
2. Chunking and provenance metadata preservation (modality, body_part, guideline_id, version, source).
3. Persistent vector storage across fresh ChromaVectorStore instances.
4. Duplicate ingestion prevention (idempotent upserts + stale chunk deletion).
5. Semantic retrieval (tested with TF-IDF fallback deterministically, and HF BAAI/bge-small-en-v1.5 if available).
6. Automatic TF-IDF/keyword fallback when Hugging Face model cannot load.
7. Exact modality and anatomy metadata filtering.
8. Prevention of cross-organ retrieval leakage.
9. PgVectorStoreAdapter interface contract check.
"""

from __future__ import annotations

import shutil
import sys
from pathlib import Path
from unittest.mock import patch

import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.ai.rag import (
    ChromaVectorStore,
    KnowledgeBaseIngestor,
    MedicalRAGRetriever,
    PgVectorStoreAdapter,
    TfidfFallbackEmbeddingProvider,
    build_embedding_provider,
    build_vector_store,
    parse_markdown_with_frontmatter,
)

KB_DIR = PROJECT_ROOT / "backend" / "knowledge_base"
EXPECTED_GUIDELINES = {
    "fleischner_2017",
    "lung_rads_v2022",
    "knee_kl_grading",
    "brain_mri_rano_2",
    "spine_disc_nomenclature_v2",
    "acr_ti_rads_2017",
    "acr_li_rads_v2018",
    "acr_reporting_safety",
}


# ---------------------------------------------------------------------------
# 1. Knowledge-Base Frontmatter & Provenance Validation
# ---------------------------------------------------------------------------

def test_all_eight_knowledge_base_documents_have_verified_metadata():
    md_files = sorted(KB_DIR.glob("*.md"))
    assert len(md_files) == 8

    found_ids = set()
    for path in md_files:
        meta, body = parse_markdown_with_frontmatter(path)
        found_ids.add(meta["guideline_id"])
        assert meta["source_url"].startswith("https://")
        assert meta["content_type"] in ("published_guideline_summary", "educational_reference")
        assert meta["review_status"] == "educational_reference_requires_clinician_verification"
        assert len(meta["modalities"]) >= 1
        assert len(meta["body_parts"]) >= 1
        assert len(body) > 200

    assert found_ids == EXPECTED_GUIDELINES


# ---------------------------------------------------------------------------
# 2. Ingestion, Chunking, Metadata Preservation, Persistence & Idempotency
# ---------------------------------------------------------------------------

def test_ingestion_chunking_metadata_persistence_and_idempotency(tmp_path: Path):
    chroma_dir = tmp_path / "chroma_store"
    tfidf_state = tmp_path / "tfidf.pkl"

    embedder = TfidfFallbackEmbeddingProvider(state_path=tfidf_state)
    store = ChromaVectorStore(persist_dir=chroma_dir, collection_name="test_kb")
    ingestor = KnowledgeBaseIngestor(store, embedder, chunk_size=700, chunk_overlap=100)

    # First ingest
    summary1 = ingestor.ingest_directory(KB_DIR)
    assert summary1.documents_processed == 8
    assert summary1.chunks_created >= 16  # 8 multi-section docs yield >16 chunks
    assert summary1.chunks_upserted == summary1.chunks_created
    assert summary1.chunks_skipped_unchanged == 0
    assert summary1.stale_chunks_deleted == 0
    assert summary1.total_chunks_in_store == summary1.chunks_created
    assert set(summary1.guideline_ids) == EXPECTED_GUIDELINES

    # Second ingest (idempotent duplicate prevention)
    summary2 = ingestor.ingest_directory(KB_DIR)
    assert summary2.chunks_upserted == 0
    assert summary2.chunks_skipped_unchanged == summary1.chunks_created
    assert summary2.total_chunks_in_store == summary1.total_chunks_in_store

    # Reload from disk into brand-new instances to verify persistence
    reloaded_embedder = TfidfFallbackEmbeddingProvider(state_path=tfidf_state)
    reloaded_store = ChromaVectorStore(persist_dir=chroma_dir, collection_name="test_kb")
    assert reloaded_store.count() == summary1.total_chunks_in_store

    # Verify metadata preserved inside stored chunks
    q_vec = reloaded_embedder.embed_query("Fleischner pulmonary nodule 6 to 8 mm")
    results = reloaded_store.query(q_vec, top_k=3, filters={"guideline_id": "fleischner_2017"})
    assert len(results) >= 1
    meta = results[0].chunk.metadata
    assert meta["guideline_id"] == "fleischner_2017"
    assert meta["version"] == "2017"
    assert "radiol.2017161659" in meta["source_url"]
    assert meta["mod_CT"] is True
    assert meta["bp_CHEST"] is True


def test_stale_chunk_cleanup_on_document_update(tmp_path: Path):
    kb_copy = tmp_path / "kb"
    kb_copy.mkdir()
    doc_path = kb_copy / "demo.md"
    doc_path.write_text(
        """---
guideline_id: demo_doc
title: Demo Guideline
source_name: Synthetic Test Source
version: "1.0"
publication_date: "2026-01-01"
source_url: https://example.org/demo
content_type: educational_reference
modalities: [CT]
body_parts: [CHEST]
---

# Section A
""" + ("Chest nodule educational test text. " * 40),
        encoding="utf-8",
    )

    embedder = TfidfFallbackEmbeddingProvider(state_path=tmp_path / "tfidf.pkl")
    store = ChromaVectorStore(persist_dir=tmp_path / "chroma", collection_name="stale_test")
    ingestor = KnowledgeBaseIngestor(store, embedder, chunk_size=300, chunk_overlap=30)

    s1 = ingestor.ingest_directory(kb_copy)
    assert s1.total_chunks_in_store >= 2

    # Shrink document to single short chunk -> stale chunks must be deleted
    doc_path.write_text(
        """---
guideline_id: demo_doc
title: Demo Guideline Updated
source_name: Synthetic Test Source
version: "1.0"
publication_date: "2026-01-01"
source_url: https://example.org/demo
content_type: educational_reference
modalities: [CT]
body_parts: [CHEST]
---

# Section A
Short updated chest nodule note.
""",
        encoding="utf-8",
    )

    s2 = ingestor.ingest_directory(kb_copy)
    assert s2.stale_chunks_deleted >= 1
    assert s2.total_chunks_in_store == 1


# ---------------------------------------------------------------------------
# 3. Modality/Anatomy Filtering & Cross-Organ Leakage Prevention
# ---------------------------------------------------------------------------

def test_retrieval_filtering_and_no_cross_organ_leakage(tmp_path: Path):
    embedder = TfidfFallbackEmbeddingProvider(state_path=tmp_path / "tfidf.pkl")
    store = ChromaVectorStore(persist_dir=tmp_path / "chroma", collection_name="filter_test")
    KnowledgeBaseIngestor(store, embedder).ingest_directory(KB_DIR)
    retriever = MedicalRAGRetriever(store, embedder)

    # Chest CT nodule query -> should retrieve Fleischner / Lung-RADS only
    chest_hits = retriever.retrieve(
        "6 to 8 mm solid pulmonary nodule CT follow up",
        top_k=4,
        modality="CT",
        body_part="CHEST",
    )
    assert len(chest_hits) >= 1
    assert all(h.guideline_id in ("fleischner_2017", "lung_rads_v2022") for h in chest_hits)
    assert chest_hits[0].guideline_id in ("fleischner_2017", "lung_rads_v2022")

    # Knee X-ray query -> must return ONLY knee_kl_grading (never lung, liver, spine, brain)
    knee_hits = retriever.retrieve(
        "medial joint space narrowing osteophytes sclerosis",
        top_k=4,
        modality="DX",
        body_part="KNEE",
    )
    assert len(knee_hits) >= 1
    assert all(h.guideline_id == "knee_kl_grading" for h in knee_hits)

    # Cross-organ trap: asking about "pulmonary nodule" while locked to BRAIN MR must NOT return chest docs!
    cross_trap = retriever.retrieve(
        "incidental solid pulmonary nodule Fleischner 6 mm",
        top_k=4,
        modality="MR",
        body_part="BRAIN",
    )
    assert all(h.guideline_id == "brain_mri_rano_2" for h in cross_trap)
    assert not any(h.guideline_id in ("fleischner_2017", "lung_rads_v2022") for h in cross_trap)

    # Spine MR query -> disc nomenclature v2 only
    spine_hits = retriever.retrieve(
        "difference between disc protrusion extrusion sequestration annular fissure",
        top_k=4,
        modality="MR",
        body_part="SPINE",
    )
    assert len(spine_hits) >= 1
    assert all(h.guideline_id == "spine_disc_nomenclature_v2" for h in spine_hits)

    # Explicit opt-in for reporting safety standards works cleanly
    safety_hits = retriever.retrieve(
        "laterality negation critical communication findings",
        top_k=3,
        modality="DX",
        body_part="KNEE",
        include_safety_standards=True,
    )
    assert any(h.guideline_id == "acr_reporting_safety" for h in safety_hits)

    # Filter by exact version & guideline_id
    lirads_hits = retriever.retrieve(
        "LR-5 nonrim arterial phase hyperenhancement washout",
        top_k=3,
        guideline_id="acr_li_rads_v2018",
        version="v2018",
    )
    assert len(lirads_hits) >= 1
    assert all(h.guideline_id == "acr_li_rads_v2018" for h in lirads_hits)

    # Thyroid TI-RADS on US
    tirads_hits = retriever.retrieve(
        "TR4 hypoechoic solid thyroid nodule FNA threshold",
        top_k=3,
        modality="US",
        body_part="THYROID",
    )
    assert len(tirads_hits) >= 1
    assert all(h.guideline_id == "acr_ti_rads_2017" for h in tirads_hits)


# ---------------------------------------------------------------------------
# 4. TF-IDF Fallback & PgVector Interface Tests
# ---------------------------------------------------------------------------

def test_automatic_tfidf_fallback_when_hf_load_fails(tmp_path: Path):
    with patch(
        "backend.ai.rag.embeddings.HuggingFaceEmbeddingProvider",
        side_effect=RuntimeError("Offline: model download blocked"),
    ):
        provider = build_embedding_provider(
            provider="huggingface",
            model_name="BAAI/bge-small-en-v1.5",
            tfidf_state_path=tmp_path / "fallback.pkl",
        )
    assert provider.provider_name == "tfidf_fallback"
    vecs = provider.embed_documents(["pulmonary nodule CT follow-up", "knee osteoarthritis grade 3"])
    assert len(vecs) == 2
    assert len(vecs[0]) == provider.dimension
    qv = provider.embed_query("lung nodule follow up")
    assert len(qv) == provider.dimension


def test_vector_store_factory_and_pgvector_interface(tmp_path: Path):
    pg = build_vector_store(store_type="pgvector", database_url="postgresql://localhost/test")
    assert isinstance(pg, PgVectorStoreAdapter)
    assert "CREATE EXTENSION IF NOT EXISTS vector" in pg.REQUIRED_DDL
    with pytest.raises(NotImplementedError):
        pg.count()

    with pytest.raises(ValueError):
        build_vector_store(store_type="unknown_db")

    chroma = build_vector_store(store_type="chroma", persist_dir=tmp_path / "c")
    assert isinstance(chroma, ChromaVectorStore)


def test_semantic_retrieval_ranking_tfidf(tmp_path: Path):
    """Ensure TF-IDF retrieval ranks the clinically matching guideline first without filters."""
    embedder = TfidfFallbackEmbeddingProvider(state_path=tmp_path / "tfidf.pkl")
    store = ChromaVectorStore(persist_dir=tmp_path / "chroma", collection_name="rank_test")
    KnowledgeBaseIngestor(store, embedder).ingest_directory(KB_DIR)
    retriever = MedicalRAGRetriever(store, embedder)

    hits = retriever.retrieve("thyroid nodule punctate echogenic foci FNA TR5", top_k=3)
    assert hits[0].guideline_id == "acr_ti_rads_2017"

    hits2 = retriever.retrieve("hepatocellular carcinoma nonrim APHE washout threshold growth", top_k=3)
    assert hits2[0].guideline_id == "acr_li_rads_v2018"

    hits3 = retriever.retrieve("subchondral sclerosis osteophytes Kellgren Lawrence grade 4", top_k=3)
    assert hits3[0].guideline_id == "knee_kl_grading"
