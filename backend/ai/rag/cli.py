"""CLI utility to ingest the approved knowledge base and run sample RAG queries.

Usage:
  .venv/bin/python -m backend.ai.rag.cli ingest
  .venv/bin/python -m backend.ai.rag.cli query "6 mm solid pulmonary nodule" --modality CT --body-part CHEST
  .venv/bin/python -m backend.ai.rag.cli demo
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.ai.rag import (
    KnowledgeBaseIngestor,
    MedicalRAGRetriever,
    build_embedding_provider,
    build_vector_store,
)
from backend.config import get_settings
from backend.logging_config import configure_logging


def _build_stack():
    settings = get_settings()
    configure_logging(level=settings.log_level, log_format=settings.log_format)
    tfidf_state = settings.resolved_chroma_dir / "tfidf_vectorizer.pkl"
    embedder = build_embedding_provider(
        provider=settings.embedding_provider,
        model_name=settings.hf_embedding_model,
        tfidf_state_path=tfidf_state,
    )
    store = build_vector_store(
        store_type=settings.vector_store,
        persist_dir=settings.resolved_chroma_dir,
        database_url=settings.database_url.get_secret_value() if settings.database_url else None,
    )
    return settings, embedder, store


def main() -> None:
    parser = argparse.ArgumentParser(description="LuminaRad Medical RAG CLI")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_ing = sub.add_parser("ingest", help="Ingest backend/knowledge_base Markdown documents")
    p_ing.add_argument("--force", action="store_true", help="Re-embed all chunks even if unchanged")

    p_q = sub.add_parser("query", help="Run a metadata-filtered RAG query")
    p_q.add_argument("text")
    p_q.add_argument("--modality", default=None)
    p_q.add_argument("--body-part", dest="body_part", default=None)
    p_q.add_argument("--top-k", dest="top_k", type=int, default=3)
    p_q.add_argument("--include-safety", dest="include_safety", action="store_true")

    sub.add_parser("demo", help="Ingest KB and run sample radiology & cross-organ trap queries")

    args = parser.parse_args()
    settings, embedder, store = _build_stack()
    kb_dir = PROJECT_ROOT / "backend" / "knowledge_base"

    if args.cmd == "ingest":
        summary = KnowledgeBaseIngestor(store, embedder).ingest_directory(kb_dir, force_reembed=args.force)
        print(json.dumps(summary.__dict__, indent=2))
        return

    retriever = MedicalRAGRetriever(store, embedder)

    if args.cmd == "query":
        hits = retriever.retrieve(
            args.text,
            top_k=args.top_k,
            modality=args.modality,
            body_part=args.body_part,
            include_safety_standards=args.include_safety,
        )
        print(json.dumps([h.to_dict() for h in hits], indent=2))
        return

    if args.cmd == "demo":
        summary = KnowledgeBaseIngestor(store, embedder).ingest_directory(kb_dir)
        print("=== INGEST SUMMARY ===")
        print(json.dumps(summary.__dict__, indent=2))
        print("\n=== SAMPLE QUERIES ===")
        samples = [
            ("Incidental 7 mm solid pulmonary nodule in high-risk patient follow-up", "CT", "CHEST", False),
            ("Annual lung cancer screening solid nodule 10 mm management", "CT", "CHEST", False),
            ("Severe medial joint space loss and subchondral sclerosis on knee X-ray", "DX", "KNEE", False),
            ("Difference between lumbar disc protrusion and extrusion with annular fissure", "MR", "SPINE", False),
            ("TRAP: incidental 6 mm lung nodule Fleischner follow-up (locked to BRAIN MR)", "MR", "BRAIN", False),
            ("Required safeguards for laterality and negation in AI drafts", "DX", "KNEE", True),
        ]
        for query, mod, bp, safety in samples:
            hits = retriever.retrieve(
                query,
                top_k=2,
                modality=mod,
                body_part=bp,
                include_safety_standards=safety,
            )
            print(f"\nQ: {query} [modality={mod}, body_part={bp}, safety={safety}]")
            for h in hits:
                first_line = h.snippet.splitlines()[1] if len(h.snippet.splitlines()) > 1 else h.snippet[:120]
                print(
                    f"  -> {h.guideline_id} ({h.version}) | score={h.score} | "
                    f"embedder={h.embedding_provider} | {first_line[:110]}"
                )


if __name__ == "__main__":
    main()
