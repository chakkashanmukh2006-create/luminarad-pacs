"""Knowledge-base document parser, chunker, and idempotent vector-store ingestor.

Reads Markdown documents with strict YAML frontmatter from `backend/knowledge_base/`,
splits them with `langchain_text_splitters.RecursiveCharacterTextSplitter`, attaches
provenance and filter metadata (`modality`, `body_part`, `guideline_id`, `version`,
`source_name`, `source_url`, `content_type`), and performs idempotent upserts.
"""

from __future__ import annotations

import hashlib
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import yaml
from langchain_text_splitters import RecursiveCharacterTextSplitter

from .embeddings import EmbeddingProviderBase, TfidfFallbackEmbeddingProvider
from .vectorstore import DocumentChunk, VectorStoreBase

logger = logging.getLogger("luminarad.rag.ingest")

REQUIRED_FRONTMATTER_FIELDS = (
    "guideline_id",
    "title",
    "source_name",
    "version",
    "publication_date",
    "source_url",
    "content_type",
    "modalities",
    "body_parts",
)


@dataclass
class IngestionSummary:
    """Telemetry summary returned by `KnowledgeBaseIngestor.ingest_directory()`."""

    documents_processed: int = 0
    chunks_created: int = 0
    chunks_upserted: int = 0
    chunks_skipped_unchanged: int = 0
    stale_chunks_deleted: int = 0
    total_chunks_in_store: int = 0
    embedding_provider: str = ""
    embedding_model: str = ""
    vector_store_type: str = ""
    guideline_ids: List[str] = field(default_factory=list)


def parse_markdown_with_frontmatter(path: Path) -> Tuple[Dict[str, Any], str]:
    """Parse YAML frontmatter and Markdown body from a knowledge-base document."""
    raw = path.read_text(encoding="utf-8")
    if not raw.startswith("---"):
        raise ValueError(f"Document '{path.name}' is missing required YAML frontmatter.")

    parts = raw.split("---", 2)
    if len(parts) < 3:
        raise ValueError(f"Document '{path.name}' has malformed YAML frontmatter delimiters.")

    metadata = yaml.safe_load(parts[1]) or {}
    if not isinstance(metadata, dict):
        raise ValueError(f"Frontmatter in '{path.name}' must be a YAML mapping.")

    missing = [k for k in REQUIRED_FRONTMATTER_FIELDS if not metadata.get(k)]
    if missing:
        raise ValueError(f"Document '{path.name}' missing required frontmatter keys: {missing}")

    body = parts[2].strip()
    if not body:
        raise ValueError(f"Document '{path.name}' has empty body content.")
    return metadata, body


def _compute_hash(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]


def _flatten_metadata(
    frontmatter: Dict[str, Any],
    *,
    filename: str,
    chunk_index: int,
    total_chunks: int,
    content_hash: str,
) -> Dict[str, Any]:
    """Build ChromaDB-compatible scalar metadata + exact boolean filter flags."""
    modalities = [str(m).strip().upper() for m in frontmatter["modalities"]]
    body_parts = [str(b).strip().upper() for b in frontmatter["body_parts"]]

    meta: Dict[str, Any] = {
        "guideline_id": str(frontmatter["guideline_id"]),
        "title": str(frontmatter["title"]),
        "source_name": str(frontmatter["source_name"]),
        "version": str(frontmatter["version"]),
        "publication_date": str(frontmatter["publication_date"]),
        "source_url": str(frontmatter["source_url"]),
        "content_type": str(frontmatter["content_type"]),
        "review_status": str(
            frontmatter.get("review_status", "educational_reference_requires_clinician_verification")
        ),
        "modalities_csv": ",".join(modalities),
        "body_parts_csv": ",".join(body_parts),
        "filename": filename,
        "chunk_index": chunk_index,
        "total_chunks": total_chunks,
        "content_hash": content_hash,
    }
    for mod in modalities:
        meta[f"mod_{mod}"] = True
    for bp in body_parts:
        meta[f"bp_{bp}"] = True
    return meta


class KnowledgeBaseIngestor:
    """Chunks approved reference documents and idempotently upserts into VectorStoreBase."""

    def __init__(
        self,
        vector_store: VectorStoreBase,
        embedder: EmbeddingProviderBase,
        *,
        chunk_size: int = 850,
        chunk_overlap: int = 120,
    ) -> None:
        self.vector_store = vector_store
        self.embedder = embedder
        self._splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            separators=["\n## ", "\n### ", "\n\n", "\n- ", "\n", ". ", " ", ""],
            keep_separator=True,
        )

    def chunk_document(self, path: Path) -> Tuple[str, List[DocumentChunk]]:
        """Parse and chunk a single Markdown guideline file."""
        meta, body = parse_markdown_with_frontmatter(path)
        guideline_id = str(meta["guideline_id"])
        raw_chunks = self._splitter.split_text(body)

        chunks: List[DocumentChunk] = []
        total = len(raw_chunks)
        for idx, text in enumerate(raw_chunks):
            enriched_text = f"[{meta['title']} | v{meta['version']}]\n{text.strip()}"
            content_hash = _compute_hash(enriched_text + str(meta))
            chunk_id = f"{guideline_id}::v{meta['version']}::c{idx:03d}".replace(" ", "_")
            chunk_meta = _flatten_metadata(
                meta,
                filename=path.name,
                chunk_index=idx,
                total_chunks=total,
                content_hash=content_hash,
            )
            chunks.append(DocumentChunk(id=chunk_id, text=enriched_text, metadata=chunk_meta))
        return guideline_id, chunks

    def ingest_directory(self, kb_dir: Path | str, *, force_reembed: bool = False) -> IngestionSummary:
        """Idempotently ingest all Markdown documents in `kb_dir`."""
        directory = Path(kb_dir)
        if not directory.exists():
            raise FileNotFoundError(f"Knowledge base directory not found: {directory}")

        md_files = sorted(p for p in directory.glob("*.md") if p.is_file())
        summary = IngestionSummary(
            embedding_provider=self.embedder.provider_name,
            embedding_model=self.embedder.model_name,
            vector_store_type=self.vector_store.store_type,
        )

        # Collect all chunks first so TF-IDF fallback can fit on the entire corpus deterministically
        parsed_docs: List[Tuple[str, List[DocumentChunk]]] = []
        all_texts: List[str] = []
        for path in md_files:
            gid, chunks = self.chunk_document(path)
            parsed_docs.append((gid, chunks))
            all_texts.extend(c.text for c in chunks)
            summary.documents_processed += 1
            summary.chunks_created += len(chunks)
            summary.guideline_ids.append(gid)

        if isinstance(self.embedder, TfidfFallbackEmbeddingProvider) and all_texts:
            # Always fit vocabulary consistently when ingesting fresh/changed content
            if force_reembed or self.vector_store.count() == 0 or self.embedder._vectorizer is None:
                self.embedder.fit(all_texts)

        for gid, chunks in parsed_docs:
            existing_hashes = self.vector_store.get_hashes_by_guideline(gid)
            current_ids = {c.id for c in chunks}

            # Remove stale chunks if a doc shrunk or changed version
            stale_ids = [cid for cid in existing_hashes.keys() if cid not in current_ids]
            if stale_ids:
                summary.stale_chunks_deleted += self.vector_store.delete_ids(stale_ids)

            if force_reembed:
                to_upsert = chunks
            else:
                to_upsert = [
                    c for c in chunks if existing_hashes.get(c.id) != c.metadata.get("content_hash")
                ]

            skipped = len(chunks) - len(to_upsert)
            summary.chunks_skipped_unchanged += skipped

            if to_upsert:
                embeddings = self.embedder.embed_documents([c.text for c in to_upsert])
                summary.chunks_upserted += self.vector_store.upsert(to_upsert, embeddings)

        summary.total_chunks_in_store = self.vector_store.count()
        logger.info(
            "RAG ingest complete: docs=%d created=%d upserted=%d skipped=%d deleted=%d total=%d (%s)",
            summary.documents_processed,
            summary.chunks_created,
            summary.chunks_upserted,
            summary.chunks_skipped_unchanged,
            summary.stale_chunks_deleted,
            summary.total_chunks_in_store,
            summary.embedding_provider,
        )
        return summary
