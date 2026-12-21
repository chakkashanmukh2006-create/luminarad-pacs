# ==============================================================================
# LuminaRad PACS — Backend Dockerfile (FastAPI + LangChain + LangGraph + RAG)
# ARM64 (Apple Silicon) & AMD64 compatible. Zero secrets baked into image.
# ==============================================================================

FROM python:3.13-slim AS base

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    HOST=0.0.0.0 \
    PORT=8008 \
    SQLITE_DB_PATH=/app/data/luminarad.db \
    CHROMA_PERSIST_DIR=/app/chroma_db \
    HF_HOME=/app/hf_cache \
    SENTENCE_TRANSFORMERS_HOME=/app/hf_cache

WORKDIR /app

# Minimal native runtime libraries required by Pillow, numpy, cryptography & pdfium
RUN apt-get update && apt-get install -y --no-install-recommends \
        build-essential \
        curl \
        libglib2.0-0 \
        libgomp1 \
    && rm -rf /var/lib/apt/lists/*

# Install Python dependencies first for layer caching
COPY backend/requirements.txt ./backend/requirements.txt
RUN python -m pip install --upgrade pip \
    && python -m pip install -r backend/requirements.txt

# Copy backend source, read-only seed datasets, knowledge base, and sample uploads
COPY backend ./backend
COPY public/samples ./public/samples

# Create non-root runtime user and persistent volume mount points
RUN groupadd --system luminarad \
    && useradd --system --gid luminarad --create-home --home-dir /home/luminarad luminarad \
    && mkdir -p /app/data /app/chroma_db /app/hf_cache /app/public/samples/uploads \
    && chown -R luminarad:luminarad /app /home/luminarad

USER luminarad

EXPOSE 8008

HEALTHCHECK --interval=30s --timeout=5s --start-period=25s --retries=3 \
    CMD curl -fsS http://127.0.0.1:8008/api/health || exit 1

CMD ["uvicorn", "backend.main:app", "--host", "0.0.0.0", "--port", "8008"]
