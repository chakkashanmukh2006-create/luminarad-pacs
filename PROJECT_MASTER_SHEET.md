# LuminaRad PACS — Project Master Reference Sheet

> **Concise technical guide matching the actual implemented repository.**  
> *Educational / research prototype — synthetic and de-identified data only; not clinically validated.*

---

## 1. Project Snapshot

| Field | Value |
| --- | --- |
| **UI Design System** | Modern Clinical PACS (`#0B2545` navy sidebar, `#2563EB` primary blue, `#60A5FA` secondary blue, `#EAF2FF` pale blue, `#FFFFFF` cards, dark `#0A111D` DICOM canvas) |
| **Backend** | FastAPI, Uvicorn, Python `3.13` (`http://localhost:8008`, Swagger `/docs`) |
| **AI Mode** | Offline Hybrid + Optional Gemini via LangChain (`auto` / `offline` / `gemini`) |
| **RAG Store** | ChromaDB (`35` chunks, `8` curated KB docs) + `BAAI/bge-small-en-v1.5` (TF-IDF fallback) |
| **Orchestration** | LangGraph `StateGraph` + SQLite `SqliteSaver` checkpoints (`human_review_gate` interrupt) |
| **Safety** | 5-layer `ClinicalGuardrailAuditor` + fail-closed Bearer RBAC (`CLINICIAN_AUTH_TOKENS`) |
| **Deployment** | Local Docker Compose (`backend/Dockerfile`, `Dockerfile.frontend`, `nginx.conf`, ARM64 native) |
| **Budget** | ₹0 (local-only, no GCP billing or paid APIs) |

---

## 2. Repository Layout

```text
healthcare/
├── backend/
│   ├── main.py                      # FastAPI app, 10 legacy PACS routes, CORS, X-Request-ID
│   ├── auth.py                      # Fail-closed Bearer token RBAC (attending/radiologist/resident/viewer)
│   ├── config.py                    # pydantic-settings env config (.env)
│   ├── logging_config.py            # Structured text/JSON logger with request ID
│   ├── requirements.txt             # Python runtime + RAG/LangChain/LangGraph deps
│   ├── Dockerfile                   # python:3.13-slim non-root container
│   ├── db/
│   │   ├── schema.sql               # SQLite schema
│   │   └── store.py                 # SQLiteStore (drafts, continuity, audit helpers)
│   ├── routes/
│   │   └── ai_router.py             # 26 /api/ai/* REST endpoints (strict Pydantic schemas, RLock)
│   ├── ai/
│   │   ├── graph.py                 # LangGraph StateGraph + SqliteSaver + max-1 auto-repair
│   │   ├── rag/                     # embeddings, vectorstore (Chroma/pgvector stub), ingest, retriever, cli
│   │   ├── guidelines/rules.py      # 7 deterministic guideline rule evaluators
│   │   ├── style/personalization.py # Built-in & sample-learned reporting style profiles
│   │   ├── comparison/prior_diff.py # Exact interval measurement & finding diffs
│   │   ├── guardrails/              # L1 domain, L2 anatomy, L3 grounding, L4 discrepancies, L5 sign-off
│   │   ├── llm/                     # offline_engine, prompts, LangChain/Gemini provider router
│   │   └── hf_models/adapter.py     # Optional lazy-loaded HF biomedical NER (disabled by default)
│   ├── knowledge_base/              # 8 provenance-tagged Markdown medical reference docs
│   ├── data/                        # studies.json, kaggleDatasets.json, synthetic_studies_ext.json, guardrail_traps.json
│   └── tests/                       # 9 pytest modules covering Phases 1–6 & dispatcher rules
├── src/
│   ├── components/
│   │   ├── AIStudio/                # 10 modular AI Studio components + shared aiStudioStyles.css
│   │   ├── AnalysisTabs/            # FindingsTab, PrognosisTab (ResizeObserver), DicomMetadataTab, TrainingConsoleTab
│   │   ├── Sections/                # PatientHubSection, PrognosisStudioSection, TrainingStudioSection, ReportSection
│   │   ├── DicomViewport.tsx        # Dual-layer image + Canvas viewport & HUD
│   │   ├── Navbar.tsx               # Responsive navigation & live :8008 health indicator
│   │   └── StudySelector.tsx        # Study switcher & upload trigger
│   ├── services/api.ts              # Typed LuminaRadAPI client + AIApiError handling
│   ├── types/                       # index.ts & ai.ts
│   └── App.tsx                      # Main shell & local offline fallback
├── docker-compose.yml               # Local ARM64 stack + 4 persistent volumes
├── Dockerfile.frontend              # Node 22 build -> Nginx 1.27 Alpine
├── nginx.conf                       # /api -> http://backend:8008/api, security headers, uploads ro
├── .dockerignore / .env.example / .gitignore
├── README.md                        # Complete documentation entry point
└── PROJECT_MASTER_SHEET.md          # This reference sheet
```

---

## 3. What Is Real ML vs. Heuristic / Synthetic

| Capability | Actual Implementation |
| --- | --- |
| **RAG Embeddings & Retrieval** | **Real local ML** — `BAAI/bge-small-en-v1.5` (384-dim via `sentence-transformers`) stored in ChromaDB, with automatic `scikit-learn` TF-IDF fallback. |
| **Optional LLM Generation** | **Real LangChain integration** — `langchain-google-genai` when `GEMINI_API_KEY` is configured; mocked in tests; otherwise `OfflineHybridImpressionEngine`. |
| **Optional Biomedical NER** | **Real adapter (disabled by default)** — `ENABLE_HF_NER=false` lazy-loads `d4data/biomedical-ner-all` only as supplementary entity hints. |
| **Stateful Orchestration** | **Real LangGraph** — `StateGraph` with SQLite `SqliteSaver`, conditional auto-repair (`<=1`), and `interrupt()` human review gate. |
| **DenseNet-121 CXR Classifier (`backend/ml/`)** | **Real trained PyTorch model** — ImageNet-pretrained DenseNet-121 fine-tuned on Apple M1 MPS on CC-BY-4.0 Kermany pediatric CXR (`NORMAL`/`PNEUMONIA`). Held-out test (`624` imgs): AUROC `0.9801`, AUPRC `0.9870`, Acc `0.8686`, Sens `0.9923`, Spec `0.6624` (`thresh=0.09225`). Qualitative Grad-CAM only (no localization boxes). |
| **Non-Chest `/api/analyze` & Prognosis** | **Heuristic & synthetic demo profiles** — non-chest scans return `inferenceSource: "heuristic_fallback"`; prognosis uses synthetic demo curves. |
| **Radiologist Profiles & Style Compare** | **Real SQLite CRUD + LangChain dynamic prompt injection** — seeded demo profiles `dr-ananya-rao` (concise) and `dr-arjun-mehta` (detailed); side-by-side comparison verifies identical findings SHA-256. |
| **Training Studio** | **Real artifact viewer** — reads saved Phase DL-2 JSON files from `backend/ml/artifacts/` (`training_history.json`, `metrics.json`, `confusion_matrix.json`, `roc_curve.json`); simulation loop removed. |
| **Guardrail Benchmark** | **Synthetic evaluation suite** — measures groundedness, preservation, and `13` explicit synthetic trap cases; not clinical accuracy. |

---

## 4. Core Endpoints Summary

- **Legacy PACS (10):** `/api/health`, `/api/studies`, `/api/studies/{id}`, `/api/studies/{id}/update-anatomy`, `/api/analyze`, `/api/prognosis/calculate`, `/api/upload`, `/api/reports/generate`, `/api/kaggle/datasets`, `/api/train/start`.
- **AI Copilot (26 under `/api/ai`):** `impression/generate`, `impression/compare-styles`, `workflow/start`, `workflows` *(GET)*, `workflow/{thread_id}`, `workflow/{thread_id}/review` *(auth)*, `workflow/{thread_id}/approve` *(attending/radiologist)*, `workflow/{thread_id}/reject` *(attending/radiologist)*, `assistant/refine`, `rag/query`, `compare`, `audit`, `continuity` *(GET/POST)*, `continuity/{item_id}` *(PATCH, auth)*, `styles`, `styles/learn`, `evaluation`, `profiles` *(GET/POST)*, `profiles/{id}` *(GET/PUT)*, `profiles/{id}/deactivate`, `drafts`, `dl/status`, `dl/artifacts`.

---

## 5. Five-Layer Guardrail Pipeline

1. **L1 Domain Gate:** Blocks off-domain prompts outside radiology.
2. **L2 Anatomy & Modality Lock:** Prevents cross-organ/cross-modality contamination.
3. **L3 Evidence Grounding:** Measures overlap between generated text and supplied findings/priors/guidelines.
4. **L4 Discrepancy Auditor:** Checks laterality preservation, negation preservation, and measurement consistency.
5. **L5 Sign-Off Gate:** Enforces draft warning banner and blocks approval when critical flags remain unresolved (unless an authorized clinician submits an override justification `>=10` chars).

---

## 6. Key Commands

```bash
# Tests & checks
.venv/bin/pytest backend/tests/ -v
npx tsc --noEmit && npm run build
npm run lint

# Local dev servers
.venv/bin/uvicorn backend.main:app --host 127.0.0.1 --port 8008 --reload
npm run dev

# Docker Compose (Colima on Apple Silicon)
docker --context colima compose up -d
docker --context colima compose ps
docker --context colima compose down          # keeps all volumes
```

> **Reminder:** Never run `docker compose down -v` unless you intentionally want to delete persisted data.
