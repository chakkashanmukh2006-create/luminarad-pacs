# LuminaRad PACS — Local AI-Assisted Radiology Workstation

> **Educational & research prototype** — not clinically validated and not intended for medical diagnosis.  
> Combines a **Modern Clinical PACS** React 19 + TypeScript + Vite workstation, a FastAPI backend, SQLite persistence, a genuine Apple M1 MPS-trained **DenseNet-121** pediatric chest X-ray binary classifier (`NORMAL` vs `PNEUMONIA`) with qualitative **Grad-CAM**, metadata-filtered medical RAG (ChromaDB + `BAAI/bge-small-en-v1.5` with TF-IDF fallback), LangChain prompt orchestration with configurable radiologist profiles, persistent LangGraph human-review workflows, and a five-layer clinical guardrail auditor — all running locally at **₹0** cost.

> [!IMPORTANT]
> **Clinical Scope & Safety Disclaimer**
> - **Not for clinical use.** All studies, benchmarks, and demonstration radiologist profiles are synthetic, public-educational, or de-identified.
> - **Model Scope:** The trained DenseNet-121 checkpoint classifies **pediatric chest X-rays only** (`NORMAL` vs `PNEUMONIA`, Kermany et al., 2018). It is **not** a general cancer, nodule, fracture, cardiomegaly, or adult thoracic detector.
> - **Localization:** **Grad-CAM** heatmaps represent **qualitative model attention only** — not verified abnormality localization, bounding-box detection, or segmentation.
> - **Non-Chest Studies:** Non-chest modalities/anatomies use **heuristic demonstration profiles** (`inferenceSource: "heuristic_fallback"`), not validated AI diagnosis.
> - **Draft-Only Outputs:** All generated Impressions are labeled as AI-assisted drafts requiring qualified clinician review and explicit approval.

[![React 19](https://img.shields.io/badge/React-19.2-2563EB?logo=react&logoColor=white)](https://react.dev/)
[![TypeScript 6](https://img.shields.io/badge/TypeScript-6.0-3178C6?logo=typescript&logoColor=white)](https://www.typescriptlang.org/)
[![Vite 8](https://img.shields.io/badge/Vite-8.2-646CFF?logo=vite&logoColor=white)](https://vite.dev/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.115+-009688?logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![Python 3.13](https://img.shields.io/badge/Python-3.13-0B2545?logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch MPS](https://img.shields.io/badge/PyTorch-DenseNet--121%20(MPS)-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-059669.svg)](#license)

---

## Table of Contents
1. [Architecture Overview](#1-architecture-overview)
2. [Technology Stack](#2-technology-stack)
3. [Implemented Capabilities](#3-implemented-capabilities)
4. [Deep Learning Model, Dataset & Evaluation](#4-deep-learning-model-dataset--evaluation)
5. [RAG, LangChain, LangGraph & Five-Layer Guardrails](#5-rag-langchain-langgraph--five-layer-guardrails)
6. [Radiologist Profiles & Personalized Reporting](#6-radiologist-profiles--personalized-reporting)
7. [API Overview (36 Routes)](#7-api-overview-36-routes)
8. [Installation & Local Setup](#8-installation--local-setup)
9. [Docker Compose Setup (Optional Local Stack)](#9-docker-compose-setup-optional-local-stack)
10. [Environment Variables](#10-environment-variables)
11. [Testing & Verification Results](#11-testing--verification-results)
12. [Security, Known Limitations & Deferred Work](#12-security-known-limitations--deferred-work)
13. [Repository Structure](#13-repository-structure)

---

## 1. Architecture Overview

LuminaRad PACS runs locally in **Offline Hybrid + Optional LLM Mode** with zero cloud billing:

```mermaid
flowchart TB
    UI["React 19 + TypeScript + Vite\nModern Clinical PACS UI (Port 5173)"]
    Proxy["Vite Dev Proxy / Nginx Proxy\n(/api -> FastAPI:8008)"]
    API["FastAPI Backend\n10 PACS routes + 26 /api/ai/* routes"]

    subgraph Core["PACS & Imaging Pipeline"]
        Ingest["Upload & Normalization\n(DICOM, PDF, PNG/JPG/WebP -> PNG)"]
        DL["DenseNet-121 Inference + Grad-CAM\n(backend/ml/inference.py — pediatric CXR only)"]
        Fallback["Heuristic Demo Profiles\n(Non-chest modalities)"]
    end

    subgraph AI["AI Reporting & Safety (backend/ai/)"]
        Router["LLMProviderRouter\n(Offline Hybrid / Optional Gemini via LangChain)"]
        Prompts["Versioned Prompts v1.1.0\n(Dynamic Radiologist Profiles)"]
        Graph["LangGraph StateGraph\n(SqliteSaver Checkpoints + RLock)"]
        RAG["MedicalRAGRetriever\n(ChromaDB + BGE-small / TF-IDF Fallback)"]
        Rules["7 Deterministic Guideline Evaluators"]
        Prior["PriorStudyComparator"]
        Audit["5-Layer ClinicalGuardrailAuditor"]
    end

    subgraph Storage["Local Persistent Storage (Gitignored)"]
        SQLite["SQLite (luminarad.db +\nluminarad_checkpoints.db)"]
        Chroma["ChromaDB (backend/chroma_db/\n8 docs, 35 chunks)"]
        Weights["backend/ml/artifacts/\n(best_model.pt + JSON metrics)"]
    end

    UI --> Proxy --> API
    API --> Core
    API --> AI
    DL --> Weights
    Graph --> Router
    Router --> Prompts
    Graph --> RAG
    Graph --> Rules
    Graph --> Prior
    Graph --> Audit
    Graph --> SQLite
    RAG --> Chroma
```

---

## 2. Technology Stack

| Layer | Technologies |
| --- | --- |
| **Frontend** | React `19.2`, TypeScript `6.0`, Vite `8.2`, `lucide-react`, `oxlint` |
| **UI Design System** | Modern Clinical PACS — Deep Navy `#0B2545`, Primary Blue `#2563EB`, Secondary Blue `#60A5FA`, Pale Blue `#EAF2FF`, White `#FFFFFF`, dark `#0A111D` DICOM canvas |
| **Backend API** | FastAPI `>=0.115`, Uvicorn, Pydantic v2, `pydantic-settings`, `python-dotenv` |
| **Medical Ingestion** | `pydicom >=3.0`, `pypdfium2 >=4.30`, Pillow `>=10.4`, NumPy `>=1.26` |
| **Deep Learning** | PyTorch `2.16` + `torchvision 0.29` (DenseNet-121, ImageNet-1K transfer learning on Apple M1 MPS) |
| **RAG & Vector Store** | ChromaDB `>=0.6`, `sentence-transformers` (`BAAI/bge-small-en-v1.5`), `scikit-learn` TF-IDF fallback, `langchain-text-splitters`, `PyYAML` |
| **LLM & Workflows** | `langchain-core`, `langchain-google-genai` (optional Gemini), `langgraph`, `langgraph-checkpoint-sqlite` (`SqliteSaver`) |
| **Persistence** | SQLite (`studies`, `report_drafts`, `radiologist_profiles`, `continuity_items`, `audit_logs`, `prior_studies` + LangGraph checkpoints) |
| **Optional NER** | Lazy-loaded Hugging Face biomedical NER (`ENABLE_HF_NER=false` default; supplementary only) |
| **Containers** | `python:3.13-slim` (non-root `luminarad` user) + `node:22-alpine` → `nginx:1.27-alpine` (ARM64/AMD64) |

---

## 3. Implemented Capabilities

### Modern Clinical PACS Interface
- **Collapsible Deep Navy Sidebar (`Navbar.tsx`)**: Expanded (`244px`) / collapsed (`68px`) toggle, grouped sections (**Clinical Workflow** & **AI & Reporting**), responsive mobile top bar + slide-over drawer (`<=900px`), live `:8008` health indicator, and active patient indicator.
- **Clinical Dashboard & Patient Cases (`PatientHubSection.tsx`)**: Live KPI cards (`Registered Studies`, `Pending Approvals`, `Trained DL Model`, `RAG Knowledge Base`), honest pediatric model scope notice, modality filter pills, DICOM/PDF/image upload dropzone, and study grid.
- **3-Panel Diagnostic Workstation (`App.tsx`, `DicomViewport.tsx`, `FindingsTab.tsx`)**: Left study queue, center dark contrast imaging viewer (Window/Level presets, zoom/pan/invert, digital caliper), and right white **Findings & AI Analysis** panel displaying real `trained_densenet121` probabilities, latency, and qualitative Grad-CAM preview.
- **5-Year Prognosis Studio (`PrognosisStudioSection.tsx`, `PrognosisTab.tsx`)**: Interactive demonstration survival/recovery curves (`ResizeObserver` responsive `<canvas>`) and treatment toggles. **These are synthetic educational projections, not validated clinical prognosis models.**
- **Training Studio (`TrainingStudioSection.tsx`, `TrainingConsoleTab.tsx`)**: Read-only dashboard reading **actual saved Phase DL-2 JSON artifacts** from `backend/ml/artifacts/` (`dataset_report.json`, `model_config.json`, `training_history.json`, `metrics.json`, `confusion_matrix.json`, `roc_curve.json`) plus the **AI Evaluation & Guardrail Benchmarks** sub-tab. Zero simulated training loops or hardcoded metrics.
- **Reports & AI Studio (`ReportSection.tsx`, `src/components/AIStudio/`)**: Wrapped 2-row sub-navigation (no horizontal scrolling at `1440×900`) hosting **12** modular components:
  1. `AIStudioOverview.tsx` — active generation source, workflow & approval summary
  2. `AIImpressionGenerator.tsx` — binary DenseNet-121 check, Web Speech API dictation (with `isListeningRef` stop guard & text fallback), radiologist profile selector, editable draft, guideline matches & inline audit
  3. `CompareStylesPanel.tsx` — side-by-side comparison from identical SHA-256-verified findings (never auto-approved)
  4. `RadiologistProfilesPanel.tsx` — SQLite CRUD for demo reporting profiles
  5. `ReportAssistant.tsx` — refine/shorten/expand/format drafts with full 5-layer re-audit
  6. `MedicalRAGAssistant.tsx` — metadata-filtered guideline Q&A with citations & similarity scores
  7. `PriorStudyComparison.tsx` — exact interval deltas, percentage changes & unchanged carry-forward (never fabricates priors)
  8. `GuardrailAuditPanel.tsx` — per-layer `PASS` / `WARN` / `BLOCK` / `SKIPPED` breakdown & evidence traceability
  9. `GuardrailTrapDemos.tsx` — interactive runner for 13 synthetic adversarial trap cases
  10. `RadiologistApprovalPanel.tsx` — persisted LangGraph review queue, in-memory Bearer token auth, edit/re-audit, approve/reject (`401`/`403`/`409`/`503` handling)
  11. `ContinuityQueue.tsx` — paginated follow-up tracking queue
  12. `AIEvaluationBenchmark.tsx` — live synthetic evaluation suite over `synthetic_studies_ext.json` and `guardrail_traps.json`
- **Report & DICOM Tags (`ReportSection.tsx`, `DicomMetadataTab.tsx`)**: Printable examination report summary and searchable DICOM header tag table.

### DICOM, PDF & Image Ingestion Workflow
`POST /api/upload` accepts `.dcm`/`.dicom` (`pydicom`), `.pdf` (page 0 via `pypdfium2`), and raster/RGBA images (`Pillow` alpha compositing), sanitizes filenames via `Path(...).name`, saves standardized PNGs under `public/samples/uploads/`, assigns an initial study profile, and persists the record in SQLite (`studies` table) so uploads and anatomy updates survive backend restarts.

---

## 4. Deep Learning Model, Dataset & Evaluation

### Dataset (`backend/ml/prepare_data.py`)
- **Dataset:** *Chest X-Ray Images (Pneumonia)* — Daniel Kermany, Kang Zhang, Michael Goldbaum (2018), DOI `10.17632/rscbjbr9sj.2`, **CC BY 4.0**.
- **Source Note:** Mendeley's direct file endpoint returned a Cloudflare anti-bot challenge (`HTTP 403`), so shards were downloaded losslessly from the verified public CC-BY-4.0 Hugging Face mirror [`hf-vision/chest-xray-pneumonia`](https://huggingface.co/datasets/hf-vision/chest-xray-pneumonia) and extracted to gitignored `data_raw/chest_xray/`.
- **Data Integrity:** `0` corrupt files; `26` exact SHA-256 internal duplicates removed from `train`; `0` exact `train` ↔ `test` hash overlap; `6` internal duplicates in official `test` reported only (test split kept untouched).
- **Stratified Splits (`seed=42`, `val_ratio=0.20`):**

| Split | `NORMAL` (0) | `PNEUMONIA` (1) | Total |
| --- | ---: | ---: | ---: |
| `train` | `1,072` | `3,080` | **`4,152`** |
| `val` | `268` | `770` | **`1,038`** |
| `test` *(official, held out)* | `234` | `390` | **`624`** |

### Architecture & Training (`backend/ml/{dataset,model,train,evaluate}.py`)
- **Model:** `torchvision` **DenseNet-121** (`IMAGENET1K_V1` pretrained), final classifier replaced with `Dropout(0.2) + Linear(1024, 1)` binary logit.
- **Preprocessing:** Grayscale → 3 channels, resize `224×224`, ImageNet normalization (shared identically across validation, test, and inference). Mild training-only augmentations (random resized crop, horizontal flip, ±7° rotation, slight brightness/contrast jitter; no vertical flips).
- **Two-Stage Transfer Learning on Apple M1 MPS:**
  1. Stage 1 (`head`, 3 epochs, `lr=1e-3`, `1,025` trainable params)
  2. Stage 2 (`finetune`, 8 epochs, unfreeze `denseblock4` + `norm5` + classifier, `2,161,153` trainable params, `lr=1e-4`, `AdamW`, `CosineAnnealingLR`, early stopping on **validation AUROC**, `pos_weight=0.348052`, `batch_size=16`, `num_workers=0`, total runtime `~25.2 min`).
- **Best Checkpoint:** Epoch `10`, saved locally (gitignored) at `backend/ml/artifacts/best_model.pt` (`27 MB`, SHA-256 `40a764fd87347cca5b26917cf96481486e7f00f8bb206207b0114282f5bc843c`).

### Actual Evaluation Results (Official Held-Out Test Set, `624` Images, Evaluated ONCE)

| Metric | Validation (Ep 10) | Held-Out Test (`thresh = 0.09225`) |
| --- | ---: | ---: |
| **AUROC** | `0.9948` | **`0.9801`** |
| **AUPRC** | `0.9983` | **`0.9870`** |
| **Accuracy** | `0.9740` | **`0.8686`** |
| **Precision** | `0.9844` | **`0.8305`** |
| **Sensitivity (Recall)** | `0.9805` | **`0.9923`** |
| **Specificity** | `0.9552` | **`0.6624`** |
| **F1 Score** | `0.9824` | **`0.9042`** |
| **Confusion Matrix** | `TN=256, FP=12, FN=15, TP=755` | **`TN=155, FP=79, FN=3, TP=387`** |

> **Threshold/Calibration Shift Note:** `pos_weight = 0.348` shifted logits downward, so validation Youden's J selected `0.09225`. On the official test set (different class prevalence: `1.67:1` vs `2.87:1`), this preserves high sensitivity (`99.2%`, 3 missed cases) with lower specificity (`66.2%`, 79 false positives). The threshold was **not** re-tuned on the test set.

### Inference & Grad-CAM (`backend/ml/inference.py`)
- Lazy-loaded, thread-safe CPU inference (`~35–122 ms` per scan) returning `inference_source: "trained_densenet121"`, probabilities, logit, threshold, and real latency (`perf_counter`).
- Returns honest `model_unavailable` when `best_model.pt` is missing; returns `heuristic_fallback` for non-chest modalities.
- Never invents anatomical locations, measurements, or findings (`findings: []`, `boundingBoxes: []`, `clinicianConfirmationRequired: true`).
- Computes **Grad-CAM** via a tensor-level backward hook on `features.norm5` (avoids DenseNet inplace-ReLU view conflicts). Strongly `NORMAL` images yield zero positive ReLU activation (`0.0 / 0.0`).

---

## 5. RAG, LangChain, LangGraph & Five-Layer Guardrails

- **Medical Knowledge Base (`backend/knowledge_base/`, `8` docs, `35` chunks in ChromaDB):** `fleischner_2017.md`, `lung_rads.md`, `knee_kl_grading.md`, `brain_mri_mass_effect.md`, `spine_mri_disc_herniation.md`, `ti_rads_summary.md`, `li_rads_summary.md`, and `reporting_safety_standards.md` — each tagged with YAML provenance metadata (`guideline_id`, `version`, `publication_date`, `source_name`, `source_url`, `modalities`, `body_parts`).
- **Retrieval Isolation:** Local `BAAI/bge-small-en-v1.5` embeddings (384-dim) with automatic `scikit-learn` TF-IDF fallback; calibrated floors (`huggingface`: `0.66`, `tfidf_fallback`: `0.15`) + exact modality/body-part filtering prevent cross-organ leakage.
- **Deterministic Guideline Evaluators (`backend/ai/guidelines/rules.py`):** Auto-dispatches Fleischner 2017, Lung-RADS v2022, Knee KL 0–4, Lumbar Disc Nomenclature v2.0, Brain RANO 2.0 / mass effect, LI-RADS v2018 (liver/abdomen CT/MR with explicit size/descriptors), and TI-RADS 2017 (thyroid US **only** when explicit numeric points + size are supplied).
- **LangChain (`backend/ai/llm/`):** Provider-agnostic `ChatPromptTemplate` (`v1.1.0`) injecting dynamic radiologist profile preferences. `LLMProviderRouter` runs offline deterministically by default (`OfflineHybridImpressionEngine`) and supports optional Gemini via `langchain-google-genai`.
- **LangGraph (`backend/ai/graph.py`):** `domain_validation` → `anatomy_validation` → `prior_comparison` → `rag_retrieval` → `impression_generation` → `guardrail_audit` → conditional `auto_repair` (max **1** attempt) → `interrupt()` at `human_review_gate` persisted in SQLite (`SqliteSaver`). Thread-safe reads protected with `threading.RLock()`. Never auto-signs reports.
- **Five-Layer Clinical Guardrail Auditor (`backend/ai/guardrails/`):**
  1. **L1 Domain Gate** — blocks off-domain prompts outside radiology.
  2. **L2 Anatomy & Modality Lock** — locks findings, queries, and drafts to active study anatomy/modality.
  3. **L3 Evidence Grounding** — skips pure formatting headers/metadata *only* when free of clinical claims/measurements; strictly blocks unsupported clinical claims (`UNSUPPORTED_CLINICAL_CLAIM`).
  4. **L4 Clinical Discrepancy Checks** — catches laterality drift, negation loss, and measurement mismatches.
  5. **L5 Sign-Off Gate** — enforces draft warning banner and blocks approval on unresolved critical flags unless justified (`>=10` chars).

---

## 6. Radiologist Profiles & Personalized Reporting

Two fictional demonstration profiles are seeded idempotently in SQLite (`radiologist_profiles`):
- **`dr-ananya-rao` — Dr. Ananya Rao (`concise`)**: compact numbered impression preserving every supplied finding verbatim.
- **`dr-arjun-mehta` — Dr. Arjun Mehta (`detailed`)**: structured `FINDINGS SUMMARY` + expanded descriptive impression + explicit recommendation wording.

Profiles support **create, edit (auto version bump), and soft-deactivate**. **Compare Styles** (`POST /api/ai/impression/compare-styles`) passes the **exact same** findings list (SHA-256 verified) to both profiles, preserves all normal and abnormal findings with `100%` groundedness, and never auto-approves either draft. Report drafts persist `profile_id`, `profile_snapshot`, `edited_impression_text`, `approval_status`, and timestamps.

---

## 7. API Overview (36 Routes)

Interactive Swagger UI: `http://localhost:8008/docs` · ReDoc: `http://localhost:8008/redoc`

### Core PACS Routes (`backend/main.py` — 10 routes)
| Method | Path | Purpose |
| --- | --- | --- |
| `GET` | `/api/health` | Service status, Python/arch (`arm64`/`aarch64`), SQLite ping, honest `dlModelStatus` & `activeModels` |
| `GET` | `/api/studies` | List registered studies (prunes missing upload files) |
| `GET` | `/api/studies/{study_id}` | Retrieve single study |
| `POST` | `/api/studies/{study_id}/update-anatomy` | Override anatomy/modality & persist to SQLite |
| `POST` | `/api/analyze` | Real `trained_densenet121` + Grad-CAM on chest `DX`/`CR` (or `model_unavailable` / `heuristic_fallback`) |
| `POST` | `/api/prognosis/calculate` | Recalculate synthetic demonstration 5-year prognosis curves |
| `POST` | `/api/upload` | Ingest `.pdf`, `.dcm`/`.dicom`, or raster images → PNG + SQLite |
| `POST` | `/api/reports/generate` | Legacy printable report summary (separate from LangGraph RBAC approval) |
| `GET` | `/api/kaggle/datasets` | List benchmark dataset catalog metadata |
| `POST` | `/api/train/start` | Legacy training-session metadata stub (not active training; real training uses CLI `backend.ml.train`) |

### AI Copilot Router (`backend/routes/ai_router.py` — 26 routes)
| Method | Path | Auth | Purpose |
| --- | --- | --- | --- |
| `POST` | `/api/ai/impression/generate` | Local | Generate audited draft Impression (optional `profile_id`) |
| `POST` | `/api/ai/impression/compare-styles` | Local | Side-by-side comparison from identical SHA-256-verified findings |
| `POST` | `/api/ai/workflow/start` | Local | Start persistent LangGraph workflow paused at `human_review_gate` |
| `GET` | `/api/ai/workflows` | Local | Paginated safe list of persisted workflow threads |
| `GET` | `/api/ai/workflow/{thread_id}` | Local | Retrieve safe workflow state |
| `POST` | `/api/ai/workflow/{thread_id}/review` | `attending`/`radiologist`/`resident` | Edit paused draft & re-run 5-layer audit |
| `POST` | `/api/ai/workflow/{thread_id}/approve` | `attending`/`radiologist` | Explicit report approval (blocks critical flags w/o override) |
| `POST` | `/api/ai/workflow/{thread_id}/reject` | `attending`/`radiologist` | Explicit rejection (`reason >= 5` chars) |
| `POST` | `/api/ai/assistant/refine` | Local | Refine/reformat draft with full 5-layer re-audit |
| `POST` | `/api/ai/rag/query` | Local | Metadata-filtered medical RAG Q&A with citations |
| `POST` | `/api/ai/compare` | Local | Prior-study measurement comparison |
| `POST` | `/api/ai/audit` | Local | Direct 5-layer clinical guardrail audit |
| `GET` | `/api/ai/continuity` | Local | Paginated follow-up continuity queue |
| `POST` | `/api/ai/continuity` | Local | Create continuity follow-up item |
| `PATCH` | `/api/ai/continuity/{item_id}` | `attending`/`radiologist`/`resident` | Update continuity item status |
| `GET` | `/api/ai/styles` | Local | List built-in style presets |
| `POST` | `/api/ai/styles/learn` | Local | Extract style cues from 1–5 sample impressions |
| `GET` | `/api/ai/evaluation` | Local | Run live synthetic evaluation & 13-trap guardrail suite |
| `GET` | `/api/ai/profiles` | Local | List radiologist reporting profiles |
| `GET` | `/api/ai/profiles/{profile_id}` | Local | Fetch single profile |
| `POST` | `/api/ai/profiles` | Local | Create custom demo profile |
| `PUT` | `/api/ai/profiles/{profile_id}` | Local | Edit profile (increments `version`) |
| `POST` | `/api/ai/profiles/{profile_id}/deactivate` | Local | Soft-deactivate profile |
| `GET` | `/api/ai/drafts` | Local | List persisted drafts (with `profile_snapshot` & edits) |
| `GET` | `/api/ai/dl/status` | Local | Live DenseNet-121 checkpoint availability status |
| `GET` | `/api/ai/dl/artifacts` | Local | Read actual saved Phase DL-2 JSON training/eval artifacts |

---

## 8. Installation & Local Setup

### Prerequisites
- **Node.js** `>=18` (Docker build uses `22`)
- **Python** `3.13` (tested with Python `3.13.7` on Apple Silicon M1)

### 1. Clone & Install Dependencies
```bash
git clone https://github.com/chakkashanmukh2006-create/luminarad-pacs.git
cd luminarad-pacs

# Frontend
npm install

# Backend virtual environment (project-local)
python3 -m venv .venv
.venv/bin/pip install -r backend/requirements.txt

# Environment template (leave GEMINI_API_KEY & CLINICIAN_AUTH_TOKENS blank for safe offline/fail-closed defaults)
cp .env.example .env
```

### 2. Optional: Ingest Local RAG Knowledge Base & Prepare/Train DenseNet-121
```bash
# Build local ChromaDB index (8 KB docs -> 35 chunks)
.venv/bin/python -m backend.ai.rag.cli ingest

# Optional: download Kermany CC-BY-4.0 dataset from Hugging Face mirror & build manifest
# (requires pyarrow installed in .venv: .venv/bin/pip install pyarrow)
.venv/bin/python -m backend.ml.prepare_data --download-hf --seed 42 --val-ratio 0.20

# Optional: train DenseNet-121 on Apple M1 MPS (~25 min on 8 GB M1)
.venv/bin/python -m backend.ml.train --device auto --batch-size 16 --num-workers 0 --head-epochs 3 --finetune-epochs 8 --patience 4 --seed 42
```

### 3. Run Locally (Recommended — Includes Full DL-3 & Redesigned UI)
```bash
# Terminal 1: FastAPI backend (http://127.0.0.1:8008)
.venv/bin/uvicorn backend.main:app --host 127.0.0.1 --port 8008 --reload

# Terminal 2: Vite frontend (http://127.0.0.1:5173)
npm run dev
```

*(Note: `npm run dev:all` / `./start.sh` invoke system `python3`; if packages are installed only in `.venv`, use the two commands above.)*

- **Workstation UI:** http://localhost:5173
- **API Docs (Swagger):** http://localhost:8008/docs

---

## 9. Docker Compose Setup (Optional Local Stack)

The repository includes `docker-compose.yml`, `backend/Dockerfile`, `Dockerfile.frontend`, `nginx.conf`, and `.dockerignore` for local ARM64/AMD64 containerization (using **Colima** on Apple Silicon at ₹0 cost).

> [!NOTE]
> The existing Phase 8.1 Docker images were **not rebuilt** after Phase DL-3 and the UI redesign to preserve the verified `11.4 GB` backend image. Run `docker --context colima compose build` when you want container images updated with the latest code. To preserve persistent volumes, never run `docker compose down -v`.

```bash
docker --context colima compose up -d
docker --context colima compose ps
docker --context colima compose down          # keeps all 4 named volumes
```

**Persistent volumes:** `luminarad_sqlite_data` (`/app/data`), `luminarad_chroma_db` (`/app/chroma_db`), `luminarad_hf_cache` (`/app/hf_cache`), and `luminarad_uploads` (rw in backend, ro in Nginx).

---

## 10. Environment Variables

Configured via [`.env.example`](.env.example) and [`backend/config.py`](backend/config.py). Never commit `.env`.

| Variable | Default | Purpose |
| --- | --- | --- |
| `HOST` / `PORT` | `127.0.0.1` / `8008` | Backend bind address & port |
| `LOG_LEVEL` / `LOG_FORMAT` | `INFO` / `text` | Logging level & format (`text` \| `json`) |
| `ALLOWED_ORIGINS` | `http://localhost:5173,http://127.0.0.1:5173` | Explicit CORS origins (wildcard `*` stripped) |
| `LLM_MODE` | `auto` | `auto` \| `gemini` \| `offline` |
| `GEMINI_API_KEY` | *(empty)* | Optional Gemini API key (unconfigured by default) |
| `GEMINI_MODEL` | `gemini-2.5-flash` | Gemini model ID for LangChain provider |
| `VECTOR_STORE` | `chroma` | `chroma` (default) or future `pgvector` interface |
| `CHROMA_PERSIST_DIR` | `./backend/chroma_db` | Persistent ChromaDB directory |
| `EMBEDDING_PROVIDER` | `huggingface` | `huggingface` (`BAAI/bge-small-en-v1.5`) \| `tfidf` \| `gemini` |
| `ENABLE_HF_NER` | `false` | Optional lazy-loaded biomedical NER |
| `SQLITE_DB_PATH` | `./backend/data/luminarad.db` | SQLite DB path (checkpoints use sibling file) |
| `CLINICIAN_AUTH_TOKENS` | *(empty)* | Fail-closed Bearer token registry (`token:Display Name:role;...` or JSON list). Empty → HTTP `503` on approval/review routes. |

---

## 11. Testing & Verification Results

Run commands:
```bash
.venv/bin/pytest backend/tests/ -q
npx tsc --noEmit && npm run build
npm run lint
```

Verified results from the final completed build:
- **Backend pytest:** **`73 passed`** (0 failed) — covers Phase 1 foundation, RAG & cross-organ isolation, 7 guideline dispatchers, prior-study diff, 5-layer guardrails & 13 synthetic traps, mocked LLM/Gemini fallback, LangGraph pause/resume/isolation/auto-repair, auth/RBAC/503 fail-closed, workflow listing, DL pipeline unit tests, real DenseNet-121 + Grad-CAM integration, profile CRUD, compare-styles finding preservation & boilerplate-aware groundedness.
- **TypeScript + Vite production build:** **Passed (`0` errors)** (`dist/assets/index-*.js` ~`522.6 kB`, chunk-size advisory `>500 kB`).
- **Oxlint:** **`0` errors**, `19` pre-existing warnings (`set-state-in-effect`, `exhaustive-deps`, unused catch variable in `api.ts`).
- **Concurrent endpoint stress test:** **`12/12` HTTP `200 OK`** across simultaneous `/api/ai/workflows` and `/api/ai/evaluation` requests after adding `threading.RLock()`.
- **Real browser verification (Chrome):** Tested across **`1440×900`**, **`768×900`**, and **`390×844`** covering Dashboard, collapsible sidebar, 3-panel Diagnostic Workstation (`trained_densenet121` + blue `Normal` bar + Grad-CAM + readable toolbar), Training Studio (real artifacts), Reports & AI Studio (`PASS` / `100%` groundedness, Compare Styles preserving `5/5` findings, Profiles, Approval fail-closed), 5-Year Prognosis, and Report & DICOM Tags with `0` runtime JS errors.

---

## 12. Security, Known Limitations & Deferred Work

### Security Controls
- **Fail-closed RBAC** (`backend/auth.py`): empty `CLINICIAN_AUTH_TOKENS` → HTTP `503`; missing/invalid token → `401`; unauthorized role → `403`; constant-time `hmac.compare_digest`.
- Explicit non-wildcard CORS, upload filename sanitization (`Path(...).name`), redacted error logs, and `X-Request-ID` tracing.
- `.env`, `*.db*`, `backend/chroma_db/`, `data_raw/`, `backend/ml/artifacts/`, `*.pt`/`*.pth`, `.venv/`, `node_modules/`, and `dist/` are excluded via `.gitignore` and `.dockerignore`.

### Known Limitations
1. **Educational prototype — not clinically validated:** `100%` adversarial trap detection applies solely to the 13 synthetic test cases in `backend/data/guardrail_traps.json`.
2. **Narrow ML scope:** `trained_densenet121` only classifies pediatric `NORMAL` vs `PNEUMONIA`; non-chest studies use heuristic profiles.
3. **Grad-CAM is qualitative attention only** (zero bounding boxes or segmentation masks).
4. **Threshold calibration trade-off:** Validation Youden threshold `0.09225` favors sensitivity (`0.9923`) over specificity (`0.6624`) on the official test split.
5. **Local-only dataset/weights:** `data_raw/` and `backend/ml/artifacts/best_model.pt` are gitignored to keep the repository lightweight; follow Section 8 to reproduce locally.
6. **Legacy `/api/reports/generate`** remains open alongside the RBAC-protected LangGraph workflow for backward compatibility.
7. **No frontend unit test runner** (e.g., Vitest/Jest) is configured; Web Speech API dictation fallback compiles cleanly and requires manual mic testing.
8. **Minor static UI notes:** Sample placeholder `chest_normal.jpg` contains burned-in text near HUD corners; Prognosis canvas X-axis starts at `Yr 1`; `3` legacy form fields lack `id`/`name`; `522 kB` JS bundle advisory.

### Deferred Capabilities (₹0 Budget)
- **Live Gemini API execution:** Provider abstraction & prompts ready; `GEMINI_API_KEY` intentionally unset.
- **Google Cloud Platform (GCP) deployment:** Cloud Run, Cloud Healthcare API (DICOMweb), Cloud Storage, Cloud SQL (`pgvector`), Vertex AI, IAM/Secret Manager, and CI/CD deferred.
- **Production-grade authentication:** Static Bearer tokens only; OIDC/JWT/SSO, MFA, expiry, TLS termination, rate limiting, and immutable audit retention deferred.
- **Docker image rebuild:** Existing Phase 8.1 images preserved; rebuild locally when shipping DL-3 + UI redesign inside containers.

---

## 13. Repository Structure

```text
luminarad-pacs/
├── backend/
│   ├── main.py                      # FastAPI core app (10 PACS routes, CORS, health, analyze, upload)
│   ├── auth.py                      # Fail-closed Bearer token RBAC
│   ├── config.py                    # Environment settings (pydantic-settings)
│   ├── logging_config.py            # Structured logger with X-Request-ID & secret redaction
│   ├── requirements.txt             # Python runtime + RAG/LangChain/LangGraph/torchvision deps
│   ├── Dockerfile                   # python:3.13-slim non-root container
│   ├── db/                          # schema.sql + SQLiteStore (studies, drafts, profiles, continuity, audit)
│   ├── routes/ai_router.py          # 26 /api/ai/* REST routes (thread-safe AIServiceContainer)
│   ├── ml/                          # prepare_data, dataset, model, train, evaluate, inference (DenseNet-121 + Grad-CAM)
│   ├── ai/                          # rag/, guidelines/, style/, comparison/, guardrails/, llm/, hf_models/, graph.py
│   ├── knowledge_base/              # 8 provenance-tagged medical reference Markdown documents
│   ├── data/                        # studies.json, kaggleDatasets.json, synthetic_studies_ext.json, guardrail_traps.json
│   └── tests/                       # 11 pytest modules (73 tests)
├── public/samples/                  # Demo reference images (uploads excluded/local)
├── src/
│   ├── components/
│   │   ├── AIStudio/                # 12 modular AI Studio components + aiStudioStyles.css
│   │   ├── AnalysisTabs/            # FindingsTab, PrognosisTab, DicomMetadataTab, TrainingConsoleTab
│   │   ├── Sections/                # PatientHubSection, PrognosisStudioSection, TrainingStudioSection, ReportSection
│   │   ├── DicomViewport.tsx        # Dual-layer image + HTML5 Canvas viewport
│   │   ├── Navbar.tsx               # Collapsible deep-navy sidebar & mobile drawer
│   │   └── StudySelector.tsx        # Workstation study strip & upload trigger
│   ├── services/api.ts              # Centralized typed API client
│   ├── types/                       # index.ts & ai.ts
│   ├── index.css                    # Modern Clinical PACS design tokens
│   └── App.tsx                      # App shell & 3-panel Diagnostic Workstation
├── docker-compose.yml               # Local ARM64/AMD64 stack + 4 named volumes
├── Dockerfile.frontend              # Node 22 build -> Nginx 1.27 Alpine
├── nginx.conf                       # /api proxy + security headers
├── .env.example / .gitignore / .dockerignore
├── PROJECT_MASTER_SHEET.md          # Concise quick-reference sheet
└── README.md                        # Complete project documentation
```

---

## License

MIT License (no `LICENSE` file is currently committed in the repository root).
