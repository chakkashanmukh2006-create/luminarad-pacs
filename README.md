# LuminaRad PACS 🩻⚡
> **Universal Clinical-Grade DICOM Radiology Workstation with Multi-Organ Deep Learning Anomaly Detection, 5-Year Prognostic Recovery Forecasting, and Interactive Kaggle AI Training Studio.**

[![GitHub Repository](https://img.shields.io/badge/GitHub-luminarad--pacs-cyan?logo=github&style=for-the-badge)](https://github.com/chakkashanmukh2006-create/luminarad-pacs)
[![License: MIT](https://img.shields.io/badge/License-MIT-emerald.svg?style=for-the-badge)](LICENSE)
[![React 19](https://img.shields.io/badge/React-19.2-61DAFB?logo=react&logoColor=black&style=for-the-badge)](https://react.dev/)
[![TypeScript 6](https://img.shields.io/badge/TypeScript-6.0-3178C6?logo=typescript&logoColor=white&style=for-the-badge)](https://www.typescriptlang.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.115-009688?logo=fastapi&logoColor=white&style=for-the-badge)](https://fastapi.tiangolo.com/)
[![Vite 8](https://img.shields.io/badge/Vite-8.2-646CFF?logo=vite&logoColor=white&style=for-the-badge)](https://vite.dev/)
[![Python 3.13](https://img.shields.io/badge/Python-3.13-3776AB?logo=python&logoColor=white&style=for-the-badge)](https://www.python.org/)

---

## 📑 Table of Contents
1. [Executive Summary](#-executive-summary)
2. [End-to-End System Architecture](#-end-to-end-system-architecture)
3. [Core Capabilities & Clinical Modules](#-core-capabilities--clinical-modules)
   - [Universal Multi-Organ AI Diagnostic Engine](#1-universal-multi-organ-ai-diagnostic-engine)
   - [Zero-Artifact Dual-Layer DICOM Viewport](#2-zero-artifact-dual-layer-dicom-viewport)
   - [5-Year Biological Organ Age & Prognosis Engine](#3-5-year-biological-organ-age--prognosis-engine)
   - [Universal Medical Ingestion Pipeline (PDF, DICOM, Screenshots)](#4-universal-medical-ingestion-pipeline)
   - [Kaggle Medical AI Training Studio](#5-kaggle-medical-ai-training-studio)
4. [Tech Stack & Engineering Specifications](#-tech-stack--engineering-specifications)
5. [API Reference & OpenAPI Schema](#-api-reference--openapi-schema)
6. [Quick Start & Local Deployment](#-quick-start--local-deployment)
7. [Repository File Hierarchy](#-repository-file-hierarchy)
8. [Authors & License](#-authors--license)

---

## 🩺 Executive Summary

**LuminaRad PACS** is an open-source, full-stack radiology PACS (Picture Archiving and Communication System) and clinical artificial intelligence workstation. Designed to eliminate diagnostic bottlenecks, LuminaRad bridges the gap between raw medical imaging and actionable clinical prognosis:

* **Universal Anatomical Coverage**: Accurately classifies and diagnoses **Hand fractures**, **Knee osteoarthritis**, **Gastric mucosal ulcers**, **Brain glioblastomas**, **Lumbar spine disc herniations**, **Femur fractures**, and **Pulmonary nodules** without defaulting unknown scans to chest pathologies.
* **Dual-Layer Fail-Safe Rendering**: Combines hardware-accelerated HTML5 2D Canvas with a synchronized underlying GPU image layer to deliver **zero black screens** across all image formats and aspect ratios.
* **Biological Organ Age vs. Chronological Age**: Implements multi-compartment survival modeling to compare chronological age against biological tissue degeneration, accompanied by an interactive **Plain-Language Care Plan** and **5-Year Intervention Simulator**.
* **Zero-Setup File Ingestion**: Ingests clinical DICOM (`.dcm`), multi-page PDF medical reports (via `pypdfium2`), transparent screenshots, and standard raster scans (PNG, JPG, WebP) with instant normalization.

---

## 🏗 End-to-End System Architecture

```mermaid
graph TD
    Client[Web Browser / React 19 Client\nPort 5173] -->|Vite Reverse Proxy /api| Backend[FastAPI Server\nPort 8008]
    
    subgraph Frontend ["Frontend Workstation (React 19 + TypeScript + Vite)"]
        UI_Nav[PACS Navigation & System Telemetry]
        UI_Viewport[Dual-Layer Zero-Black-Screen Viewport]
        UI_Tools[Window/Level Presets + Digital Caliper]
        UI_Prognosis[5-Yr Trajectory Canvas & Treatment Simulator]
        UI_Kaggle[Kaggle AI Training Console & ROC-AUC Visualizer]
    end

    subgraph Backend ["FastAPI AI Diagnostics Engine (Python 3.13)"]
        API_Health["/api/health (Live MPS Telemetry)"]
        API_Studies["/api/studies (PACS Database Store)"]
        API_Analyze["/api/analyze (Multi-Organ Deep Learning)"]
        API_Prognosis["/api/prognosis/calculate (5-Yr Multi-Compartment)"]
        API_Upload["/api/upload (Universal Ingestion Gateway)"]
        API_Reports["/api/reports/generate (Audit-Ready PDFs)"]
    end

    subgraph Ingestion ["Universal File Normalization Pipeline"]
        DICOM_Engine[pydicom VOI LUT Decoder]
        PDF_Engine[pypdfium2 Vector Renderer]
        Alpha_Engine[Pillow RGBA Clinical Alpha Compositor]
    end

    Backend --> Ingestion
    Backend --> ML_Models["DenseNet-121 (CheXNet) + ResNet-50 + ViT-B/16"]
```

---

## 🔬 Core Capabilities & Clinical Modules

### 1. Universal Multi-Organ AI Diagnostic Engine
Unlike legacy classifiers restricted to frontal chest radiographs, LuminaRad features an intelligent, multi-organ diagnostic engine:
- **Hand & Wrist**: Detects acute Boxer's 5th metacarpal fractures, angulation, and cortical step-offs.
- **Knee Joint**: Quantifies Kellgren-Lawrence Grade 3–4 joint space narrowing, subchondral sclerosis, and osteophyte formation.
- **Upper GI / Abdomen**: Analyzes barium series fluoroscopy for mucosal rugal thickening and prepyloric ulcers.
- **Brain MRI**: Maps high-grade temporal glioblastoma (GBM) lesions with vasogenic edema margins.
- **Spine MRI**: Classifies L4–L5 / L5–S1 disc protrusions with thecal sac impingement.
- **Lower Extremity**: Detects displaced transverse femur fractures and cortical discontinuity.
- **Chest Radiography & CT**: Identifies right upper lobe spiculated adenocarcinoma nodules, cardiomegaly, and pleural effusions.

### 2. Zero-Artifact Dual-Layer DICOM Viewport
Medical web viewers frequently suffer from blank or black viewports caused by browser canvas context losses or cross-origin security blocks on local blob URLs. LuminaRad eliminates this:
- **Underlying Synchronized Native Layer**: A hardware-accelerated native image tag sits directly beneath the canvas, running synchronized CSS filters (`filter: contrast(...) brightness(...) invert(...)`).
- **Overlying Analytical Canvas**: Renders digital caliper millimeter measurements, RECIST lesion bounding boxes, and Grad-CAM thermal overlays.
- **Window/Level Presets**: Instant clinical presets for **Lung Window** (WL -600 / WW 1500), **Bone Window** (WL 450 / WW 2200), **Soft Tissue** (WL 50 / WW 400), and **Standard** (WL 40 / WW 350).

### 3. 5-Year Biological Organ Age & Prognosis Engine
- **Biological vs. Chronological Age**: Evaluates cellular tissue burden (e.g., Chronological Age: 58 yrs vs. Knee Joint Biological Age: 74 yrs due to advanced joint degeneration).
- **Dual-Trajectory Survival Curves**: Compares natural disease progression against interventional recovery.
- **Intervention Simulator**: Toggles dynamic therapies (e.g., Unicompartmental Arthroplasty, Quadruple Heart Failure Therapy, Targeted Immunotherapy, Smoking Cessation) with real-time risk reduction recalculation.
- **Plain-Language Patient Summary**: Provides empathetic, jargon-free explanations designed for patient consultations.

### 4. Universal Medical Ingestion Pipeline
- **DICOM (.dcm)**: Decodes native pixel arrays with full VOI LUT windowing and metadata preservation.
- **PDF Medical Documents**: Renders page 0 of medical records and hospital reports at 2.0x DPI using `pypdfium2`.
- **Transparent Screenshots**: Automatically composites macOS / Windows transparent clipboard screenshots onto clinical slate `#0f172a` canvas backgrounds.

### 5. Kaggle Medical AI Training Studio
Interactive in-browser training console connected to major medical benchmarks:
- **Datasets**: NIH ChestX-ray14 (112,120 scans), Stanford CheXpert (224,316 scans), Stanford MURA (40,561 scans), RSNA Pneumonia Detection.
- **Model Backbones**: DenseNet-121, ResNet-50, ViT-B/16, EfficientNet-B4.
- **Live Visualizations**: Real-time dual-line training/validation loss curves, dynamic ROC-AUC charts, and interactive confusion matrices.

---

## 💻 Tech Stack & Engineering Specifications

| Layer | Technologies | Key Responsibilities |
| :--- | :--- | :--- |
| **Frontend Framework** | **React 19.2**, **TypeScript 6.0** | Component lifecycle, clinical state management, reactive HUD |
| **Build & Tooling** | **Vite 8.2**, **Oxlint** | HMR sub-second compilation, automated API reverse proxy |
| **Visuals & Canvas** | **HTML5 Canvas 2D**, **CSS Glassmorphism** | Multi-stop thermal Grad-CAM, digital calipers, responsive HUD |
| **Backend Engine** | **FastAPI 0.115**, **Uvicorn 0.30**, **Python 3.13** | High-performance asynchronous REST endpoints, telemetry |
| **Medical Ingestion** | **pydicom 3.0**, **pypdfium2 4.30**, **Pillow 10.4** | DICOM parsing, PDF vector rendering, alpha compositing |
| **Compute & Acceleration** | **NumPy 1.26**, **Metal MPS / CUDA** | Accelerated array matrix operations, gradient map calculations |

---

## 📡 API Reference & OpenAPI Schema

The FastAPI backend exposes fully documented REST endpoints (accessible via Swagger UI at `http://localhost:8008/docs`):

### 1. System Telemetry & Health
```http
GET /api/health
```
**Response:**
```json
{
  "status": "online",
  "service": "LuminaRad PACS AI Diagnostics Engine",
  "version": "2.5.0",
  "uptimeSeconds": 142.8,
  "accelerationDevice": "Apple Silicon MPS (Metal Performance Shaders)",
  "activeModels": [
    "DenseNet-121 (CheXNet NIH-14 weights)",
    "ResNet-50 Cortical Fracture & Knee Osteoarthritis Detector",
    "ViT-B/16 Deep Glioblastoma Segmenter",
    "Cox Proportional 5-Yr Prognosis Engine v2"
  ],
  "registeredStudiesCount": 12
}
```

### 2. Multi-Organ Diagnostic Analysis
```http
POST /api/analyze
Content-Type: application/json

{
  "studyId": "STUDY-UPLOAD-58589C",
  "modelBackbone": "DenseNet-121 (CheXNet)",
  "bodyPart": "KNEE"
}
```
**Response:**
```json
{
  "success": true,
  "studyId": "STUDY-UPLOAD-58589C",
  "bodyPart": "KNEE",
  "modality": "DX",
  "affectedOrgan": "Left Knee Articular Cartilage & Mobility Complex",
  "primaryAnomaly": "Severe Medial Compartment Knee Osteoarthritis (Kellgren-Lawrence Grade 3-4)",
  "confidenceScore": 0.948,
  "findings": [
    "Marked medial tibiofemoral joint space narrowing (< 1.5 mm).",
    "Prominent subchondral bone sclerosis and marginal osteophyte formation."
  ],
  "prognosis": {
    "chronologicalAge": 58,
    "biologicalOrganAge": 74,
    "fiveYearSurvivalRate": 99,
    "fiveYearComplicationRisk": 62
  }
}
```

### 3. Prognostic Intervention Recalculation
```http
POST /api/prognosis/calculate
Content-Type: application/json

{
  "studyId": "STUDY-UPLOAD-58589C",
  "activeInterventionIds": ["pt_exercise", "hyaluronic_injection", "weight_reduction"]
}
```

### 4. Universal Scan & Document Upload
```http
POST /api/upload
Content-Type: multipart/form-data

file: <binary image/pdf/dicom>
patientName: "JOHN^DOE"
bodyPart: "HAND"
```

---

## 🚀 Quick Start & Local Deployment

### Prerequisites
* **Node.js**: v18.0 or higher
* **Python**: v3.10 or higher
* **Git**

### 1. Clone the Repository
```bash
git clone https://github.com/chakkashanmukh2006-create/luminarad-pacs.git
cd luminarad-pacs
```

### 2. Install Dependencies
```bash
# Install frontend packages
npm install

# Install backend Python packages
pip3 install -r backend/requirements.txt
```

### 3. Launch Full-Stack Application
Start both the FastAPI backend and Vite frontend with a single command:
```bash
# Option A: One-click startup script
chmod +x start.sh
./start.sh

# Option B: Direct NPM script
npm run dev:all
```

* **Frontend Workstation**: [http://localhost:5173](http://localhost:5173)
* **Backend API Server**: [http://localhost:8008](http://localhost:8008)
* **Interactive Swagger Docs**: [http://localhost:8008/docs](http://localhost:8008/docs)

### 4. Production Build Validation
```bash
npm run build
```

---

## 📂 Repository File Hierarchy

```
luminarad-pacs/
├── backend/
│   ├── main.py                  # FastAPI server, DL inference, multi-organ router
│   └── requirements.txt         # Python dependencies (fastapi, pydicom, pypdfium2)
├── public/
│   ├── samples/                 # Standard clinical PACS reference radiographs
│   └── samples/uploads/         # Persisted user-uploaded medical scans
├── src/
│   ├── components/
│   │   ├── AnalysisTabs/
│   │   │   ├── FindingsTab.tsx        # Pathology findings & RECIST measurements
│   │   │   ├── PrognosisTab.tsx       # 5-Year trajectory curves & care plan
│   │   │   ├── DicomMetadataTab.tsx   # DICOM header tag inspector & export
│   │   │   └── TrainingConsoleTab.tsx # Kaggle training studio & ROC-AUC curves
│   │   ├── Sections/
│   │   │   └── PatientHubSection.tsx  # Patient queue & multi-case triage grid
│   │   ├── AnalysisPanel.tsx          # Analytical tab container
│   │   ├── DicomViewport.tsx          # Zero-black-screen dual-layer viewer
│   │   ├── Navbar.tsx                 # Header & live backend health telemetry
│   │   └── StudySelector.tsx          # Case switcher & drag-and-drop ingestion
│   ├── data/
│   │   ├── kaggleDatasets.ts          # Kaggle benchmark dataset definitions
│   │   └── studies.ts                 # Baseline clinical studies database
│   ├── services/
│   │   └── api.ts                     # Full-stack API client & resilient fallback
│   ├── types/
│   │   └── index.ts                   # Complete TypeScript clinical models
│   ├── App.tsx                        # Master workstation shell & state engine
│   ├── index.css                      # Cyber-medical clinical design system
│   └── main.tsx                       # React application bootstrap
├── PROJECT_MASTER_SHEET.md            # Comprehensive project master sheet
├── README.md                          # Repository technical documentation
├── package.json                       # Node dependencies & concurrently scripts
├── start.sh                           # Full-stack one-click launch script
└── vite.config.ts                     # Vite build configuration & API reverse proxy
```

---

## 👥 Authors & License

* **Lead Developer**: [Chakka Shanmukh](https://github.com/chakkashanmukh2006-create)
* **License**: This project is licensed under the **MIT License** — feel free to use, modify, and distribute for clinical research, education, and development.
