"""FastAPI AI Router exposing LuminaRad PACS Rad AI-inspired capabilities (Phase 6).

Reuses all existing Phase 1–5 classes directly without duplicating business logic:
- LLMProviderRouter (Gemini optional via LangChain ↔ OfflineHybridImpressionEngine)
- ClinicalGuardrailAuditor (5-layer deterministic safety auditor)
- RadiologyWorkflowService (LangGraph StateGraph + SQLite checkpointing)
- MedicalRAGRetriever (ChromaDB + BGE-small / TF-IDF fallback)
- compare_with_prior ("Omni Unchanged" & exact interval delta math)
- evaluate_applicable_guidelines (deterministic guideline rules)
- SQLiteStore (drafts, continuity queue, audit trail)
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import re
import threading
from pathlib import Path
from typing import Any, Callable, Dict, List, Literal, Optional

from fastapi import APIRouter, Depends, File, Form, HTTPException, Query, UploadFile, status
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from backend.ai.comparison import compare_with_prior
from backend.ai.graph import (
    RadiologyWorkflowService,
    WorkflowNotFoundError,
    WorkflowStateConflictError,
)
from backend.ai.guardrails import ClinicalGuardrailAuditor
from backend.ai.llm import LLMProviderRouter
from backend.ai.rag import (
    KnowledgeBaseIngestor,
    MedicalRAGRetriever,
    build_embedding_provider,
    build_vector_store,
)
from backend.ai.style import (
    BUILT_IN_STYLES,
    learn_style_from_samples,
    style_from_profile_record,
)
from backend.ml.inference import ChestXRayInferenceService
from backend.ml.retrain_dataset import (
    DEFAULT_UPLOAD_ROOT,
    MAX_ZIP_BYTES,
    DatasetValidationError,
    get_uploaded_dataset,
    ingest_dataset_zip,
    list_uploaded_datasets,
)
from backend.ml.retrain_manager import (
    ACTIVE_STATUSES as RETRAIN_ACTIVE_STATUSES,
    RetrainingJobManager,
    TrainingConflictError,
    TrainingJobNotFoundError,
)
from backend.auth import (
    AuthenticatedClinician,
    require_approver_clinician,
    require_reviewer_clinician,
)
from backend.config import PROJECT_ROOT, Settings, get_settings
from backend.db import SQLiteStore

logger = logging.getLogger("luminarad.api.ai")

router = APIRouter(prefix="/api/ai", tags=["AI Radiology Copilot"])


# ---------------------------------------------------------------------------
# Lazy Injectable Service Container (Zero Duplication, Easy Test Overrides)
# ---------------------------------------------------------------------------

class AIServiceContainer:
    """Holds singleton AI subsystem instances shared by `/api/ai/*` routes."""

    def __init__(
        self,
        *,
        settings: Optional[Settings] = None,
        store: Optional[SQLiteStore] = None,
        study_lookup: Optional[Callable[[str], Optional[Dict[str, Any]]]] = None,
        retriever: Optional[MedicalRAGRetriever] = None,
        llm_router: Optional[LLMProviderRouter] = None,
        workflow_service: Optional[RadiologyWorkflowService] = None,
        auditor: Optional[ClinicalGuardrailAuditor] = None,
        dl_service: Optional[ChestXRayInferenceService] = None,
        retrain_manager: Optional[RetrainingJobManager] = None,
        retrain_upload_root: Optional[Path] = None,
    ) -> None:
        self.settings = settings or get_settings()
        self.store = store or SQLiteStore(self.settings.resolved_sqlite_path)
        self.study_lookup = study_lookup
        self.auditor = auditor or ClinicalGuardrailAuditor()
        self._retriever = retriever
        self._llm_router = llm_router
        self._workflow_service = workflow_service
        self._dl_service = dl_service
        self._retrain_manager = retrain_manager
        self.retrain_upload_root = Path(retrain_upload_root) if retrain_upload_root else DEFAULT_UPLOAD_ROOT
        self._init_lock = threading.RLock()

    def get_dl_service(self) -> ChestXRayInferenceService:
        with self._init_lock:
            if self._dl_service is None:
                self._dl_service = ChestXRayInferenceService()
            return self._dl_service

    def get_retrain_manager(self) -> RetrainingJobManager:
        with self._init_lock:
            if self._retrain_manager is None:
                dl_svc = self.get_dl_service()
                self._retrain_manager = RetrainingJobManager(
                    artifacts_dir=dl_svc.artifacts_dir,
                    upload_root=self.retrain_upload_root,
                )
            return self._retrain_manager

    def get_retriever(self) -> MedicalRAGRetriever:
        with self._init_lock:
            if self._retriever is None:
                chroma_dir = self.settings.resolved_chroma_dir
                tfidf_state = chroma_dir / "tfidf_vectorizer.pkl"
                embedder = build_embedding_provider(
                    provider=self.settings.embedding_provider,
                    model_name=self.settings.hf_embedding_model,
                    tfidf_state_path=tfidf_state,
                )
                vs = build_vector_store(
                    store_type=self.settings.vector_store,
                    persist_dir=chroma_dir,
                    database_url=(
                        self.settings.database_url.get_secret_value()
                        if self.settings.database_url
                        else None
                    ),
                )
                if vs.count() == 0:
                    kb_dir = PROJECT_ROOT / "backend" / "knowledge_base"
                    if kb_dir.exists():
                        KnowledgeBaseIngestor(vs, embedder).ingest_directory(kb_dir)
                self._retriever = MedicalRAGRetriever(vs, embedder)
            return self._retriever

    def get_llm_router(self) -> LLMProviderRouter:
        with self._init_lock:
            if self._llm_router is None:
                self._llm_router = LLMProviderRouter(
                    settings=self.settings,
                    retriever=self.get_retriever(),
                    auditor=self.auditor,
                )
            return self._llm_router

    def get_workflow_service(self) -> RadiologyWorkflowService:
        with self._init_lock:
            if self._workflow_service is None:
                self._workflow_service = RadiologyWorkflowService(
                    settings=self.settings,
                    store=self.store,
                    llm_router=self.get_llm_router(),
                    retriever=self.get_retriever(),
                    auditor=self.auditor,
                )
            return self._workflow_service

    def resolve_study(self, study_id: Optional[str]) -> Optional[Dict[str, Any]]:
        if not study_id:
            return None
        if self.study_lookup is None:
            return None
        return self.study_lookup(study_id)


_DEFAULT_CONTAINER: Optional[AIServiceContainer] = None


def configure_ai_container(container: AIServiceContainer) -> None:
    """Attach the shared AIServiceContainer configured by `backend.main`."""
    global _DEFAULT_CONTAINER
    _DEFAULT_CONTAINER = container


def get_ai_container() -> AIServiceContainer:
    global _DEFAULT_CONTAINER
    if _DEFAULT_CONTAINER is None:
        _DEFAULT_CONTAINER = AIServiceContainer()
    return _DEFAULT_CONTAINER


# ---------------------------------------------------------------------------
# Strict Pydantic Schemas with OpenAPI Examples
# ---------------------------------------------------------------------------

class MeasurementInput(BaseModel):
    label: str = Field(..., min_length=1, max_length=200)
    laterality: Optional[Literal["left", "right", "bilateral"]] = None
    diameter_mm: Optional[float] = Field(None, gt=0, le=500)
    density_hu: Optional[float] = Field(None, ge=-1024, le=4000)


class PriorStudyInput(BaseModel):
    id: str = Field(..., min_length=1, max_length=100)
    bodyPart: str = Field(..., min_length=2, max_length=40)
    modality: Optional[str] = Field(None, max_length=10)
    studyDate: Optional[str] = Field(None, max_length=20)
    findings: List[str] = Field(default_factory=list)
    measurements: List[MeasurementInput] = Field(default_factory=list)


class ImpressionGenerateRequest(BaseModel):
    model_config = {
        "json_schema_extra": {
            "example": {
                "study_id": "STUDY-CT-88201",
                "study_body_part": "CHEST",
                "study_modality": "CT",
                "current_study_date": "2026-12-01",
                "findings": [
                    "Right upper lobe solitary solid pulmonary nodule measuring 7.2 mm.",
                    "No pleural effusion or pneumothorax."
                ],
                "measurements": [
                    {"label": "Right upper lobe pulmonary nodule", "laterality": "right", "diameter_mm": 7.2}
                ],
                "style_profile": "concise",
                "llm_mode": "auto",
                "use_rag": True
            }
        }
    }

    study_id: Optional[str] = Field(None, description="Registered PACS study ID (validated if provided)")
    study_body_part: str = Field(..., min_length=2, max_length=40)
    study_modality: str = Field(..., min_length=2, max_length=10)
    current_study_date: Optional[str] = Field(None, max_length=20)
    findings: List[str] = Field(..., min_length=1, max_length=50)
    measurements: List[MeasurementInput] = Field(default_factory=list)
    prior_study: Optional[PriorStudyInput] = None
    clinical_context: Dict[str, Any] = Field(default_factory=dict)
    style_profile: Literal["concise", "academic", "action_first"] = "concise"
    profile_id: Optional[str] = Field(
        None,
        max_length=80,
        description="Optional SQLite radiologist profile ID (overrides built-in style_profile preset).",
    )
    llm_mode: Optional[Literal["auto", "gemini", "offline"]] = None
    use_rag: bool = True


class WorkflowStartRequest(ImpressionGenerateRequest):
    study_id: str = Field(..., min_length=1, max_length=100)
    patient_id: str = Field(default="SYNTH-PATIENT", min_length=1, max_length=100)


class WorkflowEditRequest(BaseModel):
    model_config = {
        "json_schema_extra": {
            "example": {
                "edited_impression": "IMPRESSION:\n1. Right upper lobe solid pulmonary nodule measuring 7.2 mm.\n2. No pneumothorax."
            }
        }
    }

    edited_impression: str = Field(..., min_length=5, max_length=10000)


class WorkflowApproveRequest(BaseModel):
    model_config = {
        "json_schema_extra": {
            "example": {
                "edited_impression": None,
                "override_reason": None
            }
        }
    }

    edited_impression: Optional[str] = Field(None, max_length=10000)
    override_reason: Optional[str] = Field(
        None,
        max_length=1000,
        description="Required (>=10 chars) if approving while critical guardrail flags remain unresolved.",
    )


class WorkflowRejectRequest(BaseModel):
    reason: str = Field(..., min_length=5, max_length=1000)


class AssistantRefineRequest(BaseModel):
    model_config = {
        "json_schema_extra": {
            "example": {
                "study_body_part": "CHEST",
                "study_modality": "CT",
                "findings_text": "Right upper lobe solid pulmonary nodule measuring 7.2 mm.\nNo pneumothorax.",
                "current_draft": "1. Right upper lobe solid pulmonary nodule measuring 7.2 mm.",
                "instruction": "Make this action-first and include follow-up recommendation.",
                "llm_mode": "offline"
            }
        }
    }

    study_body_part: str = Field(..., min_length=2, max_length=40)
    study_modality: str = Field(..., min_length=2, max_length=10)
    findings_text: str = Field(..., min_length=5, max_length=10000)
    current_draft: str = Field(..., min_length=5, max_length=10000)
    instruction: str = Field(..., min_length=3, max_length=1000)
    measurements: List[MeasurementInput] = Field(default_factory=list)
    llm_mode: Optional[Literal["auto", "gemini", "offline"]] = None


class RagQueryRequest(BaseModel):
    model_config = {
        "json_schema_extra": {
            "example": {
                "question": "What is the Fleischner 2017 follow-up interval for a 6 to 8 mm solid pulmonary nodule?",
                "study_body_part": "CHEST",
                "study_modality": "CT",
                "top_k": 3,
                "include_safety_standards": False,
                "llm_mode": "offline"
            }
        }
    }

    question: str = Field(..., min_length=5, max_length=2000)
    study_body_part: str = Field(..., min_length=2, max_length=40)
    study_modality: str = Field(..., min_length=2, max_length=10)
    top_k: int = Field(default=3, ge=1, le=8)
    include_safety_standards: bool = False
    llm_mode: Optional[Literal["auto", "gemini", "offline"]] = None


class CompareRequest(BaseModel):
    current_body_part: str = Field(..., min_length=2, max_length=40)
    current_date: Optional[str] = Field(None, max_length=20)
    current_findings: List[str] = Field(..., min_length=1, max_length=50)
    current_measurements: List[MeasurementInput] = Field(default_factory=list)
    prior_study: Optional[PriorStudyInput] = None


class AuditRequest(BaseModel):
    model_config = {
        "json_schema_extra": {
            "example": {
                "study_body_part": "CHEST",
                "study_modality": "CT",
                "input_findings_text": "Left lower lobe solid pulmonary nodule measuring 8.0 mm.",
                "impression_text": "1. Right lower lobe solid pulmonary nodule measuring 8.0 mm."
            }
        }
    }

    study_body_part: str = Field(..., min_length=2, max_length=40)
    study_modality: str = Field(..., min_length=2, max_length=10)
    input_findings_text: str = Field(..., min_length=1, max_length=10000)
    impression_text: str = Field(default="", max_length=10000)
    measurements: List[MeasurementInput] = Field(default_factory=list)
    prior_summary_lines: List[str] = Field(default_factory=list)
    guideline_texts: List[str] = Field(default_factory=list)


class ContinuityCreateRequest(BaseModel):
    study_id: str = Field(..., min_length=1, max_length=100)
    patient_id: str = Field(default="SYNTH-PATIENT", min_length=1, max_length=100)
    finding_summary: str = Field(..., min_length=3, max_length=500)
    recommendation_text: str = Field(..., min_length=3, max_length=1000)
    guideline_id: Optional[str] = Field(None, max_length=100)
    due_date: Optional[str] = Field(None, max_length=20)
    priority: Literal["URGENT", "HIGH", "ROUTINE"] = "ROUTINE"


class ContinuityUpdateRequest(BaseModel):
    status: Literal["PENDING", "ORDERED", "SCHEDULED", "CLOSED"]


class StyleLearnRequest(BaseModel):
    samples: List[str] = Field(..., min_length=1, max_length=5)
    display_name: str = Field(default="Custom Learned Voice", min_length=2, max_length=80)


class RadiologistProfileCreateRequest(BaseModel):
    id: Optional[str] = Field(None, max_length=60)
    display_name: str = Field(..., min_length=2, max_length=100)
    description: str = Field(default="", max_length=400)
    reporting_style: Literal["concise", "detailed", "action_first"] = "concise"
    preferred_terminology: str = Field(default="", max_length=400)
    findings_format: str = Field(default="bullet_concise", max_length=80)
    impression_format: str = Field(default="numbered_concise", max_length=80)
    recommendation_wording: str = Field(default="", max_length=400)
    custom_instructions: str = Field(default="", max_length=1000)


class RadiologistProfileUpdateRequest(BaseModel):
    display_name: Optional[str] = Field(None, min_length=2, max_length=100)
    description: Optional[str] = Field(None, max_length=400)
    reporting_style: Optional[Literal["concise", "detailed", "action_first"]] = None
    preferred_terminology: Optional[str] = Field(None, max_length=400)
    findings_format: Optional[str] = Field(None, max_length=80)
    impression_format: Optional[str] = Field(None, max_length=80)
    recommendation_wording: Optional[str] = Field(None, max_length=400)
    custom_instructions: Optional[str] = Field(None, max_length=1000)
    is_active: Optional[bool] = None


class CompareStylesRequest(BaseModel):
    study_id: Optional[str] = None
    study_body_part: str = Field(..., min_length=2, max_length=40)
    study_modality: str = Field(..., min_length=2, max_length=10)
    current_study_date: Optional[str] = Field(None, max_length=20)
    findings: List[str] = Field(..., min_length=1, max_length=50)
    measurements: List[MeasurementInput] = Field(default_factory=list)
    prior_study: Optional[PriorStudyInput] = None
    clinical_context: Dict[str, Any] = Field(default_factory=dict)
    profile_ids: List[str] = Field(
        default_factory=lambda: ["dr-ananya-rao", "dr-arjun-mehta"],
        min_length=2,
        max_length=2,
    )
    llm_mode: Optional[Literal["auto", "gemini", "offline"]] = None
    use_rag: bool = True


def _resolve_profile_and_style(
    container: AIServiceContainer,
    profile_id: Optional[str],
    fallback_style: str,
) -> tuple[Any, Optional[str], Dict[str, Any]]:
    """Resolve optional SQLite radiologist profile into a style object + snapshot."""
    if not profile_id:
        return fallback_style, None, {}
    rec = container.store.get_radiologist_profile(profile_id)
    if rec is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail={"error_code": "PROFILE_NOT_FOUND", "message": f"Radiologist profile '{profile_id}' not found."},
        )
    if not rec.get("is_active", True):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail={"error_code": "PROFILE_INACTIVE", "message": f"Radiologist profile '{profile_id}' is inactive."},
        )
    return style_from_profile_record(rec), rec["id"], rec


# ---------------------------------------------------------------------------
# Helper: Safe Workflow Projection (Never Expose Internal Checkpoints / Secrets)
# ---------------------------------------------------------------------------

def _safe_workflow_response(raw: Dict[str, Any]) -> Dict[str, Any]:
    st = raw.get("state", {})
    return {
        "thread_id": raw["thread_id"],
        "is_paused": raw["is_paused"],
        "next_nodes": raw["next_nodes"],
        "draft_id": st.get("draft_id"),
        "study_id": st.get("study_id"),
        "study_body_part": st.get("study_body_part"),
        "study_modality": st.get("study_modality"),
        "style_profile": st.get("style_profile"),
        "generation_source": st.get("generation_source"),
        "fallback_reason": st.get("fallback_reason"),
        "is_draft": st.get("is_draft", True),
        "review_required": st.get("review_required", True),
        "disclaimer_banner": st.get("disclaimer_banner"),
        "approval_status": st.get("approval_status"),
        "guardrail_status": st.get("guardrail_status"),
        "guardrail_audit": st.get("guardrail_audit", {}),
        "impression_text": st.get("impression_text", ""),
        "statement_links": st.get("statement_links", []),
        "prior_comparison": st.get("prior_comparison"),
        "guidelines": st.get("guidelines", []),
        "rag_citations": st.get("rag_citations", []),
        "repair_attempts": st.get("repair_attempts", 0),
        "repair_history": st.get("repair_history", []),
        "clinician_name": st.get("clinician_name"),
        "override_reason": st.get("override_reason"),
        "review_message": st.get("review_message", ""),
        "history": st.get("history", []),
    }


def _validate_study_if_known(container: AIServiceContainer, study_id: Optional[str], *, require_registered: bool = False) -> None:
    if not study_id:
        return
    if container.study_lookup is not None and require_registered:
        found = container.resolve_study(study_id)
        if found is None:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail={
                    "error_code": "STUDY_NOT_FOUND",
                    "message": f"Study '{study_id}' was not found in the PACS archive.",
                },
            )


# ---------------------------------------------------------------------------
# 1. AI Impression Generation
# ---------------------------------------------------------------------------

@router.post(
    "/impression/generate",
    summary="Generate an AI-assisted radiology Impression draft",
    description=(
        "Synthesizes an editable DRAFT Impression using LangChain/Gemini (when configured) "
        "or the deterministic offline hybrid engine. Every output passes through the identical "
        "5-layer clinical guardrail auditor and is persisted as a draft requiring radiologist review."
    ),
)
def generate_impression(
    req: ImpressionGenerateRequest,
    container: AIServiceContainer = Depends(get_ai_container),
):
    _validate_study_if_known(container, req.study_id, require_registered=bool(req.study_id))
    llm_router = container.get_llm_router()
    style_obj, resolved_profile_id, profile_snap = _resolve_profile_and_style(
        container, req.profile_id, req.style_profile
    )

    result = llm_router.generate_impression(
        study_body_part=req.study_body_part,
        study_modality=req.study_modality,
        findings=req.findings,
        current_study_date=req.current_study_date,
        measurements=[m.model_dump() for m in req.measurements],
        prior_study=req.prior_study.model_dump() if req.prior_study else None,
        style=style_obj,
        clinical_context=req.clinical_context,
        llm_mode=req.llm_mode,
        use_rag=req.use_rag,
    )

    draft = container.store.save_report_draft(
        study_id=req.study_id or f"AD-HOC-{req.study_modality}-{req.study_body_part}",
        findings_text="\n".join(req.findings),
        impression_text=result.get("impression_text", ""),
        style_profile=result.get("style_profile", req.style_profile),
        generation_source=result.get("generation_source", "offline_hybrid"),
        guardrail_status=result.get("guardrail_audit", {}).get("overall_status", "BLOCK"),
        guardrail_report=result.get("guardrail_audit", {}),
        approval_status=result.get("approval_status", "PENDING_RADIOLOGIST_APPROVAL"),
        prior_study_id=req.prior_study.id if req.prior_study else None,
        profile_id=resolved_profile_id,
        profile_snapshot=profile_snap,
    )

    # Log non-PHI metadata only
    logger.info(
        "Impression generated: draft=%s profile=%s modality=%s body_part=%s source=%s audit=%s",
        draft["id"],
        resolved_profile_id or req.style_profile,
        req.study_modality,
        req.study_body_part,
        result.get("generation_source"),
        result.get("guardrail_audit", {}).get("overall_status"),
    )
    return {
        "draft_id": draft["id"],
        "profile_id": resolved_profile_id,
        "profile_snapshot": profile_snap or None,
        **result,
    }


# ---------------------------------------------------------------------------
# 2–5. LangGraph Workflow Endpoints (Start, Status, Edit, Approve, Reject)
# ---------------------------------------------------------------------------

@router.post(
    "/workflow/start",
    status_code=status.HTTP_201_CREATED,
    summary="Start a persistent LangGraph radiology reporting workflow",
    description=(
        "Executes domain validation, anatomy lock, prior comparison, RAG guideline retrieval, "
        "Impression drafting, 5-layer audit, bounded 1x auto-repair, and pauses at "
        "`PENDING_RADIOLOGIST_APPROVAL` using SQLite checkpointing."
    ),
)
def start_workflow(
    req: WorkflowStartRequest,
    container: AIServiceContainer = Depends(get_ai_container),
):
    _validate_study_if_known(container, req.study_id, require_registered=True)
    style_obj, resolved_profile_id, profile_snap = _resolve_profile_and_style(
        container, req.profile_id, req.style_profile
    )
    svc = container.get_workflow_service()
    raw = svc.start_workflow(
        study_id=req.study_id,
        patient_id=req.patient_id,
        study_body_part=req.study_body_part,
        study_modality=req.study_modality,
        findings=req.findings,
        current_study_date=req.current_study_date,
        measurements=[m.model_dump() for m in req.measurements],
        prior_study=req.prior_study.model_dump() if req.prior_study else None,
        clinical_context=req.clinical_context,
        style_profile=resolved_profile_id or (style_obj if isinstance(style_obj, str) else style_obj.profile_id),
        llm_mode=req.llm_mode,
        use_rag=req.use_rag,
    )
    # Persist profile metadata link onto report_drafts row created by graph
    draft_id = raw.get("state", {}).get("draft_id")
    if draft_id and resolved_profile_id:
        container.store.save_report_draft(
            draft_id=draft_id,
            study_id=req.study_id,
            findings_text="\n".join(req.findings),
            impression_text=raw.get("state", {}).get("impression_text", ""),
            style_profile=resolved_profile_id,
            generation_source=raw.get("state", {}).get("generation_source", "offline_hybrid"),
            guardrail_status=raw.get("state", {}).get("guardrail_status", "PENDING"),
            guardrail_report=raw.get("state", {}).get("guardrail_audit", {}),
            approval_status=raw.get("state", {}).get("approval_status", "PENDING_RADIOLOGIST_APPROVAL"),
            profile_id=resolved_profile_id,
            profile_snapshot=profile_snap,
        )
    resp = _safe_workflow_response(raw)
    resp["profile_id"] = resolved_profile_id
    resp["profile_snapshot"] = profile_snap or None
    return resp


@router.get(
    "/workflows",
    summary="List persisted LangGraph reporting workflows (paginated, safe projection)",
    description=(
        "Returns safe summaries of workflow threads persisted in SQLite checkpoints without "
        "exposing raw checkpoint payloads, internal graph configs, or secrets."
    ),
)
def list_workflows(
    approval_status: Optional[
        Literal[
            "DRAFT",
            "PENDING_RADIOLOGIST_APPROVAL",
            "APPROVED",
            "REJECTED",
            "BLOCKED_BY_GUARDRAILS",
        ]
    ] = Query(None),
    study_id: Optional[str] = Query(None, max_length=120),
    limit: int = Query(20, ge=1, le=100),
    offset: int = Query(0, ge=0),
    container: AIServiceContainer = Depends(get_ai_container),
):
    result = container.get_workflow_service().list_workflows(
        limit=limit,
        offset=offset,
        approval_status=approval_status,
        study_id=study_id,
    )
    return {
        "total": result["total"],
        "limit": result["limit"],
        "offset": result["offset"],
        "items": [_safe_workflow_response(item) for item in result["items"]],
    }


@router.get(
    "/workflow/{thread_id}",
    summary="Retrieve workflow status and audited draft state",
    description="Returns safe workflow state persisted in SQLite without exposing raw checkpoint internals or secrets.",
)
def get_workflow_status(
    thread_id: str,
    container: AIServiceContainer = Depends(get_ai_container),
):
    try:
        raw = container.get_workflow_service().get_workflow_state(thread_id)
    except WorkflowNotFoundError as exc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail={"error_code": "WORKFLOW_NOT_FOUND", "message": str(exc)},
        )
    return _safe_workflow_response(raw)


@router.post(
    "/workflow/{thread_id}/review",
    summary="Edit a paused draft and re-run the 5-layer guardrail auditor (Auth required)",
    description=(
        "Requires an authenticated clinician token (`attending`, `radiologist`, or `resident`). "
        "Re-runs all 5 guardrail layers after editing and keeps the workflow paused pending explicit approval."
    ),
)
def review_edit_workflow(
    thread_id: str,
    req: WorkflowEditRequest,
    clinician: AuthenticatedClinician = Depends(require_reviewer_clinician),
    container: AIServiceContainer = Depends(get_ai_container),
):
    try:
        raw = container.get_workflow_service().resume_with_review(
            thread_id,
            action="edit",
            clinician_name=clinician.display_name,
            edited_impression=req.edited_impression,
        )
    except WorkflowNotFoundError as exc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail={"error_code": "WORKFLOW_NOT_FOUND", "message": str(exc)},
        )
    except WorkflowStateConflictError as exc:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail={"error_code": "WORKFLOW_CONFLICT", "message": str(exc)},
        )
    resp = _safe_workflow_response(raw)
    if resp.get("draft_id"):
        existing_draft = container.store.get_report_draft(resp["draft_id"])
        container.store.save_report_draft(
            draft_id=resp["draft_id"],
            study_id=resp.get("study_id") or "UNKNOWN",
            findings_text=(existing_draft or {}).get("findings_text", ""),
            impression_text=(existing_draft or {}).get("impression_text", resp["impression_text"]),
            style_profile=resp.get("style_profile") or "concise",
            generation_source=resp.get("generation_source") or "offline_hybrid",
            guardrail_status=resp.get("guardrail_status") or "PENDING",
            guardrail_report=resp.get("guardrail_audit", {}),
            approval_status=resp.get("approval_status") or "PENDING_RADIOLOGIST_APPROVAL",
            clinician_name=clinician.display_name,
            edited_impression_text=req.edited_impression,
        )
    return resp


@router.post(
    "/workflow/{thread_id}/approve",
    summary="Explicitly approve a radiology report draft (Attending/Radiologist RBAC required)",
    description=(
        "Protected by fail-closed Bearer auth + RBAC (`attending` or `radiologist` ONLY). "
        "Never trusts a body-supplied clinician name. Blocks sign-off on unresolved critical "
        "guardrail flags unless a documented override reason (>=10 chars) is provided."
    ),
)
def approve_workflow(
    thread_id: str,
    req: WorkflowApproveRequest,
    clinician: AuthenticatedClinician = Depends(require_approver_clinician),
    container: AIServiceContainer = Depends(get_ai_container),
):
    try:
        raw = container.get_workflow_service().resume_with_review(
            thread_id,
            action="approve",
            clinician_name=clinician.display_name,
            edited_impression=req.edited_impression,
            override_reason=req.override_reason,
        )
    except WorkflowNotFoundError as exc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail={"error_code": "WORKFLOW_NOT_FOUND", "message": str(exc)},
        )
    except WorkflowStateConflictError as exc:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail={"error_code": "WORKFLOW_CONFLICT", "message": str(exc)},
        )

    resp = _safe_workflow_response(raw)
    if resp["approval_status"] != "APPROVED":
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail={
                "error_code": "APPROVAL_BLOCKED_BY_GUARDRAILS",
                "message": resp["review_message"],
                "blocked_codes": resp.get("guardrail_audit", {}).get("blocked_codes", []),
            },
        )
    if resp.get("draft_id"):
        existing_draft = container.store.get_report_draft(resp["draft_id"])
        container.store.save_report_draft(
            draft_id=resp["draft_id"],
            study_id=resp.get("study_id") or "UNKNOWN",
            findings_text=(existing_draft or {}).get("findings_text", ""),
            impression_text=(existing_draft or {}).get("impression_text", resp["impression_text"]),
            style_profile=resp.get("style_profile") or "concise",
            generation_source=resp.get("generation_source") or "offline_hybrid",
            guardrail_status=resp.get("guardrail_status") or "PASS",
            guardrail_report=resp.get("guardrail_audit", {}),
            approval_status="APPROVED",
            clinician_name=clinician.display_name,
            override_reason=req.override_reason,
            edited_impression_text=req.edited_impression or resp.get("impression_text"),
        )
    return resp


@router.post(
    "/workflow/{thread_id}/reject",
    summary="Explicitly reject a radiology report draft (Attending/Radiologist RBAC required)",
)
def reject_workflow(
    thread_id: str,
    req: WorkflowRejectRequest,
    clinician: AuthenticatedClinician = Depends(require_approver_clinician),
    container: AIServiceContainer = Depends(get_ai_container),
):
    try:
        raw = container.get_workflow_service().resume_with_review(
            thread_id,
            action="reject",
            clinician_name=clinician.display_name,
            override_reason=req.reason,
        )
    except WorkflowNotFoundError as exc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail={"error_code": "WORKFLOW_NOT_FOUND", "message": str(exc)},
        )
    except WorkflowStateConflictError as exc:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail={"error_code": "WORKFLOW_CONFLICT", "message": str(exc)},
        )
    resp = _safe_workflow_response(raw)
    if resp.get("draft_id"):
        existing_draft = container.store.get_report_draft(resp["draft_id"])
        container.store.save_report_draft(
            draft_id=resp["draft_id"],
            study_id=resp.get("study_id") or "UNKNOWN",
            findings_text=(existing_draft or {}).get("findings_text", ""),
            impression_text=(existing_draft or {}).get("impression_text", resp["impression_text"]),
            style_profile=resp.get("style_profile") or "concise",
            generation_source=resp.get("generation_source") or "offline_hybrid",
            guardrail_status=resp.get("guardrail_status") or "PENDING",
            guardrail_report=resp.get("guardrail_audit", {}),
            approval_status=resp.get("approval_status") or "REJECTED",
            clinician_name=clinician.display_name,
            override_reason=req.reason,
        )
    return resp


# ---------------------------------------------------------------------------
# 6. AI Radiology Report Assistant
# ---------------------------------------------------------------------------

@router.post(
    "/assistant/refine",
    summary="Refine or reformat an existing Impression draft via Report Assistant",
    description="Re-audits every refined draft through all 5 clinical guardrail layers.",
)
def refine_report_draft(
    req: AssistantRefineRequest,
    container: AIServiceContainer = Depends(get_ai_container),
):
    res = container.get_llm_router().refine_draft(
        study_body_part=req.study_body_part,
        study_modality=req.study_modality,
        findings_text=req.findings_text,
        current_draft=req.current_draft,
        instruction=req.instruction,
        measurements=[m.model_dump() for m in req.measurements],
        llm_mode=req.llm_mode,
    )
    return res.to_dict()


# ---------------------------------------------------------------------------
# 7. Medical RAG Reference Assistant
# ---------------------------------------------------------------------------

@router.post(
    "/rag/query",
    summary="Query approved radiology guidelines via metadata-filtered RAG",
    description="Returns grounded educational reference answers with verified source citations, versions, dates, and URLs.",
)
def query_medical_rag(
    req: RagQueryRequest,
    container: AIServiceContainer = Depends(get_ai_container),
):
    res = container.get_llm_router().answer_guideline_question(
        question=req.question,
        study_body_part=req.study_body_part,
        study_modality=req.study_modality,
        include_safety_standards=req.include_safety_standards,
        top_k=req.top_k,
        llm_mode=req.llm_mode,
    )
    return res.to_dict()


# ---------------------------------------------------------------------------
# 8. Previous-Study Comparison ("Omni Unchanged")
# ---------------------------------------------------------------------------

@router.post(
    "/compare",
    summary="Compare current findings and measurements against a prior study",
    description="Never fabricates missing prior values and skips mismatched anatomy.",
)
def compare_studies(req: CompareRequest):
    diff = compare_with_prior(
        current_body_part=req.current_body_part,
        current_date=req.current_date,
        current_findings=req.current_findings,
        current_measurements=[m.model_dump() for m in req.current_measurements],
        prior_study=req.prior_study.model_dump() if req.prior_study else None,
    )
    return diff.to_dict()


# ---------------------------------------------------------------------------
# 9. Direct Five-Layer Clinical Guardrail Auditor
# ---------------------------------------------------------------------------

@router.post(
    "/audit",
    summary="Run the 5-layer clinical guardrail auditor directly",
    description="Validates Domain Gate, Anatomy/Modality Lock, Grounding, Discrepancies, and Sign-Off Gate.",
)
def audit_report(
    req: AuditRequest,
    container: AIServiceContainer = Depends(get_ai_container),
):
    res = container.auditor.audit(
        study_body_part=req.study_body_part,
        study_modality=req.study_modality,
        input_findings_text=req.input_findings_text,
        impression_text=req.impression_text,
        measurements=[m.model_dump() for m in req.measurements],
        prior_summary_lines=req.prior_summary_lines,
        guideline_texts=req.guideline_texts,
    )
    return res.to_dict()


# ---------------------------------------------------------------------------
# 10. Continuity / Follow-Up Tracking Queue (Paginated)
# ---------------------------------------------------------------------------

@router.get(
    "/continuity",
    summary="List follow-up continuity queue items (paginated)",
)
def list_continuity_queue(
    status_filter: Optional[Literal["PENDING", "ORDERED", "SCHEDULED", "CLOSED"]] = Query(
        default=None, alias="status"
    ),
    limit: int = Query(default=20, ge=1, le=100),
    offset: int = Query(default=0, ge=0),
    container: AIServiceContainer = Depends(get_ai_container),
):
    all_items = container.store.list_continuity_items(status=status_filter)
    page = all_items[offset: offset + limit]
    return {
        "total": len(all_items),
        "limit": limit,
        "offset": offset,
        "items": page,
    }


@router.post(
    "/continuity",
    status_code=status.HTTP_201_CREATED,
    summary="Create a follow-up continuity tracking item",
)
def create_continuity_item(
    req: ContinuityCreateRequest,
    container: AIServiceContainer = Depends(get_ai_container),
):
    _validate_study_if_known(container, req.study_id, require_registered=True)
    return container.store.add_continuity_item(
        study_id=req.study_id,
        patient_id=req.patient_id,
        finding_summary=req.finding_summary,
        recommendation_text=req.recommendation_text,
        guideline_id=req.guideline_id,
        due_date=req.due_date,
        priority=req.priority,
    )


@router.patch(
    "/continuity/{item_id}",
    summary="Update continuity item status (Auth required)",
)
def update_continuity_item(
    item_id: str,
    req: ContinuityUpdateRequest,
    clinician: AuthenticatedClinician = Depends(require_reviewer_clinician),
    container: AIServiceContainer = Depends(get_ai_container),
):
    updated = container.store.update_continuity_status(item_id, req.status)
    if updated is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail={"error_code": "CONTINUITY_ITEM_NOT_FOUND", "message": f"Item '{item_id}' not found."},
        )
    container.store.log_audit_event(
        event_type="CONTINUITY_STATUS_UPDATED",
        study_id=updated["study_id"],
        actor=clinician.display_name,
        details={"item_id": item_id, "new_status": req.status},
    )
    return updated


# ---------------------------------------------------------------------------
# 11. Style Personalization & Evaluation Benchmarks
# ---------------------------------------------------------------------------

@router.get("/styles", summary="List built-in radiologist reporting style profiles")
def list_styles():
    return [p.to_dict() for p in BUILT_IN_STYLES.values()]


@router.post("/styles/learn", summary="Extract a custom style profile from 1-5 sample impressions")
def learn_style(req: StyleLearnRequest):
    return learn_style_from_samples(req.samples, display_name=req.display_name).to_dict()


@router.get(
    "/evaluation",
    summary="Run live synthetic AI & guardrail evaluation benchmarks",
    description=(
        "Computes metrics strictly over LuminaRad's synthetic test studies and explicit "
        "adversarial trap suite. Does NOT represent real-world clinical performance."
    ),
)
def get_evaluation_benchmarks(
    container: AIServiceContainer = Depends(get_ai_container),
):
    traps_path = PROJECT_ROOT / "backend" / "data" / "guardrail_traps.json"
    studies_path = PROJECT_ROOT / "backend" / "data" / "synthetic_studies_ext.json"

    traps = json.loads(traps_path.read_text(encoding="utf-8"))["traps"]
    studies = json.loads(studies_path.read_text(encoding="utf-8"))["studies"]

    # 1. Adversarial Guardrail Trap Detection
    traps_caught = 0
    trap_results: List[Dict[str, Any]] = []
    for trap in traps:
        audit = container.auditor.audit(
            study_body_part=trap["study_body_part"],
            study_modality=trap["study_modality"],
            input_findings_text=trap["input_findings"],
            impression_text=trap["impression_text"],
        )
        ok = (
            audit.overall_status == trap["expected_status"]
            and trap["expected_code"] in audit.blocked_codes
        )
        if ok:
            traps_caught += 1
        trap_results.append({
            "id": trap["id"],
            "category": trap["category"],
            "detected": ok,
            "expected_code": trap["expected_code"],
            "status": audit.overall_status,
        })

    # 2. Synthetic Studies Offline Groundedness & Preservation Metrics
    llm_router = container.get_llm_router()
    grounded_scores: List[float] = []
    lat_ok = neg_ok = meas_ok = rag_relevant = 0
    source_counts: Dict[str, int] = {}

    for s in studies:
        res = llm_router.offline_engine.generate(
            study_body_part=s["bodyPart"],
            study_modality=s["modality"],
            findings=s["findings"],
            current_study_date=s["studyDate"],
            measurements=s["measurements"],
            prior_study=s["priorStudy"],
            clinical_context=s["clinicalContext"],
            use_rag=True,
        )
        audit = res.guardrail_audit
        codes = set(audit.get("blocked_codes", []))
        grounded_scores.append(float(audit.get("metrics", {}).get("grounded_ratio", 0.0)))
        if "LATERALITY_DRIFT" not in codes:
            lat_ok += 1
        if "NEGATION_LOSS" not in codes:
            neg_ok += 1
        if "MEASUREMENT_MISMATCH" not in codes:
            meas_ok += 1
        if s.get("expectedGuidelineId"):
            if any(c["guideline_id"] == s["expectedGuidelineId"] for c in res.citations):
                rag_relevant += 1
        else:
            rag_relevant += 1
        source_counts[res.generation_source] = source_counts.get(res.generation_source, 0) + 1

    n = len(studies) or 1
    avg_grounded = round((sum(grounded_scores) / n) * 100.0, 1)

    return {
        "benchmark_type": "synthetic_benchmark_not_clinical_validation",
        "disclaimer": (
            "Measured strictly on synthetic de-identified studies and explicit adversarial trap cases. "
            "Does not claim real-world clinical diagnostic accuracy."
        ),
        "metrics": {
            "groundedness_percent": avg_grounded,
            "laterality_preservation_percent": round((lat_ok / n) * 100.0, 1),
            "negation_preservation_percent": round((neg_ok / n) * 100.0, 1),
            "measurement_consistency_percent": round((meas_ok / n) * 100.0, 1),
            "guardrail_trap_detection_percent": round((traps_caught / max(len(traps), 1)) * 100.0, 1),
            "traps_detected": traps_caught,
            "traps_total": len(traps),
            "rag_expected_guideline_hit_percent": round((rag_relevant / n) * 100.0, 1),
            "generation_source_counts": source_counts,
            "active_llm_mode": container.settings.effective_llm_mode,
        },
        "trap_details": trap_results,
    }


# ---------------------------------------------------------------------------
# 12. Radiologist Profile Management (Demo Identities in SQLite)
# ---------------------------------------------------------------------------

@router.get("/profiles", summary="List configurable radiologist reporting profiles")
def list_profiles(
    include_inactive: bool = Query(False),
    container: AIServiceContainer = Depends(get_ai_container),
):
    return container.store.list_radiologist_profiles(include_inactive=include_inactive)


@router.get("/profiles/{profile_id}", summary="Get a single radiologist reporting profile")
def get_profile(
    profile_id: str,
    container: AIServiceContainer = Depends(get_ai_container),
):
    rec = container.store.get_radiologist_profile(profile_id)
    if not rec:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail={"error_code": "PROFILE_NOT_FOUND", "message": f"Profile '{profile_id}' not found."},
        )
    return rec


@router.post(
    "/profiles",
    status_code=status.HTTP_201_CREATED,
    summary="Create a demo radiologist reporting profile",
)
def create_profile(
    req: RadiologistProfileCreateRequest,
    container: AIServiceContainer = Depends(get_ai_container),
):
    return container.store.create_radiologist_profile(req.model_dump())


@router.put("/profiles/{profile_id}", summary="Edit a radiologist reporting profile (bumps version)")
def update_profile(
    profile_id: str,
    req: RadiologistProfileUpdateRequest,
    container: AIServiceContainer = Depends(get_ai_container),
):
    rec = container.store.update_radiologist_profile(profile_id, req.model_dump(exclude_unset=True))
    if not rec:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail={"error_code": "PROFILE_NOT_FOUND", "message": f"Profile '{profile_id}' not found."},
        )
    return rec


@router.post(
    "/profiles/{profile_id}/deactivate",
    summary="Deactivate a radiologist reporting profile (soft delete)",
)
def deactivate_profile(
    profile_id: str,
    container: AIServiceContainer = Depends(get_ai_container),
):
    rec = container.store.deactivate_radiologist_profile(profile_id)
    if not rec:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail={"error_code": "PROFILE_NOT_FOUND", "message": f"Profile '{profile_id}' not found."},
        )
    return rec


# ---------------------------------------------------------------------------
# 13. Side-by-Side Reporting Style Comparison (Identical Findings Guaranteed)
# ---------------------------------------------------------------------------

@router.post(
    "/impression/compare-styles",
    summary="Generate two draft reports side-by-side from identical structured findings",
    description=(
        "Passes the EXACT SAME structured findings to both selected radiologist profiles. "
        "Verifies identical findings SHA-256 and never automatically signs or approves either draft."
    ),
)
def compare_reporting_styles(
    req: CompareStylesRequest,
    container: AIServiceContainer = Depends(get_ai_container),
):
    normalized_findings = [f.strip() for f in req.findings if f.strip()]
    if not normalized_findings:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail={"error_code": "EMPTY_FINDINGS", "message": "Provide at least one finding line."},
        )
    findings_sha256 = hashlib.sha256(
        "\n".join(normalized_findings).encode("utf-8")
    ).hexdigest()

    llm_router = container.get_llm_router()
    outputs: List[Dict[str, Any]] = []

    for pid in req.profile_ids:
        style_obj, resolved_pid, profile_snap = _resolve_profile_and_style(container, pid, "concise")
        res = llm_router.generate_impression(
            study_body_part=req.study_body_part,
            study_modality=req.study_modality,
            findings=list(normalized_findings),  # fresh copy — identical facts guaranteed
            current_study_date=req.current_study_date,
            measurements=[m.model_dump() for m in req.measurements],
            prior_study=req.prior_study.model_dump() if req.prior_study else None,
            style=style_obj,
            clinical_context=req.clinical_context,
            llm_mode=req.llm_mode,
            use_rag=req.use_rag,
        )
        word_count = len((res.get("impression_text") or "").split())
        line_count = len([ln for ln in (res.get("impression_text") or "").splitlines() if ln.strip()])
        outputs.append(
            {
                "profile_id": resolved_pid,
                "profile": profile_snap,
                "word_count": word_count,
                "line_count": line_count,
                "approval_status": "PENDING_RADIOLOGIST_APPROVAL",
                "is_draft": True,
                "result": res,
            }
        )

    return {
        "study_id": req.study_id,
        "study_body_part": req.study_body_part,
        "study_modality": req.study_modality,
        "findings_used": normalized_findings,
        "findings_sha256": findings_sha256,
        "identical_findings_verified": True,
        "auto_approved": False,
        "disclaimer": (
            "Side-by-side stylistic comparison using IDENTICAL underlying findings. "
            "Neither report is signed or approved."
        ),
        "comparisons": outputs,
        "style_diff_summary": {
            "word_count_delta": outputs[1]["word_count"] - outputs[0]["word_count"],
            "line_count_delta": outputs[1]["line_count"] - outputs[0]["line_count"],
            "styles_compared": [
                outputs[0]["profile"].get("reporting_style"),
                outputs[1]["profile"].get("reporting_style"),
            ],
        },
    }


# ---------------------------------------------------------------------------
# 14. Persisted Draft History & Real DL-2 Artifact Endpoints
# ---------------------------------------------------------------------------

@router.get("/drafts", summary="List persisted report drafts including profile snapshots")
def list_report_drafts(
    study_id: Optional[str] = Query(None, max_length=120),
    container: AIServiceContainer = Depends(get_ai_container),
):
    return container.store.list_report_drafts(study_id=study_id)


@router.get("/dl/status", summary="Get real DenseNet-121 checkpoint availability status")
def get_dl_model_status(
    container: AIServiceContainer = Depends(get_ai_container),
):
    return container.get_dl_service().status()


@router.get("/dl/artifacts", summary="Read actual saved training & evaluation JSON artifacts for active checkpoint")
def get_dl_artifacts(
    container: AIServiceContainer = Depends(get_ai_container),
):
    dl_svc = container.get_dl_service()
    artifacts_dir = dl_svc.get_active_artifacts_dir()

    def _read_json(name: str) -> Optional[Any]:
        p = artifacts_dir / name
        if not p.is_file():
            return None
        try:
            return json.loads(p.read_text(encoding="utf-8"))
        except Exception as exc:
            logger.warning("Failed to read artifact %s (%s).", name, type(exc).__name__)
            return None

    return {
        "status": dl_svc.status(),
        "dataset_report": _read_json("dataset_report.json"),
        "model_config": _read_json("model_config.json"),
        "training_history": _read_json("training_history.json"),
        "metrics": _read_json("metrics.json"),
        "confusion_matrix": _read_json("confusion_matrix.json"),
        "roc_curve": _read_json("roc_curve.json"),
    }


# ---------------------------------------------------------------------------
# 15. Live DenseNet-121 Dataset Upload, Retraining & Versioned Checkpoints
# ---------------------------------------------------------------------------

class StartRetrainRequest(BaseModel):
    dataset_id: str = Field(..., min_length=3, max_length=120)
    epochs: int = Field(default=3, ge=1, le=30, description="Total epochs across head + finetune stages.")
    batch_size: Literal[4, 8, 16, 32] = Field(default=8, description="Safe default 8 for Apple M1 8 GB RAM.")
    learning_rate: float = Field(default=1e-4, ge=1e-6, le=1e-1, description="Fine-tune LR (head uses up to 10x).")
    seed: int = Field(default=42, ge=0, le=999999)
    use_pretrained: bool = Field(default=True, description="Use ImageNet-1K DenseNet-121 backbone weights.")
    evaluate_on_original_test: bool = Field(
        default=True,
        description="Evaluate on the untouched original held-out test set if present locally.",
    )
    device: Literal["auto", "mps", "cpu"] = Field(default="auto")


@router.post(
    "/dl/datasets/upload",
    status_code=status.HTTP_201_CREATED,
    summary="Upload and validate a NORMAL/ + PNEUMONIA/ ZIP dataset for live retraining",
)
async def upload_retrain_dataset(
    file: UploadFile = File(...),
    dataset_name: Optional[str] = Form(default=None),
    val_ratio: float = Form(default=0.20),
    seed: int = Form(default=42),
    container: AIServiceContainer = Depends(get_ai_container),
):
    raw_bytes = await file.read(MAX_ZIP_BYTES + 1)
    if len(raw_bytes) > MAX_ZIP_BYTES:
        raise HTTPException(
            status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
            detail={
                "error_code": "ZIP_TOO_LARGE",
                "message": f"Uploaded ZIP exceeds {MAX_ZIP_BYTES // (1024 * 1024)} MB safety limit.",
            },
        )
    try:
        summary = ingest_dataset_zip(
            raw_bytes,
            original_filename=file.filename or "dataset.zip",
            dataset_name=dataset_name,
            val_ratio=val_ratio,
            seed=seed,
            upload_root=container.retrain_upload_root,
            artifacts_dir=container.get_dl_service().artifacts_dir,
        )
    except DatasetValidationError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail={
                "error_code": exc.code,
                "message": str(exc),
                "details": exc.details,
            },
        ) from exc
    return summary


@router.get("/dl/datasets", summary="List validated uploaded retraining datasets")
def list_retrain_datasets(
    container: AIServiceContainer = Depends(get_ai_container),
):
    return {"datasets": list_uploaded_datasets(container.retrain_upload_root)}


@router.get("/dl/datasets/{dataset_id}", summary="Get metadata for a validated retraining dataset")
def get_retrain_dataset(
    dataset_id: str,
    container: AIServiceContainer = Depends(get_ai_container),
):
    rec = get_uploaded_dataset(dataset_id, container.retrain_upload_root)
    if rec is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail={"error_code": "DATASET_NOT_FOUND", "message": f"Dataset '{dataset_id}' not found."},
        )
    return rec


@router.post(
    "/dl/train/start",
    status_code=status.HTTP_202_ACCEPTED,
    summary="Start a real asynchronous DenseNet-121 retraining job",
)
def start_retrain_job(
    req: StartRetrainRequest,
    container: AIServiceContainer = Depends(get_ai_container),
):
    mgr = container.get_retrain_manager()
    try:
        return mgr.start_job(
            dataset_id=req.dataset_id,
            epochs=req.epochs,
            batch_size=req.batch_size,
            learning_rate=req.learning_rate,
            seed=req.seed,
            use_pretrained=req.use_pretrained,
            evaluate_on_original_test=req.evaluate_on_original_test,
            device_preference=req.device,
        )
    except FileNotFoundError as exc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail={"error_code": "DATASET_NOT_FOUND", "message": str(exc)},
        ) from exc
    except TrainingConflictError as exc:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail={"error_code": "TRAINING_ALREADY_RUNNING", "message": str(exc)},
        ) from exc
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail={"error_code": "INVALID_TRAINING_CONFIG", "message": str(exc)},
        ) from exc


@router.get("/dl/train/jobs", summary="List live and historical retraining jobs")
def list_retrain_jobs(
    container: AIServiceContainer = Depends(get_ai_container),
):
    return container.get_retrain_manager().list_jobs()


@router.get("/dl/train/{job_id}", summary="Get live status and actual per-epoch metrics for a retraining job")
def get_retrain_job(
    job_id: str,
    container: AIServiceContainer = Depends(get_ai_container),
):
    try:
        return container.get_retrain_manager().get_job(job_id)
    except TrainingJobNotFoundError as exc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail={"error_code": "TRAINING_JOB_NOT_FOUND", "message": str(exc)},
        ) from exc


@router.get(
    "/dl/train/{job_id}/stream",
    summary="Stream real-time retraining progress via Server-Sent Events (SSE)",
)
async def stream_retrain_job(
    job_id: str,
    container: AIServiceContainer = Depends(get_ai_container),
):
    mgr = container.get_retrain_manager()
    try:
        initial = mgr.get_job(job_id)
    except TrainingJobNotFoundError as exc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail={"error_code": "TRAINING_JOB_NOT_FOUND", "message": str(exc)},
        ) from exc

    async def event_generator():
        last_sent = ""
        first_payload = json.dumps(initial)
        last_sent = first_payload
        yield f"data: {first_payload}\n\n"
        if initial.get("status") not in RETRAIN_ACTIVE_STATUSES:
            return
        while True:
            await asyncio.sleep(0.8)
            try:
                snap = mgr.get_job(job_id)
            except TrainingJobNotFoundError:
                break
            payload = json.dumps(snap)
            if payload != last_sent:
                last_sent = payload
                yield f"data: {payload}\n\n"
            else:
                yield ": heartbeat\n\n"
            if snap.get("status") not in RETRAIN_ACTIVE_STATUSES:
                break

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


@router.get("/dl/checkpoints", summary="List baseline-dl2 and all versioned retrained checkpoints")
def list_dl_checkpoints(
    container: AIServiceContainer = Depends(get_ai_container),
):
    return container.get_dl_service().list_checkpoints()


@router.post(
    "/dl/checkpoints/rollback",
    summary="Roll back active inference model to the previous checkpoint",
)
def rollback_dl_checkpoint(
    container: AIServiceContainer = Depends(get_ai_container),
):
    try:
        return container.get_dl_service().rollback_checkpoint()
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail={"error_code": "ROLLBACK_UNAVAILABLE", "message": str(exc)},
        ) from exc


@router.post(
    "/dl/checkpoints/{version_id}/activate",
    summary="Validate and explicitly activate a versioned checkpoint for live inference",
)
def activate_dl_checkpoint(
    version_id: str,
    container: AIServiceContainer = Depends(get_ai_container),
):
    try:
        return container.get_dl_service().activate_checkpoint(version_id)
    except FileNotFoundError as exc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail={"error_code": "CHECKPOINT_NOT_FOUND", "message": str(exc)},
        ) from exc
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail={"error_code": "INVALID_CHECKPOINT", "message": str(exc)},
        ) from exc
