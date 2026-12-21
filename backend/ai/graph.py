"""LangGraph Stateful Radiology Reporting Workflow (Phase 5).

Graph topology:
  domain_validation
    ├── BLOCK -> finalize_blocked -> END
    └── PASS  -> anatomy_validation
                   ├── BLOCK -> finalize_blocked -> END
                   └── PASS  -> prior_comparison
                                  -> rag_retrieval
                                  -> impression_generation
                                  -> guardrail_audit
                                       ├── BLOCK & repair_attempts == 0 -> auto_repair -> guardrail_audit
                                       └── PASS / WARN / repair_attempts >= 1 -> human_review_gate (interrupt)
                                                                                  ├── edit / blocked_signoff -> human_review_gate
                                                                                  └── APPROVED / REJECTED -> END

Key safety properties:
- Hard cap of **1** automatic repair attempt (no infinite retry loop).
- Persistent SQLite checkpointing via `SqliteSaver` (survives backend restart).
- Unique `thread_id` per workflow (zero cross-study state leakage).
- Generated reports remain AI-assisted drafts until explicit radiologist action.
- Editing re-runs the full 5-layer `ClinicalGuardrailAuditor`.
- Duplicate approvals and invalid thread IDs are rejected safely.
"""

from __future__ import annotations

import logging
import sqlite3
import threading
import uuid
from pathlib import Path
from typing import Any, Dict, List, Literal, Optional, Sequence, TypedDict

from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, interrupt

from backend.ai.comparison import compare_with_prior
from backend.ai.guardrails import (
    AI_DRAFT_BANNER,
    ClinicalGuardrailAuditor,
    check_anatomy_lock,
    check_domain_gate,
    validate_radiologist_signoff,
)
from backend.ai.guidelines import evaluate_applicable_guidelines
from backend.ai.hf_models import BiomedicalNERAdapter
from backend.ai.llm import LLMProviderRouter
from backend.ai.llm.offline_engine import _split_findings
from backend.ai.rag import MedicalRAGRetriever
from backend.config import Settings, get_settings
from backend.db import SQLiteStore

logger = logging.getLogger("luminarad.workflow.graph")

MAX_AUTO_REPAIR_ATTEMPTS = 1


class WorkflowNotFoundError(KeyError):
    """Raised when attempting to access or resume an unknown workflow thread_id."""


class WorkflowStateConflictError(RuntimeError):
    """Raised on duplicate approval or resuming an already finalized/blocked workflow."""


class RadiologyWorkflowState(TypedDict, total=False):
    """Strongly typed LangGraph state persisted cleanly to SQLite per thread."""

    # Identifiers
    thread_id: str
    draft_id: str
    study_id: str
    patient_id: str

    # Active study context (authoritative; NEVER overridden by NER or LLM)
    study_body_part: str
    study_modality: str
    current_study_date: Optional[str]
    findings_lines: List[str]
    findings_text: str
    measurements: List[Dict[str, Any]]
    prior_study: Optional[Dict[str, Any]]
    clinical_context: Dict[str, Any]
    style_profile: str
    llm_mode: Optional[str]
    use_rag: bool

    # Validation & Enrichment outputs
    domain_status: str
    anatomy_status: str
    ner_entities: Dict[str, Any]
    prior_comparison: Dict[str, Any]
    guidelines: List[Dict[str, Any]]
    rag_citations: List[Dict[str, Any]]

    # Drafting & Auditing
    impression_text: str
    statement_links: List[Dict[str, Any]]
    generation_source: str
    fallback_reason: Optional[str]
    guardrail_audit: Dict[str, Any]
    guardrail_status: str
    repair_attempts: int
    repair_history: List[Dict[str, Any]]

    # Human-in-the-loop review & final status
    is_draft: bool
    review_required: bool
    disclaimer_banner: str
    approval_status: str  # PENDING_RADIOLOGIST_APPROVAL | APPROVED | REJECTED | BLOCKED_BY_GUARDRAILS
    review_action: str  # "" | "edit" | "approve" | "reject" | "blocked_signoff"
    clinician_name: Optional[str]
    override_reason: Optional[str]
    review_message: str
    history: List[str]


class RadiologyWorkflowService:
    """High-level persistent service wrapping the compiled LangGraph StateGraph."""

    def __init__(
        self,
        *,
        settings: Optional[Settings] = None,
        store: Optional[SQLiteStore] = None,
        checkpoint_db_path: Optional[Path | str] = None,
        llm_router: Optional[LLMProviderRouter] = None,
        retriever: Optional[MedicalRAGRetriever] = None,
        auditor: Optional[ClinicalGuardrailAuditor] = None,
        ner_adapter: Optional[BiomedicalNERAdapter] = None,
    ) -> None:
        self.settings = settings or get_settings()
        self.store = store or SQLiteStore(self.settings.resolved_sqlite_path)
        self.auditor = auditor or ClinicalGuardrailAuditor()
        self.retriever = retriever
        self.llm_router = llm_router or LLMProviderRouter(
            settings=self.settings,
            retriever=self.retriever,
            auditor=self.auditor,
        )
        self.ner_adapter = ner_adapter or BiomedicalNERAdapter(
            enabled=self.settings.enable_hf_ner,
            model_name=self.settings.hf_ner_model,
        )

        cp_path = (
            Path(checkpoint_db_path)
            if checkpoint_db_path
            else self.settings.resolved_sqlite_path.parent / "luminarad_checkpoints.db"
        )
        cp_path.parent.mkdir(parents=True, exist_ok=True)
        self.checkpoint_db_path = cp_path
        self._conn = sqlite3.connect(str(self.checkpoint_db_path), check_same_thread=False)
        self._lock = threading.RLock()
        self.checkpointer = SqliteSaver(self._conn)
        self.checkpointer.setup()
        self.graph = self._build_graph()

    def close(self) -> None:
        """Cleanly close the SQLite checkpointer connection."""
        try:
            self._conn.close()
        except Exception:
            pass

    # ------------------------------------------------------------------
    # Graph Construction
    # ------------------------------------------------------------------

    def _build_graph(self):
        builder = StateGraph(RadiologyWorkflowState)

        builder.add_node("domain_validation", self._node_domain_validation)
        builder.add_node("anatomy_validation", self._node_anatomy_validation)
        builder.add_node("prior_comparison", self._node_prior_comparison)
        builder.add_node("rag_retrieval", self._node_rag_retrieval)
        builder.add_node("impression_generation", self._node_impression_generation)
        builder.add_node("guardrail_audit", self._node_guardrail_audit)
        builder.add_node("auto_repair", self._node_auto_repair)
        builder.add_node("human_review_gate", self._node_human_review_gate)
        builder.add_node("finalize_blocked", self._node_finalize_blocked)

        builder.add_edge(START, "domain_validation")
        builder.add_conditional_edges(
            "domain_validation",
            self._route_after_domain,
            {"pass": "anatomy_validation", "block": "finalize_blocked"},
        )
        builder.add_conditional_edges(
            "anatomy_validation",
            self._route_after_anatomy,
            {"pass": "prior_comparison", "block": "finalize_blocked"},
        )
        builder.add_edge("prior_comparison", "rag_retrieval")
        builder.add_edge("rag_retrieval", "impression_generation")
        builder.add_edge("impression_generation", "guardrail_audit")
        builder.add_conditional_edges(
            "guardrail_audit",
            self._route_after_audit,
            {"repair": "auto_repair", "review": "human_review_gate"},
        )
        builder.add_edge("auto_repair", "guardrail_audit")
        builder.add_conditional_edges(
            "human_review_gate",
            self._route_after_human_review,
            {"continue_review": "human_review_gate", "end": END},
        )
        builder.add_edge("finalize_blocked", END)

        return builder.compile(checkpointer=self.checkpointer)

    # ------------------------------------------------------------------
    # Graph Nodes
    # ------------------------------------------------------------------

    def _node_domain_validation(self, state: RadiologyWorkflowState) -> Dict[str, Any]:
        status, issues = check_domain_gate(state.get("findings_text", ""))
        history = list(state.get("history", [])) + [f"domain_validation:{status}"]
        updates: Dict[str, Any] = {"domain_status": status, "history": history}
        if status == "BLOCK":
            updates["guardrail_status"] = "BLOCK"
            updates["guardrail_audit"] = {
                "overall_status": "BLOCK",
                "blocked_codes": [i["code"] for i in issues if i.get("severity") == "CRITICAL"],
                "issues": issues,
                "layers": [{"layer": "domain_gate", "status": "BLOCK", "issues": issues}],
                "metrics": {"grounded_ratio": 0.0},
                "is_draft": True,
                "review_required": True,
                "disclaimer_banner": AI_DRAFT_BANNER,
            }
            updates["approval_status"] = "BLOCKED_BY_GUARDRAILS"
        return updates

    def _node_anatomy_validation(self, state: RadiologyWorkflowState) -> Dict[str, Any]:
        # Optional lazy-loaded HF biomedical NER (supplementary only — NEVER overrides study metadata!)
        ner = self.ner_adapter.extract(state.get("findings_text", ""))
        status, issues = check_anatomy_lock(
            study_body_part=state["study_body_part"],
            study_modality=state["study_modality"],
            input_text=state.get("findings_text", ""),
        )
        history = list(state.get("history", [])) + [f"anatomy_validation:{status}"]
        updates: Dict[str, Any] = {
            "anatomy_status": status,
            "ner_entities": ner.to_dict(),
            "history": history,
        }
        if status == "BLOCK":
            updates["guardrail_status"] = "BLOCK"
            updates["guardrail_audit"] = {
                "overall_status": "BLOCK",
                "blocked_codes": [i["code"] for i in issues if i.get("severity") == "CRITICAL"],
                "issues": issues,
                "layers": [
                    {"layer": "domain_gate", "status": "PASS", "issues": []},
                    {"layer": "anatomy_lock", "status": "BLOCK", "issues": issues},
                ],
                "metrics": {"grounded_ratio": 0.0},
                "is_draft": True,
                "review_required": True,
                "disclaimer_banner": AI_DRAFT_BANNER,
            }
            updates["approval_status"] = "BLOCKED_BY_GUARDRAILS"
        return updates

    def _node_prior_comparison(self, state: RadiologyWorkflowState) -> Dict[str, Any]:
        diff = compare_with_prior(
            current_body_part=state["study_body_part"],
            current_date=state.get("current_study_date"),
            current_findings=state.get("findings_lines", []),
            current_measurements=state.get("measurements", []),
            prior_study=state.get("prior_study"),
        )
        return {
            "prior_comparison": diff.to_dict(),
            "history": list(state.get("history", [])) + [f"prior_comparison:{diff.comparison_status}"],
        }

    def _node_rag_retrieval(self, state: RadiologyWorkflowState) -> Dict[str, Any]:
        guidelines = evaluate_applicable_guidelines(
            body_part=state["study_body_part"],
            modality=state["study_modality"],
            findings_text=state.get("findings_text", ""),
            measurements=state.get("measurements", []),
            clinical_context=state.get("clinical_context", {}),
        )
        citations: List[Dict[str, Any]] = []
        if state.get("use_rag", True) and self.retriever is not None:
            hits = self.retriever.retrieve(
                state.get("findings_text", ""),
                top_k=2,
                modality=state["study_modality"],
                body_part=state["study_body_part"],
                include_safety_standards=False,
            )
            citations = [h.to_dict() for h in hits]
        return {
            "guidelines": [g.to_dict() for g in guidelines],
            "rag_citations": citations,
            "history": list(state.get("history", [])) + [f"rag_retrieval:{len(citations)}_hits"],
        }

    def _resolve_style(self, style_id: str) -> Any:
        """Resolve built-in style preset OR SQLite-persisted radiologist profile."""
        key = (style_id or "concise").strip()
        if key.lower() in ("concise", "academic", "action_first"):
            return key.lower()
        try:
            rec = self.store.get_radiologist_profile(key)
            if rec is not None:
                from backend.ai.style import style_from_profile_record

                return style_from_profile_record(rec)
        except Exception as exc:
            logger.warning("Could not load profile '%s' (%s); falling back to concise.", key, type(exc).__name__)
        return "concise"

    def _node_impression_generation(self, state: RadiologyWorkflowState) -> Dict[str, Any]:
        res = self.llm_router.generate_impression(
            study_body_part=state["study_body_part"],
            study_modality=state["study_modality"],
            findings=state.get("findings_lines", []),
            current_study_date=state.get("current_study_date"),
            measurements=state.get("measurements", []),
            prior_study=state.get("prior_study"),
            style=self._resolve_style(state.get("style_profile", "concise")),
            clinical_context=state.get("clinical_context", {}),
            llm_mode=state.get("llm_mode"),
            use_rag=state.get("use_rag", True),
        )
        return {
            "impression_text": res.get("impression_text", ""),
            "statement_links": res.get("statement_links", []),
            "generation_source": res.get("generation_source", "offline_hybrid"),
            "fallback_reason": res.get("fallback_reason"),
            "is_draft": True,
            "review_required": True,
            "disclaimer_banner": AI_DRAFT_BANNER,
            "approval_status": "PENDING_RADIOLOGIST_APPROVAL",
            "history": list(state.get("history", [])) + [f"impression_generation:{res.get('generation_source')}"],
        }

    def _node_guardrail_audit(self, state: RadiologyWorkflowState) -> Dict[str, Any]:
        prior_lines = (
            (state.get("prior_comparison") or {}).get("summary_statements", [])
            if (state.get("prior_comparison") or {}).get("comparison_status") == "COMPARED"
            else []
        )
        guideline_texts = [
            f"{g.get('title', '')} {g.get('category', '')} {g.get('recommendation', '')}"
            for g in state.get("guidelines", [])
        ]
        audit = self.auditor.audit(
            study_body_part=state["study_body_part"],
            study_modality=state["study_modality"],
            input_findings_text=state.get("findings_text", ""),
            findings_lines=state.get("findings_lines", []),
            impression_text=state.get("impression_text", ""),
            measurements=state.get("measurements", []),
            prior_summary_lines=prior_lines,
            guideline_texts=guideline_texts,
        )
        status = audit.overall_status
        approval_status = state.get("approval_status", "PENDING_RADIOLOGIST_APPROVAL")
        if approval_status not in ("APPROVED", "REJECTED"):
            approval_status = "PENDING_RADIOLOGIST_APPROVAL"

        # Persist current draft snapshot to SQLite
        self.store.save_report_draft(
            draft_id=state["draft_id"],
            study_id=state["study_id"],
            findings_text=state.get("findings_text", ""),
            impression_text=state.get("impression_text", ""),
            style_profile=state.get("style_profile", "concise"),
            generation_source=state.get("generation_source", "offline_hybrid"),
            guardrail_status=status,
            guardrail_report=audit.to_dict(),
            approval_status=approval_status,
            prior_study_id=(state.get("prior_comparison") or {}).get("prior_study_id"),
        )
        return {
            "guardrail_audit": audit.to_dict(),
            "guardrail_status": status,
            "approval_status": approval_status,
            "history": list(state.get("history", [])) + [f"guardrail_audit:{status}"],
        }

    def _node_auto_repair(self, state: RadiologyWorkflowState) -> Dict[str, Any]:
        attempts = int(state.get("repair_attempts", 0)) + 1
        prev_audit = state.get("guardrail_audit") or {}
        blocked_codes = prev_audit.get("blocked_codes", [])
        logger.info(
            "Running bounded auto-repair attempt %d/%d for thread=%s (codes=%s)",
            attempts,
            MAX_AUTO_REPAIR_ATTEMPTS,
            state.get("thread_id"),
            blocked_codes,
        )

        # Try bounded repair using offline deterministic safe re-synthesis (never invents facts!)
        repair_note = f"Auto-repair attempted for {blocked_codes}."
        repaired_text = state.get("impression_text", "")
        repair_source = "offline_hybrid_repair"

        try:
            # First attempt LLM-assisted refinement only if Gemini mode is active
            if self.llm_router._get_chat_model(state.get("llm_mode")) is not None:
                ref = self.llm_router.refine_draft(
                    study_body_part=state["study_body_part"],
                    study_modality=state["study_modality"],
                    findings_text=state.get("findings_text", ""),
                    current_draft=state.get("impression_text", ""),
                    instruction=(
                        f"Fix these clinical safety errors strictly from original findings: "
                        f"{', '.join(blocked_codes)}. Preserve exact laterality, negations, "
                        "measurements, and critical findings. Remove unsupported claims."
                    ),
                    measurements=state.get("measurements", []),
                    llm_mode=state.get("llm_mode"),
                )
                if not ref.blocked and ref.refined_impression:
                    repaired_text = ref.refined_impression
                    repair_source = f"{ref.generation_source}_repair"
                else:
                    raise ValueError("LLM repair draft still failed guardrails; trying offline repair.")
            else:
                raise RuntimeError("Offline mode active; using deterministic safe repair.")
        except Exception as exc:
            repair_note = f"Deterministic offline repair attempted ({type(exc).__name__})."
            try:
                safe_offline = self.llm_router.offline_engine.generate(
                    study_body_part=state["study_body_part"],
                    study_modality=state["study_modality"],
                    findings=state.get("findings_lines", []),
                    current_study_date=state.get("current_study_date"),
                    measurements=state.get("measurements", []),
                    prior_study=state.get("prior_study"),
                    style=self._resolve_style(state.get("style_profile", "concise")),
                    clinical_context=state.get("clinical_context", {}),
                    use_rag=False,
                )
                if not safe_offline.blocked and safe_offline.impression_text:
                    repaired_text = safe_offline.impression_text
            except Exception as inner_exc:
                logger.warning("Offline auto-repair fallback also failed (%s); preserving flagged draft for human review.", inner_exc)
                repair_note = f"Auto-repair failed ({type(inner_exc).__name__}); draft preserved with guardrail flags for human review."
            repair_source = "offline_hybrid_repair"

        history_entries = list(state.get("repair_history", [])) + [{
            "attempt": attempts,
            "previous_codes": blocked_codes,
            "source": repair_source,
            "note": repair_note,
        }]
        self.store.log_audit_event(
            event_type="WORKFLOW_AUTO_REPAIR",
            study_id=state["study_id"],
            actor="langgraph_auto_repair",
            details={"thread_id": state["thread_id"], "attempt": attempts, "previous_codes": blocked_codes},
        )
        return {
            "impression_text": repaired_text,
            "generation_source": repair_source,
            "repair_attempts": attempts,
            "repair_history": history_entries,
            "history": list(state.get("history", [])) + [f"auto_repair:attempt_{attempts}"],
        }

    def _node_human_review_gate(self, state: RadiologyWorkflowState) -> Dict[str, Any]:
        # Genuine LangGraph interrupt — pauses execution and persists checkpoint to SQLite!
        decision_payload = interrupt({
            "thread_id": state["thread_id"],
            "draft_id": state["draft_id"],
            "study_id": state["study_id"],
            "approval_status": "PENDING_RADIOLOGIST_APPROVAL",
            "is_draft": True,
            "review_required": True,
            "disclaimer_banner": AI_DRAFT_BANNER,
            "impression_text": state.get("impression_text", ""),
            "guardrail_status": state.get("guardrail_status", "WARN"),
            "guardrail_audit": state.get("guardrail_audit", {}),
            "message": state.get("review_message") or "Awaiting radiologist review, optional edit, and explicit approval.",
        })

        action = str((decision_payload or {}).get("action", "")).strip().lower()
        clinician = str((decision_payload or {}).get("clinician_name", "")).strip()
        override_reason = (decision_payload or {}).get("override_reason")
        edited_text = (decision_payload or {}).get("edited_impression")

        current_impression = state.get("impression_text", "")
        if edited_text is not None and str(edited_text).strip():
            current_impression = str(edited_text).strip()

        # ALWAYS re-run complete 5-layer clinical guardrail auditor after any edit/before approval!
        prior_lines = (
            (state.get("prior_comparison") or {}).get("summary_statements", [])
            if (state.get("prior_comparison") or {}).get("comparison_status") == "COMPARED"
            else []
        )
        guideline_texts = [
            f"{g.get('title', '')} {g.get('category', '')} {g.get('recommendation', '')}"
            for g in state.get("guidelines", [])
        ]
        audit = self.auditor.audit(
            study_body_part=state["study_body_part"],
            study_modality=state["study_modality"],
            input_findings_text=state.get("findings_text", ""),
            findings_lines=state.get("findings_lines", []),
            impression_text=current_impression,
            measurements=state.get("measurements", []),
            prior_summary_lines=prior_lines,
            guideline_texts=guideline_texts,
        )

        # Case 1: Clinician saved an edit — re-audit and STAY paused for explicit sign-off!
        if action == "edit":
            self.store.save_report_draft(
                draft_id=state["draft_id"],
                study_id=state["study_id"],
                findings_text=state.get("findings_text", ""),
                impression_text=current_impression,
                style_profile=state.get("style_profile", "concise"),
                generation_source="clinician_edited_draft",
                guardrail_status=audit.overall_status,
                guardrail_report=audit.to_dict(),
                approval_status="PENDING_RADIOLOGIST_APPROVAL",
                clinician_name=clinician or None,
                prior_study_id=(state.get("prior_comparison") or {}).get("prior_study_id"),
            )
            self.store.log_audit_event(
                event_type="DRAFT_EDITED_AND_REAUDITED",
                study_id=state["study_id"],
                actor=clinician or "radiologist",
                details={"thread_id": state["thread_id"], "guardrail_status": audit.overall_status},
            )
            return {
                "impression_text": current_impression,
                "generation_source": "clinician_edited_draft",
                "guardrail_audit": audit.to_dict(),
                "guardrail_status": audit.overall_status,
                "approval_status": "PENDING_RADIOLOGIST_APPROVAL",
                "review_action": "edit",
                "clinician_name": clinician or None,
                "review_message": f"Draft updated and re-audited (status: {audit.overall_status}). Explicit approval still required.",
                "history": list(state.get("history", [])) + [f"human_edit:{audit.overall_status}"],
            }

        # Case 2: Clinician rejected the draft
        if action == "reject":
            self.store.save_report_draft(
                draft_id=state["draft_id"],
                study_id=state["study_id"],
                findings_text=state.get("findings_text", ""),
                impression_text=current_impression,
                style_profile=state.get("style_profile", "concise"),
                generation_source=state.get("generation_source", "offline_hybrid"),
                guardrail_status=audit.overall_status,
                guardrail_report=audit.to_dict(),
                approval_status="REJECTED",
                clinician_name=clinician or "unknown_clinician",
                override_reason=override_reason,
                prior_study_id=(state.get("prior_comparison") or {}).get("prior_study_id"),
            )
            self.store.log_audit_event(
                event_type="DRAFT_REJECTED",
                study_id=state["study_id"],
                actor=clinician or "unknown_clinician",
                details={"thread_id": state["thread_id"], "reason": override_reason or "Rejected by reviewer"},
            )
            return {
                "impression_text": current_impression,
                "guardrail_audit": audit.to_dict(),
                "guardrail_status": audit.overall_status,
                "approval_status": "REJECTED",
                "is_draft": False,
                "review_required": False,
                "review_action": "reject",
                "clinician_name": clinician or None,
                "override_reason": override_reason,
                "review_message": "Draft rejected by reviewing radiologist.",
                "history": list(state.get("history", [])) + ["human_reject"],
            }

        # Case 3: Clinician requested approval -> validate Layer 5 sign-off gate!
        signoff = validate_radiologist_signoff(
            guardrail_status=audit.overall_status,
            issues=audit.issues,
            clinician_name=clinician,
            override_reason=override_reason,
        )
        if not signoff.allowed:
            self.store.save_report_draft(
                draft_id=state["draft_id"],
                study_id=state["study_id"],
                findings_text=state.get("findings_text", ""),
                impression_text=current_impression,
                style_profile=state.get("style_profile", "concise"),
                generation_source=state.get("generation_source", "offline_hybrid"),
                guardrail_status=audit.overall_status,
                guardrail_report=audit.to_dict(),
                approval_status="PENDING_RADIOLOGIST_APPROVAL",
                clinician_name=clinician or None,
                prior_study_id=(state.get("prior_comparison") or {}).get("prior_study_id"),
            )
            self.store.log_audit_event(
                event_type="SIGNOFF_BLOCKED",
                study_id=state["study_id"],
                actor=clinician or "unknown_clinician",
                details={"thread_id": state["thread_id"], "reason": signoff.reason, "blocked_codes": audit.blocked_codes},
            )
            return {
                "impression_text": current_impression,
                "guardrail_audit": audit.to_dict(),
                "guardrail_status": audit.overall_status,
                "approval_status": "PENDING_RADIOLOGIST_APPROVAL",
                "review_action": "blocked_signoff",
                "clinician_name": clinician or None,
                "review_message": signoff.reason,
                "history": list(state.get("history", [])) + ["signoff_blocked"],
            }

        # Approved! Persist final record + immutable audit trail
        self.store.save_report_draft(
            draft_id=state["draft_id"],
            study_id=state["study_id"],
            findings_text=state.get("findings_text", ""),
            impression_text=current_impression,
            style_profile=state.get("style_profile", "concise"),
            generation_source=state.get("generation_source", "offline_hybrid"),
            guardrail_status=audit.overall_status,
            guardrail_report=audit.to_dict(),
            approval_status="APPROVED",
            clinician_name=signoff.clinician_name,
            override_reason=signoff.override_reason,
            prior_study_id=(state.get("prior_comparison") or {}).get("prior_study_id"),
        )
        self.store.log_audit_event(
            event_type="DRAFT_APPROVED",
            study_id=state["study_id"],
            actor=signoff.clinician_name or "unknown",
            details={
                "thread_id": state["thread_id"],
                "draft_id": state["draft_id"],
                "override_used": signoff.requires_override,
                "override_reason": signoff.override_reason,
            },
        )
        return {
            "impression_text": current_impression,
            "guardrail_audit": audit.to_dict(),
            "guardrail_status": audit.overall_status,
            "approval_status": "APPROVED",
            "is_draft": False,
            "review_required": False,
            "review_action": "approve",
            "clinician_name": signoff.clinician_name,
            "override_reason": signoff.override_reason,
            "review_message": signoff.reason,
            "history": list(state.get("history", [])) + ["human_approved"],
        }

    def _node_finalize_blocked(self, state: RadiologyWorkflowState) -> Dict[str, Any]:
        audit = state.get("guardrail_audit") or {}
        self.store.save_report_draft(
            draft_id=state["draft_id"],
            study_id=state["study_id"],
            findings_text=state.get("findings_text", ""),
            impression_text="",
            style_profile=state.get("style_profile", "concise"),
            generation_source="guardrail_precheck",
            guardrail_status="BLOCK",
            guardrail_report=audit,
            approval_status="BLOCKED_BY_GUARDRAILS",
        )
        self.store.log_audit_event(
            event_type="WORKFLOW_BLOCKED",
            study_id=state["study_id"],
            actor="guardrails",
            details={"thread_id": state["thread_id"], "blocked_codes": audit.get("blocked_codes", [])},
        )
        return {
            "approval_status": "BLOCKED_BY_GUARDRAILS",
            "is_draft": True,
            "review_required": True,
            "impression_text": "",
            "review_message": "Workflow blocked by pre-flight clinical guardrails.",
            "history": list(state.get("history", [])) + ["finalize_blocked"],
        }

    # ------------------------------------------------------------------
    # Conditional Edge Routers
    # ------------------------------------------------------------------

    @staticmethod
    def _route_after_domain(state: RadiologyWorkflowState) -> Literal["pass", "block"]:
        return "block" if state.get("domain_status") == "BLOCK" else "pass"

    @staticmethod
    def _route_after_anatomy(state: RadiologyWorkflowState) -> Literal["pass", "block"]:
        return "block" if state.get("anatomy_status") == "BLOCK" else "pass"

    @staticmethod
    def _route_after_audit(state: RadiologyWorkflowState) -> Literal["repair", "review"]:
        if (
            state.get("guardrail_status") == "BLOCK"
            and int(state.get("repair_attempts", 0)) < MAX_AUTO_REPAIR_ATTEMPTS
        ):
            return "repair"
        return "review"

    @staticmethod
    def _route_after_human_review(state: RadiologyWorkflowState) -> Literal["continue_review", "end"]:
        if state.get("approval_status") in ("APPROVED", "REJECTED"):
            return "end"
        return "continue_review"

    # ------------------------------------------------------------------
    # Public Service API (Start, Inspect, Resume)
    # ------------------------------------------------------------------

    def start_workflow(
        self,
        *,
        study_id: str,
        patient_id: str,
        study_body_part: str,
        study_modality: str,
        findings: str | Sequence[str],
        current_study_date: Optional[str] = None,
        measurements: Optional[List[Dict[str, Any]]] = None,
        prior_study: Optional[Dict[str, Any]] = None,
        clinical_context: Optional[Dict[str, Any]] = None,
        style_profile: str = "concise",
        llm_mode: Optional[str] = None,
        use_rag: bool = True,
        thread_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Start a new isolated radiology workflow thread and pause at human approval."""
        wf_thread_id = thread_id or f"WF-{uuid.uuid4().hex[:10].upper()}"
        draft_id = f"DRF-{uuid.uuid4().hex[:10].upper()}"
        findings_lines = _split_findings(findings)
        findings_text = "\n".join(findings_lines)

        initial_state: RadiologyWorkflowState = {
            "thread_id": wf_thread_id,
            "draft_id": draft_id,
            "study_id": study_id,
            "patient_id": patient_id,
            "study_body_part": study_body_part.upper().strip(),
            "study_modality": study_modality.upper().strip(),
            "current_study_date": current_study_date,
            "findings_lines": findings_lines,
            "findings_text": findings_text,
            "measurements": list(measurements or []),
            "prior_study": prior_study,
            "clinical_context": dict(clinical_context or {}),
            "style_profile": style_profile,
            "llm_mode": llm_mode,
            "use_rag": use_rag,
            "repair_attempts": 0,
            "repair_history": [],
            "is_draft": True,
            "review_required": True,
            "disclaimer_banner": AI_DRAFT_BANNER,
            "history": [],
        }

        config = {"configurable": {"thread_id": wf_thread_id}}
        self.graph.invoke(initial_state, config=config)
        return self.get_workflow_state(wf_thread_id)

    def get_workflow_state(self, thread_id: str) -> Dict[str, Any]:
        """Fetch live persisted state (including pending interrupt status) from SQLite."""
        config = {"configurable": {"thread_id": thread_id}}
        with self._lock:
            snapshot = self.graph.get_state(config)
        if not snapshot or not snapshot.values:
            raise WorkflowNotFoundError(f"Workflow thread '{thread_id}' not found.")

        values = dict(snapshot.values)
        is_paused = bool(snapshot.next)
        return {
            "thread_id": thread_id,
            "is_paused": is_paused,
            "next_nodes": list(snapshot.next),
            "state": values,
        }

    def list_workflows(
        self,
        *,
        limit: int = 20,
        offset: int = 0,
        approval_status: Optional[str] = None,
        study_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Safely list persisted workflow threads from SQLite checkpoints with pagination."""
        conn = sqlite3.connect(str(self.checkpoint_db_path), timeout=10.0)
        try:
            row = conn.execute(
                "SELECT name FROM sqlite_master WHERE type='table' AND name='checkpoints'"
            ).fetchone()
            if not row:
                return {"total": 0, "limit": limit, "offset": offset, "items": []}
            thread_rows = conn.execute(
                """
                SELECT thread_id, MAX(checkpoint_id) AS latest_cp
                FROM checkpoints
                GROUP BY thread_id
                ORDER BY latest_cp DESC
                """
            ).fetchall()
        finally:
            conn.close()

        matched: List[Dict[str, Any]] = []
        status_filter = approval_status.upper().strip() if approval_status else None
        for thread_id, _latest_cp in thread_rows:
            try:
                wf = self.get_workflow_state(str(thread_id))
            except Exception:
                continue
            st = wf.get("state", {})
            if status_filter and str(st.get("approval_status", "")).upper() != status_filter:
                continue
            if study_id and st.get("study_id") != study_id:
                continue
            matched.append(wf)

        total = len(matched)
        page = matched[offset : offset + limit]
        return {"total": total, "limit": limit, "offset": offset, "items": page}

    def resume_with_review(
        self,
        thread_id: str,
        *,
        action: Literal["edit", "approve", "reject"],
        clinician_name: str,
        edited_impression: Optional[str] = None,
        override_reason: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Resume a paused workflow with radiologist edit, approval, or rejection."""
        current = self.get_workflow_state(thread_id)
        status = current["state"].get("approval_status")

        if status in ("APPROVED", "REJECTED"):
            raise WorkflowStateConflictError(
                f"Workflow '{thread_id}' is already finalized with status '{status}'. Duplicate actions are rejected."
            )
        if status == "BLOCKED_BY_GUARDRAILS" or not current["is_paused"]:
            raise WorkflowStateConflictError(
                f"Workflow '{thread_id}' is not paused at human review (status='{status}')."
            )

        clean_action = action.strip().lower()
        if clean_action not in ("edit", "approve", "reject"):
            raise ValueError(f"Unsupported review action '{action}'. Expected 'edit', 'approve', or 'reject'.")

        config = {"configurable": {"thread_id": thread_id}}
        self.graph.invoke(
            Command(resume={
                "action": clean_action,
                "clinician_name": clinician_name,
                "edited_impression": edited_impression,
                "override_reason": override_reason,
            }),
            config=config,
        )
        return self.get_workflow_state(thread_id)
