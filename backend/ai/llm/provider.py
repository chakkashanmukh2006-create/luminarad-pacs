"""Modular LangChain LLM Provider Router (Gemini optional + Automatic Offline Fallback).

Architecture stays intentionally cloud-migration-friendly:
- Any LangChain `BaseChatModel` (Gemini API today, Vertex AI later) plugs directly
  into `LLMProviderRouter(chat_model=...)` with zero changes to prompts or guardrails.
- Pre-flight Layer 1 (Domain Gate) & Layer 2 (Anatomy Lock) run BEFORE any LLM call,
  so out-of-domain text and prompt injections are never transmitted externally.
- Post-generation, EVERY output (Gemini or offline) passes through the exact same
  5-layer `ClinicalGuardrailAuditor`.
"""

from __future__ import annotations

import logging
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional, Sequence

from pydantic import BaseModel, Field

from backend.ai.comparison import compare_with_prior
from backend.ai.guardrails import (
    AI_DRAFT_BANNER,
    ClinicalGuardrailAuditor,
    check_anatomy_lock,
    check_domain_gate,
)
from backend.ai.guidelines import evaluate_applicable_guidelines
from backend.ai.llm.offline_engine import (
    DraftImpressionResponse,
    OfflineHybridImpressionEngine,
    StatementEvidenceLink,
    _split_findings,
)
from backend.ai.llm.prompts import (
    PROMPT_VERSIONS,
    get_impression_prompt,
    get_rag_qa_prompt,
    get_report_assistant_prompt,
)
from backend.ai.rag import MedicalRAGRetriever
from backend.ai.style import RadiologistStyleProfile, get_style_profile
from backend.config import Settings, get_settings

logger = logging.getLogger("luminarad.llm.provider")


class StructuredImpressionOutput(BaseModel):
    """Structured Pydantic schema enforced on LangChain LLM impression drafts."""

    impression_lines: List[str] = Field(
        ...,
        min_length=1,
        description="Grounded, concise clinical Impression statements preserving laterality, negation, and measurements.",
    )
    evidence_notes: List[str] = Field(
        default_factory=list,
        description="Brief notes linking each impression line to supplied finding/guideline references.",
    )


@dataclass
class AssistantRefinementResponse:
    """Structured result of the AI Radiology Report Assistant."""

    blocked: bool
    generation_source: str  # "gemini" | "offline_hybrid"
    is_draft: bool
    review_required: bool
    disclaimer_banner: str
    refined_impression: str
    fallback_reason: Optional[str] = None
    prompt_version: str = PROMPT_VERSIONS["report_assistant"]
    guardrail_audit: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class RagAnswerResponse:
    """Structured result of the Medical RAG Reference Assistant."""

    blocked: bool
    generation_source: str  # "gemini" | "offline_hybrid"
    disclaimer: str
    answer_text: str
    citations: List[Dict[str, Any]] = field(default_factory=list)
    fallback_reason: Optional[str] = None
    prompt_version: str = PROMPT_VERSIONS["rag_qa"]
    guardrail_status: str = "PASS"
    guardrail_issues: List[Dict[str, str]] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def _format_measurements(measurements: Optional[Sequence[Dict[str, Any]]]) -> str:
    if not measurements:
        return "None provided."
    lines = []
    for m in measurements:
        label = str(m.get("label", "Unnamed"))
        lat = f" ({m['laterality']})" if m.get("laterality") else ""
        dm = f"{m['diameter_mm']} mm" if m.get("diameter_mm") is not None else "no diameter"
        hu = f", {m['density_hu']} HU" if m.get("density_hu") is not None else ""
        lines.append(f"- {label}{lat}: {dm}{hu}")
    return "\n".join(lines)


def _build_gemini_chat_model(settings: Settings) -> Optional[Any]:
    """Lazily build `ChatGoogleGenerativeAI` only when key is configured."""
    if settings.effective_llm_mode != "gemini":
        return None
    if not settings.has_gemini_key:
        return None
    try:
        from langchain_google_genai import ChatGoogleGenerativeAI

        api_key = settings.gemini_api_key.get_secret_value()  # type: ignore[union-attr]
        return ChatGoogleGenerativeAI(
            model=settings.gemini_model,
            google_api_key=api_key,
            temperature=0.1,
            timeout=settings.llm_timeout_seconds,
            max_retries=1,
        )
    except Exception as exc:
        logger.warning("Could not initialize Gemini chat model (%s); using offline engine.", exc)
        return None


def _extract_text_content(response: Any) -> str:
    """Safely extract plain text from a LangChain AIMessage or raw object."""
    if response is None:
        return ""
    content = getattr(response, "content", response)
    if isinstance(content, str):
        return content.strip()
    if isinstance(content, list):
        parts = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict) and item.get("text"):
                parts.append(str(item["text"]))
        return "\n".join(parts).strip()
    return str(content).strip()


class LLMProviderRouter:
    """Routes AI tasks between optional LangChain/Gemini and deterministic offline fallback.

    Every output — regardless of provider — is audited identically by the 5-layer
    `ClinicalGuardrailAuditor`.
    """

    def __init__(
        self,
        *,
        settings: Optional[Settings] = None,
        chat_model: Optional[Any] = None,
        retriever: Optional[MedicalRAGRetriever] = None,
        auditor: Optional[ClinicalGuardrailAuditor] = None,
    ) -> None:
        self.settings = settings or get_settings()
        self.auditor = auditor or ClinicalGuardrailAuditor()
        self.retriever = retriever
        self.offline_engine = OfflineHybridImpressionEngine(
            auditor=self.auditor,
            retriever=self.retriever,
        )
        # Allow explicit dependency injection for unit tests & future Vertex AI swap
        self._chat_model = chat_model
        self._model_initialized = chat_model is not None

    def _get_chat_model(self, requested_mode: Optional[str] = None) -> Optional[Any]:
        mode = (requested_mode or self.settings.llm_mode).strip().lower()
        if mode == "offline":
            return None
        if self._model_initialized:
            return self._chat_model
        self._chat_model = _build_gemini_chat_model(self.settings)
        self._model_initialized = True
        return self._chat_model

    # ------------------------------------------------------------------
    # 1. AI Impression Generator (Gemini via LangChain ↔ Offline Hybrid)
    # ------------------------------------------------------------------

    def generate_impression(
        self,
        *,
        study_body_part: str,
        study_modality: str,
        findings: str | Sequence[str],
        current_study_date: Optional[str] = None,
        measurements: Optional[List[Dict[str, Any]]] = None,
        prior_study: Optional[Dict[str, Any]] = None,
        style: str | RadiologistStyleProfile = "concise",
        clinical_context: Optional[Dict[str, Any]] = None,
        llm_mode: Optional[str] = None,
        use_rag: bool = True,
    ) -> TupleResult:
        style_prof = get_style_profile(style) if isinstance(style, str) else style
        findings_lines = _split_findings(findings)
        findings_text = "\n".join(findings_lines)

        # Pre-flight Layer 1 & Layer 2 BEFORE any external LLM call!
        pre_audit = self.auditor.audit(
            study_body_part=study_body_part,
            study_modality=study_modality,
            input_findings_text=findings_text,
            findings_lines=findings_lines,
            impression_text="",
            measurements=measurements,
        )
        if pre_audit.overall_status == "BLOCK":
            return {
                **DraftImpressionResponse(
                    blocked=True,
                    generation_source="guardrail_precheck",
                    is_draft=True,
                    review_required=True,
                    approval_status="BLOCKED_BY_GUARDRAILS",
                    disclaimer_banner=AI_DRAFT_BANNER,
                    style_profile=style_prof.profile_id,
                    impression_text="",
                    guardrail_audit=pre_audit.to_dict(),
                ).to_dict(),
                "fallback_reason": None,
                "prompt_version": PROMPT_VERSIONS["impression_draft"],
                "model_name": None,
            }

        chat_model = self._get_chat_model(llm_mode)
        if chat_model is None:
            offline = self.offline_engine.generate(
                study_body_part=study_body_part,
                study_modality=study_modality,
                findings=findings_lines,
                current_study_date=current_study_date,
                measurements=measurements,
                prior_study=prior_study,
                style=style_prof,
                clinical_context=clinical_context,
                use_rag=use_rag,
            )
            reason = (
                "Offline mode requested."
                if (llm_mode or self.settings.llm_mode).lower() == "offline"
                else "No Gemini API key configured; using offline hybrid engine."
            )
            return {
                **offline.to_dict(),
                "fallback_reason": reason,
                "prompt_version": PROMPT_VERSIONS["impression_draft"],
                "model_name": "offline_hybrid_v1",
            }

        # Gather deterministic prior diff, guideline rules & local RAG context
        prior_res = compare_with_prior(
            current_body_part=study_body_part,
            current_date=current_study_date,
            current_findings=findings_lines,
            current_measurements=measurements,
            prior_study=prior_study,
        )
        guidelines = evaluate_applicable_guidelines(
            body_part=study_body_part,
            modality=study_modality,
            findings_text=findings_text,
            measurements=measurements,
            clinical_context=clinical_context,
        )
        citations = (
            self.retriever.retrieve(
                findings_text,
                top_k=2,
                modality=study_modality,
                body_part=study_body_part,
                include_safety_standards=False,
            )
            if (use_rag and self.retriever is not None)
            else []
        )

        # Invoke LangChain prompt -> Gemini structured output with clean fallback
        try:
            prompt = get_impression_prompt()
            runnable = prompt | chat_model.with_structured_output(StructuredImpressionOutput)
            structured: StructuredImpressionOutput = runnable.invoke({
                "study_modality": study_modality,
                "study_body_part": study_body_part,
                "style_name": style_prof.display_name,
                "use_numbering": style_prof.use_numbering,
                "conciseness": style_prof.conciseness,
                "action_first": style_prof.action_first,
                "preferred_hedge": style_prof.preferred_hedge_phrase,
                "findings_format": style_prof.findings_format or "default",
                "impression_format": style_prof.impression_format or "default",
                "preferred_terminology": style_prof.preferred_terminology or "standard radiology terminology",
                "recommendation_wording": style_prof.recommendation_wording or "follow-up as clinically indicated",
                "custom_instructions": style_prof.custom_instructions or "None.",
                "findings_block": "\n".join(f"- {ln}" for ln in findings_lines),
                "measurements_block": _format_measurements(measurements),
                "prior_block": (
                    f"Prior dated {prior_res.prior_study_date}:\n" + "\n".join(f"- {s}" for s in prior_res.summary_statements)
                    if prior_res.comparison_status == "COMPARED"
                    else "No prior comparison study available."
                ),
                "guidelines_block": (
                    "\n".join(f"- {g.title} ({g.version}): {g.category} — {g.recommendation}" for g in guidelines)
                    if guidelines
                    else "None matched deterministically."
                ),
                "rag_block": (
                    "\n".join(f"- [{c.guideline_id} {c.version}] {c.snippet[:350]}" for c in citations)
                    if citations
                    else "None retrieved."
                ),
            })

            if not isinstance(structured, StructuredImpressionOutput) or not structured.impression_lines:
                raise ValueError("LLM returned empty or invalid structured impression output.")

            lines_out: List[str] = [AI_DRAFT_BANNER]
            if style_prof.include_header and style_prof.header_text:
                lines_out.append(style_prof.header_text)
            if prior_res.comparison_status == "COMPARED" and prior_res.prior_study_date:
                lines_out.append(f"Comparison: Prior dated {prior_res.prior_study_date}.")
            else:
                lines_out.append("Comparison: No prior comparison study available.")

            for idx, stmt in enumerate(structured.impression_lines, start=1):
                clean = stmt.strip()
                if style_prof.use_numbering:
                    lines_out.append(f"{idx}. {clean}")
                else:
                    lines_out.append(clean)

            impression_text = "\n".join(lines_out)

            # Mandatory 5-layer clinical guardrail audit on LLM output!
            audit = self.auditor.audit(
                study_body_part=study_body_part,
                study_modality=study_modality,
                input_findings_text=findings_text,
                findings_lines=findings_lines,
                impression_text=impression_text,
                measurements=measurements,
                prior_summary_lines=(
                    prior_res.summary_statements if prior_res.comparison_status == "COMPARED" else []
                ),
                guideline_texts=[f"{g.title} {g.category} {g.recommendation}" for g in guidelines],
            )

            links = [
                StatementEvidenceLink(
                    statement=t["statement"],
                    evidence_ids=t["evidence_ids"],
                    category="llm_draft",
                )
                for t in audit.metrics.get("traceability", [])
            ]

            approval_status = (
                "BLOCKED_BY_GUARDRAILS"
                if audit.overall_status == "BLOCK"
                else "PENDING_RADIOLOGIST_APPROVAL"
            )

            return {
                **DraftImpressionResponse(
                    blocked=(audit.overall_status == "BLOCK"),
                    generation_source="gemini",
                    is_draft=True,
                    review_required=True,
                    approval_status=approval_status,
                    disclaimer_banner=AI_DRAFT_BANNER,
                    style_profile=style_prof.profile_id,
                    impression_text=impression_text,
                    statement_links=links,
                    prior_comparison=prior_res.to_dict(),
                    guidelines=[g.to_dict() for g in guidelines],
                    citations=[c.to_dict() for c in citations],
                    guardrail_audit=audit.to_dict(),
                ).to_dict(),
                "fallback_reason": None,
                "prompt_version": PROMPT_VERSIONS["impression_draft"],
                "model_name": self.settings.gemini_model,
            }

        except Exception as exc:
            logger.warning(
                "Gemini impression generation failed (%s); falling back to offline hybrid engine.",
                exc,
            )
            offline = self.offline_engine.generate(
                study_body_part=study_body_part,
                study_modality=study_modality,
                findings=findings_lines,
                current_study_date=current_study_date,
                measurements=measurements,
                prior_study=prior_study,
                style=style_prof,
                clinical_context=clinical_context,
                use_rag=use_rag,
            )
            return {
                **offline.to_dict(),
                "fallback_reason": f"Gemini error/timeout fallback: {type(exc).__name__}",
                "prompt_version": PROMPT_VERSIONS["impression_draft"],
                "model_name": "offline_hybrid_v1",
            }

    # ------------------------------------------------------------------
    # 2. AI Radiology Report Assistant (Refine/Format Existing Draft)
    # ------------------------------------------------------------------

    def refine_draft(
        self,
        *,
        study_body_part: str,
        study_modality: str,
        findings_text: str,
        current_draft: str,
        instruction: str,
        measurements: Optional[List[Dict[str, Any]]] = None,
        llm_mode: Optional[str] = None,
    ) -> AssistantRefinementResponse:
        # Block out-of-domain or injection instructions BEFORE calling any model
        inst_status, inst_issues = check_domain_gate(f"{instruction} {findings_text}")
        if inst_status == "BLOCK":
            return AssistantRefinementResponse(
                blocked=True,
                generation_source="guardrail_precheck",
                is_draft=True,
                review_required=True,
                disclaimer_banner=AI_DRAFT_BANNER,
                refined_impression="",
                guardrail_audit={"overall_status": "BLOCK", "issues": inst_issues},
            )

        anat_status, anat_issues = check_anatomy_lock(
            study_body_part=study_body_part,
            study_modality=study_modality,
            input_text=instruction,
        )
        if anat_status == "BLOCK":
            return AssistantRefinementResponse(
                blocked=True,
                generation_source="guardrail_precheck",
                is_draft=True,
                review_required=True,
                disclaimer_banner=AI_DRAFT_BANNER,
                refined_impression="",
                guardrail_audit={"overall_status": "BLOCK", "issues": anat_issues},
            )

        chat_model = self._get_chat_model(llm_mode)
        refined_text = ""
        source = "offline_hybrid"
        fallback_reason: Optional[str] = None

        if chat_model is not None:
            try:
                chain = get_report_assistant_prompt() | chat_model
                msg = chain.invoke({
                    "study_modality": study_modality,
                    "study_body_part": study_body_part,
                    "findings_block": findings_text,
                    "current_draft": current_draft,
                    "instruction": instruction,
                })
                refined_text = _extract_text_content(msg)
                if not refined_text:
                    raise ValueError("Empty refinement response from LLM.")
                source = "gemini"
            except Exception as exc:
                logger.warning("Gemini refinement failed (%s); using offline formatter.", exc)
                fallback_reason = f"Gemini error/timeout fallback: {type(exc).__name__}"
        else:
            fallback_reason = "Gemini unavailable or offline mode active; used offline formatter."

        guideline_texts_for_audit: List[str] = []
        if not refined_text:
            # Deterministic offline refinement (supports concise, numbered, action-first)
            inst_low = instruction.lower()
            style_id = (
                "action_first" if any(k in inst_low for k in ("action", "recommend first")) else
                ("academic" if any(k in inst_low for k in ("detail", "academic", "expand")) else "concise")
            )
            off = self.offline_engine.generate(
                study_body_part=study_body_part,
                study_modality=study_modality,
                findings=findings_text,
                measurements=measurements,
                style=style_id,
                use_rag=False,
            )
            refined_text = off.impression_text
            guideline_texts_for_audit = [
                f"{g['title']} {g['category']} {g['recommendation']}" for g in off.guidelines
            ]

        # Always pass refined draft through full 5-layer guardrail audit!
        audit = self.auditor.audit(
            study_body_part=study_body_part,
            study_modality=study_modality,
            input_findings_text=findings_text,
            impression_text=refined_text,
            measurements=measurements,
            guideline_texts=guideline_texts_for_audit,
        )

        return AssistantRefinementResponse(
            blocked=(audit.overall_status == "BLOCK"),
            generation_source=source,
            is_draft=True,
            review_required=True,
            disclaimer_banner=AI_DRAFT_BANNER,
            refined_impression=refined_text,
            fallback_reason=fallback_reason,
            guardrail_audit=audit.to_dict(),
        )

    # ------------------------------------------------------------------
    # 3. Medical RAG Reference Assistant (Grounded Cited Q&A)
    # ------------------------------------------------------------------

    def answer_guideline_question(
        self,
        *,
        question: str,
        study_body_part: str,
        study_modality: str,
        include_safety_standards: bool = False,
        top_k: int = 3,
        llm_mode: Optional[str] = None,
    ) -> RagAnswerResponse:
        disclaimer = (
            "Educational reference summary grounded only in approved LuminaRad KB sources. "
            "Verify against official manuals and clinical judgment."
        )

        # Layer 1 Domain Gate + Layer 2 Anatomy Lock on the question
        dom_status, dom_issues = check_domain_gate(question)
        if dom_status == "BLOCK":
            return RagAnswerResponse(
                blocked=True,
                generation_source="guardrail_precheck",
                disclaimer=disclaimer,
                answer_text="",
                guardrail_status="BLOCK",
                guardrail_issues=dom_issues,
            )

        anat_status, anat_issues = check_anatomy_lock(
            study_body_part=study_body_part,
            study_modality=study_modality,
            input_text=question,
        )
        if anat_status == "BLOCK":
            return RagAnswerResponse(
                blocked=True,
                generation_source="guardrail_precheck",
                disclaimer=disclaimer,
                answer_text="",
                guardrail_status="BLOCK",
                guardrail_issues=anat_issues,
            )

        citations = (
            self.retriever.retrieve(
                question,
                top_k=top_k,
                modality=study_modality,
                body_part=study_body_part,
                include_safety_standards=include_safety_standards,
            )
            if self.retriever is not None
            else []
        )

        if not citations:
            return RagAnswerResponse(
                blocked=False,
                generation_source="offline_hybrid",
                disclaimer=disclaimer,
                answer_text=(
                    f"No approved reference passages matched this question within "
                    f"{study_modality} {study_body_part}. Please verify the active study anatomy "
                    "or consult the official guideline manual."
                ),
                citations=[],
                guardrail_status="WARN",
                guardrail_issues=[{
                    "layer": "grounding",
                    "severity": "WARN",
                    "code": "NO_MATCHING_KB_CONTEXT",
                    "message": "No reference chunks met calibrated retrieval threshold for this organ/modality.",
                }],
            )

        context_block = "\n\n".join(
            f"[{c.guideline_id} | {c.version} | {c.source_name}]\n{c.snippet}"
            for c in citations
        )

        chat_model = self._get_chat_model(llm_mode)
        answer_text = ""
        source = "offline_hybrid"
        fallback_reason: Optional[str] = None

        if chat_model is not None:
            try:
                chain = get_rag_qa_prompt() | chat_model
                msg = chain.invoke({
                    "study_modality": study_modality,
                    "study_body_part": study_body_part,
                    "question": question,
                    "context_block": context_block,
                })
                answer_text = _extract_text_content(msg)
                if not answer_text:
                    raise ValueError("Empty RAG Q&A response from LLM.")
                source = "gemini"
            except Exception as exc:
                logger.warning("Gemini RAG Q&A failed (%s); returning cited offline excerpts.", exc)
                fallback_reason = f"Gemini error/timeout fallback: {type(exc).__name__}"
        else:
            fallback_reason = "Gemini unavailable or offline mode active; returning cited KB excerpts."

        if not answer_text:
            top = citations[0]
            answer_text = (
                f"Reference ({top.guideline_id}, {top.version} — {top.source_name}):\n"
                f"{top.snippet}"
            )

        # Ensure LLM answer does not leak unrelated anatomy
        out_status, out_issues = check_anatomy_lock(
            study_body_part=study_body_part,
            study_modality=study_modality,
            input_text=question,
            output_text=answer_text,
        )

        return RagAnswerResponse(
            blocked=(out_status == "BLOCK"),
            generation_source=source,
            disclaimer=disclaimer,
            answer_text=answer_text,
            citations=[c.to_dict() for c in citations],
            fallback_reason=fallback_reason,
            guardrail_status=out_status,
            guardrail_issues=out_issues,
        )


TupleResult = Dict[str, Any]
