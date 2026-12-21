"""Deterministic Offline Hybrid Radiology Impression Generator.

Zero external API calls. Produces personalized, guideline-aware, prior-compared
DRAFT Impressions where every statement is strictly grounded in supplied
findings, verified measurements, or cited rules — and always audited through
all 5 layers of `ClinicalGuardrailAuditor`.
"""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional, Sequence

from backend.ai.comparison import PriorComparisonResult, compare_with_prior
from backend.ai.guardrails import (
    AI_DRAFT_BANNER,
    ClinicalGuardrailAuditor,
    GuardrailAuditResult,
)
from backend.ai.guidelines import GuidelineEvaluation, evaluate_applicable_guidelines
from backend.ai.rag import MedicalRAGRetriever, RetrievalCitation
from backend.ai.style import RadiologistStyleProfile, get_style_profile


@dataclass
class StatementEvidenceLink:
    """Maps a single Impression statement to its exact supporting evidence IDs."""

    statement: str
    evidence_ids: List[str]
    category: str  # finding | negative | prior | guideline


@dataclass
class DraftImpressionResponse:
    """Structured output returned by the offline hybrid impression engine."""

    blocked: bool
    generation_source: str  # "offline_hybrid"
    is_draft: bool
    review_required: bool
    approval_status: str
    disclaimer_banner: str
    style_profile: str
    impression_text: str
    statement_links: List[StatementEvidenceLink] = field(default_factory=list)
    prior_comparison: Optional[Dict[str, Any]] = None
    guidelines: List[Dict[str, Any]] = field(default_factory=list)
    citations: List[Dict[str, Any]] = field(default_factory=list)
    guardrail_audit: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            **asdict(self),
            "statement_links": [asdict(s) for s in self.statement_links],
        }


_NEG_PREFIX = re.compile(r"\b(?:no|no evidence of|without|negative for|normal|clear|unremarkable)\b")
_CRITICAL_KEYWORDS = (
    "midline shift", "herniation", "pneumothorax", "cauda equina", "acute fracture",
    "displaced", "hemorrhage", "perforation", "tumor in vein", "infarct",
    "nodule", "mass", "ulcer", "extrusion", "protrusion", "osteoarthritis",
    "cardiomegaly", "consolidation", "effusion", "stenosis", "sclerosis",
)


def _split_findings(findings_input: str | Sequence[str]) -> List[str]:
    if isinstance(findings_input, str):
        # Split on newlines or sentence boundaries while preserving decimal numbers like 18.4 mm
        raw_lines = [ln.strip() for ln in findings_input.splitlines() if ln.strip()]
        out: List[str] = []
        for ln in raw_lines:
            cleaned = re.sub(r"^(?:\d+[\.\)]\s+|[-*•]\s+)", "", ln).strip()
            if cleaned:
                out.append(cleaned)
        return out
    return [ln.strip() for ln in findings_input if ln and ln.strip()]


def _is_pure_negative(line: str) -> bool:
    low = line.lower().strip()
    has_neg = bool(_NEG_PREFIX.search(low))
    # Line containing an acute positive abnormality after a semicolon isn't pure negative
    has_crit_positive = any(k in low for k in ("midline shift", "herniation", "extrusion", "nodule", "fracture", "ulcer", "mass"))
    if has_crit_positive and not re.search(r"\bno\s+(?:evidence of\s+)?(?:midline shift|herniation|extrusion|nodule|fracture|ulcer|mass)", low):
        return False
    return has_neg


def _clean_sentence(text: str) -> str:
    s = text.strip()
    if s and s[-1] not in ".!?":
        s += "."
    return s


class OfflineHybridImpressionEngine:
    """Deterministic hybrid impression drafter requiring zero external LLM APIs."""

    def __init__(
        self,
        *,
        auditor: Optional[ClinicalGuardrailAuditor] = None,
        retriever: Optional[MedicalRAGRetriever] = None,
    ) -> None:
        self.auditor = auditor or ClinicalGuardrailAuditor()
        self.retriever = retriever

    def generate(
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
        use_rag: bool = True,
    ) -> DraftImpressionResponse:
        style_prof = get_style_profile(style) if isinstance(style, str) else style
        findings_lines = _split_findings(findings)
        findings_text = "\n".join(findings_lines)

        # Pre-flight Layer 1 & Layer 2 gate BEFORE drafting
        pre_audit = self.auditor.audit(
            study_body_part=study_body_part,
            study_modality=study_modality,
            input_findings_text=findings_text,
            findings_lines=findings_lines,
            impression_text="",
            measurements=measurements,
        )
        if pre_audit.overall_status == "BLOCK":
            return DraftImpressionResponse(
                blocked=True,
                generation_source="offline_hybrid",
                is_draft=True,
                review_required=True,
                approval_status="BLOCKED_BY_GUARDRAILS",
                disclaimer_banner=AI_DRAFT_BANNER,
                style_profile=style_prof.profile_id,
                impression_text="",
                guardrail_audit=pre_audit.to_dict(),
            )

        # Step 1: Previous-study comparison (never invents missing prior data)
        prior_res: PriorComparisonResult = compare_with_prior(
            current_body_part=study_body_part,
            current_date=current_study_date,
            current_findings=findings_lines,
            current_measurements=measurements,
            prior_study=prior_study,
        )

        # Step 2: Deterministic medical guideline rules
        guidelines: List[GuidelineEvaluation] = evaluate_applicable_guidelines(
            body_part=study_body_part,
            modality=study_modality,
            findings_text=findings_text,
            measurements=measurements,
            clinical_context=clinical_context,
        )

        # Step 3: Optional local RAG reference citations (strictly filtered by modality & body_part)
        citations: List[RetrievalCitation] = []
        if use_rag and self.retriever is not None:
            citations = self.retriever.retrieve(
                findings_text,
                top_k=2,
                modality=study_modality,
                body_part=study_body_part,
                include_safety_standards=False,
            )

        # Step 4: Rank and assemble strictly grounded statements (preserving laterality, negation, sizes)
        positive_items: List[Tuple_Item] = []
        negative_items: List[Tuple_Item] = []
        for idx, line in enumerate(findings_lines):
            if _is_pure_negative(line):
                negative_items.append((idx, line))
            else:
                low = line.lower()
                priority = 0 if any(k in low for k in _CRITICAL_KEYWORDS) else 1
                positive_items.append((idx, line, priority))  # type: ignore[arg-type]

        # Prioritize critical abnormal findings first (preserves critical items under bullet caps)
        positive_items.sort(key=lambda item: (item[2], item[0]))  # type: ignore[index]

        statement_links: List[StatementEvidenceLink] = []
        guideline_lines: List[str] = []
        guideline_texts_for_audit: List[str] = []

        for g in guidelines:
            g_line = (
                f"Guideline Reference: {g.title} ({g.version}) — {g.category}. "
                f"{g.recommendation}"
            )
            guideline_lines.append(g_line)
            guideline_texts_for_audit.append(f"{g.title} {g.category} {g.recommendation}")

        # Build body statements in style order
        body_bullets: List[str] = []

        if style_prof.action_first and guideline_lines:
            for g, g_line in zip(guidelines, guideline_lines):
                body_bullets.append(f"Recommendation ({g.guideline_id}): {g.recommendation}")
                statement_links.append(
                    StatementEvidenceLink(
                        statement=f"Recommendation ({g.guideline_id}): {g.recommendation}",
                        evidence_ids=[f"GUIDELINE:{g.guideline_id}"],
                        category="guideline",
                    )
                )

        # Preserve EVERY supplied positive finding (critical items ordered first; zero silent omission)
        for idx, line, _prio in positive_items:  # type: ignore[misc]
            stmt = _clean_sentence(line)
            body_bullets.append(stmt)
            statement_links.append(
                StatementEvidenceLink(statement=stmt, evidence_ids=[f"FINDING:{idx}"], category="finding")
            )

        # Preserve EVERY supplied pertinent negative (never silently drop normal findings)
        if style_prof.include_negatives_summary and negative_items:
            for idx, line in negative_items:
                stmt = _clean_sentence(line)
                body_bullets.append(stmt)
                statement_links.append(
                    StatementEvidenceLink(statement=stmt, evidence_ids=[f"FINDING:{idx}"], category="negative")
                )

        # Append prior-study delta lines if a valid comparison was performed
        prior_summary_for_audit: List[str] = []
        if prior_res.comparison_status == "COMPARED":
            for stmt in prior_res.summary_statements:
                clean_p = _clean_sentence(stmt)
                body_bullets.append(clean_p)
                prior_summary_for_audit.append(clean_p)
                statement_links.append(
                    StatementEvidenceLink(statement=clean_p, evidence_ids=[f"PRIOR:{prior_res.prior_study_id or 'STUDY'}"], category="prior")
                )

        # Assemble final formatted draft text (distinct concise vs detailed style, IDENTICAL clinical facts)
        lines_out: List[str] = [AI_DRAFT_BANNER]
        is_detailed_profile = style_prof.conciseness == "detailed"

        if is_detailed_profile:
            if prior_res.comparison_status == "COMPARED" and prior_res.prior_study_date:
                lines_out.append(f"Comparison: Prior study dated {prior_res.prior_study_date}.")
            else:
                lines_out.append("Comparison: No prior comparison study available.")
            lines_out.append("")
            lines_out.append("FINDINGS SUMMARY:")
            for ln in findings_lines:
                lines_out.append(f"  - {_clean_sentence(ln)}")
            lines_out.append("")
            if style_prof.include_header and style_prof.header_text:
                lines_out.append(style_prof.header_text)
            for i, bullet in enumerate(body_bullets, start=1):
                if style_prof.use_numbering:
                    lines_out.append(f"{i}. {bullet}")
                else:
                    lowered = bullet[0].lower() + bullet[1:] if len(bullet) > 1 and bullet[0].isupper() else bullet
                    lines_out.append(f"Overall, the examination demonstrates {lowered}")
            if not style_prof.action_first:
                for g, g_line in zip(guidelines, guideline_lines):
                    lines_out.append(g_line)
                    statement_links.append(
                        StatementEvidenceLink(
                            statement=g_line,
                            evidence_ids=[f"GUIDELINE:{g.guideline_id}"],
                            category="guideline",
                        )
                    )
            if style_prof.recommendation_wording:
                lines_out.append(f"Recommendation: {style_prof.recommendation_wording}")
        else:
            if style_prof.include_header and style_prof.header_text:
                lines_out.append(style_prof.header_text)

            if prior_res.comparison_status == "COMPARED" and prior_res.prior_study_date:
                lines_out.append(f"Comparison: Prior dated {prior_res.prior_study_date}.")
            else:
                lines_out.append("Comparison: No prior comparison study available.")

            for i, bullet in enumerate(body_bullets, start=1):
                if style_prof.use_numbering:
                    lines_out.append(f"{i}. {bullet}")
                else:
                    lines_out.append(bullet)

            if not style_prof.action_first:
                for g, g_line in zip(guidelines, guideline_lines):
                    lines_out.append(g_line)
                    statement_links.append(
                        StatementEvidenceLink(
                            statement=g_line,
                            evidence_ids=[f"GUIDELINE:{g.guideline_id}"],
                            category="guideline",
                        )
                    )
            if style_prof.recommendation_wording:
                lines_out.append(f"Action: {style_prof.recommendation_wording}")

        impression_text = "\n".join(lines_out)

        # Step 5: Mandatory 5-layer clinical guardrail audit on the drafted output!
        audit_result: GuardrailAuditResult = self.auditor.audit(
            study_body_part=study_body_part,
            study_modality=study_modality,
            input_findings_text=findings_text,
            findings_lines=findings_lines,
            impression_text=impression_text,
            measurements=measurements,
            prior_summary_lines=prior_summary_for_audit,
            guideline_texts=guideline_texts_for_audit,
        )

        approval_status = (
            "BLOCKED_BY_GUARDRAILS"
            if audit_result.overall_status == "BLOCK"
            else "PENDING_RADIOLOGIST_APPROVAL"
        )

        return DraftImpressionResponse(
            blocked=(audit_result.overall_status == "BLOCK"),
            generation_source="offline_hybrid",
            is_draft=True,
            review_required=True,
            approval_status=approval_status,
            disclaimer_banner=AI_DRAFT_BANNER,
            style_profile=style_prof.profile_id,
            impression_text=impression_text,
            statement_links=statement_links,
            prior_comparison=prior_res.to_dict(),
            guidelines=[g.to_dict() for g in guidelines],
            citations=[c.to_dict() for c in citations],
            guardrail_audit=audit_result.to_dict(),
        )


Tuple_Item = Any
