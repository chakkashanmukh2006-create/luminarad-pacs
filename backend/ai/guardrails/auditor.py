"""Orchestrator running all 5 clinical guardrail layers identically on ANY output."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional, Sequence

from .anatomy_lock import check_anatomy_lock
from .discrepancies import check_discrepancies
from .domain_gate import check_domain_gate
from .grounding import check_grounding
from .signoff import AI_DRAFT_BANNER


@dataclass
class GuardrailIssue:
    """Single structured guardrail finding."""

    layer: str
    severity: str  # CRITICAL | WARN | INFO
    code: str
    message: str


@dataclass
class LayerResult:
    """Per-layer pass/warn/block summary."""

    layer: str
    status: str  # PASS | WARN | BLOCK | SKIPPED
    issues: List[Dict[str, str]] = field(default_factory=list)


@dataclass
class GuardrailAuditResult:
    """Complete 5-layer audit report attached to every draft (offline or LLM)."""

    overall_status: str  # PASS | WARN | BLOCK
    layers: List[LayerResult] = field(default_factory=list)
    issues: List[Dict[str, str]] = field(default_factory=list)
    metrics: Dict[str, Any] = field(default_factory=dict)
    is_draft: bool = True
    review_required: bool = True
    disclaimer_banner: str = AI_DRAFT_BANNER

    @property
    def blocked_codes(self) -> List[str]:
        return [i["code"] for i in self.issues if i.get("severity") == "CRITICAL"]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "overall_status": self.overall_status,
            "is_draft": self.is_draft,
            "review_required": self.review_required,
            "disclaimer_banner": self.disclaimer_banner,
            "blocked_codes": self.blocked_codes,
            "layers": [asdict(l) for l in self.layers],
            "issues": self.issues,
            "metrics": self.metrics,
        }


def _combine_status(statuses: Sequence[str]) -> str:
    if any(s == "BLOCK" for s in statuses):
        return "BLOCK"
    if any(s == "WARN" for s in statuses):
        return "WARN"
    return "PASS"


class ClinicalGuardrailAuditor:
    """Runs Layers 1–5 deterministically against input + generated Impression."""

    def audit(
        self,
        *,
        study_body_part: str,
        study_modality: str,
        input_findings_text: str,
        findings_lines: Optional[Sequence[str]] = None,
        impression_text: str = "",
        measurements: Optional[Sequence[Dict[str, Any]]] = None,
        prior_summary_lines: Optional[Sequence[str]] = None,
        guideline_texts: Optional[Sequence[str]] = None,
    ) -> GuardrailAuditResult:
        layers: List[LayerResult] = []
        all_issues: List[Dict[str, str]] = []
        metrics: Dict[str, Any] = {}

        # Layer 1: Domain Gate
        l1_status, l1_issues = check_domain_gate(input_findings_text)
        layers.append(LayerResult("domain_gate", l1_status, l1_issues))
        all_issues.extend(l1_issues)

        # Layer 2: Anatomy & Modality Lock (validates input AND output!)
        if l1_status == "BLOCK":
            layers.append(LayerResult("anatomy_lock", "SKIPPED", []))
            layers.append(LayerResult("grounding", "SKIPPED", []))
            layers.append(LayerResult("discrepancies", "SKIPPED", []))
            layers.append(LayerResult("signoff_gate", "BLOCK", [{
                "layer": "signoff_gate",
                "severity": "CRITICAL",
                "code": "DRAFT_BLOCKED_AT_DOMAIN_GATE",
                "message": "Draft blocked at Layer 1 Domain Gate; human review required before proceeding.",
            }]))
            all_issues.append(layers[-1].issues[0])
            return GuardrailAuditResult(
                overall_status="BLOCK",
                layers=layers,
                issues=all_issues,
                metrics={"grounded_ratio": 0.0},
            )

        l2_status, l2_issues = check_anatomy_lock(
            study_body_part=study_body_part,
            study_modality=study_modality,
            input_text=input_findings_text,
            output_text=impression_text or None,
        )
        layers.append(LayerResult("anatomy_lock", l2_status, l2_issues))
        all_issues.extend(l2_issues)

        # Layers 3 & 4 run whenever an Impression draft is present
        lines = list(findings_lines) if findings_lines is not None else [
            ln.strip() for ln in input_findings_text.splitlines() if ln.strip()
        ]
        if impression_text and impression_text.strip():
            l3_status, l3_issues, l3_metrics = check_grounding(
                impression_text=impression_text,
                findings_lines=lines,
                measurements=measurements,
                prior_summary_lines=prior_summary_lines,
                guideline_texts=guideline_texts,
            )
            layers.append(LayerResult("grounding", l3_status, l3_issues))
            all_issues.extend(l3_issues)
            metrics.update(l3_metrics)

            l4_status, l4_issues = check_discrepancies(
                findings_text=input_findings_text,
                impression_text=impression_text,
                measurements=measurements,
                prior_summary_lines=prior_summary_lines,
            )
            layers.append(LayerResult("discrepancies", l4_status, l4_issues))
            all_issues.extend(l4_issues)
        else:
            layers.append(LayerResult("grounding", "SKIPPED", []))
            layers.append(LayerResult("discrepancies", "SKIPPED", []))

        overall = _combine_status([l.status for l in layers if l.status != "SKIPPED"])

        # Layer 5: Human-in-the-Loop Sign-Off Metadata
        l5_status = "BLOCK" if overall == "BLOCK" else "PASS"
        l5_issues: List[Dict[str, str]] = []
        if overall == "BLOCK":
            l5_issues.append({
                "layer": "signoff_gate",
                "severity": "CRITICAL",
                "code": "SIGNOFF_REQUIRES_RESOLUTION",
                "message": "Critical guardrail issue(s) present; edit draft or supply documented clinician override.",
            })
            all_issues.extend(l5_issues)
        layers.append(LayerResult("signoff_gate", l5_status, l5_issues))

        return GuardrailAuditResult(
            overall_status=overall,
            layers=layers,
            issues=all_issues,
            metrics=metrics,
        )
