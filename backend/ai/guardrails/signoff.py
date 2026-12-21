"""Layer 5: Human-in-the-Loop Sign-Off Gate.

Guarantees every AI-generated draft stays labeled as AI-assisted and requires
explicit radiologist review. Blocks sign-off on unresolved CRITICAL guardrail
flags unless a named clinician provides a documented override reason.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Dict, List, Optional

AI_DRAFT_BANNER = (
    "DRAFT — AI-Assisted Only (Not a Confirmed Medical Diagnosis). "
    "Requires Radiologist Review and Approval."
)


@dataclass
class SignoffDecision:
    """Result of evaluating whether a report draft may be signed off."""

    allowed: bool
    approval_status: str  # PENDING_RADIOLOGIST_APPROVAL | APPROVED | BLOCKED_BY_GUARDRAILS
    requires_override: bool
    reason: str
    clinician_name: Optional[str] = None
    override_reason: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def build_draft_envelope(
    *,
    impression_text: str,
    generation_source: str,
    guardrail_status: str,
) -> Dict[str, Any]:
    """Wrap any generated draft with mandatory AI-assisted disclosure metadata."""
    return {
        "is_draft": True,
        "review_required": True,
        "approval_status": "PENDING_RADIOLOGIST_APPROVAL",
        "disclaimer_banner": AI_DRAFT_BANNER,
        "generation_source": generation_source,
        "guardrail_status": guardrail_status,
        "impression_text": impression_text,
    }


def validate_radiologist_signoff(
    *,
    guardrail_status: str,
    issues: List[Dict[str, str]],
    clinician_name: Optional[str],
    override_reason: Optional[str] = None,
) -> SignoffDecision:
    """Validate whether a clinician may approve and finalize a drafted report."""
    name = (clinician_name or "").strip()
    if len(name) < 3:
        return SignoffDecision(
            allowed=False,
            approval_status="PENDING_RADIOLOGIST_APPROVAL",
            requires_override=False,
            reason="A valid reviewing radiologist name is required for sign-off.",
        )

    critical_issues = [i for i in issues if i.get("severity") == "CRITICAL"]
    if guardrail_status == "BLOCK" or critical_issues:
        override = (override_reason or "").strip()
        if len(override) < 10:
            return SignoffDecision(
                allowed=False,
                approval_status="BLOCKED_BY_GUARDRAILS",
                requires_override=True,
                reason=(
                    f"Sign-off blocked by {len(critical_issues)} unresolved critical guardrail alert(s). "
                    "Edit the draft to resolve them or document a clinical override reason (>= 10 characters)."
                ),
                clinician_name=name,
            )
        return SignoffDecision(
            allowed=True,
            approval_status="APPROVED",
            requires_override=True,
            reason="Approved with documented radiologist override of guardrail alert(s).",
            clinician_name=name,
            override_reason=override,
        )

    return SignoffDecision(
        allowed=True,
        approval_status="APPROVED",
        requires_override=False,
        reason="Guardrails cleared; approved by reviewing radiologist.",
        clinician_name=name,
    )
