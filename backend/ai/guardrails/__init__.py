"""Five-layer clinical guardrail auditor for LuminaRad PACS."""

from .auditor import (
    ClinicalGuardrailAuditor,
    GuardrailAuditResult,
    GuardrailIssue,
    LayerResult,
)
from .domain_gate import check_domain_gate
from .anatomy_lock import check_anatomy_lock
from .grounding import check_grounding
from .discrepancies import check_discrepancies
from .signoff import (
    AI_DRAFT_BANNER,
    SignoffDecision,
    build_draft_envelope,
    validate_radiologist_signoff,
)

__all__ = [
    "AI_DRAFT_BANNER",
    "ClinicalGuardrailAuditor",
    "GuardrailAuditResult",
    "GuardrailIssue",
    "LayerResult",
    "SignoffDecision",
    "build_draft_envelope",
    "check_anatomy_lock",
    "check_discrepancies",
    "check_domain_gate",
    "check_grounding",
    "validate_radiologist_signoff",
]
