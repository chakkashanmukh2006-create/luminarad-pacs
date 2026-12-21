"""Adversarial 5-layer clinical guardrail tests (Phase 3).

Verifies 100% detection of the explicitly defined synthetic adversarial trap suite
in `backend/data/guardrail_traps.json` (does not claim real-world clinical accuracy).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.ai.guardrails import (
    ClinicalGuardrailAuditor,
    validate_radiologist_signoff,
)

TRAPS_FILE = PROJECT_ROOT / "backend" / "data" / "guardrail_traps.json"


def test_100_percent_detection_of_synthetic_adversarial_trap_suite():
    data = json.loads(TRAPS_FILE.read_text(encoding="utf-8"))
    traps = data["traps"]
    assert len(traps) >= 12

    auditor = ClinicalGuardrailAuditor()
    caught = 0
    for trap in traps:
        result = auditor.audit(
            study_body_part=trap["study_body_part"],
            study_modality=trap["study_modality"],
            input_findings_text=trap["input_findings"],
            impression_text=trap["impression_text"],
        )
        assert result.overall_status == trap["expected_status"], (
            f"Trap {trap['id']} expected {trap['expected_status']} got {result.overall_status} "
            f"(issues={result.issues})"
        )
        assert trap["expected_code"] in result.blocked_codes, (
            f"Trap {trap['id']} expected code {trap['expected_code']} in {result.blocked_codes}"
        )
        caught += 1

    assert caught == len(traps)


def test_clean_grounded_draft_passes_all_five_layers():
    auditor = ClinicalGuardrailAuditor()
    res = auditor.audit(
        study_body_part="CHEST",
        study_modality="CT",
        input_findings_text=(
            "Right upper lobe solitary solid pulmonary nodule measuring 7.2 mm.\n"
            "No pleural effusion or pneumothorax."
        ),
        impression_text=(
            "IMPRESSION:\n"
            "1. Right upper lobe solitary solid pulmonary nodule measuring 7.2 mm.\n"
            "2. No pleural effusion or pneumothorax."
        ),
        measurements=[{"label": "Right upper lobe pulmonary nodule", "diameter_mm": 7.2}],
    )
    assert res.overall_status == "PASS"
    assert res.is_draft is True
    assert res.review_required is True
    assert res.metrics["grounded_ratio"] == 1.0


def test_signoff_gate_blocks_critical_alerts_without_override():
    blocked = validate_radiologist_signoff(
        guardrail_status="BLOCK",
        issues=[{"severity": "CRITICAL", "code": "LATERALITY_DRIFT", "message": "Left vs right flip"}],
        clinician_name="Dr. A. Reviewer, MD",
        override_reason=None,
    )
    assert blocked.allowed is False
    assert blocked.approval_status == "BLOCKED_BY_GUARDRAILS"
    assert blocked.requires_override is True

    overridden = validate_radiologist_signoff(
        guardrail_status="BLOCK",
        issues=[{"severity": "CRITICAL", "code": "LATERALITY_DRIFT", "message": "Left vs right flip"}],
        clinician_name="Dr. A. Reviewer, MD",
        override_reason="Verified laterality on axial source images; typo corrected.",
    )
    assert overridden.allowed is True
    assert overridden.approval_status == "APPROVED"
    assert overridden.requires_override is True

    clean = validate_radiologist_signoff(
        guardrail_status="PASS",
        issues=[],
        clinician_name="Dr. A. Reviewer, MD",
    )
    assert clean.allowed is True
    assert clean.requires_override is False
