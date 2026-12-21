"""Unit tests for deterministic medical guideline rules (Phase 3)."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.ai.guidelines import (
    evaluate_applicable_guidelines,
    evaluate_brain_mass_effect,
    evaluate_fleischner_2017,
    evaluate_knee_kl_grade,
    evaluate_li_rads_v2018,
    evaluate_lung_rads_v2022,
    evaluate_spine_disc_nomenclature,
    evaluate_ti_rads_2017,
)


def test_fleischner_2017_thresholds():
    low_small = evaluate_fleischner_2017(diameter_mm=4.5, nodule_type="solid", risk_level="low")
    assert "No routine follow-up" in low_small.recommendation
    assert low_small.follow_up_months is None

    high_mid = evaluate_fleischner_2017(diameter_mm=7.2, nodule_type="solid", risk_level="high")
    assert "6–12 months" in high_mid.recommendation
    assert "18–24 months" in high_mid.recommendation
    assert high_mid.source_url.startswith("https://")

    large = evaluate_fleischner_2017(diameter_mm=10.2, nodule_type="solid", risk_level="low")
    assert "PET/CT" in large.recommendation

    part_solid_susp = evaluate_fleischner_2017(
        diameter_mm=14.0, nodule_type="part_solid", solid_component_mm=7.0
    )
    assert "Highly suspicious" in part_solid_susp.recommendation


def test_lung_rads_v2022_categories():
    assert "1" in evaluate_lung_rads_v2022(diameter_mm=0.0).category
    assert "2" in evaluate_lung_rads_v2022(diameter_mm=4.0).category
    assert "3" in evaluate_lung_rads_v2022(diameter_mm=7.0).category
    assert "4A" in evaluate_lung_rads_v2022(diameter_mm=10.0).category
    assert "4B" in evaluate_lung_rads_v2022(diameter_mm=16.0).category
    assert "4X" in evaluate_lung_rads_v2022(diameter_mm=10.0, suspicious_features=True).category


def test_knee_kl_grade_bounds_and_output():
    res = evaluate_knee_kl_grade(3)
    assert "KL Grade 3" in res.category
    assert res.priority == "HIGH"
    with pytest.raises(ValueError):
        evaluate_knee_kl_grade(5)


def test_spine_nomenclature_prefers_annular_fissure():
    res = evaluate_spine_disc_nomenclature(
        "L4-L5 disc extrusion with L5-S1 posterior annular tear."
    )
    assert res is not None
    assert "Extrusion" in res.category
    assert "annular fissure" in res.recommendation


def test_brain_mass_effect_alert_and_negation_awareness():
    urgent = evaluate_brain_mass_effect("4.5 mm right-to-left midline shift present.")
    assert urgent is not None and urgent.priority == "URGENT"

    neg = evaluate_brain_mass_effect("No midline shift or herniation.")
    assert neg is None


def test_ti_rads_2017_thresholds():
    assert "No FNA" in evaluate_ti_rads_2017(total_points=0, size_cm=3.0).recommendation
    assert "FNA threshold" in evaluate_ti_rads_2017(total_points=3, size_cm=2.6).recommendation
    assert "follow-up threshold" in evaluate_ti_rads_2017(total_points=4, size_cm=1.2).recommendation
    assert "FNA threshold" in evaluate_ti_rads_2017(total_points=8, size_cm=1.1).recommendation


def test_li_rads_v2018_categories():
    lr5 = evaluate_li_rads_v2018(size_mm=15.0, nonrim_aphe=True, nonperipheral_washout=True)
    assert "LR-5" in lr5.category

    lr4 = evaluate_li_rads_v2018(size_mm=15.0, nonrim_aphe=True, enhancing_capsule=True)
    assert "LR-4" in lr4.category

    lrtiv = evaluate_li_rads_v2018(size_mm=20.0, nonrim_aphe=False, tumor_in_vein=True)
    assert "LR-TIV" in lrtiv.category


def test_dispatcher_scopes_strictly_by_anatomy_and_modality():
    # Chest screening CT -> Lung-RADS
    scr = evaluate_applicable_guidelines(
        body_part="CHEST",
        modality="CT",
        findings_text="LDCT screening shows a 10 mm spiculated solid nodule.",
        clinical_context={"is_lung_screening": True},
    )
    assert [e.guideline_id for e in scr] == ["lung_rads_v2022"]

    # Wrong organ: mentioning "nodule" on Brain MR must NOT trigger Fleischner!
    brain = evaluate_applicable_guidelines(
        body_part="BRAIN",
        modality="MR",
        findings_text="7 mm enhancing nodule in temporal lobe.",
    )
    assert all(e.guideline_id != "fleischner_2017" for e in brain)

    # Liver MR with LI-RADS descriptors and explicit size -> LI-RADS v2018
    liver = evaluate_applicable_guidelines(
        body_part="LIVER",
        modality="MR",
        findings_text="15 mm hepatic observation with nonrim APHE and nonperipheral washout.",
    )
    assert [e.guideline_id for e in liver] == ["acr_li_rads_v2018"]
    assert "LR-5" in liver[0].category

    # Liver MR without size or with negated washout should behave safely
    liver_no_size = evaluate_applicable_guidelines(
        body_part="LIVER",
        modality="MR",
        findings_text="Hepatic observation with nonrim APHE; size not specified.",
    )
    assert liver_no_size == []

    liver_neg = evaluate_applicable_guidelines(
        body_part="LIVER",
        modality="MR",
        findings_text="15 mm hepatic observation with nonrim APHE, no washout, no enhancing capsule.",
    )
    assert len(liver_neg) == 1
    assert "LR-3" in liver_neg[0].category


def test_ti_rads_auto_dispatch_requires_explicit_points_and_size():
    # Explicit structured points + size -> dispatches ACR TI-RADS 2017
    matched = evaluate_applicable_guidelines(
        body_part="THYROID",
        modality="US",
        findings_text="Right lobe thyroid nodule measuring 1.6 cm (ACR TI-RADS 5 points).",
    )
    assert [e.guideline_id for e in matched] == ["acr_ti_rads_2017"]
    assert "TR4" in matched[0].category
    assert "FNA threshold" in matched[0].recommendation

    # Explicit clinical_context ti_rads_points + mm measurement -> converts to cm
    from_ctx = evaluate_applicable_guidelines(
        body_part="THYROID",
        modality="US",
        findings_text="Left lobe thyroid nodule.",
        measurements=[{"label": "Thyroid nodule", "diameter_mm": 12.0}],
        clinical_context={"ti_rads_points": 8},
    )
    assert [e.guideline_id for e in from_ctx] == ["acr_ti_rads_2017"]
    assert "TR5" in from_ctx[0].category

    # Missing explicit points -> MUST NOT invent TI-RADS points from free text
    no_pts = evaluate_applicable_guidelines(
        body_part="THYROID",
        modality="US",
        findings_text="Hypoechoic solid thyroid nodule measuring 1.8 cm.",
    )
    assert no_pts == []

    # Missing size -> MUST NOT invent nodule size
    no_size = evaluate_applicable_guidelines(
        body_part="THYROID",
        modality="US",
        findings_text="Thyroid nodule with TI-RADS 5 points.",
    )
    assert no_size == []

    # Wrong modality/anatomy -> MUST NOT fire
    wrong = evaluate_applicable_guidelines(
        body_part="CHEST",
        modality="CT",
        findings_text="1.6 cm nodule, 5 points.",
    )
    assert all(e.guideline_id != "acr_ti_rads_2017" for e in wrong)
