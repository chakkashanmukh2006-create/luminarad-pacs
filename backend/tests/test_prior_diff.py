"""Unit tests for prior-study comparison ('Omni Unchanged') & measurement math (Phase 3)."""

from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.ai.comparison import compare_with_prior


def test_no_prior_never_invents_measurements():
    res = compare_with_prior(
        current_body_part="CHEST",
        current_date="2026-12-01",
        current_findings=["Right upper lobe nodule measuring 7.2 mm."],
        current_measurements=[{"label": "Right upper lobe nodule", "laterality": "right", "diameter_mm": 7.2}],
        prior_study=None,
    )
    assert res.comparison_status == "NO_PRIOR_AVAILABLE"
    assert res.measurement_deltas == []


def test_interval_growth_calculation_and_carry_forward():
    res = compare_with_prior(
        current_body_part="LIVER",
        current_date="2026-12-14",
        current_findings=[
            "Cirrhosis with a 22.0 mm segment VIII lesion.",
            "No tumor in vein.",
        ],
        current_measurements=[{"label": "Segment VIII hepatic observation", "diameter_mm": 22.0}],
        prior_study={
            "id": "PRIOR-1",
            "bodyPart": "LIVER",
            "studyDate": "2026-07-14",
            "findings": ["No tumor in vein."],
            "measurements": [{"label": "Segment VIII hepatic observation", "diameter_mm": 14.0}],
        },
    )
    assert res.comparison_status == "COMPARED"
    assert res.months_between == 5.0
    assert res.carried_forward_unchanged == ["No tumor in vein."]
    d = res.measurement_deltas[0]
    assert d.status == "INCREASED"
    assert d.delta_mm == 8.0
    assert d.percent_change == 57.1
    assert ">= 50%" in d.note


def test_laterality_never_conflated_in_prior_diff():
    res = compare_with_prior(
        current_body_part="CHEST",
        current_date="2026-12-01",
        current_findings=["Left lower lobe nodule 8.0 mm."],
        current_measurements=[{"label": "Left lower lobe nodule", "laterality": "left", "diameter_mm": 8.0}],
        prior_study={
            "id": "PRIOR-2",
            "bodyPart": "CHEST",
            "studyDate": "2026-06-01",
            "findings": ["Right lower lobe nodule 6.0 mm."],
            "measurements": [{"label": "Right lower lobe nodule", "laterality": "right", "diameter_mm": 6.0}],
        },
    )
    statuses = {d.laterality: d.status for d in res.measurement_deltas}
    assert statuses["left"] == "NEW"
    assert statuses["right"] == "RESOLVED"


def test_anatomy_mismatch_skips_comparison():
    res = compare_with_prior(
        current_body_part="BRAIN",
        current_date="2026-12-01",
        current_findings=["Right temporal mass."],
        prior_study={"id": "PRIOR-CHEST", "bodyPart": "CHEST", "studyDate": "2026-06-01"},
    )
    assert res.comparison_status == "ANATOMY_MISMATCH"
