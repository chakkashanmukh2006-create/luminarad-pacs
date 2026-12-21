"""Deterministic, rule-backed clinical guideline evaluators.

Every threshold and recommendation mirrors the verified Phase 2 knowledge base
documents exactly. No probabilities or unverified cutoffs are invented.
All outputs carry provenance metadata and a clinician-verification notice.
"""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional


@dataclass
class GuidelineEvaluation:
    """Structured output of a deterministic medical guideline rule."""

    guideline_id: str
    title: str
    version: str
    source_name: str
    source_url: str
    category: str
    recommendation: str
    rationale: str
    priority: str = "ROUTINE"  # URGENT | HIGH | ROUTINE
    follow_up_months: Optional[int] = None
    disclaimer: str = "Educational guideline rule summary — requires clinician verification."
    matched_inputs: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def evaluate_fleischner_2017(
    *,
    diameter_mm: float,
    nodule_type: str = "solid",  # solid | ground_glass | part_solid
    solid_component_mm: Optional[float] = None,
    risk_level: str = "high",  # low | high
    multiple: bool = False,
) -> GuidelineEvaluation:
    """Fleischner Society 2017 incidental pulmonary nodule rules (adults >=35 yrs)."""
    ntype = nodule_type.lower().strip()
    risk = "high" if risk_level.lower().strip() == "high" else "low"

    if ntype == "solid":
        if not multiple:
            if diameter_mm < 6.0:
                cat = "< 6 mm single solid"
                rec = (
                    "Optional CT at 12 months."
                    if risk == "high"
                    else "No routine follow-up."
                )
                months = 12 if risk == "high" else None
                prio = "ROUTINE"
            elif diameter_mm <= 8.0:
                cat = "6–8 mm single solid"
                rec = (
                    "CT at 6–12 months, then CT at 18–24 months."
                    if risk == "high"
                    else "CT at 6–12 months, then consider CT at 18–24 months."
                )
                months = 6
                prio = "HIGH"
            else:
                cat = "> 8 mm single solid"
                rec = "Consider CT at 3 months, PET/CT, or tissue sampling."
                months = 3
                prio = "HIGH"
        else:
            if diameter_mm < 6.0:
                cat = "< 6 mm multiple solid"
                rec = (
                    "Optional CT at 12 months."
                    if risk == "high"
                    else "No routine follow-up."
                )
                months = 12 if risk == "high" else None
                prio = "ROUTINE"
            else:
                cat = ">= 6 mm multiple solid"
                rec = "CT at 3–6 months, then consider CT at 18–24 months (guided by most suspicious nodule)."
                months = 3
                prio = "HIGH"
    elif ntype in ("ground_glass", "ggn", "non_solid"):
        if multiple:
            if diameter_mm < 6.0:
                cat = "< 6 mm multiple subsolid"
                rec = "CT at 3–6 months; if stable, consider CT at 2 and 4 years."
                months = 3
                prio = "ROUTINE"
            else:
                cat = ">= 6 mm multiple subsolid"
                rec = "CT at 3–6 months; subsequent management guided by most suspicious nodule."
                months = 3
                prio = "HIGH"
        elif diameter_mm < 6.0:
            cat = "< 6 mm single pure ground-glass"
            rec = "No routine follow-up."
            months = None
            prio = "ROUTINE"
        else:
            cat = ">= 6 mm single pure ground-glass"
            rec = "CT at 6–12 months to confirm persistence, then CT every 2 years until 5 years."
            months = 6
            prio = "HIGH"
    elif ntype == "part_solid":
        if multiple:
            cat = "multiple subsolid (part-solid)"
            rec = "CT at 3–6 months; subsequent management guided by most suspicious nodule."
            months = 3
            prio = "HIGH"
        elif diameter_mm < 6.0:
            cat = "< 6 mm single part-solid"
            rec = "No routine follow-up."
            months = None
            prio = "ROUTINE"
        elif solid_component_mm is not None and solid_component_mm >= 6.0:
            cat = ">= 6 mm part-solid (solid component >= 6 mm)"
            rec = "Highly suspicious; consider short-interval CT at 3–6 months, PET/CT, biopsy, or surgical evaluation per clinical risk."
            months = 3
            prio = "HIGH"
        else:
            cat = ">= 6 mm single part-solid"
            rec = "CT at 3–6 months to confirm persistence; if unchanged and solid component remains < 6 mm, annual CT for 5 years."
            months = 3
            prio = "HIGH"
    else:
        raise ValueError(f"Unsupported nodule_type '{nodule_type}'.")

    return GuidelineEvaluation(
        guideline_id="fleischner_2017",
        title="Fleischner Society Incidental Pulmonary Nodule Guidelines",
        version="2017",
        source_name="MacMahon H et al., Radiology 2017; 284(1):228-243",
        source_url="https://doi.org/10.1148/radiol.2017161659",
        category=cat,
        recommendation=rec,
        rationale=(
            f"Matched {cat} rule ({diameter_mm:.1f} mm, risk={risk}, multiple={multiple}). "
            "Applies only to incidental nodules in adults >=35 yrs without known malignancy or screening protocol."
        ),
        priority=prio,
        follow_up_months=months,
        matched_inputs={
            "diameter_mm": diameter_mm,
            "nodule_type": ntype,
            "solid_component_mm": solid_component_mm,
            "risk_level": risk,
            "multiple": multiple,
        },
    )


def evaluate_lung_rads_v2022(
    *,
    diameter_mm: Optional[float] = None,
    nodule_type: str = "solid",
    solid_component_mm: Optional[float] = None,
    is_new: bool = False,
    suspicious_features: bool = False,
    definitively_benign: bool = False,
) -> GuidelineEvaluation:
    """ACR Lung-RADS v2022 categories for LDCT lung cancer screening."""
    ntype = nodule_type.lower().strip()
    if diameter_mm is None or diameter_mm == 0.0 or definitively_benign:
        cat, rec, months, prio = (
            "Lung-RADS 1 (Negative)",
            "Continue annual screening with LDCT in 12 months.",
            12,
            "ROUTINE",
        )
    elif ntype in ("ground_glass", "non_solid", "ggn"):
        if diameter_mm >= 30.0:
            cat, rec, months, prio = (
                "Lung-RADS 3 (Probably Benign)",
                "6-month follow-up LDCT.",
                6,
                "ROUTINE",
            )
        else:
            cat, rec, months, prio = (
                "Lung-RADS 2 (Benign Appearance/Behavior)",
                "Continue annual screening with LDCT in 12 months.",
                12,
                "ROUTINE",
            )
    elif ntype == "part_solid" and solid_component_mm is not None:
        if solid_component_mm >= 8.0:
            cat, rec, months, prio = (
                "Lung-RADS 4B (Very Suspicious)",
                "Diagnostic chest CT (with/without contrast), PET/CT, and/or tissue sampling.",
                1,
                "URGENT",
            )
        elif solid_component_mm >= 6.0:
            cat, rec, months, prio = (
                "Lung-RADS 4A (Suspicious)",
                "3-month follow-up LDCT; PET/CT may be used when solid component >= 8 mm.",
                3,
                "HIGH",
            )
        elif diameter_mm >= 6.0:
            cat, rec, months, prio = (
                "Lung-RADS 3 (Probably Benign)",
                "6-month follow-up LDCT.",
                6,
                "ROUTINE",
            )
        else:
            cat, rec, months, prio = (
                "Lung-RADS 2 (Benign Appearance/Behavior)",
                "Continue annual screening with LDCT in 12 months.",
                12,
                "ROUTINE",
            )
    else:
        # Solid nodule (baseline vs new)
        if (is_new and diameter_mm >= 8.0) or diameter_mm >= 15.0:
            cat, rec, months, prio = (
                "Lung-RADS 4B (Very Suspicious)",
                "Diagnostic chest CT (with/without contrast), PET/CT, and/or tissue sampling.",
                1,
                "URGENT",
            )
        elif (is_new and diameter_mm >= 6.0) or (not is_new and diameter_mm >= 8.0):
            cat, rec, months, prio = (
                "Lung-RADS 4A (Suspicious)",
                "3-month follow-up LDCT; PET/CT may be considered for solid component >= 8 mm.",
                3,
                "HIGH",
            )
        elif (is_new and diameter_mm >= 4.0) or (not is_new and diameter_mm >= 6.0):
            cat, rec, months, prio = (
                "Lung-RADS 3 (Probably Benign)",
                "6-month follow-up LDCT.",
                6,
                "ROUTINE",
            )
        else:
            cat, rec, months, prio = (
                "Lung-RADS 2 (Benign Appearance/Behavior)",
                "Continue annual screening with LDCT in 12 months.",
                12,
                "ROUTINE",
            )

    if suspicious_features and any(k in cat for k in ("3", "4A", "4B")):
        cat = "Lung-RADS 4X (Very Suspicious + Additional Features)"
        rec = "Diagnostic chest CT, PET/CT, tissue sampling, and/or multidisciplinary specialist evaluation."
        months = 1
        prio = "URGENT"

    return GuidelineEvaluation(
        guideline_id="lung_rads_v2022",
        title="ACR Lung-RADS Assessment Categories",
        version="v2022",
        source_name="American College of Radiology (ACR) Lung-RADS v2022",
        source_url="https://www.acr.org/Clinical-Resources/Reporting-and-Data-Systems/Lung-Rads",
        category=cat,
        recommendation=rec,
        rationale=f"Derived from size={diameter_mm} mm, type={ntype}, is_new={is_new}, suspicious_features={suspicious_features}.",
        priority=prio,
        follow_up_months=months,
        matched_inputs={
            "diameter_mm": diameter_mm,
            "nodule_type": ntype,
            "solid_component_mm": solid_component_mm,
            "is_new": is_new,
            "suspicious_features": suspicious_features,
        },
    )


def evaluate_knee_kl_grade(grade: int) -> GuidelineEvaluation:
    """Kellgren-Lawrence radiographic grading summary (grades 0-4)."""
    table = {
        0: ("KL Grade 0 (None)", "No radiographic features of osteoarthritis.", "ROUTINE"),
        1: ("KL Grade 1 (Doubtful)", "Doubtful joint space narrowing and possible minute osteophytes; correlate clinically.", "ROUTINE"),
        2: ("KL Grade 2 (Mild)", "Definite osteophytes and possible joint space narrowing; correlate with symptoms.", "ROUTINE"),
        3: ("KL Grade 3 (Moderate)", "Moderate/multiple osteophytes, definite joint space narrowing, some sclerosis, possible deformity; clinical correlation advised.", "HIGH"),
        4: ("KL Grade 4 (Severe)", "Large osteophytes, marked joint space narrowing, severe sclerosis, definite bone contour deformity; orthopedic correlation as clinically indicated.", "HIGH"),
    }
    if grade not in table:
        raise ValueError(f"Kellgren-Lawrence grade must be 0–4, got {grade}.")
    cat, rec, prio = table[grade]
    return GuidelineEvaluation(
        guideline_id="knee_kl_grading",
        title="Kellgren-Lawrence Knee Osteoarthritis Classification",
        version="1957 (1963 Atlas)",
        source_name="Kellgren JH & Lawrence JS, Ann Rheum Dis 1957; 16(4):494-502",
        source_url="https://pubmed.ncbi.nlm.nih.gov/13498604/",
        category=cat,
        recommendation=rec,
        rationale=f"Exact radiographic grade descriptor for KL Grade {grade}; does not prescribe surgery independently.",
        priority=prio,
        matched_inputs={"kl_grade": grade},
    )


def evaluate_spine_disc_nomenclature(findings_text: str) -> Optional[GuidelineEvaluation]:
    """Check Lumbar Disc Nomenclature v2.0 descriptors and preferred terminology."""
    low = findings_text.lower()
    if not any(k in low for k in ("disc", "herniat", "protrus", "extrus", "sequestr", "bulge", "annular")):
        return None

    notes: List[str] = []
    if "annular tear" in low:
        notes.append("Terminology note: v2.0 prefers 'annular fissure' instead of 'annular tear'.")
    if "sequestr" in low:
        cat = "Disc Sequestration (free fragment)"
    elif "extrus" in low:
        cat = "Disc Extrusion"
    elif "protrus" in low:
        cat = "Disc Protrusion"
    elif "bulge" in low:
        cat = "Disc Bulge (>25% circumference; not a herniation)"
    else:
        cat = "Lumbar Disc Morphology Assessment"

    urgent = any(k in low for k in ("cauda equina", "severe canal stenosis", "cord compression"))
    rec = (
        "Prompt clinical correlation and direct communication recommended if red-flag neural compression is present."
        if urgent
        else "Document anatomic zone, laterality, and nerve root/thecal sac relationship; correlate clinically."
    )
    if notes:
        rec = f"{rec} {' '.join(notes)}"

    return GuidelineEvaluation(
        guideline_id="spine_disc_nomenclature_v2",
        title="Lumbar Disc Nomenclature Version 2.0",
        version="2.0 (2014)",
        source_name="Fardon DF et al., The Spine Journal 2014; 14(11):2525-2545",
        source_url="https://doi.org/10.1016/j.spinee.2014.04.022",
        category=cat,
        recommendation=rec,
        rationale="Descriptors characterize morphology only and do not establish symptom causation.",
        priority="URGENT" if urgent else "ROUTINE",
        matched_inputs={"detected_category": cat, "terminology_notes": notes},
    )


def evaluate_brain_mass_effect(findings_text: str) -> Optional[GuidelineEvaluation]:
    """Check intracranial mass effect / midline shift and RANO 2.0 context."""
    low = findings_text.lower()
    neg_pattern = re.compile(
        r"\b(?:no|without|no evidence of|negative for|absent)\b(?:\s+[\w-]+){0,5}\s*$"
    )

    def _has_affirmed(terms: tuple[str, ...]) -> bool:
        for term in terms:
            for match in re.finditer(r"\b" + re.escape(term) + r"\b", low):
                prefix = low[max(0, match.start() - 60):match.start()]
                if not neg_pattern.search(prefix):
                    return True
        return False

    has_shift = _has_affirmed(("midline shift",))
    has_herniation = _has_affirmed(("herniation", "uncal", "subfalcine", "tonsillar descent"))
    has_glioma = _has_affirmed(("glioblastoma", "glioma", "enhancing mass", "gbm"))

    if not (has_shift or has_herniation or has_glioma):
        return None

    urgent = has_shift or has_herniation
    if urgent:
        cat = "Intracranial Mass Effect Alert"
        rec = "Follow institutional critical-results communication protocol and compare with prior neuroimaging."
    else:
        cat = "RANO 2.0 Glioma Assessment Context"
        rec = "For newly diagnosed glioblastoma, use post-radiotherapy MRI as baseline and confirm apparent progression within 12 weeks post-RT."

    return GuidelineEvaluation(
        guideline_id="brain_mri_rano_2",
        title="RANO 2.0 Glioma Assessment & Mass Effect Checklist",
        version="RANO 2.0 (2023)",
        source_name="Wen PY et al., Journal of Clinical Oncology 2023; 41(33):5187-5199",
        source_url="https://doi.org/10.1200/JCO.23.01059",
        category=cat,
        recommendation=rec,
        rationale="Educational mass-effect alert and RANO 2.0 reference context (not an autonomous triage rule).",
        priority="URGENT" if urgent else "HIGH",
        matched_inputs={"mass_effect_or_shift": has_shift, "herniation_mention": has_herniation},
    )


def evaluate_ti_rads_2017(*, total_points: int, size_cm: float) -> GuidelineEvaluation:
    """ACR TI-RADS 2017 thyroid nodule risk tier and FNA/follow-up thresholds."""
    if total_points <= 1:
        cat, rec, prio = "TR1 (Benign, ~0.3% risk)", "No FNA; no routine ultrasound follow-up.", "ROUTINE"
    elif total_points == 2:
        cat, rec, prio = "TR2 (Not Suspicious, ~1.5% risk)", "No FNA; no routine ultrasound follow-up.", "ROUTINE"
    elif total_points == 3:
        cat = "TR3 (Mildly Suspicious, ~4.8% risk)"
        if size_cm >= 2.5:
            rec, prio = "Meets FNA threshold (>= 2.5 cm).", "HIGH"
        elif size_cm >= 1.5:
            rec, prio = "Meets ultrasound follow-up threshold (>= 1.5 cm).", "ROUTINE"
        else:
            rec, prio = "Below follow-up threshold (< 1.5 cm); no routine follow-up.", "ROUTINE"
    elif total_points <= 6:
        cat = "TR4 (Moderately Suspicious, ~9.1% risk)"
        if size_cm >= 1.5:
            rec, prio = "Meets FNA threshold (>= 1.5 cm).", "HIGH"
        elif size_cm >= 1.0:
            rec, prio = "Meets ultrasound follow-up threshold (>= 1.0 cm).", "ROUTINE"
        else:
            rec, prio = "Below follow-up threshold (< 1.0 cm); no routine follow-up.", "ROUTINE"
    else:
        cat = "TR5 (Highly Suspicious, ~35% risk)"
        if size_cm >= 1.0:
            rec, prio = "Meets FNA threshold (>= 1.0 cm).", "HIGH"
        elif size_cm >= 0.5:
            rec, prio = "Meets ultrasound follow-up threshold (>= 0.5 cm).", "HIGH"
        else:
            rec, prio = "Below follow-up threshold (< 0.5 cm); no routine follow-up.", "ROUTINE"

    return GuidelineEvaluation(
        guideline_id="acr_ti_rads_2017",
        title="ACR TI-RADS Thyroid Nodule Risk Stratification",
        version="2017",
        source_name="Tessler FN et al., JACR 2017; 14(5):587-595",
        source_url="https://www.acr.org/Clinical-Resources/Reporting-and-Data-Systems/TI-RADS",
        category=cat,
        recommendation=rec,
        rationale=f"Total points={total_points}, max diameter={size_cm:.1f} cm (ultrasound criteria only).",
        priority=prio,
        matched_inputs={"total_points": total_points, "size_cm": size_cm},
    )


def evaluate_li_rads_v2018(
    *,
    size_mm: float,
    nonrim_aphe: bool,
    nonperipheral_washout: bool = False,
    enhancing_capsule: bool = False,
    threshold_growth: bool = False,
    lr_m_features: bool = False,
    tumor_in_vein: bool = False,
) -> GuidelineEvaluation:
    """ACR LI-RADS v2018 core categories for at-risk HCC CT/MRI observations."""
    extra_count = sum([nonperipheral_washout, enhancing_capsule, threshold_growth])

    if tumor_in_vein:
        cat, rec, prio = "LR-TIV (Tumor in Vein)", "Definite enhancing soft tissue in vein; multidisciplinary oncology evaluation.", "URGENT"
    elif lr_m_features:
        cat, rec, prio = "LR-M (Malignant, Not Specific for HCC)", "Multidisciplinary evaluation; biopsy often required to confirm etiology.", "HIGH"
    elif nonrim_aphe and 10.0 <= size_mm < 20.0 and (nonperipheral_washout or threshold_growth):
        cat, rec, prio = "LR-5 (Definitely HCC)", "Non-invasive HCC diagnosis criteria met in at-risk patient; multidisciplinary care.", "URGENT"
    elif nonrim_aphe and size_mm >= 20.0 and extra_count >= 1:
        cat, rec, prio = "LR-5 (Definitely HCC)", "Non-invasive HCC diagnosis criteria met in at-risk patient; multidisciplinary care.", "URGENT"
    elif nonrim_aphe and (
        (size_mm < 10.0 and extra_count >= 1)
        or (10.0 <= size_mm < 20.0 and enhancing_capsule and not nonperipheral_washout and not threshold_growth)
        or size_mm >= 20.0
    ):
        cat, rec, prio = "LR-4 (Probably HCC)", "Multidisciplinary discussion for short-interval imaging, biopsy, or treatment per clinical context.", "HIGH"
    else:
        cat, rec, prio = "LR-3 (Intermediate Probability of HCC)", "Consult complete ACR LI-RADS v2018 table and repeat multiphase imaging per protocol.", "ROUTINE"

    return GuidelineEvaluation(
        guideline_id="acr_li_rads_v2018",
        title="ACR LI-RADS CT/MRI Core Categories",
        version="v2018",
        source_name="American College of Radiology (ACR) LI-RADS CT/MRI Core v2018",
        source_url="https://www.acr.org/Clinical-Resources/Reporting-and-Data-Systems/LI-RADS",
        category=cat,
        recommendation=rec,
        rationale=(
            f"Size={size_mm:.1f} mm, nonrim_APHE={nonrim_aphe}, washout={nonperipheral_washout}, "
            f"capsule={enhancing_capsule}, threshold_growth={threshold_growth}. "
            "Applies only to at-risk patients (cirrhosis, chronic HBV, or prior/current HCC)."
        ),
        priority=prio,
        matched_inputs={
            "size_mm": size_mm,
            "nonrim_aphe": nonrim_aphe,
            "nonperipheral_washout": nonperipheral_washout,
            "enhancing_capsule": enhancing_capsule,
            "threshold_growth": threshold_growth,
            "lr_m_features": lr_m_features,
            "tumor_in_vein": tumor_in_vein,
        },
    )


def evaluate_applicable_guidelines(
    *,
    body_part: str,
    modality: str,
    findings_text: str,
    measurements: Optional[List[Dict[str, Any]]] = None,
    clinical_context: Optional[Dict[str, Any]] = None,
) -> List[GuidelineEvaluation]:
    """Dispatch deterministic guideline evaluators strictly matching body_part & modality."""
    bp = body_part.upper().strip()
    mod = modality.upper().strip()
    low = findings_text.lower()
    ctx = clinical_context or {}
    evals: List[GuidelineEvaluation] = []

    if bp in ("CHEST", "LUNG") and mod in ("CT", "DX", "CR"):
        if "nodule" in low or any("nodule" in str(m.get("label", "")).lower() for m in (measurements or [])):
            # Extract diameter strictly from measurements or findings text
            diam: Optional[float] = None
            for m in measurements or []:
                if "nodule" in str(m.get("label", "")).lower() and m.get("diameter_mm"):
                    diam = float(m["diameter_mm"])
                    break
            if diam is None:
                match = re.search(r"(\d+(?:\.\d+)?)\s*mm", low)
                if match:
                    diam = float(match.group(1))
            if diam is not None:
                ntype = "part_solid" if "part-solid" in low or "part solid" in low else (
                    "ground_glass" if "ground-glass" in low or "ground glass" in low or "ggn" in low else "solid"
                )
                is_screening = bool(ctx.get("is_lung_screening") or "ldct screening" in low or "lung cancer screening" in low)
                if is_screening and mod == "CT":
                    evals.append(
                        evaluate_lung_rads_v2022(
                            diameter_mm=diam,
                            nodule_type=ntype,
                            suspicious_features=("spiculat" in low or "lymphadenopathy" in low),
                        )
                    )
                else:
                    evals.append(
                        evaluate_fleischner_2017(
                            diameter_mm=diam,
                            nodule_type=ntype,
                            risk_level=str(ctx.get("risk_level", "high")),
                            multiple=("multiple" in low),
                        )
                    )

    elif bp in ("KNEE", "LEG") and mod in ("DX", "CR"):
        kl_match = re.search(r"(?:kellgren[- ]lawrence|\bkl\b)\s*(?:grade)?\s*([0-4])", low)
        if kl_match:
            evals.append(evaluate_knee_kl_grade(int(kl_match.group(1))))

    elif bp == "SPINE" and mod in ("MR", "CT"):
        res = evaluate_spine_disc_nomenclature(findings_text)
        if res:
            evals.append(res)

    elif bp == "BRAIN" and mod in ("MR", "CT"):
        res = evaluate_brain_mass_effect(findings_text)
        if res:
            evals.append(res)

    elif bp in ("LIVER", "ABDOMEN") and mod in ("MR", "CT"):
        has_li_rads_signal = any(
            k in low
            for k in (
                "li-rads",
                "lirads",
                "nonrim aphe",
                "arterial phase hyperenhancement",
                "nonperipheral washout",
                "enhancing capsule",
                "tumor in vein",
            )
        )
        if has_li_rads_signal:
            size_mm: Optional[float] = None
            for m in measurements or []:
                label_low = str(m.get("label", "")).lower()
                if any(k in label_low for k in ("liver", "hepatic", "lesion", "observation")) and m.get("diameter_mm"):
                    size_mm = float(m["diameter_mm"])
                    break
            if size_mm is None:
                mm_match = re.search(r"(\d+(?:\.\d+)?)\s*mm", low)
                cm_match = re.search(r"(\d+(?:\.\d+)?)\s*cm", low)
                if mm_match:
                    size_mm = float(mm_match.group(1))
                elif cm_match:
                    size_mm = float(cm_match.group(1)) * 10.0
            if size_mm is not None:
                neg_window = r"(?:no|without|negative for|absent)\s+(?:\w+\s+){0,3}"
                has_aphe = bool(
                    re.search(r"\b(?:nonrim aphe|arterial phase hyperenhancement)\b", low)
                    and not re.search(neg_window + r"(?:nonrim aphe|arterial phase hyperenhancement)", low)
                )
                has_washout = bool(
                    "washout" in low and not re.search(neg_window + r"(?:nonperipheral\s+)?washout", low)
                )
                has_capsule = bool(
                    "capsule" in low and not re.search(neg_window + r"(?:enhancing\s+)?capsule", low)
                )
                has_growth = bool(
                    "threshold growth" in low and not re.search(neg_window + r"threshold growth", low)
                )
                has_tiv = bool(
                    "tumor in vein" in low and not re.search(neg_window + r"tumor in vein", low)
                )
                evals.append(
                    evaluate_li_rads_v2018(
                        size_mm=size_mm,
                        nonrim_aphe=has_aphe,
                        nonperipheral_washout=has_washout,
                        enhancing_capsule=has_capsule,
                        threshold_growth=has_growth,
                        tumor_in_vein=has_tiv,
                    )
                )

    elif bp == "THYROID" and mod in ("US", "ULTRASOUND"):
        # Require EXPLICIT numeric ACR TI-RADS point total AND explicit nodule size;
        # never invent point totals from incomplete free-text descriptors.
        total_points: Optional[int] = None
        if ctx.get("ti_rads_points") is not None:
            try:
                pts_val = int(ctx["ti_rads_points"])
                if 0 <= pts_val <= 20:
                    total_points = pts_val
            except (TypeError, ValueError):
                total_points = None
        if total_points is None and ("ti-rads" in low or "tirads" in low or "thyroid nodule" in low):
            pts_match = re.search(r"\b(\d{1,2})\s*(?:ti-?rads\s+)?(?:points?|pts?)\b", low)
            if pts_match:
                pts_val = int(pts_match.group(1))
                if 0 <= pts_val <= 20:
                    total_points = pts_val

        size_cm: Optional[float] = None
        for m in measurements or []:
            label_low = str(m.get("label", "")).lower()
            if any(k in label_low for k in ("thyroid", "nodule", "lesion")) and m.get("diameter_mm"):
                size_cm = float(m["diameter_mm"]) / 10.0
                break
        if size_cm is None:
            cm_match = re.search(r"(\d+(?:\.\d+)?)\s*cm", low)
            mm_match = re.search(r"(\d+(?:\.\d+)?)\s*mm", low)
            if cm_match:
                size_cm = float(cm_match.group(1))
            elif mm_match:
                size_cm = float(mm_match.group(1)) / 10.0

        if total_points is not None and size_cm is not None and size_cm > 0:
            evals.append(evaluate_ti_rads_2017(total_points=total_points, size_cm=size_cm))

    return evals
