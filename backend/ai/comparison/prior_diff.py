"""Deterministic prior-study comparison engine ('Omni Unchanged' concept).

Strictly matches measurements by normalized label AND laterality so left/right
lesions are never conflated. Never invents missing prior measurements.
"""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass, field
from datetime import datetime
from typing import Any, Dict, List, Optional


@dataclass
class MeasurementDelta:
    """Computed interval change between verified current and prior measurements."""

    label: str
    laterality: Optional[str]
    current_mm: Optional[float]
    prior_mm: Optional[float]
    delta_mm: Optional[float]
    percent_change: Optional[float]
    months_between: Optional[float]
    status: str  # UNCHANGED | INCREASED | DECREASED | NEW | RESOLVED | UNCOMPARABLE
    note: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class FindingDiffItem:
    """Finding-level carry-forward or interval change classification."""

    text: str
    status: str  # UNCHANGED | NEW | RESOLVED


@dataclass
class PriorComparisonResult:
    """Complete structured diff between current study and optional prior study."""

    comparison_status: str  # COMPARED | NO_PRIOR_AVAILABLE | ANATOMY_MISMATCH
    prior_study_id: Optional[str] = None
    prior_study_date: Optional[str] = None
    current_study_date: Optional[str] = None
    months_between: Optional[float] = None
    measurement_deltas: List[MeasurementDelta] = field(default_factory=list)
    carried_forward_unchanged: List[str] = field(default_factory=list)
    new_findings: List[str] = field(default_factory=list)
    resolved_findings: List[str] = field(default_factory=list)
    summary_statements: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            **asdict(self),
            "measurement_deltas": [m.to_dict() for m in self.measurement_deltas],
        }


def _normalize_text(text: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9\s]", " ", text.lower())).strip()


def _extract_laterality(label: str) -> Optional[str]:
    low = label.lower()
    if "bilateral" in low:
        return "bilateral"
    has_left = bool(re.search(r"\b(left|l\.)\b", low))
    has_right = bool(re.search(r"\b(right|r\.)\b", low))
    if has_left and not has_right:
        return "left"
    if has_right and not has_left:
        return "right"
    return None


def _match_key(item: Dict[str, Any]) -> str:
    raw_label = str(item.get("label", ""))
    lat = str(item.get("laterality") or _extract_laterality(raw_label) or "unspecified").lower()
    norm_label = _normalize_text(raw_label)
    # Remove side words after capturing laterality explicitly
    norm_label = re.sub(r"\b(left|right|bilateral)\b", "", norm_label).strip()
    norm_label = re.sub(r"\s+", " ", norm_label)
    return f"{lat}::{norm_label}"


def _months_between(prior_date: Optional[str], current_date: Optional[str]) -> Optional[float]:
    if not prior_date or not current_date:
        return None
    for fmt in ("%Y-%m-%d", "%Y%m%d"):
        try:
            d0 = datetime.strptime(prior_date.strip(), fmt)
            d1 = datetime.strptime(current_date.strip(), fmt)
            days = (d1 - d0).days
            if days < 0:
                return None
            return round(days / 30.4375, 1)
        except ValueError:
            continue
    return None


def compare_with_prior(
    *,
    current_body_part: str,
    current_date: Optional[str],
    current_findings: List[str],
    current_measurements: Optional[List[Dict[str, Any]]] = None,
    prior_study: Optional[Dict[str, Any]] = None,
    stability_tolerance_mm: float = 1.0,
) -> PriorComparisonResult:
    """Compare current study against an optional supplied prior study.

    Never fabricates missing prior values or compares mismatched body parts.
    """
    if not prior_study:
        return PriorComparisonResult(
            comparison_status="NO_PRIOR_AVAILABLE",
            current_study_date=current_date,
            summary_statements=["No prior comparison study available."],
        )

    prior_bp = str(prior_study.get("bodyPart") or prior_study.get("body_part") or "").upper()
    if prior_bp and prior_bp != current_body_part.upper():
        return PriorComparisonResult(
            comparison_status="ANATOMY_MISMATCH",
            prior_study_id=str(prior_study.get("id", "")),
            prior_study_date=prior_study.get("studyDate") or prior_study.get("study_date"),
            current_study_date=current_date,
            summary_statements=[
                f"Prior study ({prior_bp}) does not match active anatomy ({current_body_part.upper()}); comparison skipped."
            ],
        )

    prior_id = str(prior_study.get("id", "")) or None
    prior_date = prior_study.get("studyDate") or prior_study.get("study_date")
    months = _months_between(prior_date, current_date)

    curr_meas = current_measurements or []
    prior_meas = prior_study.get("measurements") or []

    curr_map = {_match_key(m): m for m in curr_meas if m.get("label")}
    prior_map = {_match_key(m): m for m in prior_meas if m.get("label")}

    deltas: List[MeasurementDelta] = []
    summaries: List[str] = []

    for key in sorted(set(curr_map.keys()) | set(prior_map.keys())):
        cm = curr_map.get(key)
        pm = prior_map.get(key)
        if cm and pm:
            c_val = cm.get("diameter_mm")
            p_val = pm.get("diameter_mm")
            lat = cm.get("laterality") or _extract_laterality(str(cm.get("label", "")))
            if c_val is None or p_val is None:
                deltas.append(
                    MeasurementDelta(
                        label=str(cm["label"]),
                        laterality=lat,
                        current_mm=float(c_val) if c_val is not None else None,
                        prior_mm=float(p_val) if p_val is not None else None,
                        delta_mm=None,
                        percent_change=None,
                        months_between=months,
                        status="UNCOMPARABLE",
                        note="Prior or current numerical measurement missing; not estimated.",
                    )
                )
                continue

            c_f = float(c_val)
            p_f = float(p_val)
            delta = round(c_f - p_f, 2)
            pct = round((delta / p_f) * 100.0, 1) if p_f > 0 else None

            if abs(delta) <= stability_tolerance_mm:
                status = "UNCHANGED"
                stmt = f"{cm['label']}: stable ({p_f:.1f} mm prior -> {c_f:.1f} mm current, delta {delta:+.1f} mm)."
            elif delta > 0:
                status = "INCREASED"
                pct_txt = f", {pct:+.1f}%" if pct is not None else ""
                stmt = f"{cm['label']}: increased from {p_f:.1f} mm to {c_f:.1f} mm ({delta:+.1f} mm{pct_txt})."
            else:
                status = "DECREASED"
                pct_txt = f", {pct:+.1f}%" if pct is not None else ""
                stmt = f"{cm['label']}: decreased from {p_f:.1f} mm to {c_f:.1f} mm ({delta:+.1f} mm{pct_txt})."

            note = ""
            if status == "INCREASED" and pct is not None and pct >= 50.0 and months is not None and months <= 6.0:
                note = "Mathematical increase >= 50% within <= 6 months (note: check organ-specific criteria such as LI-RADS threshold growth)."

            deltas.append(
                MeasurementDelta(
                    label=str(cm["label"]),
                    laterality=lat,
                    current_mm=c_f,
                    prior_mm=p_f,
                    delta_mm=delta,
                    percent_change=pct,
                    months_between=months,
                    status=status,
                    note=note,
                )
            )
            summaries.append(stmt)
        elif cm and not pm:
            c_val = cm.get("diameter_mm")
            lat = cm.get("laterality") or _extract_laterality(str(cm.get("label", "")))
            deltas.append(
                MeasurementDelta(
                    label=str(cm["label"]),
                    laterality=lat,
                    current_mm=float(c_val) if c_val is not None else None,
                    prior_mm=None,
                    delta_mm=None,
                    percent_change=None,
                    months_between=months,
                    status="NEW",
                    note="No matching prior measurement supplied; prior value not invented.",
                )
            )
            size_txt = f" ({float(c_val):.1f} mm)" if c_val is not None else ""
            summaries.append(f"{cm['label']}{size_txt}: new (not documented on prior exam).")
        elif pm and not cm:
            p_val = pm.get("diameter_mm")
            lat = pm.get("laterality") or _extract_laterality(str(pm.get("label", "")))
            deltas.append(
                MeasurementDelta(
                    label=str(pm["label"]),
                    laterality=lat,
                    current_mm=None,
                    prior_mm=float(p_val) if p_val is not None else None,
                    delta_mm=None,
                    percent_change=None,
                    months_between=months,
                    status="RESOLVED",
                    note="Present on prior study, not listed on current study.",
                )
            )

    # Finding-level carry-forward ("Omni Unchanged")
    prior_findings_raw = prior_study.get("findings") or []
    prior_norm = {_normalize_text(f): f for f in prior_findings_raw}
    curr_norm = {_normalize_text(f): f for f in current_findings}

    unchanged = [curr_norm[k] for k in curr_norm if k in prior_norm]
    new_f = [curr_norm[k] for k in curr_norm if k not in prior_norm]
    resolved_f = [prior_norm[k] for k in prior_norm if k not in curr_norm]

    if unchanged and not summaries:
        summaries.append(f"{len(unchanged)} prior finding(s) unchanged and carried forward.")

    return PriorComparisonResult(
        comparison_status="COMPARED",
        prior_study_id=prior_id,
        prior_study_date=prior_date,
        current_study_date=current_date,
        months_between=months,
        measurement_deltas=deltas,
        carried_forward_unchanged=unchanged,
        new_findings=new_f,
        resolved_findings=resolved_f,
        summary_statements=summaries,
    )
