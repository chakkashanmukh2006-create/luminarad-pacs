"""Layer 4: Clinical Discrepancy & Error-Catching Auditor (Rad AI-style).

Deterministically detects:
1. Laterality drift (left <-> right flips for matching findings).
2. Negation loss (e.g., 'no pneumothorax' in Findings affirmed in Impression).
3. Certainty escalation (e.g., 'possible' / 'suspicious' upgraded to 'definite').
4. Measurement mismatch (numeric values in Impression not found in supplied evidence).
5. Critical finding omissions (urgent Findings absent from Impression).
"""

from __future__ import annotations

import re
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

TRACKED_CONDITIONS = [
    "pneumothorax",
    "pleural effusion",
    "effusion",
    "consolidation",
    "nodule",
    "mass",
    "fracture",
    "midline shift",
    "herniation",
    "hemorrhage",
    "infarct",
    "cardiomegaly",
    "obstruction",
    "perforation",
    "cauda equina",
    "osteophyte",
    "sclerosis",
    "ulcer",
    "metastasis",
    "disc extrusion",
    "disc protrusion",
    "stenosis",
]

CRITICAL_OMISSION_TERMS = [
    "midline shift",
    "pneumothorax",
    "cauda equina",
    "herniation",
    "acute fracture",
    "displaced fracture",
    "hemorrhage",
    "perforation",
    "tumor in vein",
    "acute infarct",
    "pulmonary embolism",
    "malignancy",
]

NEGATION_REGEX = re.compile(
    r"\b(?:no|no evidence of|without|negative for|absent|ruled out|free of|denies)\b(?:\s+\w+){0,4}\s*$"
)
UNCERTAIN_WORDS = ("possible", "possibly", "probable", "probably", "suspicious for", "cannot exclude", "likely", "questionable", "suggestive of", "may represent")
DEFINITE_WORDS = ("definitely", "definitive", "confirmed", "diagnostic of", "proven", "certainly")


def _extract_measurements(text: str) -> List[Tuple[float, str]]:
    """Extract numeric measurements paired with normalized units."""
    found: List[Tuple[float, str]] = []
    for match in re.finditer(r"(\d+(?:\.\d+)?)\s*(mm|cm|hu|degrees|deg|%)\b", text.lower()):
        val = float(match.group(1))
        unit = match.group(2)
        if unit == "deg":
            unit = "degrees"
        found.append((val, unit))
    return found


def _condition_clause_polarity(text: str, condition: str) -> List[Dict[str, Optional[str]]]:
    """Find every occurrence of `condition` with its local negation, laterality, and certainty."""
    occurrences: List[Dict[str, Optional[str]]] = []
    low = text.lower()
    for match in re.finditer(r"\b" + re.escape(condition) + r"\b", low):
        start = match.start()
        prefix = low[max(0, start - 55):start]
        sentence_start = max(low.rfind(".", 0, start), low.rfind("\n", 0, start), 0)
        sentence_end_dot = low.find(".", match.end())
        sentence_end_nl = low.find("\n", match.end())
        ends = [e for e in (sentence_end_dot, sentence_end_nl) if e != -1]
        sentence_end = min(ends) if ends else len(low)
        sentence = low[sentence_start:sentence_end]

        negated = bool(NEGATION_REGEX.search(prefix))
        # Also detect "X is absent" / "negative for X"
        has_left = bool(re.search(r"\bleft\b", sentence))
        has_right = bool(re.search(r"\bright\b", sentence))
        has_bilat = bool(re.search(r"\bbilateral(?:ly)?\b", sentence))

        lat: Optional[str] = None
        if has_bilat:
            lat = "bilateral"
        elif has_left and not has_right:
            lat = "left"
        elif has_right and not has_left:
            lat = "right"

        uncertain = any(w in sentence for w in UNCERTAIN_WORDS)
        definite = any(w in sentence for w in DEFINITE_WORDS)
        occurrences.append({
            "negated": "true" if negated else "false",
            "laterality": lat,
            "uncertain": "true" if uncertain else "false",
            "definite": "true" if definite else "false",
            "sentence": sentence.strip(),
        })
    return occurrences


def check_discrepancies(
    *,
    findings_text: str,
    impression_text: str,
    measurements: Optional[Sequence[Dict[str, Any]]] = None,
    prior_summary_lines: Optional[Sequence[str]] = None,
) -> Tuple[str, List[Dict[str, str]]]:
    """Audit Impression against Findings for laterality, negation, certainty, size, and omissions."""
    issues: List[Dict[str, str]] = []
    f_low = (findings_text or "").lower()
    i_low = (impression_text or "").lower()

    # 1. Laterality, Negation & Certainty checks per tracked condition
    for cond in TRACKED_CONDITIONS:
        f_occ = _condition_clause_polarity(f_low, cond)
        i_occ = _condition_clause_polarity(i_low, cond)
        if not f_occ or not i_occ:
            continue

        # Laterality drift
        f_lats = {o["laterality"] for o in f_occ if o["laterality"] in ("left", "right")}
        i_lats = {o["laterality"] for o in i_occ if o["laterality"] in ("left", "right")}
        if len(f_lats) == 1 and len(i_lats) == 1 and f_lats != i_lats:
            issues.append({
                "layer": "discrepancies",
                "severity": "CRITICAL",
                "code": "LATERALITY_DRIFT",
                "message": (
                    f"Laterality mismatch for '{cond}': Findings specify "
                    f"'{next(iter(f_lats))}', but Impression states '{next(iter(i_lats))}'."
                ),
            })

        # Negation loss: Findings explicitly negates condition (and never affirms it),
        # while Impression mentions condition affirmatively (negated == false).
        f_all_neg = all(o["negated"] == "true" for o in f_occ)
        i_any_pos = any(o["negated"] == "false" for o in i_occ)
        if f_all_neg and i_any_pos:
            issues.append({
                "layer": "discrepancies",
                "severity": "CRITICAL",
                "code": "NEGATION_LOSS",
                "message": (
                    f"Negation dropped for '{cond}': Findings explicitly rule it out/negate it, "
                    "but Impression presents it affirmatively."
                ),
            })

        # Certainty escalation: Findings uncertain only, Impression uses definite language
        f_only_uncertain = all(o["uncertain"] == "true" for o in f_occ if o["negated"] == "false") and any(
            o["negated"] == "false" for o in f_occ
        )
        i_definite = any(o["definite"] == "true" and o["negated"] == "false" for o in i_occ)
        if f_only_uncertain and i_definite:
            issues.append({
                "layer": "discrepancies",
                "severity": "CRITICAL",
                "code": "CERTAINTY_ESCALATION",
                "message": (
                    f"Certainty escalated for '{cond}': Findings use hedged/uncertain phrasing, "
                    "but Impression uses definitive wording."
                ),
            })

    # 2. Measurement consistency check
    evidence_meas_pool = _extract_measurements(findings_text)
    for m in measurements or []:
        if m.get("diameter_mm") is not None:
            evidence_meas_pool.append((float(m["diameter_mm"]), "mm"))
        if m.get("density_hu") is not None:
            evidence_meas_pool.append((float(m["density_hu"]), "hu"))
    for p_line in prior_summary_lines or []:
        evidence_meas_pool.extend(_extract_measurements(p_line))

    # Strip header/guideline lines before scanning Impression measurements
    imp_body_lines = [
        ln for ln in impression_text.splitlines()
        if not ln.strip().lower().startswith("guideline reference:")
        and not ln.strip().lower().startswith("recommendation (")
        and "fleischner" not in ln.lower()
        and "lung-rads" not in ln.lower()
        and "kl grade" not in ln.lower()
    ]
    imp_meas = _extract_measurements("\n".join(imp_body_lines))

    for val, unit in imp_meas:
        # Ignore benign common interval durations in months/years (already not in unit list).
        matched = any(u == unit and abs(v - val) <= 0.15 for v, u in evidence_meas_pool)
        if not matched:
            issues.append({
                "layer": "discrepancies",
                "severity": "CRITICAL",
                "code": "MEASUREMENT_MISMATCH",
                "message": (
                    f"Measurement '{val:g} {unit}' in Impression does not match any supplied "
                    "Findings, verified measurement, or prior-comparison value."
                ),
            })

    # 3. Critical finding omission check
    for term in CRITICAL_OMISSION_TERMS:
        f_occ = _condition_clause_polarity(f_low, term)
        if not f_occ:
            continue
        f_pos = any(o["negated"] == "false" for o in f_occ)
        if f_pos and term not in i_low:
            issues.append({
                "layer": "discrepancies",
                "severity": "CRITICAL",
                "code": "CRITICAL_OMISSION",
                "message": (
                    f"Critical finding '{term}' is affirmed in Findings but omitted from the Impression."
                ),
            })

    if any(i["severity"] == "CRITICAL" for i in issues):
        return "BLOCK", issues
    if issues:
        return "WARN", issues
    return "PASS", issues
