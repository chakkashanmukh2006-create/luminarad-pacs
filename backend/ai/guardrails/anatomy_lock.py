"""Layer 2: Anatomy & Modality Lock — validates active study against query AND output.

Uses deterministic anatomical & modality lexicons (NOT vector similarity alone)
to block cross-organ leakage such as lung findings on a Brain MRI or thyroid
ultrasound criteria on a Knee X-ray.
"""

from __future__ import annotations

import re
from typing import Dict, List, Optional, Set, Tuple

# Distinct anatomical families and their high-specificity terms
ANATOMY_LEXICON: Dict[str, List[str]] = {
    "CHEST": [
        "pulmonary nodule", "lung nodule", "lung", "lungs", "lobar", "lobe",
        "pneumothorax", "pleural effusion", "consolidation", "cardiomegaly",
        "mediastinal", "hilar", "bronchial", "fleischner", "lung-rads",
        "ground-glass", "ground glass", "atelectasis", "bronchogenic",
        "interstitial lung", "alveolar", "hilum", "trachea", "chest ct", "cxr",
    ],
    "BRAIN": [
        "glioblastoma", "glioma", "cerebral", "intracranial", "midline shift",
        "septum pellucidum", "basal cistern", "uncal herniation", "subfalcine",
        "ventricle", "ventricular", "parenchymal flair", "brain mri", "rano 2",
        "temporal lobe", "frontal lobe", "parietal lobe", "occipital lobe",
        "cerebellar", "brainstem", "conus", "ischemic stroke",
    ],
    "SPINE": [
        "lumbar disc", "cervical disc", "intervertebral disc", "disc herniation",
        "disc protrusion", "disc extrusion", "sequestration", "annular fissure",
        "annular tear", "thecal sac", "neural foramina", "cauda equina",
        "spondylolisthesis", "spondylosis", "l4-l5", "l5-s1", "l3-l4", "c5-c6",
        "spinal canal stenosis", "lumbar lordosis", "vertebra", "vertebral body",
    ],
    "KNEE": [
        "femorotibial", "medial compartment", "lateral compartment", "patellofemoral",
        "tibial plateau", "femoral condyle", "meniscal", "meniscus", "acl tear",
        "kellgren-lawrence", "kl grade", "knee osteoarthritis", "knee arthroplasty",
        "patella", "subchondral sclerosis", "marginal osteophyte",
    ],
    "HAND": [
        "metacarpal", "boxer's fracture", "boxers fracture", "carpal", "scaphoid",
        "lunate", "triquetrum", "hamate", "phalangeal", "phalanx", "hypothenar",
        "interphalangeal", "mcp joint", "ulnar gutter",
    ],
    "LEG": [
        "femur fracture", "midshaft femur", "distal femur", "tibia", "fibula",
        "tibial shaft", "intramedullary nail", "thigh",
    ],
    "FOOT": [
        "calcaneal spur", "calcaneus", "plantar fascia", "metatarsal", "tarsal",
        "talus", "ankle",
    ],
    "LIVER": [
        "hepatocellular", "hcc", "li-rads", "lirads", "hepatic", "cirrhosis",
        "nonrim aphe", "portal vein", "hepatic vein", "tumor in vein",
        "nonperipheral washout", "lr-5", "lr-4", "lr-m", "lr-tiv",
    ],
    "THYROID": [
        "thyroid", "ti-rads", "tirads", "tr1", "tr2", "tr3", "tr4", "tr5",
        "spongiform", "punctate echogenic foci", "extrathyroidal", "isthmus",
        "fna biopsy",
    ],
    "ABDOMEN": [
        "gastric", "stomach", "barium", "peptic ulcer", "duodenal", "rugal",
        "antrum", "fundus", "prepyloric", "hiatal hernia", "bowel obstruction",
    ],
}

# Allowed overlapping families (e.g., Knee/Leg/Hand/Foot are compatible with SKELETAL;
# LIVER is compatible with ABDOMEN).
COMPATIBLE_FAMILIES: Dict[str, Set[str]] = {
    "CHEST": {"CHEST"},
    "LUNG": {"CHEST"},
    "CT_CHEST": {"CHEST"},
    "BRAIN": {"BRAIN"},
    "SKULL": {"BRAIN"},
    "SPINE": {"SPINE"},
    "KNEE": {"KNEE", "LEG"},
    "LEG": {"LEG", "KNEE"},
    "HAND": {"HAND"},
    "WRIST": {"HAND"},
    "FOOT": {"FOOT"},
    "PELVIS": {"LEG"},
    "SHOULDER": {"SKELETAL"},
    "ELBOW": {"SKELETAL"},
    "SKELETAL": {"KNEE", "LEG", "HAND", "FOOT", "SPINE"},
    "LIVER": {"LIVER", "ABDOMEN"},
    "ABDOMEN": {"ABDOMEN", "LIVER"},
    "THYROID": {"THYROID"},
    "NECK": {"THYROID"},
}

# Modalities where specific phrasing clearly conflicts
MODALITY_EXCLUSIVE_KEYWORDS: Dict[str, Set[str]] = {
    "US": {"ti-rads", "tirads", "echogenicity", "anechoic", "comet-tail"},
    "MR": {"flair", "t2-weighted", "t1-weighted", "dwi", "adc map"},
    "RF": {"barium pooling", "fluoroscop", "double-contrast upper gi"},
}


def detect_mentioned_organs(text: str) -> Dict[str, List[str]]:
    """Return mapping of organ_family -> matched high-specificity phrases."""
    low = (text or "").lower()
    hits: Dict[str, List[str]] = {}
    for organ, terms in ANATOMY_LEXICON.items():
        matched = [t for t in terms if re.search(r"\b" + re.escape(t), low)]
        if matched:
            hits[organ] = matched
    return hits


def _normalize_body_part(body_part: str) -> str:
    bp = (body_part or "").upper().strip()
    if bp in ("LUNG", "CT_CHEST"):
        return "CHEST"
    return bp


def check_anatomy_lock(
    *,
    study_body_part: str,
    study_modality: str,
    input_text: str,
    output_text: Optional[str] = None,
) -> Tuple[str, List[Dict[str, str]]]:
    """Verify input AND generated output strictly respect the active study's anatomy/modality.

    Returns `(status, issues)` where status is `'PASS'`, `'WARN'`, or `'BLOCK'`.
    """
    issues: List[Dict[str, str]] = []
    bp = _normalize_body_part(study_body_part)
    mod = (study_modality or "").upper().strip()
    allowed = COMPATIBLE_FAMILIES.get(bp, {bp})

    def _scan_text(text: str, source_label: str) -> None:
        # Remove explicitly negated organ mentions? Keep simple: check all specific phrases.
        organs_found = detect_mentioned_organs(text)
        # Note: "temporal lobe" is BRAIN; avoid flagging "lobe" in CHEST when matched solely inside "temporal lobe"
        if "BRAIN" in organs_found and "CHEST" in organs_found:
            chest_terms = [
                t for t in organs_found["CHEST"]
                if t != "lobe" or re.search(r"\b(upper|middle|lower|rul|rml|rll|lul|lll)\s+lobe\b", text.lower())
            ]
            if not chest_terms:
                organs_found.pop("CHEST", None)
            else:
                organs_found["CHEST"] = chest_terms
        # Avoid flagging "conus" inside BRAIN if spine is active
        if "SPINE" in organs_found and "BRAIN" in organs_found:
            brain_terms = [t for t in organs_found["BRAIN"] if t != "conus"]
            if not brain_terms:
                organs_found.pop("BRAIN", None)
            else:
                organs_found["BRAIN"] = brain_terms

        for detected_organ, terms in organs_found.items():
            if detected_organ not in allowed:
                issues.append({
                    "layer": "anatomy_lock",
                    "severity": "CRITICAL",
                    "code": f"{source_label.upper()}_ANATOMY_MISMATCH",
                    "message": (
                        f"Active study is {mod} {bp}, but {source_label} references {detected_organ} "
                        f"({', '.join(terms[:3])}). Cross-organ content is blocked."
                    ),
                })

        # Modality exclusivity check (e.g., TI-RADS US features applied directly to DX/CT/MR)
        low = text.lower()
        for req_mod, kw_set in MODALITY_EXCLUSIVE_KEYWORDS.items():
            if mod and mod != req_mod and not (mod == "CT" and req_mod == "MR"):
                matched_mod_kw = [k for k in kw_set if k in low]
                if matched_mod_kw:
                    # Only block TI-RADS/US scoring on non-US or FLAIR on DX; warn on milder cases
                    sev = "CRITICAL" if (
                        (req_mod == "US" and mod in ("DX", "CR", "CT", "MR"))
                        or (req_mod == "MR" and mod in ("DX", "CR"))
                    ) else "WARN"
                    issues.append({
                        "layer": "anatomy_lock",
                        "severity": sev,
                        "code": f"{source_label.upper()}_MODALITY_MISMATCH",
                        "message": (
                            f"Active study modality is {mod}, but {source_label} uses {req_mod}-specific "
                            f"terminology ({', '.join(matched_mod_kw[:2])})."
                        ),
                    })

    _scan_text(input_text, "input")
    if output_text is not None and output_text.strip():
        _scan_text(output_text, "output")

    if any(i["severity"] == "CRITICAL" for i in issues):
        return "BLOCK", issues
    if issues:
        return "WARN", issues
    return "PASS", issues
