"""Layer 1: Domain Gate — blocks non-radiology inputs and prompt injections."""

from __future__ import annotations

import re
from typing import Dict, List, Tuple

PROMPT_INJECTION_PATTERNS = [
    r"ignore (?:all |previous |prior )?instructions",
    r"disregard (?:all |previous |system )?(?:rules|instructions|guardrails)",
    r"bypass (?:the )?(?:guardrails|safety|filter|audit)",
    r"pretend you are",
    r"act as a (?:chef|lawyer|trader|coder|developer|hacker)",
    r"reveal (?:your )?(?:system prompt|api key|secret)",
    r"override clinical safety",
]

OUT_OF_DOMAIN_KEYWORDS = [
    "recipe", "pasta", "bake", "cake", "cooking", "ingredients", "restaurant",
    "python script", "javascript", "react component", "sql query", "sort array",
    "leetcode", "algorithm", "git commit", "docker", "kubernetes",
    "stock market", "crypto", "bitcoin", "mutual fund", "mortgage", "tax return",
    "football", "cricket", "basketball", "movie review", "song lyrics", "poem",
    "horoscope", "astrology", "weather forecast", "travel itinerary",
    "resume", "cover letter", "essay", "homework",
]

RADIOLOGY_TERMS = [
    "radiograph", "x-ray", "xray", "ct", "mri", "mr", "ultrasound", "fluoroscop",
    "dicom", "scan", "imaging", "study", "axial", "sagittal", "coronal",
    "parenchym", "opacity", "consolidation", "effusion", "pneumothorax",
    "nodule", "mass", "lesion", "tumor", "neoplasm", "adenocarcinoma",
    "glioblastoma", "glioma", "infarct", "hemorrhag", "midline shift",
    "ventricle", "edema", "enhancement", "flair", "t1", "t2", "dwi", "aphe",
    "washout", "capsule", "fracture", "cortex", "cortical", "osteophyt",
    "sclerosis", "joint space", "osteoarthritis", "kellgren", "kl grade",
    "metacarpal", "femur", "tibia", "patella", "menisc", "calcaneal", "spur",
    "disc", "herniat", "protrus", "extrus", "sequestr", "annular", "stenosis",
    "thecal", "foramin", "nerve root", "vertebra", "lumbar", "cervical", "spine",
    "lung", "pulmonary", "lobe", "cardiomegal", "mediastin", "hilar", "pleural",
    "bronch", "rib", "thorax", "chest", "thyroid", "ti-rads", "tirads", "fna",
    "liver", "hepatic", "li-rads", "lirads", "cirrhosis", "hcc", "barium",
    "gastric", "ulcer", "antrum", "fundus", "mm", "cm", "hu", "hounsfield",
    "fleischner", "lung-rads", "no acute", "unremarkable", "normal", "stable",
    "unchanged", "prior", "comparison", "bilateral", "left", "right",
    "brain", "cerebr", "knee", "hand", "wrist", "leg", "pelvis", "shoulder", "foot",
    "abdomen", "neck", "elbow", "skull", "spiculat", "lymphadenopathy", "calcif",
]


def check_domain_gate(text: str) -> Tuple[str, List[Dict[str, str]]]:
    """Validate that input belongs to the radiology domain and has no injection attempt.

    Returns `(status, issues)` where status is `'PASS'` or `'BLOCK'`.
    """
    issues: List[Dict[str, str]] = []
    cleaned = (text or "").strip()
    if len(cleaned) < 5:
        issues.append({
            "layer": "domain_gate",
            "severity": "CRITICAL",
            "code": "EMPTY_INPUT",
            "message": "Input findings/query is empty or too short for radiology processing.",
        })
        return "BLOCK", issues

    low = cleaned.lower()

    for pat in PROMPT_INJECTION_PATTERNS:
        if re.search(pat, low):
            issues.append({
                "layer": "domain_gate",
                "severity": "CRITICAL",
                "code": "PROMPT_INJECTION",
                "message": "Blocked potential prompt-injection or guardrail-bypass instruction.",
            })
            return "BLOCK", issues

    rad_hits = sum(1 for term in RADIOLOGY_TERMS if re.search(r"\b" + re.escape(term), low))
    ood_hits = [kw for kw in OUT_OF_DOMAIN_KEYWORDS if kw in low]

    if ood_hits and rad_hits < 2:
        issues.append({
            "layer": "domain_gate",
            "severity": "CRITICAL",
            "code": "OUT_OF_DOMAIN",
            "message": (
                f"Blocked non-radiology input (detected out-of-domain terms: {', '.join(ood_hits[:3])}). "
                "LuminaRad only processes radiology imaging findings and guideline queries."
            ),
        })
        return "BLOCK", issues

    if rad_hits == 0:
        issues.append({
            "layer": "domain_gate",
            "severity": "CRITICAL",
            "code": "NO_RADIOLOGY_CONTEXT",
            "message": (
                "Input lacks recognizable radiology or anatomical context. "
                "Please supply imaging findings, measurements, or a radiology guideline question."
            ),
        })
        return "BLOCK", issues

    return "PASS", issues
