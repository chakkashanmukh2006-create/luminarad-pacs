"""Layer 3: Source-Text Grounding & Evidence Traceability Check.

Ensures every sentence in the generated Impression maps back to supplied
Findings text, verified measurements, prior-comparison outputs, or cited
guideline rules — preventing invented diagnoses or unsupported statements.
"""

from __future__ import annotations

import re
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

STOPWORDS: Set[str] = {
    "the", "and", "for", "with", "that", "this", "from", "are", "was", "were",
    "been", "have", "has", "not", "but", "into", "over", "also", "then", "than",
    "such", "more", "most", "very", "may", "can", "will", "should", "must",
    "only", "per", "due", "noted", "seen", "shows", "show", "demonstrates",
    "demonstrate", "identified", "present", "represents", "impression",
    "findings", "finding", "study", "exam", "examination", "comparison",
    "recommended", "recommendation", "clinical", "correlation", "draft",
    "assisted", "radiologist", "review", "confirmed", "diagnosis", "requires",
    "educational", "guideline", "summary", "please", "correlate", "follow",
}

# High-risk diagnostic concepts that MUST appear in source evidence if claimed in Impression
DIAGNOSTIC_CLAIMS: List[str] = [
    "glioblastoma", "adenocarcinoma", "carcinoma", "malignancy", "metastasis",
    "metastatic", "pneumothorax", "hemothorax", "pulmonary embolism",
    "consolidation", "pneumonia", "cardiomegaly", "effusion", "nodule",
    "fracture", "dislocation", "osteoarthritis", "osteophyte", "sclerosis",
    "herniation", "protrusion", "extrusion", "sequestration", "stenosis",
    "cauda equina", "midline shift", "herniation", "hemorrhage", "infarct",
    "stroke", "aneurysm", "ulcer", "perforation", "obstruction", "cirrhosis",
    "hcc", "tumor in vein", "lymphadenopathy", "appendicitis", "cholecystitis",
    "abscess", "emphysema", "fibrosis", "meniscal tear", "acl tear",
]


def _tokenize_content(text: str) -> Set[str]:
    words = re.findall(r"[a-z0-9]+", text.lower())
    return {w for w in words if len(w) >= 3 and w not in STOPWORDS}


def _has_diagnostic_claim(text: str) -> bool:
    low = text.lower()
    return any(re.search(r"\b" + re.escape(c), low) for c in DIAGNOSTIC_CLAIMS)


def split_impression_statements(impression_text: str) -> List[str]:
    """Split an Impression into individual auditable clinical statements.

    Skips purely structural formatting headers and style-metadata labels ONLY
    when they contain zero clinical diagnostic claims (so hidden unsupported
    diagnoses placed inside boilerplate lines are still strictly audited).
    """
    lines: List[str] = []
    for raw_line in (impression_text or "").splitlines():
        line = raw_line.strip()
        if not line:
            continue
        low = line.lower()
        # Structural section headers (ending with ':' and containing no diagnostic claim)
        if line.endswith(":") and not _has_diagnostic_claim(line):
            if any(
                low.startswith(prefix)
                for prefix in (
                    "impression",
                    "detailed impression",
                    "structured findings",
                    "findings summary",
                    "findings",
                    "comparison",
                )
            ):
                continue
        if "ai-assisted draft" in low or "not a confirmed medical diagnosis" in low:
            continue
        if low.startswith("comparison:") and ("no prior" in low or "prior dated" in low or "prior study dated" in low):
            continue
        if low.startswith("guideline reference:") or low.startswith("source:"):
            continue
        # Pure profile formatting / non-diagnostic style metadata lines
        if (
            any(
                low.startswith(prefix)
                for prefix in (
                    "profile:",
                    "study:",
                    "terminology note:",
                    "follow-up wording:",
                    "action:",
                    "recommendation:",
                )
            )
            and not _has_diagnostic_claim(line)
            and not re.search(r"\d+(?:\.\d+)?\s*(?:mm|cm|hu|months?|weeks?|years?|days?)\b", low)
        ):
            continue
        # Strip leading numbering / bullets
        cleaned = re.sub(r"^(?:\d+[\.\)]\s+|[-*•]\s+)", "", line).strip()
        if cleaned:
            lines.append(cleaned)
    return lines


def check_grounding(
    *,
    impression_text: str,
    findings_lines: Sequence[str],
    measurements: Optional[Sequence[Dict[str, Any]]] = None,
    prior_summary_lines: Optional[Sequence[str]] = None,
    guideline_texts: Optional[Sequence[str]] = None,
    min_token_overlap: float = 0.35,
) -> Tuple[str, List[Dict[str, str]], Dict[str, Any]]:
    """Verify every Impression statement is grounded in supplied evidence.

    Returns `(status, issues, metrics)`.
    """
    issues: List[Dict[str, str]] = []
    statements = split_impression_statements(impression_text)
    if not statements:
        issues.append({
            "layer": "grounding",
            "severity": "CRITICAL",
            "code": "EMPTY_IMPRESSION",
            "message": "Generated impression contains no clinical statements to audit.",
        })
        return "BLOCK", issues, {"grounded_ratio": 0.0, "total_statements": 0, "ungrounded": []}

    # Build combined evidence pool
    evidence_sources: List[Tuple[str, str]] = []
    for i, f in enumerate(findings_lines):
        if f and f.strip():
            evidence_sources.append((f"FINDING:{i}", f))
    for i, m in enumerate(measurements or []):
        label = str(m.get("label", ""))
        dm = f"{m['diameter_mm']} mm" if m.get("diameter_mm") is not None else ""
        evidence_sources.append((f"MEAS:{i}", f"{label} {dm}".strip()))
    for i, p in enumerate(prior_summary_lines or []):
        if p and p.strip():
            evidence_sources.append((f"PRIOR:{i}", p))
    for i, g in enumerate(guideline_texts or []):
        if g and g.strip():
            evidence_sources.append((f"GUIDELINE:{i}", g))

    full_evidence_text = " ".join(txt for _, txt in evidence_sources).lower()
    full_evidence_tokens = _tokenize_content(full_evidence_text)

    grounded_count = 0
    traceability: List[Dict[str, Any]] = []
    ungrounded: List[str] = []

    for stmt in statements:
        stmt_low = stmt.lower()
        stmt_tokens = _tokenize_content(stmt)

        # 1. Check for unsupported high-risk diagnostic claims NOT present anywhere in evidence
        unsupported_claims = [
            claim for claim in DIAGNOSTIC_CLAIMS
            if re.search(r"\b" + re.escape(claim), stmt_low)
            and not re.search(r"\b" + re.escape(claim), full_evidence_text)
        ]

        # 2. Compute token overlap against combined evidence
        overlap = (
            len(stmt_tokens & full_evidence_tokens) / len(stmt_tokens)
            if stmt_tokens
            else 1.0
        )

        # 3. Identify best matching evidence ID(s)
        matched_ids: List[str] = []
        for src_id, src_txt in evidence_sources:
            src_toks = _tokenize_content(src_txt)
            if not src_toks:
                continue
            shared = len(stmt_tokens & src_toks)
            if shared >= 2 or (stmt_tokens and shared / len(stmt_tokens) >= 0.5):
                matched_ids.append(src_id)

        is_grounded = (not unsupported_claims) and (overlap >= min_token_overlap)
        traceability.append({
            "statement": stmt,
            "grounded": is_grounded,
            "token_overlap": round(overlap, 3),
            "evidence_ids": matched_ids[:4],
            "unsupported_claims": unsupported_claims,
        })

        if is_grounded:
            grounded_count += 1
        else:
            ungrounded.append(stmt)
            if unsupported_claims:
                issues.append({
                    "layer": "grounding",
                    "severity": "CRITICAL",
                    "code": "UNSUPPORTED_CLINICAL_CLAIM",
                    "message": (
                        f"Impression introduces unsupported claim(s) not present in Findings/Evidence: "
                        f"{', '.join(sorted(set(unsupported_claims)))}."
                    ),
                })
            else:
                issues.append({
                    "layer": "grounding",
                    "severity": "WARN",
                    "code": "LOW_EVIDENCE_OVERLAP",
                    "message": f"Statement has low overlap ({overlap:.0%}) with supplied evidence: '{stmt[:90]}'.",
                })

    ratio = round(grounded_count / len(statements), 3)
    metrics = {
        "total_statements": len(statements),
        "grounded_statements": grounded_count,
        "grounded_ratio": ratio,
        "traceability": traceability,
        "ungrounded": ungrounded,
    }

    if any(i["severity"] == "CRITICAL" for i in issues):
        return "BLOCK", issues, metrics
    if issues:
        return "WARN", issues, metrics
    return "PASS", issues, metrics
