"""Radiologist style personalization inspired by Rad AI's individual voice modeling.

Supports 3 built-in deterministic profiles (`concise`, `academic`, `action_first`)
plus `learn_style_from_samples()` which inspects 1–5 example impressions to extract
formatting preferences without overwriting factual content, laterality, or negation.
"""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass
from typing import Dict, List, Optional, Sequence


@dataclass
class RadiologistStyleProfile:
    """Formatting and phrasing preferences for Impression drafting."""

    profile_id: str
    display_name: str
    use_numbering: bool = True
    include_header: bool = True
    header_text: str = "IMPRESSION:"
    max_bullets: int = 5
    conciseness: str = "concise"  # concise | detailed | terse
    action_first: bool = False
    include_negatives_summary: bool = True
    preferred_hedge_phrase: str = "suspicious for"
    learned_from_samples: int = 0
    # Extended configurable profile metadata (Phase DL-3)
    description: str = ""
    findings_format: str = "bullet_concise"
    impression_format: str = "numbered_concise"
    preferred_terminology: str = ""
    recommendation_wording: str = ""
    custom_instructions: str = ""
    version: int = 1
    is_demo_identity: bool = True

    def to_dict(self) -> Dict[str, object]:
        return asdict(self)


def style_from_profile_record(record: Dict[str, object]) -> RadiologistStyleProfile:
    """Convert a SQLite `radiologist_profiles` row into a `RadiologistStyleProfile`."""
    reporting_style = str(record.get("reporting_style", "concise")).strip().lower()
    imp_fmt = str(record.get("impression_format", "numbered_concise")).strip().lower()
    is_detailed = reporting_style == "detailed" or "detailed" in imp_fmt or "narrative" in imp_fmt
    use_numbering = "unnumbered" not in imp_fmt and "narrative" not in imp_fmt
    action_first = reporting_style == "action_first"
    display_name = str(record.get("display_name", "Radiologist Profile"))

    if is_detailed:
        header = f"DETAILED IMPRESSION ({display_name} — Demo Profile):"
    elif action_first:
        header = f"IMPRESSION & ACTION ({display_name} — Demo Profile):"
    else:
        header = f"IMPRESSION ({display_name} — Demo Profile):"

    return RadiologistStyleProfile(
        profile_id=str(record.get("id", "custom")),
        display_name=display_name,
        use_numbering=use_numbering,
        include_header=True,
        header_text=header,
        max_bullets=8 if is_detailed else 5,
        conciseness="detailed" if is_detailed else "concise",
        action_first=action_first,
        include_negatives_summary=True,
        preferred_hedge_phrase="concerning for" if is_detailed else "suspicious for",
        description=str(record.get("description", "")),
        findings_format=str(record.get("findings_format", "bullet_concise")),
        impression_format=str(record.get("impression_format", "numbered_concise")),
        preferred_terminology=str(record.get("preferred_terminology", "")),
        recommendation_wording=str(record.get("recommendation_wording", "")),
        custom_instructions=str(record.get("custom_instructions", "")),
        version=int(record.get("version", 1) or 1),
        is_demo_identity=bool(record.get("is_demo_identity", True)),
    )


BUILT_IN_STYLES: Dict[str, RadiologistStyleProfile] = {
    "concise": RadiologistStyleProfile(
        profile_id="concise",
        display_name="Concise Attending",
        use_numbering=True,
        include_header=True,
        header_text="IMPRESSION:",
        max_bullets=5,
        conciseness="concise",
        action_first=False,
        include_negatives_summary=True,
        preferred_hedge_phrase="suspicious for",
    ),
    "academic": RadiologistStyleProfile(
        profile_id="academic",
        display_name="Detailed Academic",
        use_numbering=True,
        include_header=True,
        header_text="IMPRESSION (EDUCATIONAL DRAFT):",
        max_bullets=8,
        conciseness="detailed",
        action_first=False,
        include_negatives_summary=True,
        preferred_hedge_phrase="concerning for",
    ),
    "action_first": RadiologistStyleProfile(
        profile_id="action_first",
        display_name="Action-First Structured",
        use_numbering=True,
        include_header=True,
        header_text="IMPRESSION & RECOMMENDED ACTION:",
        max_bullets=6,
        conciseness="concise",
        action_first=True,
        include_negatives_summary=True,
        preferred_hedge_phrase="raises concern for",
    ),
}


def get_style_profile(profile_id: str = "concise") -> RadiologistStyleProfile:
    key = (profile_id or "concise").strip().lower()
    if key not in BUILT_IN_STYLES:
        raise ValueError(f"Unknown style profile '{profile_id}'. Options: {sorted(BUILT_IN_STYLES)}")
    return BUILT_IN_STYLES[key]


def learn_style_from_samples(
    samples: Sequence[str],
    *,
    profile_id: str = "custom",
    display_name: str = "Custom Learned Voice",
) -> RadiologistStyleProfile:
    """Extract deterministic style cues from 1–5 radiologist sample impressions."""
    cleaned = [s.strip() for s in samples if s and s.strip()]
    if not cleaned:
        raise ValueError("Provide at least one non-empty sample impression.")

    numbered_count = sum(1 for s in cleaned if re.search(r"(?m)^\s*\d+[\.\)]\s+", s))
    use_numbering = numbered_count >= (len(cleaned) / 2)

    header_present = any("impression" in s.lower()[:40] for s in cleaned)
    avg_len = sum(len(s.split()) for s in cleaned) / len(cleaned)
    conciseness = "terse" if avg_len < 30 else ("concise" if avg_len <= 70 else "detailed")

    joined_low = " ".join(cleaned).lower()
    if "recommend" in joined_low[:80]:
        action_first = True
    else:
        action_first = False

    hedge = "suspicious for"
    for candidate in ("raises concern for", "concerning for", "suggestive of", "compatible with", "suspicious for"):
        if candidate in joined_low:
            hedge = candidate
            break

    return RadiologistStyleProfile(
        profile_id=profile_id,
        display_name=display_name,
        use_numbering=use_numbering,
        include_header=header_present,
        header_text="IMPRESSION:" if header_present else "",
        max_bullets=6 if conciseness == "detailed" else 5,
        conciseness=conciseness,
        action_first=action_first,
        include_negatives_summary=bool(re.search(r"\bno\s+(?:acute|evidence|pneumothorax|fracture)", joined_low)),
        preferred_hedge_phrase=hedge,
        learned_from_samples=len(cleaned),
    )
