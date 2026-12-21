"""Lightweight SQLite store for reports, continuity follow-ups, priors, and audit logs.

Uses Python's built-in `sqlite3` with WAL mode and parameterized queries.
Stores synthetic / de-identified data only.
"""

from __future__ import annotations

import json
import sqlite3
import uuid
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional

SCHEMA_PATH = Path(__file__).resolve().parent / "schema.sql"


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


class SQLiteStore:
    """Thread-safe per-operation SQLite persistence helper."""

    def __init__(self, db_path: Path | str) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.init_db()

    @contextmanager
    def connect(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(str(self.db_path), timeout=10.0)
        conn.row_factory = sqlite3.Row
        try:
            conn.execute("PRAGMA journal_mode=WAL;")
            conn.execute("PRAGMA foreign_keys=ON;")
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def init_db(self) -> None:
        schema_sql = SCHEMA_PATH.read_text(encoding="utf-8")
        with self.connect() as conn:
            conn.executescript(schema_sql)
            # Lightweight idempotent column migrations for report_drafts (Phase DL-3)
            existing_cols = {
                row["name"]
                for row in conn.execute("PRAGMA table_info(report_drafts)").fetchall()
            }
            for col_name, col_def in (
                ("profile_id", "TEXT"),
                ("profile_snapshot_json", "TEXT NOT NULL DEFAULT '{}'"),
                ("edited_impression_text", "TEXT"),
            ):
                if col_name not in existing_cols:
                    conn.execute(f"ALTER TABLE report_drafts ADD COLUMN {col_name} {col_def}")
            self._seed_demo_radiologist_profiles(conn)

    @staticmethod
    def _seed_demo_radiologist_profiles(conn: sqlite3.Connection) -> None:
        """Seed two fictional demonstration radiologist profiles idempotently."""
        now = _utc_now()
        seeds = [
            (
                "dr-ananya-rao",
                "Dr. Ananya Rao",
                "Fictional demonstration profile — concise, direct reporting voice.",
                "concise",
                "Direct clinical phrasing; preserve standard radiographic terms verbatim.",
                "bullet_concise",
                "numbered_concise",
                "Follow-up per clinical correlation.",
                "Keep sentences compact and action-oriented without omitting any finding, laterality, negation, or measurement.",
                1,
                1,
                1,
                now,
                now,
            ),
            (
                "dr-arjun-mehta",
                "Dr. Arjun Mehta",
                "Fictional demonstration profile — structured, detailed reporting voice.",
                "detailed",
                "Descriptive radiographic phrasing; explicitly articulate clinical context and pertinent negatives.",
                "structured_sectioned",
                "detailed_narrative",
                "Clinical correlation and appropriate follow-up evaluation are recommended as clinically indicated.",
                "Present a structured findings recap followed by a thorough, clearly worded impression preserving exact clinical facts, laterality, negations, and measurements.",
                1,
                1,
                1,
                now,
                now,
            ),
        ]
        conn.executemany(
            """
            INSERT OR IGNORE INTO radiologist_profiles (
                id, display_name, description, reporting_style,
                preferred_terminology, findings_format, impression_format,
                recommendation_wording, custom_instructions,
                is_active, is_demo_identity, version, created_at, updated_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            seeds,
        )

    def ping(self) -> bool:
        with self.connect() as conn:
            row = conn.execute("SELECT 1 AS ok").fetchone()
            return bool(row and row["ok"] == 1)

    # ------------------------------------------------------------------
    # Report Drafts & Approval Records
    # ------------------------------------------------------------------

    def save_report_draft(
        self,
        *,
        study_id: str,
        findings_text: str,
        impression_text: str,
        style_profile: str = "concise",
        generation_source: str = "offline_hybrid",
        guardrail_status: str = "PENDING",
        guardrail_report: Optional[Dict[str, Any]] = None,
        approval_status: str = "DRAFT",
        clinician_name: Optional[str] = None,
        override_reason: Optional[str] = None,
        prior_study_id: Optional[str] = None,
        draft_id: Optional[str] = None,
        profile_id: Optional[str] = None,
        profile_snapshot: Optional[Dict[str, Any]] = None,
        edited_impression_text: Optional[str] = None,
    ) -> Dict[str, Any]:
        now = _utc_now()
        record_id = draft_id or f"DRF-{uuid.uuid4().hex[:10].upper()}"
        approved_at = now if approval_status == "APPROVED" else None
        report_json = json.dumps(guardrail_report or {}, ensure_ascii=False)
        profile_snap_json = json.dumps(profile_snapshot or {}, ensure_ascii=False)

        with self.connect() as conn:
            conn.execute(
                """
                INSERT INTO report_drafts (
                    id, study_id, findings_text, impression_text, style_profile,
                    generation_source, guardrail_status, guardrail_report_json,
                    approval_status, clinician_name, override_reason,
                    prior_study_id, profile_id, profile_snapshot_json,
                    edited_impression_text, created_at, updated_at, approved_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(id) DO UPDATE SET
                    findings_text = excluded.findings_text,
                    impression_text = excluded.impression_text,
                    style_profile = excluded.style_profile,
                    generation_source = excluded.generation_source,
                    guardrail_status = excluded.guardrail_status,
                    guardrail_report_json = excluded.guardrail_report_json,
                    approval_status = excluded.approval_status,
                    clinician_name = excluded.clinician_name,
                    override_reason = excluded.override_reason,
                    prior_study_id = excluded.prior_study_id,
                    profile_id = COALESCE(excluded.profile_id, report_drafts.profile_id),
                    profile_snapshot_json = CASE
                        WHEN excluded.profile_snapshot_json != '{}' THEN excluded.profile_snapshot_json
                        ELSE report_drafts.profile_snapshot_json
                    END,
                    edited_impression_text = COALESCE(excluded.edited_impression_text, report_drafts.edited_impression_text),
                    updated_at = excluded.updated_at,
                    approved_at = COALESCE(excluded.approved_at, report_drafts.approved_at)
                """,
                (
                    record_id,
                    study_id,
                    findings_text,
                    impression_text,
                    style_profile,
                    generation_source,
                    guardrail_status,
                    report_json,
                    approval_status,
                    clinician_name,
                    override_reason,
                    prior_study_id,
                    profile_id,
                    profile_snap_json,
                    edited_impression_text,
                    now,
                    now,
                    approved_at,
                ),
            )
            row = conn.execute(
                "SELECT * FROM report_drafts WHERE id = ?", (record_id,)
            ).fetchone()
        return self._row_to_draft(row)

    def get_report_draft(self, draft_id: str) -> Optional[Dict[str, Any]]:
        with self.connect() as conn:
            row = conn.execute(
                "SELECT * FROM report_drafts WHERE id = ?", (draft_id,)
            ).fetchone()
        return self._row_to_draft(row) if row else None

    def list_report_drafts(self, study_id: Optional[str] = None) -> List[Dict[str, Any]]:
        with self.connect() as conn:
            if study_id:
                rows = conn.execute(
                    "SELECT * FROM report_drafts WHERE study_id = ? ORDER BY updated_at DESC",
                    (study_id,),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT * FROM report_drafts ORDER BY updated_at DESC"
                ).fetchall()
        return [self._row_to_draft(r) for r in rows]

    @staticmethod
    def _row_to_draft(row: sqlite3.Row) -> Dict[str, Any]:
        data = dict(row)
        data["guardrail_report"] = json.loads(data.pop("guardrail_report_json") or "{}")
        snap = data.pop("profile_snapshot_json", "{}")
        data["profile_snapshot"] = json.loads(snap or "{}")
        return data

    # ------------------------------------------------------------------
    # Continuity Follow-Up Queue
    # ------------------------------------------------------------------

    def add_continuity_item(
        self,
        *,
        study_id: str,
        patient_id: str,
        finding_summary: str,
        recommendation_text: str,
        guideline_id: Optional[str] = None,
        due_date: Optional[str] = None,
        priority: str = "ROUTINE",
    ) -> Dict[str, Any]:
        now = _utc_now()
        item_id = f"CNT-{uuid.uuid4().hex[:8].upper()}"
        with self.connect() as conn:
            conn.execute(
                """
                INSERT INTO continuity_items (
                    id, study_id, patient_id, finding_summary, guideline_id,
                    recommendation_text, due_date, priority, status, created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, 'PENDING', ?, ?)
                """,
                (
                    item_id,
                    study_id,
                    patient_id,
                    finding_summary,
                    guideline_id,
                    recommendation_text,
                    due_date,
                    priority,
                    now,
                    now,
                ),
            )
            row = conn.execute(
                "SELECT * FROM continuity_items WHERE id = ?", (item_id,)
            ).fetchone()
        return dict(row)

    def list_continuity_items(self, status: Optional[str] = None) -> List[Dict[str, Any]]:
        with self.connect() as conn:
            if status:
                rows = conn.execute(
                    "SELECT * FROM continuity_items WHERE status = ? ORDER BY created_at DESC",
                    (status,),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT * FROM continuity_items ORDER BY created_at DESC"
                ).fetchall()
        return [dict(r) for r in rows]

    def update_continuity_status(self, item_id: str, status: str) -> Optional[Dict[str, Any]]:
        allowed = {"PENDING", "ORDERED", "SCHEDULED", "CLOSED"}
        if status not in allowed:
            raise ValueError(f"Invalid continuity status '{status}'. Must be one of {sorted(allowed)}.")
        with self.connect() as conn:
            cur = conn.execute(
                "UPDATE continuity_items SET status = ?, updated_at = ? WHERE id = ?",
                (status, _utc_now(), item_id),
            )
            if cur.rowcount == 0:
                return None
            row = conn.execute(
                "SELECT * FROM continuity_items WHERE id = ?", (item_id,)
            ).fetchone()
        return dict(row) if row else None

    # ------------------------------------------------------------------
    # Audit Logging
    # ------------------------------------------------------------------

    def log_audit_event(
        self,
        *,
        event_type: str,
        study_id: Optional[str] = None,
        actor: str = "system",
        details: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        now = _utc_now()
        event_id = f"AUD-{uuid.uuid4().hex[:10].upper()}"
        with self.connect() as conn:
            conn.execute(
                """
                INSERT INTO audit_logs (id, event_type, study_id, actor, details_json, created_at)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (
                    event_id,
                    event_type,
                    study_id,
                    actor,
                    json.dumps(details or {}, ensure_ascii=False),
                    now,
                ),
            )
        return {
            "id": event_id,
            "event_type": event_type,
            "study_id": study_id,
            "actor": actor,
            "details": details or {},
            "created_at": now,
        }

    def list_audit_logs(self, study_id: Optional[str] = None, limit: int = 100) -> List[Dict[str, Any]]:
        with self.connect() as conn:
            if study_id:
                rows = conn.execute(
                    "SELECT * FROM audit_logs WHERE study_id = ? ORDER BY created_at DESC LIMIT ?",
                    (study_id, limit),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT * FROM audit_logs ORDER BY created_at DESC LIMIT ?",
                    (limit,),
                ).fetchall()
        results: List[Dict[str, Any]] = []
        for r in rows:
            item = dict(r)
            item["details"] = json.loads(item.pop("details_json") or "{}")
            results.append(item)
        return results

    # ------------------------------------------------------------------
    # Persisted PACS Study Registry (Survives Backend Restarts)
    # ------------------------------------------------------------------

    def upsert_study(
        self,
        study: Dict[str, Any],
        *,
        source: str = "upload",
    ) -> Dict[str, Any]:
        study_id = str(study.get("id", "")).strip()
        if not study_id:
            raise ValueError("Study must include a non-empty 'id' field.")
        now = _utc_now()
        payload = json.dumps(study, ensure_ascii=False)
        with self.connect() as conn:
            conn.execute(
                """
                INSERT INTO studies (id, study_json, source, created_at, updated_at)
                VALUES (?, ?, ?, ?, ?)
                ON CONFLICT(id) DO UPDATE SET
                    study_json = excluded.study_json,
                    source = excluded.source,
                    updated_at = excluded.updated_at
                """,
                (study_id, payload, source, now, now),
            )
        return study

    def get_study(self, study_id: str) -> Optional[Dict[str, Any]]:
        with self.connect() as conn:
            row = conn.execute(
                "SELECT study_json FROM studies WHERE id = ?", (study_id,)
            ).fetchone()
        return json.loads(row["study_json"]) if row else None

    def list_studies(self) -> List[Dict[str, Any]]:
        with self.connect() as conn:
            rows = conn.execute(
                "SELECT study_json FROM studies ORDER BY created_at ASC"
            ).fetchall()
        return [json.loads(r["study_json"]) for r in rows]

    def delete_study(self, study_id: str) -> bool:
        with self.connect() as conn:
            cur = conn.execute("DELETE FROM studies WHERE id = ?", (study_id,))
            return cur.rowcount > 0

    # ------------------------------------------------------------------
    # Radiologist Reporting Profiles (Fictional Demo Profiles Only)
    # ------------------------------------------------------------------

    @staticmethod
    def _row_to_profile(row: sqlite3.Row) -> Dict[str, Any]:
        item = dict(row)
        item["is_active"] = bool(item.get("is_active", 1))
        item["is_demo_identity"] = bool(item.get("is_demo_identity", 1))
        return item

    def list_radiologist_profiles(self, *, include_inactive: bool = False) -> List[Dict[str, Any]]:
        with self.connect() as conn:
            if include_inactive:
                rows = conn.execute(
                    "SELECT * FROM radiologist_profiles ORDER BY is_active DESC, display_name ASC"
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT * FROM radiologist_profiles WHERE is_active = 1 ORDER BY display_name ASC"
                ).fetchall()
        return [self._row_to_profile(r) for r in rows]

    def get_radiologist_profile(self, profile_id: str) -> Optional[Dict[str, Any]]:
        with self.connect() as conn:
            row = conn.execute(
                "SELECT * FROM radiologist_profiles WHERE id = ?", (profile_id,)
            ).fetchone()
        return self._row_to_profile(row) if row else None

    def create_radiologist_profile(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        import re

        now = _utc_now()
        raw_id = str(payload.get("id") or payload.get("display_name") or "").strip().lower()
        slug = re.sub(r"[^a-z0-9]+", "-", raw_id).strip("-")[:48]
        if not slug:
            slug = f"profile-{uuid.uuid4().hex[:6]}"
        with self.connect() as conn:
            if conn.execute("SELECT 1 FROM radiologist_profiles WHERE id = ?", (slug,)).fetchone():
                slug = f"{slug}-{uuid.uuid4().hex[:4]}"
            conn.execute(
                """
                INSERT INTO radiologist_profiles (
                    id, display_name, description, reporting_style,
                    preferred_terminology, findings_format, impression_format,
                    recommendation_wording, custom_instructions,
                    is_active, is_demo_identity, version, created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 1, 1, ?, ?)
                """,
                (
                    slug,
                    str(payload["display_name"]).strip(),
                    str(payload.get("description", "")).strip(),
                    str(payload.get("reporting_style", "concise")).strip().lower(),
                    str(payload.get("preferred_terminology", "")).strip(),
                    str(payload.get("findings_format", "bullet_concise")).strip(),
                    str(payload.get("impression_format", "numbered_concise")).strip(),
                    str(payload.get("recommendation_wording", "")).strip(),
                    str(payload.get("custom_instructions", "")).strip(),
                    1 if payload.get("is_active", True) else 0,
                    now,
                    now,
                ),
            )
            row = conn.execute("SELECT * FROM radiologist_profiles WHERE id = ?", (slug,)).fetchone()
        return self._row_to_profile(row)

    def update_radiologist_profile(
        self, profile_id: str, updates: Dict[str, Any]
    ) -> Optional[Dict[str, Any]]:
        allowed = (
            "display_name",
            "description",
            "reporting_style",
            "preferred_terminology",
            "findings_format",
            "impression_format",
            "recommendation_wording",
            "custom_instructions",
            "is_active",
        )
        set_clauses: List[str] = []
        params: List[Any] = []
        for field_name in allowed:
            if field_name in updates and updates[field_name] is not None:
                val = updates[field_name]
                if field_name == "is_active":
                    val = 1 if bool(val) else 0
                elif isinstance(val, str):
                    val = val.strip()
                set_clauses.append(f"{field_name} = ?")
                params.append(val)
        if not set_clauses:
            return self.get_radiologist_profile(profile_id)
        set_clauses.append("version = version + 1")
        set_clauses.append("updated_at = ?")
        params.append(_utc_now())
        params.append(profile_id)
        with self.connect() as conn:
            cur = conn.execute(
                f"UPDATE radiologist_profiles SET {', '.join(set_clauses)} WHERE id = ?",
                tuple(params),
            )
            if cur.rowcount == 0:
                return None
            row = conn.execute("SELECT * FROM radiologist_profiles WHERE id = ?", (profile_id,)).fetchone()
        return self._row_to_profile(row)

    def deactivate_radiologist_profile(self, profile_id: str) -> Optional[Dict[str, Any]]:
        return self.update_radiologist_profile(profile_id, {"is_active": False})
