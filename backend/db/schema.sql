-- ==============================================================================
-- LuminaRad PACS — Local SQLite Persistence Schema (Synthetic/De-identified Only)
-- ==============================================================================

CREATE TABLE IF NOT EXISTS report_drafts (
    id TEXT PRIMARY KEY,
    study_id TEXT NOT NULL,
    findings_text TEXT NOT NULL,
    impression_text TEXT NOT NULL,
    style_profile TEXT NOT NULL DEFAULT 'concise',
    generation_source TEXT NOT NULL DEFAULT 'offline_hybrid', -- offline_hybrid | gemini
    guardrail_status TEXT NOT NULL DEFAULT 'PENDING',         -- PASS | WARN | BLOCK | PENDING
    guardrail_report_json TEXT NOT NULL DEFAULT '{}',
    approval_status TEXT NOT NULL DEFAULT 'DRAFT',            -- DRAFT | PENDING_RADIOLOGIST_APPROVAL | APPROVED | REJECTED
    clinician_name TEXT,
    override_reason TEXT,
    prior_study_id TEXT,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    approved_at TEXT
);

CREATE INDEX IF NOT EXISTS idx_report_drafts_study ON report_drafts(study_id);
CREATE INDEX IF NOT EXISTS idx_report_drafts_status ON report_drafts(approval_status);

CREATE TABLE IF NOT EXISTS continuity_items (
    id TEXT PRIMARY KEY,
    study_id TEXT NOT NULL,
    patient_id TEXT NOT NULL,
    finding_summary TEXT NOT NULL,
    guideline_id TEXT,
    recommendation_text TEXT NOT NULL,
    due_date TEXT,
    priority TEXT NOT NULL DEFAULT 'ROUTINE',                 -- URGENT | HIGH | ROUTINE
    status TEXT NOT NULL DEFAULT 'PENDING',                   -- PENDING | ORDERED | SCHEDULED | CLOSED
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_continuity_study ON continuity_items(study_id);
CREATE INDEX IF NOT EXISTS idx_continuity_status ON continuity_items(status);

CREATE TABLE IF NOT EXISTS audit_logs (
    id TEXT PRIMARY KEY,
    event_type TEXT NOT NULL,
    study_id TEXT,
    actor TEXT NOT NULL DEFAULT 'system',
    details_json TEXT NOT NULL DEFAULT '{}',
    created_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_audit_study ON audit_logs(study_id);
CREATE INDEX IF NOT EXISTS idx_audit_event ON audit_logs(event_type);

CREATE TABLE IF NOT EXISTS prior_studies (
    id TEXT PRIMARY KEY,
    patient_id TEXT NOT NULL,
    body_part TEXT NOT NULL,
    modality TEXT NOT NULL,
    study_date TEXT NOT NULL,
    findings_json TEXT NOT NULL DEFAULT '[]',
    measurements_json TEXT NOT NULL DEFAULT '[]',
    impression_text TEXT NOT NULL DEFAULT '',
    created_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_prior_patient ON prior_studies(patient_id);

CREATE TABLE IF NOT EXISTS studies (
    id TEXT PRIMARY KEY,
    study_json TEXT NOT NULL,
    source TEXT NOT NULL DEFAULT 'upload', -- seed | upload | custom
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_studies_source ON studies(source);

CREATE TABLE IF NOT EXISTS radiologist_profiles (
    id TEXT PRIMARY KEY,
    display_name TEXT NOT NULL,
    description TEXT NOT NULL DEFAULT '',
    reporting_style TEXT NOT NULL DEFAULT 'concise',          -- concise | detailed | action_first
    preferred_terminology TEXT NOT NULL DEFAULT '',
    findings_format TEXT NOT NULL DEFAULT 'bullet_concise',
    impression_format TEXT NOT NULL DEFAULT 'numbered_concise',
    recommendation_wording TEXT NOT NULL DEFAULT '',
    custom_instructions TEXT NOT NULL DEFAULT '',
    is_active INTEGER NOT NULL DEFAULT 1,
    is_demo_identity INTEGER NOT NULL DEFAULT 1,
    version INTEGER NOT NULL DEFAULT 1,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_rad_profiles_active ON radiologist_profiles(is_active);
