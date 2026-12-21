import React, { useCallback, useEffect, useState } from 'react';
import { UserCog, Plus, Edit3, PowerOff, RefreshCw } from 'lucide-react';
import type { RadiologistProfile } from '../../types/ai';
import { AIApiError, LuminaRadAPI } from '../../services/api';
import './aiStudioStyles.css';

interface RadiologistProfilesPanelProps {
  onProfilesChanged?: (profiles: RadiologistProfile[]) => void;
}

const EMPTY_FORM = {
  display_name: '',
  description: '',
  reporting_style: 'concise' as 'concise' | 'detailed' | 'action_first',
  preferred_terminology: '',
  findings_format: 'bullet_concise',
  impression_format: 'numbered_concise',
  recommendation_wording: '',
  custom_instructions: '',
};

export const RadiologistProfilesPanel: React.FC<RadiologistProfilesPanelProps> = ({
  onProfilesChanged,
}) => {
  const [profiles, setProfiles] = useState<RadiologistProfile[]>([]);
  const [includeInactive, setIncludeInactive] = useState(true);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [notice, setNotice] = useState<string | null>(null);
  const [editingId, setEditingId] = useState<string | null>(null);
  const [form, setForm] = useState(EMPTY_FORM);

  const loadProfiles = useCallback(async () => {
    setLoading(true);
    setError(null);
    try {
      const list = await LuminaRadAPI.ai.listProfiles(includeInactive);
      setProfiles(list);
      onProfilesChanged?.(list.filter((p) => p.is_active));
    } catch (err) {
      setError(
        err instanceof AIApiError
          ? `${err.errorCode}: ${err.message}`
          : 'Failed to load radiologist profiles from backend.'
      );
    } finally {
      setLoading(false);
    }
  }, [includeInactive, onProfilesChanged]);

  useEffect(() => {
    void loadProfiles();
  }, [loadProfiles]);

  const startEdit = (p: RadiologistProfile) => {
    setEditingId(p.id);
    setForm({
      display_name: p.display_name,
      description: p.description,
      reporting_style: (['concise', 'detailed', 'action_first'].includes(p.reporting_style)
        ? p.reporting_style
        : 'concise') as 'concise' | 'detailed' | 'action_first',
      preferred_terminology: p.preferred_terminology,
      findings_format: p.findings_format,
      impression_format: p.impression_format,
      recommendation_wording: p.recommendation_wording,
      custom_instructions: p.custom_instructions,
    });
    setNotice(null);
  };

  const resetForm = () => {
    setEditingId(null);
    setForm(EMPTY_FORM);
  };

  const handleSubmit = async (e: React.FormEvent) => {
    e.preventDefault();
    if (form.display_name.trim().length < 2) {
      setError('Display name must be at least 2 characters.');
      return;
    }
    setLoading(true);
    setError(null);
    setNotice(null);
    try {
      if (editingId) {
        const updated = await LuminaRadAPI.ai.updateProfile(editingId, form);
        setNotice(`Updated '${updated.display_name}' (v${updated.version}).`);
      } else {
        const created = await LuminaRadAPI.ai.createProfile(form);
        setNotice(`Created demo profile '${created.display_name}' (ID: ${created.id}).`);
      }
      resetForm();
      await loadProfiles();
    } catch (err) {
      setError(err instanceof AIApiError ? `${err.errorCode}: ${err.message}` : 'Save failed.');
    } finally {
      setLoading(false);
    }
  };

  const handleDeactivate = async (p: RadiologistProfile) => {
    setLoading(true);
    setError(null);
    setNotice(null);
    try {
      await LuminaRadAPI.ai.deactivateProfile(p.id);
      setNotice(`Deactivated '${p.display_name}'.`);
      await loadProfiles();
    } catch (err) {
      setError(err instanceof AIApiError ? `${err.errorCode}: ${err.message}` : 'Deactivation failed.');
    } finally {
      setLoading(false);
    }
  };

  return (
    <div style={{ display: 'flex', flexDirection: 'column', gap: 14 }}>
      <div className="ai-card">
        <div className="ai-card-header">
          <div>
            <div className="ai-card-title">
              <UserCog size={16} color="var(--cyan-bright)" />
              <span>Radiologist Reporting Profiles (SQLite)</span>
            </div>
            <div className="ai-card-subtitle">
              Fictional demonstration identities controlling formatting &amp; phrasing ONLY — never alters clinical facts.
            </div>
          </div>
          <div className="ai-row">
            <label htmlFor="profiles-include-inactive" style={{ display: 'flex', alignItems: 'center', gap: 6, fontSize: '0.76rem', color: 'var(--text-secondary)' }}>
              <input
                id="profiles-include-inactive"
                type="checkbox"
                checked={includeInactive}
                onChange={(e) => setIncludeInactive(e.target.checked)}
              />
              <span>Show inactive</span>
            </label>
            <button type="button" className="btn-secondary ai-btn-sm" onClick={() => void loadProfiles()} disabled={loading}>
              <RefreshCw size={12} /> Refresh
            </button>
          </div>
        </div>

        <div className="ai-draft-banner">
          <span>
            Demo identities only (e.g., Dr. Ananya Rao &amp; Dr. Arjun Mehta) — NOT verified clinicians or separate ML models.
          </span>
        </div>

        {error && <div className="ai-error-box">{error}</div>}
        {notice && <div className="ai-success-box">{notice}</div>}

        <div className="ai-grid-2">
          {profiles.map((p) => (
            <div
              key={p.id}
              className="ai-citation-card"
              style={{ borderLeftColor: p.is_active ? 'var(--cyan-primary)' : 'var(--text-muted)', opacity: p.is_active ? 1 : 0.65 }}
            >
              <div className="ai-row" style={{ justifyContent: 'space-between' }}>
                <strong>{p.display_name}</strong>
                <div className="ai-row" style={{ gap: 6 }}>
                  <span className="badge badge-purple">{p.reporting_style}</span>
                  <span className={`badge ${p.is_active ? 'ai-pill-pass' : 'ai-pill-skip'}`}>
                    {p.is_active ? `ACTIVE v${p.version}` : 'INACTIVE'}
                  </span>
                </div>
              </div>
              <div style={{ color: 'var(--text-secondary)', fontSize: '0.75rem' }}>{p.description}</div>
              <div style={{ fontSize: '0.73rem', color: 'var(--text-primary)' }}>
                <div><strong>Format:</strong> {p.findings_format} / {p.impression_format}</div>
                {p.preferred_terminology && <div><strong>Terminology:</strong> {p.preferred_terminology}</div>}
                {p.recommendation_wording && <div><strong>Recommendation Wording:</strong> {p.recommendation_wording}</div>}
              </div>
              <div className="ai-row" style={{ marginTop: 4 }}>
                <button type="button" className="btn-secondary ai-btn-sm" onClick={() => startEdit(p)}>
                  <Edit3 size={12} /> Edit
                </button>
                {p.is_active && (
                  <button type="button" className="btn-danger ai-btn-sm" onClick={() => void handleDeactivate(p)} disabled={loading}>
                    <PowerOff size={12} /> Deactivate
                  </button>
                )}
              </div>
            </div>
          ))}
        </div>
      </div>

      <form className="ai-card" onSubmit={handleSubmit}>
        <div className="ai-card-header">
          <div className="ai-card-title">
            <Plus size={15} color="var(--cyan-bright)" />
            <span>{editingId ? `Edit Profile (${editingId})` : 'Create Custom Demo Profile'}</span>
          </div>
          {editingId && (
            <button type="button" className="btn-secondary ai-btn-sm" onClick={resetForm}>
              Cancel Edit
            </button>
          )}
        </div>

        <div className="ai-grid-2">
          <div>
            <label className="ai-label" htmlFor="prof-display-name">Display Name</label>
            <input
              id="prof-display-name"
              className="ai-input"
              value={form.display_name}
              onChange={(e) => setForm({ ...form, display_name: e.target.value })}
              placeholder="e.g., Dr. Kavya Nair (Demo)"
              required
            />
          </div>
          <div>
            <label className="ai-label" htmlFor="prof-style">Reporting Style</label>
            <select
              id="prof-style"
              className="ai-select"
              value={form.reporting_style}
              onChange={(e) =>
                setForm({
                  ...form,
                  reporting_style: e.target.value as 'concise' | 'detailed' | 'action_first',
                })
              }
            >
              <option value="concise">Concise</option>
              <option value="detailed">Detailed</option>
              <option value="action_first">Action-First</option>
            </select>
          </div>
          <div>
            <label className="ai-label" htmlFor="prof-findings-fmt">Findings Format</label>
            <input
              id="prof-findings-fmt"
              className="ai-input"
              value={form.findings_format}
              onChange={(e) => setForm({ ...form, findings_format: e.target.value })}
            />
          </div>
          <div>
            <label className="ai-label" htmlFor="prof-imp-fmt">Impression Format</label>
            <input
              id="prof-imp-fmt"
              className="ai-input"
              value={form.impression_format}
              onChange={(e) => setForm({ ...form, impression_format: e.target.value })}
            />
          </div>
          <div style={{ gridColumn: '1 / -1' }}>
            <label className="ai-label" htmlFor="prof-desc">Profile Description</label>
            <input
              id="prof-desc"
              className="ai-input"
              value={form.description}
              onChange={(e) => setForm({ ...form, description: e.target.value })}
              placeholder="Short summary of reporting voice preference"
            />
          </div>
          <div>
            <label className="ai-label" htmlFor="prof-term">Preferred Terminology</label>
            <input
              id="prof-term"
              className="ai-input"
              value={form.preferred_terminology}
              onChange={(e) => setForm({ ...form, preferred_terminology: e.target.value })}
            />
          </div>
          <div>
            <label className="ai-label" htmlFor="prof-rec">Recommendation Wording</label>
            <input
              id="prof-rec"
              className="ai-input"
              value={form.recommendation_wording}
              onChange={(e) => setForm({ ...form, recommendation_wording: e.target.value })}
            />
          </div>
          <div style={{ gridColumn: '1 / -1' }}>
            <label className="ai-label" htmlFor="prof-inst">Custom Reporting Instructions</label>
            <textarea
              id="prof-inst"
              className="ai-textarea"
              rows={2}
              value={form.custom_instructions}
              onChange={(e) => setForm({ ...form, custom_instructions: e.target.value })}
            />
          </div>
        </div>

        <div className="ai-row" style={{ justifyContent: 'flex-end' }}>
          <button type="submit" className="btn-primary ai-btn-sm" disabled={loading}>
            {editingId ? 'Save Changes (Bump Version)' : 'Create Profile'}
          </button>
        </div>
      </form>
    </div>
  );
};
