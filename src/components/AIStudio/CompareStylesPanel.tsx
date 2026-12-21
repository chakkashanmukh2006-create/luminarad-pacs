import React, { useEffect, useState } from 'react';
import { Columns2, ShieldCheck, AlertTriangle, RefreshCw } from 'lucide-react';
import type { ClinicalStudy } from '../../types';
import type { CompareStylesResponse, LLMMode, RadiologistProfile } from '../../types/ai';
import { AIApiError, LuminaRadAPI } from '../../services/api';
import './aiStudioStyles.css';

interface CompareStylesPanelProps {
  study: ClinicalStudy;
  findingsText: string;
}

export const CompareStylesPanel: React.FC<CompareStylesPanelProps> = ({ study, findingsText }) => {
  const [profiles, setProfiles] = useState<RadiologistProfile[]>([]);
  const [leftId, setLeftId] = useState('dr-ananya-rao');
  const [rightId, setRightId] = useState('dr-arjun-mehta');
  const [llmMode, setLlmMode] = useState<LLMMode>('auto');
  const [localFindings, setLocalFindings] = useState(findingsText || study.findings.join('\n'));
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [data, setData] = useState<CompareStylesResponse | null>(null);

  useEffect(() => {
    setLocalFindings(findingsText || study.findings.join('\n'));
  }, [study.id, findingsText, study.findings]);

  useEffect(() => {
    LuminaRadAPI.ai
      .listProfiles(false)
      .then((list) => {
        setProfiles(list);
        if (list.length >= 2) {
          setLeftId((curr) => (list.some((p) => p.id === curr) ? curr : list[0].id));
          setRightId((curr) => (list.some((p) => p.id === curr) ? curr : list[1].id));
        }
      })
      .catch(() => {});
  }, []);

  const handleCompare = async () => {
    const lines = localFindings
      .split('\n')
      .map((l) => l.trim())
      .filter(Boolean);
    if (lines.length === 0) {
      setError('Enter at least one confirmed structured finding line before comparing styles.');
      return;
    }
    setLoading(true);
    setError(null);
    try {
      const resp = await LuminaRadAPI.ai.compareStyles({
        study_id: study.id,
        study_body_part: study.bodyPart,
        study_modality: study.modality,
        current_study_date: study.metadata.studyDate,
        findings: lines,
        measurements: study.boundingBoxes.map((b) => ({
          label: b.label,
          diameter_mm: b.diameterMm > 0 ? b.diameterMm : undefined,
        })),
        profile_ids: [leftId, rightId],
        llm_mode: llmMode,
        use_rag: true,
      });
      setData(resp);
    } catch (err) {
      setError(
        err instanceof AIApiError ? `${err.errorCode}: ${err.message}` : 'Comparison request failed.'
      );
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
              <Columns2 size={16} color="var(--cyan-bright)" />
              <span>Compare Reporting Styles (Side-by-Side)</span>
            </div>
            <div className="ai-card-subtitle">
              Both profiles receive the exact same structured findings — style changes never add, remove, or alter clinical facts.
            </div>
          </div>
          <button type="button" className="btn-primary ai-btn-sm" onClick={() => void handleCompare()} disabled={loading}>
            <Columns2 size={14} />
            <span>{loading ? 'Generating...' : 'Compare Profiles'}</span>
          </button>
        </div>

        <div className="ai-draft-banner">
          <AlertTriangle size={14} />
          <span>Neither comparison report is automatically signed or approved. Both remain editable drafts.</span>
        </div>

        <div className="ai-grid-2">
          <div>
            <label className="ai-label" htmlFor="cmp-left-profile">Profile A</label>
            <select id="cmp-left-profile" className="ai-select" value={leftId} onChange={(e) => setLeftId(e.target.value)}>
              {profiles.map((p) => (
                <option key={p.id} value={p.id}>
                  {p.display_name} ({p.reporting_style})
                </option>
              ))}
            </select>
          </div>
          <div>
            <label className="ai-label" htmlFor="cmp-right-profile">Profile B</label>
            <select id="cmp-right-profile" className="ai-select" value={rightId} onChange={(e) => setRightId(e.target.value)}>
              {profiles.map((p) => (
                <option key={p.id} value={p.id}>
                  {p.display_name} ({p.reporting_style})
                </option>
              ))}
            </select>
          </div>
        </div>

        <div className="ai-grid-2">
          <div>
            <label className="ai-label" htmlFor="cmp-mode">Provider Mode</label>
            <select id="cmp-mode" className="ai-select" value={llmMode} onChange={(e) => setLlmMode(e.target.value as LLMMode)}>
              <option value="auto">Auto (Gemini if configured, else Offline)</option>
              <option value="offline">Offline Hybrid</option>
              <option value="gemini">Gemini (with offline fallback)</option>
            </select>
          </div>
          <div style={{ display: 'flex', alignItems: 'flex-end', fontSize: '0.75rem', color: 'var(--text-secondary)' }}>
            Active study: <strong className="font-mono" style={{ marginLeft: 6 }}>{study.modality} {study.bodyPart}</strong>
          </div>
        </div>

        <div>
          <label className="ai-label" htmlFor="cmp-findings">Shared Clinician-Confirmed Findings (sent identically to both profiles)</label>
          <textarea
            id="cmp-findings"
            className="ai-textarea"
            rows={4}
            value={localFindings}
            onChange={(e) => setLocalFindings(e.target.value)}
          />
        </div>

        {error && (
          <div className="ai-error-box">
            <span>{error}</span>
            <button type="button" className="btn-secondary ai-btn-sm" onClick={() => void handleCompare()}>
              <RefreshCw size={12} /> Retry
            </button>
          </div>
        )}
      </div>

      {data && (
        <>
          <div className="ai-success-box">
            <ShieldCheck size={15} />
            <span>
              Identical Findings Verified (SHA-256: <code className="font-mono">{data.findings_sha256.slice(0, 12)}…</code>)
              {' '}• Delta: <strong>{data.style_diff_summary.word_count_delta >= 0 ? `+${data.style_diff_summary.word_count_delta}` : data.style_diff_summary.word_count_delta} words</strong>,{' '}
              <strong>{data.style_diff_summary.line_count_delta >= 0 ? `+${data.style_diff_summary.line_count_delta}` : data.style_diff_summary.line_count_delta} lines</strong>
              {' '}• Auto-approved: <strong>NO</strong>
            </span>
          </div>

          <div className="ai-grid-2">
            {data.comparisons.map((cmp) => (
              <div key={cmp.profile_id} className="ai-card">
                <div className="ai-card-header">
                  <div>
                    <div className="ai-card-title">{cmp.profile.display_name}</div>
                    <div className="ai-card-subtitle">
                      {cmp.profile.reporting_style} • v{cmp.profile.version} • {cmp.word_count} words • {cmp.line_count} lines
                    </div>
                  </div>
                  <span
                    className={`badge ${
                      cmp.result.guardrail_audit.overall_status === 'PASS'
                        ? 'ai-pill-pass'
                        : cmp.result.guardrail_audit.overall_status === 'WARN'
                        ? 'ai-pill-warn'
                        : 'ai-pill-block'
                    }`}
                  >
                    Audit: {cmp.result.guardrail_audit.overall_status}
                  </span>
                </div>
                <textarea
                  className="ai-textarea ai-draft-textarea"
                  readOnly
                  rows={11}
                  value={cmp.result.impression_text}
                />
                <div style={{ fontSize: '0.73rem', color: 'var(--text-muted)' }}>
                  Source: <code>{cmp.result.generation_source}</code> • Status: <code>{cmp.approval_status}</code>
                </div>
              </div>
            ))}
          </div>
        </>
      )}
    </div>
  );
};
