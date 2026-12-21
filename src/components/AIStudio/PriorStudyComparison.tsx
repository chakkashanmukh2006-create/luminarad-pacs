import React, { useState } from 'react';
import { GitCompare, ArrowUpRight, ArrowDownRight, Minus, RefreshCw } from 'lucide-react';
import type { ClinicalStudy } from '../../types';
import type { PriorComparisonResult } from '../../types/ai';
import { AIApiError, LuminaRadAPI } from '../../services/api';
import './aiStudioStyles.css';

interface PriorStudyComparisonProps {
  study: ClinicalStudy;
}

export const PriorStudyComparison: React.FC<PriorStudyComparisonProps> = ({ study }) => {
  const defaultCurrentMeas = study.boundingBoxes[0]
    ? {
        label: study.boundingBoxes[0].label,
        diameter_mm: study.boundingBoxes[0].diameterMm,
      }
    : { label: 'Primary finding', diameter_mm: 7.2 };

  const [priorDate, setPriorDate] = useState('2026-06-01');
  const [priorLabel, setPriorLabel] = useState(defaultCurrentMeas.label);
  const [priorMm, setPriorMm] = useState(
    String(Math.max(1, Number((defaultCurrentMeas.diameter_mm * 0.78).toFixed(1))))
  );
  const [includePrior, setIncludePrior] = useState(true);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [result, setResult] = useState<PriorComparisonResult | null>(null);

  const handleCompare = async () => {
    setLoading(true);
    setError(null);
    try {
      const parsedPriorMm = Number(priorMm);
      const resp = await LuminaRadAPI.ai.compareStudies({
        current_body_part: study.bodyPart,
        current_date: study.metadata.studyDate,
        current_findings: study.findings,
        current_measurements: study.boundingBoxes.map((b) => ({
          label: b.label,
          diameter_mm: b.diameterMm > 0 ? b.diameterMm : undefined,
        })),
        prior_study: includePrior
          ? {
              id: `SYN-PRIOR-${study.id}`,
              bodyPart: study.bodyPart,
              modality: study.modality,
              studyDate: priorDate,
              findings: study.findings.slice(1),
              measurements:
                Number.isFinite(parsedPriorMm) && parsedPriorMm > 0
                  ? [{ label: priorLabel, diameter_mm: parsedPriorMm }]
                  : [],
            }
          : null,
      });
      setResult(resp);
    } catch (err) {
      setError(
        err instanceof AIApiError ? `${err.errorCode}: ${err.message}` : 'Failed to run prior-study comparison.'
      );
    } finally {
      setLoading(false);
    }
  };

  return (
    <div className="ai-card">
      <div className="ai-card-header">
        <div>
          <div className="ai-card-title">
            <GitCompare size={16} color="var(--cyan-bright)" />
            <span>Previous Study Comparison (Omni Unchanged)</span>
          </div>
          <div className="ai-card-subtitle">
            Computes exact interval deltas from supplied synthetic priors — never fabricates missing prior values.
          </div>
        </div>
        <button type="button" className="btn-primary ai-btn-sm" onClick={handleCompare} disabled={loading}>
          <GitCompare size={14} />
          <span>{loading ? 'Comparing...' : 'Run Comparison'}</span>
        </button>
      </div>

      <label htmlFor="prior-include-checkbox" style={{ display: 'flex', alignItems: 'center', gap: 7, fontSize: '0.8rem', color: 'var(--text-secondary)' }}>
        <input
          id="prior-include-checkbox"
          name="includePrior"
          type="checkbox"
          checked={includePrior}
          onChange={(e) => setIncludePrior(e.target.checked)}
        />
        <span>Supply synthetic prior measurement for comparison testing</span>
      </label>

      {includePrior && (
        <div className="ai-grid-2">
          <div>
            <label className="ai-label" htmlFor="prior-study-date">Prior Study Date</label>
            <input id="prior-study-date" name="priorStudyDate" className="ai-input font-mono" value={priorDate} onChange={(e) => setPriorDate(e.target.value)} />
          </div>
          <div>
            <label className="ai-label" htmlFor="prior-diameter-mm">Prior Diameter (mm)</label>
            <input
              id="prior-diameter-mm"
              name="priorDiameterMm"
              type="number"
              step="0.1"
              min="0.1"
              className="ai-input font-mono"
              value={priorMm}
              onChange={(e) => setPriorMm(e.target.value)}
            />
          </div>
          <div style={{ gridColumn: '1 / -1' }}>
            <label className="ai-label" htmlFor="prior-measurement-label">Prior Measurement Label</label>
            <input id="prior-measurement-label" name="priorMeasurementLabel" className="ai-input" value={priorLabel} onChange={(e) => setPriorLabel(e.target.value)} />
          </div>
        </div>
      )}

      {error && (
        <div className="ai-error-box">
          <span>{error}</span>
          <button type="button" className="btn-secondary ai-btn-sm" onClick={handleCompare}>
            <RefreshCw size={12} /> Retry
          </button>
        </div>
      )}

      {!result ? (
        <div className="ai-empty-state">
          Click <strong>Run Comparison</strong> to compute exact measurement differences, percentage change, and carried-forward unchanged findings.
        </div>
      ) : (
        <div style={{ display: 'flex', flexDirection: 'column', gap: 12 }}>
          <div className="ai-row">
            <span className="badge badge-cyan">Status: {result.comparison_status}</span>
            {result.months_between !== null && result.months_between !== undefined && (
              <span className="badge badge-purple">Interval: {result.months_between} mo</span>
            )}
          </div>

          {result.measurement_deltas.length > 0 && (
            <div style={{ display: 'flex', flexDirection: 'column', gap: 8 }}>
              <span className="ai-label">Measurement Deltas</span>
              {result.measurement_deltas.map((d, idx) => (
                <div key={idx} className="ai-citation-card">
                  <div className="ai-row" style={{ justifyContent: 'space-between' }}>
                    <strong>{d.label}</strong>
                    <span
                      className={`badge ${
                        d.status === 'INCREASED'
                          ? 'ai-pill-block'
                          : d.status === 'DECREASED'
                          ? 'ai-pill-pass'
                          : d.status === 'UNCHANGED'
                          ? 'badge-cyan'
                          : 'ai-pill-warn'
                      }`}
                    >
                      {d.status === 'INCREASED' && <ArrowUpRight size={12} />}
                      {d.status === 'DECREASED' && <ArrowDownRight size={12} />}
                      {d.status === 'UNCHANGED' && <Minus size={12} />}
                      <span>{d.status}</span>
                    </span>
                  </div>
                  <div className="font-mono" style={{ fontSize: '0.76rem' }}>
                    Prior: {d.prior_mm ?? 'N/A'} mm → Current: {d.current_mm ?? 'N/A'} mm
                    {d.delta_mm !== null && d.delta_mm !== undefined ? ` | Δ ${d.delta_mm > 0 ? '+' : ''}${d.delta_mm} mm` : ''}
                    {d.percent_change !== null && d.percent_change !== undefined
                      ? ` (${d.percent_change > 0 ? '+' : ''}${d.percent_change}%)`
                      : ''}
                  </div>
                  {d.note && <div style={{ color: 'var(--amber-warn)', fontSize: '0.74rem' }}>{d.note}</div>}
                </div>
              ))}
            </div>
          )}

          {result.summary_statements.length > 0 && (
            <div style={{ fontSize: '0.8rem', color: 'var(--text-primary)' }}>
              <span className="ai-label">Summary Statements</span>
              <ul style={{ paddingLeft: 18 }}>
                {result.summary_statements.map((s, i) => (
                  <li key={i}>{s}</li>
                ))}
              </ul>
            </div>
          )}

          <div className="ai-grid-2">
            <div className="ai-stat-tile">
              <span className="ai-stat-label">Carried Forward (Unchanged)</span>
              <span className="ai-stat-value">{result.carried_forward_unchanged.length}</span>
            </div>
            <div className="ai-stat-tile">
              <span className="ai-stat-label">New / Resolved Findings</span>
              <span className="ai-stat-value">
                {result.new_findings.length} / {result.resolved_findings.length}
              </span>
            </div>
          </div>
        </div>
      )}
    </div>
  );
};
