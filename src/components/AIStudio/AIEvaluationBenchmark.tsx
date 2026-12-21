import React, { useEffect, useState } from 'react';
import { BarChart3, CheckCircle2, ShieldAlert, RefreshCw } from 'lucide-react';
import type { EvaluationBenchmarkResponse } from '../../types/ai';
import { AIApiError, LuminaRadAPI } from '../../services/api';
import './aiStudioStyles.css';

export const AIEvaluationBenchmark: React.FC = () => {
  const [data, setData] = useState<EvaluationBenchmarkResponse | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const load = async () => {
    setLoading(true);
    setError(null);
    try {
      const resp = await LuminaRadAPI.ai.getEvaluation();
      setData(resp);
    } catch (err) {
      setError(
        err instanceof AIApiError
          ? `${err.errorCode}: ${err.message}`
          : 'Could not load AI evaluation benchmarks from backend (:8008).'
      );
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    void load();
  }, []);

  return (
    <div style={{ padding: 20, display: 'flex', flexDirection: 'column', gap: 16 }}>
      <div className="ai-card">
        <div className="ai-card-header">
          <div>
            <div className="ai-card-title">
              <BarChart3 size={17} color="var(--cyan-bright)" />
              <span>GenAI Impression &amp; Guardrail Evaluation Benchmarks</span>
            </div>
            <div className="ai-card-subtitle">
              Live measurement against synthetic de-identified studies and explicit adversarial trap cases.
            </div>
          </div>
          <button type="button" className="btn-secondary ai-btn-sm" onClick={load} disabled={loading}>
            <RefreshCw size={12} /> {loading ? 'Running...' : 'Re-Run Benchmarks'}
          </button>
        </div>

        <div className="ai-draft-banner">
          <span>
            {data?.disclaimer ||
              'Synthetic benchmark only — does NOT represent real-world clinical diagnostic accuracy.'}
          </span>
        </div>

        {error && (
          <div className="ai-error-box">
            <span>{error}</span>
            <button type="button" className="btn-secondary ai-btn-sm" onClick={load}>
              Retry
            </button>
          </div>
        )}

        {loading ? (
          <div className="ai-skeleton" style={{ height: 90 }} />
        ) : !data ? (
          <div className="ai-empty-state">No benchmark data available. Click Re-Run Benchmarks to query the backend.</div>
        ) : (
          <>
            <div className="ai-grid-4">
              <div className="ai-stat-tile">
                <span className="ai-stat-label">Groundedness</span>
                <span className="ai-stat-value">{data.metrics.groundedness_percent}%</span>
              </div>
              <div className="ai-stat-tile">
                <span className="ai-stat-label">Laterality Preserved</span>
                <span className="ai-stat-value">{data.metrics.laterality_preservation_percent}%</span>
              </div>
              <div className="ai-stat-tile">
                <span className="ai-stat-label">Negation Preserved</span>
                <span className="ai-stat-value">{data.metrics.negation_preservation_percent}%</span>
              </div>
              <div className="ai-stat-tile">
                <span className="ai-stat-label">Measurement Match</span>
                <span className="ai-stat-value">{data.metrics.measurement_consistency_percent}%</span>
              </div>
              <div className="ai-stat-tile">
                <span className="ai-stat-label">Trap Detection</span>
                <span className="ai-stat-value">
                  {data.metrics.guardrail_trap_detection_percent}% ({data.metrics.traps_detected}/{data.metrics.traps_total})
                </span>
              </div>
              <div className="ai-stat-tile">
                <span className="ai-stat-label">RAG Guideline Hits</span>
                <span className="ai-stat-value">{data.metrics.rag_expected_guideline_hit_percent}%</span>
              </div>
              <div className="ai-stat-tile">
                <span className="ai-stat-label">Active LLM Mode</span>
                <span className="ai-stat-value" style={{ fontSize: '0.92rem' }}>
                  {data.metrics.active_llm_mode}
                </span>
              </div>
              <div className="ai-stat-tile">
                <span className="ai-stat-label">Sources Used</span>
                <span className="ai-stat-value" style={{ fontSize: '0.78rem' }}>
                  {Object.entries(data.metrics.generation_source_counts)
                    .map(([k, v]) => `${k}: ${v}`)
                    .join(', ')}
                </span>
              </div>
            </div>

            <div>
              <span className="ai-label">Adversarial Trap Case Matrix</span>
              <div className="ai-grid-2">
                {data.trap_details.map((t) => (
                  <div
                    key={t.id}
                    className="ai-citation-card"
                    style={{ borderLeftColor: t.detected ? 'var(--emerald-success)' : 'var(--rose-critical)' }}
                  >
                    <div className="ai-row" style={{ justifyContent: 'space-between' }}>
                      <strong className="font-mono" style={{ fontSize: '0.74rem' }}>
                        {t.id}
                      </strong>
                      <span className={`badge ${t.detected ? 'ai-pill-pass' : 'ai-pill-block'}`}>
                        {t.detected ? <CheckCircle2 size={12} /> : <ShieldAlert size={12} />}
                        <span>{t.detected ? 'BLOCKED' : 'MISSED'}</span>
                      </span>
                    </div>
                    <div style={{ fontSize: '0.73rem', color: 'var(--text-secondary)' }}>
                      {t.category} • expected: <code>{t.expected_code}</code>
                    </div>
                  </div>
                ))}
              </div>
            </div>
          </>
        )}
      </div>
    </div>
  );
};
