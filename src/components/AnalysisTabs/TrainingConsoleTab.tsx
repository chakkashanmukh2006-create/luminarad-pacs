import React, { useCallback, useEffect, useState } from 'react';
import {
  CheckCircle2,
  Cpu,
  Database,
  FileCheck2,
  RefreshCw,
  AlertTriangle,
  LineChart,
  Layers,
} from 'lucide-react';
import type { DLArtifactsResponse, DLTrainingEpoch } from '../../types/ai';
import { AIApiError, LuminaRadAPI } from '../../services/api';
import '../AIStudio/aiStudioStyles.css';

interface TrainingConsoleTabProps {
  onSelectStudyById?: (studyId: string) => void;
}

function buildPolyline(
  points: Array<{ x: number; y: number }>,
  width: number,
  height: number,
  pad: number,
  yMin: number,
  yMax: number,
  xMin: number,
  xMax: number
): string {
  const xSpan = Math.max(xMax - xMin, 1e-6);
  const ySpan = Math.max(yMax - yMin, 1e-6);
  return points
    .map((p) => {
      const px = pad + ((p.x - xMin) / xSpan) * (width - pad * 2);
      const py = height - pad - ((p.y - yMin) / ySpan) * (height - pad * 2);
      return `${px.toFixed(1)},${py.toFixed(1)}`;
    })
    .join(' ');
}

const MiniLineChart: React.FC<{
  title: string;
  series: Array<{ label: string; color: string; points: Array<{ x: number; y: number }> }>;
  yMin: number;
  yMax: number;
  xLabel: string;
}> = ({ title, series, yMin, yMax, xLabel }) => {
  const width = 360;
  const height = 165;
  const pad = 28;
  const allX = series.flatMap((s) => s.points.map((p) => p.x));
  const xMin = allX.length ? Math.min(...allX) : 0;
  const xMax = allX.length ? Math.max(...allX) : 1;

  return (
    <div className="ai-citation-card" style={{ borderLeftColor: 'var(--cyan-primary)' }}>
      <div className="ai-row" style={{ justifyContent: 'space-between' }}>
        <strong style={{ fontSize: '0.8rem' }}>{title}</strong>
        <div className="ai-row" style={{ gap: 8 }}>
          {series.map((s) => (
            <span key={s.label} style={{ fontSize: '0.7rem', color: s.color }}>
              ● {s.label}
            </span>
          ))}
        </div>
      </div>
      <svg viewBox={`0 0 ${width} ${height}`} style={{ width: '100%', height: 'auto', display: 'block' }}>
        <rect x={pad} y={pad} width={width - pad * 2} height={height - pad * 2} fill="#F8FAFC" stroke="#CBD5E1" />
        <text x={4} y={pad + 8} fill="#475569" fontSize="9">{yMax.toFixed(2)}</text>
        <text x={4} y={height - pad} fill="#475569" fontSize="9">{yMin.toFixed(2)}</text>
        <text x={width / 2} y={height - 6} fill="#475569" fontSize="9" textAnchor="middle">{xLabel}</text>
        {series.map((s) => (
          <polyline
            key={s.label}
            fill="none"
            stroke={s.color}
            strokeWidth="2.2"
            points={buildPolyline(s.points, width, height, pad, yMin, yMax, xMin, xMax)}
          />
        ))}
      </svg>
    </div>
  );
};

export const TrainingConsoleTab: React.FC<TrainingConsoleTabProps> = () => {
  const [data, setData] = useState<DLArtifactsResponse | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const loadArtifacts = useCallback(async () => {
    setLoading(true);
    setError(null);
    try {
      const resp = await LuminaRadAPI.ai.getDLArtifacts();
      setData(resp);
    } catch (err) {
      setError(
        err instanceof AIApiError
          ? `${err.errorCode}: ${err.message}`
          : 'Could not load saved DL-2 training artifacts from backend (:8008).'
      );
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    void loadArtifacts();
  }, [loadArtifacts]);

  const epochs: DLTrainingEpoch[] = data?.training_history || [];
  const cfg = data?.model_config;
  const ds = data?.dataset_report;
  const test = data?.metrics?.test_metrics;
  const cm = data?.confusion_matrix?.test;
  const maxLoss = epochs.length
    ? Math.max(0.2, ...epochs.flatMap((e) => [e.train_loss, e.val_loss]))
    : 1;

  return (
    <div style={{ padding: 20, display: 'flex', flexDirection: 'column', gap: 16 }}>
      <div className="ai-card">
        <div className="ai-card-header">
          <div>
            <div className="ai-card-title">
              <Cpu size={17} color="var(--purple-ai)" />
              <span>DenseNet-121 Real Training &amp; Evaluation Artifacts</span>
            </div>
            <div className="ai-card-subtitle">
              Reads actual saved Phase DL-2 JSON files from <code>backend/ml/artifacts/</code> — zero simulated training or hardcoded metrics.
            </div>
          </div>
          <button type="button" className="btn-secondary ai-btn-sm" onClick={() => void loadArtifacts()} disabled={loading}>
            <RefreshCw size={12} /> {loading ? 'Loading...' : 'Reload Artifacts'}
          </button>
        </div>

        <div className="ai-draft-banner">
          <AlertTriangle size={14} />
          <span>
            {cfg?.disclaimer ||
              'Educational pediatric chest X-ray classification experiment (Kermany et al., 2018). NOT clinically validated.'}
          </span>
        </div>

        {error && (
          <div className="ai-error-box">
            <span>{error}</span>
            <button type="button" className="btn-secondary ai-btn-sm" onClick={() => void loadArtifacts()}>
              Retry
            </button>
          </div>
        )}

        {loading && !data ? (
          <div className="ai-skeleton" style={{ height: 110 }} />
        ) : !data ? (
          <div className="ai-empty-state">No artifact data loaded.</div>
        ) : (
          <>
            {/* Checkpoint & Model Summary */}
            <div className="ai-grid-4">
              <div className="ai-stat-tile">
                <span className="ai-stat-label">Architecture</span>
                <span className="ai-stat-value" style={{ fontSize: '0.92rem' }}>
                  {cfg?.architecture || data.status.architecture || 'Unavailable'}
                </span>
              </div>
              <div className="ai-stat-tile">
                <span className="ai-stat-label">Checkpoint Status</span>
                <span className="ai-stat-value" style={{ fontSize: '0.84rem', color: data.status.available ? 'var(--status-success)' : 'var(--status-critical)' }}>
                  {data.status.available ? `PRESENT (${(data.status.checkpoint_size_bytes / 1024 / 1024).toFixed(1)} MB)` : 'MISSING'}
                </span>
              </div>
              <div className="ai-stat-tile">
                <span className="ai-stat-label">Device / Best Epoch</span>
                <span className="ai-stat-value" style={{ fontSize: '0.88rem' }}>
                  {cfg?.device_used || 'N/A'} • Ep {cfg?.checkpoint?.best_epoch ?? 'N/A'}
                </span>
              </div>
              <div className="ai-stat-tile">
                <span className="ai-stat-label">Val Threshold (Youden J)</span>
                <span className="ai-stat-value" style={{ fontSize: '0.92rem' }}>
                  {cfg?.selected_validation_threshold?.toFixed(4) ?? 'N/A'}
                </span>
              </div>
            </div>

            {/* Dataset Summary */}
            {ds?.prepared_counts && (
              <div className="ai-citation-card" style={{ borderLeftColor: 'var(--purple-ai)' }}>
                <div className="ai-row" style={{ justifyContent: 'space-between' }}>
                  <span style={{ display: 'inline-flex', alignItems: 'center', gap: 6, fontWeight: 700 }}>
                    <Database size={14} /> {ds.dataset?.name || 'Prepared Dataset'}
                  </span>
                  <span className="badge badge-cyan">{ds.dataset?.license || 'CC BY 4.0'}</span>
                </div>
                <div className="font-mono" style={{ fontSize: '0.75rem' }}>
                  Train: {ds.prepared_counts.train} (N={ds.class_distribution?.train?.NORMAL}, P={ds.class_distribution?.train?.PNEUMONIA}) •
                  Val: {ds.prepared_counts.val} (N={ds.class_distribution?.val?.NORMAL}, P={ds.class_distribution?.val?.PNEUMONIA}) •
                  Test: {ds.prepared_counts.test} (N={ds.class_distribution?.test?.NORMAL}, P={ds.class_distribution?.test?.PNEUMONIA})
                </div>
                <div style={{ fontSize: '0.72rem', color: 'var(--text-muted)' }}>
                  DOI: {ds.dataset?.doi} • Seed: {ds.seed} • Checkpoint SHA-256: <code className="font-mono">{data.status.checkpoint_sha256?.slice(0, 16) || 'N/A'}…</code>
                </div>
              </div>
            )}

            {/* Held-Out Official Test Metrics */}
            {test && (
              <div>
                <div className="ai-label" style={{ display: 'inline-flex', alignItems: 'center', gap: 6 }}>
                  <FileCheck2 size={13} /> Held-Out Official Test Metrics ({test.support.total} images, evaluated ONCE)
                </div>
                <div className="ai-grid-4">
                  <div className="ai-stat-tile">
                    <span className="ai-stat-label">Test AUROC</span>
                    <span className="ai-stat-value">{test.auroc !== null ? test.auroc.toFixed(4) : 'N/A'}</span>
                  </div>
                  <div className="ai-stat-tile">
                    <span className="ai-stat-label">Test AUPRC</span>
                    <span className="ai-stat-value">{test.auprc !== null ? test.auprc.toFixed(4) : 'N/A'}</span>
                  </div>
                  <div className="ai-stat-tile">
                    <span className="ai-stat-label">Sensitivity (Recall)</span>
                    <span className="ai-stat-value">{test.sensitivity !== null ? test.sensitivity.toFixed(4) : 'N/A'}</span>
                  </div>
                  <div className="ai-stat-tile">
                    <span className="ai-stat-label">Specificity</span>
                    <span className="ai-stat-value">{test.specificity !== null ? test.specificity.toFixed(4) : 'N/A'}</span>
                  </div>
                  <div className="ai-stat-tile">
                    <span className="ai-stat-label">Accuracy</span>
                    <span className="ai-stat-value">{test.accuracy.toFixed(4)}</span>
                  </div>
                  <div className="ai-stat-tile">
                    <span className="ai-stat-label">Precision</span>
                    <span className="ai-stat-value">{test.precision.toFixed(4)}</span>
                  </div>
                  <div className="ai-stat-tile">
                    <span className="ai-stat-label">F1 Score</span>
                    <span className="ai-stat-value">{test.f1.toFixed(4)}</span>
                  </div>
                  <div className="ai-stat-tile">
                    <span className="ai-stat-label">Training Time</span>
                    <span className="ai-stat-value">{cfg?.training_duration_sec ? `${(cfg.training_duration_sec / 60).toFixed(1)}m` : 'N/A'}</span>
                  </div>
                </div>
              </div>
            )}

            {/* Actual Curves from JSON */}
            {epochs.length > 0 && (
              <div className="ai-grid-2">
                <MiniLineChart
                  title="Training vs Validation Loss"
                  xLabel="Epoch"
                  yMin={0}
                  yMax={Number((maxLoss * 1.08).toFixed(2))}
                  series={[
                    { label: 'Train Loss', color: '#2563EB', points: epochs.map((e) => ({ x: e.epoch, y: e.train_loss })) },
                    { label: 'Val Loss', color: '#E11D48', points: epochs.map((e) => ({ x: e.epoch, y: e.val_loss })) },
                  ]}
                />
                <MiniLineChart
                  title="Validation AUROC & Accuracy@0.5"
                  xLabel="Epoch"
                  yMin={0.7}
                  yMax={1.0}
                  series={[
                    { label: 'Val AUROC', color: '#0B2545', points: epochs.map((e) => ({ x: e.epoch, y: e.val_auroc })) },
                    { label: 'Val Acc', color: '#059669', points: epochs.map((e) => ({ x: e.epoch, y: e.val_acc_at_0_5 })) },
                  ]}
                />
              </div>
            )}

            {/* Confusion Matrix & ROC Curve */}
            <div className="ai-grid-2">
              {cm && (
                <div className="ai-citation-card" style={{ borderLeftColor: 'var(--emerald-success)' }}>
                  <div style={{ display: 'inline-flex', alignItems: 'center', gap: 6, fontWeight: 700, marginBottom: 6 }}>
                    <Layers size={14} /> Held-Out Test Confusion Matrix
                  </div>
                  <table style={{ width: '100%', borderCollapse: 'collapse', fontSize: '0.78rem', fontFamily: 'var(--font-mono)' }}>
                    <thead>
                      <tr>
                        <th style={{ textAlign: 'left', padding: 6, color: 'var(--text-muted)' }}>Actual \ Pred</th>
                        <th style={{ padding: 6 }}>NORMAL</th>
                        <th style={{ padding: 6 }}>PNEUMONIA</th>
                      </tr>
                    </thead>
                    <tbody>
                      <tr>
                        <td style={{ padding: 6, fontWeight: 700 }}>NORMAL</td>
                        <td style={{ padding: 8, textAlign: 'center', background: 'rgba(16,185,129,0.16)' }}>TN: {cm.tn}</td>
                        <td style={{ padding: 8, textAlign: 'center', background: 'rgba(244,63,94,0.14)' }}>FP: {cm.fp}</td>
                      </tr>
                      <tr>
                        <td style={{ padding: 6, fontWeight: 700 }}>PNEUMONIA</td>
                        <td style={{ padding: 8, textAlign: 'center', background: 'rgba(244,63,94,0.14)' }}>FN: {cm.fn}</td>
                        <td style={{ padding: 8, textAlign: 'center', background: 'rgba(16,185,129,0.16)' }}>TP: {cm.tp}</td>
                      </tr>
                    </tbody>
                  </table>
                </div>
              )}

              {data.roc_curve && (
                <MiniLineChart
                  title="ROC Curve (Val vs Held-Out Test)"
                  xLabel="False Positive Rate (1 - Specificity)"
                  yMin={0}
                  yMax={1}
                  series={[
                    {
                      label: `Val (${data.roc_curve.validation_auroc !== null ? data.roc_curve.validation_auroc.toFixed(3) : 'N/A'})`,
                      color: '#0B2545',
                      points: data.roc_curve.validation_points.map((p) => ({ x: p.fpr, y: p.tpr })),
                    },
                    {
                      label: `Test (${data.roc_curve.test_auroc !== null ? data.roc_curve.test_auroc.toFixed(3) : 'N/A'})`,
                      color: '#2563EB',
                      points: data.roc_curve.test_points.map((p) => ({ x: p.fpr, y: p.tpr })),
                    },
                  ]}
                />
              )}
            </div>

            {/* Epoch Table */}
            {epochs.length > 0 && (
              <div style={{ overflowX: 'auto' }}>
                <div className="ai-label" style={{ display: 'inline-flex', alignItems: 'center', gap: 6 }}>
                  <LineChart size={13} /> Actual Epoch History ({epochs.length} epochs)
                </div>
                <table style={{ width: '100%', borderCollapse: 'collapse', fontSize: '0.75rem', fontFamily: 'var(--font-mono)' }}>
                  <thead>
                    <tr style={{ borderBottom: '1px solid var(--border-subtle)', color: 'var(--text-secondary)' }}>
                      <th style={{ padding: 6, textAlign: 'left' }}>Ep</th>
                      <th style={{ padding: 6, textAlign: 'left' }}>Stage</th>
                      <th style={{ padding: 6, textAlign: 'right' }}>Train Loss</th>
                      <th style={{ padding: 6, textAlign: 'right' }}>Val Loss</th>
                      <th style={{ padding: 6, textAlign: 'right' }}>Val Acc</th>
                      <th style={{ padding: 6, textAlign: 'right' }}>Val AUROC</th>
                      <th style={{ padding: 6, textAlign: 'right' }}>Time</th>
                      <th style={{ padding: 6, textAlign: 'center' }}>Best</th>
                    </tr>
                  </thead>
                  <tbody>
                    {epochs.map((e) => (
                      <tr key={e.epoch} style={{ borderBottom: '1px solid rgba(148,163,184,0.1)' }}>
                        <td style={{ padding: 6 }}>{e.epoch}</td>
                        <td style={{ padding: 6 }}>{e.stage}</td>
                        <td style={{ padding: 6, textAlign: 'right' }}>{e.train_loss.toFixed(4)}</td>
                        <td style={{ padding: 6, textAlign: 'right' }}>{e.val_loss.toFixed(4)}</td>
                        <td style={{ padding: 6, textAlign: 'right' }}>{e.val_acc_at_0_5.toFixed(4)}</td>
                        <td style={{ padding: 6, textAlign: 'right' }}>{e.val_auroc.toFixed(4)}</td>
                        <td style={{ padding: 6, textAlign: 'right' }}>{e.duration_sec.toFixed(1)}s</td>
                        <td style={{ padding: 6, textAlign: 'center' }}>
                          {e.is_best ? <CheckCircle2 size={13} color="#059669" /> : ''}
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            )}
          </>
        )}
      </div>
    </div>
  );
};
