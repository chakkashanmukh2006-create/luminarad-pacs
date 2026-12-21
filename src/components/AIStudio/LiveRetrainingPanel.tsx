import React, { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import {
  AlertTriangle,
  CheckCircle2,
  Cpu,
  Database,
  Play,
  RefreshCw,
  RotateCcw,
  ShieldCheck,
  Upload,
  XCircle,
  Loader2,
  Layers,
} from 'lucide-react';
import type {
  CheckpointListResponse,
  RetrainDatasetSummary,
  RetrainJobResponse,
  RetrainMetricsSummary,
} from '../../types/ai';
import { AIApiError, LuminaRadAPI } from '../../services/api';
import './aiStudioStyles.css';

const ACTIVE_JOB_STATUSES = new Set(['queued', 'running', 'evaluating']);

function formatMetric(value: number | null | undefined, digits = 4): string {
  if (value === null || value === undefined || Number.isNaN(value)) return 'N/A';
  return value.toFixed(digits);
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
  if (points.length === 0) return '';
  const xSpan = Math.max(xMax - xMin, 1e-6);
  const ySpan = Math.max(yMax - yMin, 1e-6);
  return points
    .map((p) => {
      const px = points.length === 1 ? width / 2 : pad + ((p.x - xMin) / xSpan) * (width - pad * 2);
      const py = height - pad - ((p.y - yMin) / ySpan) * (height - pad * 2);
      return `${px.toFixed(1)},${py.toFixed(1)}`;
    })
    .join(' ');
}

const LiveMetricChart: React.FC<{
  title: string;
  xLabel: string;
  yMin: number;
  yMax: number;
  totalEpochs: number;
  series: Array<{ label: string; color: string; points: Array<{ x: number; y: number }> }>;
}> = ({ title, xLabel, yMin, yMax, totalEpochs, series }) => {
  const width = 340;
  const height = 165;
  const pad = 30;
  const xMin = 1;
  const xMax = Math.max(totalEpochs, 2);
  const hasPoints = series.some((s) => s.points.length > 0);

  return (
    <div className="ai-citation-card" style={{ borderLeftColor: 'var(--blue-primary)' }}>
      <div className="ai-row" style={{ justifyContent: 'space-between', flexWrap: 'wrap' }}>
        <strong style={{ fontSize: '0.8rem', color: 'var(--navy)' }}>{title}</strong>
        <div className="ai-row" style={{ gap: 8 }}>
          {series.map((s) => (
            <span key={s.label} style={{ fontSize: '0.69rem', fontWeight: 600, color: s.color }}>
              ● {s.label}
            </span>
          ))}
        </div>
      </div>
      <svg viewBox={`0 0 ${width} ${height}`} style={{ width: '100%', height: 'auto', display: 'block' }}>
        <rect x={pad} y={pad} width={width - pad * 2} height={height - pad * 2} fill="#F8FAFC" stroke="#CBD5E1" />
        <line
          x1={pad}
          y1={height / 2}
          x2={width - pad}
          y2={height / 2}
          stroke="#E2E8F0"
          strokeDasharray="3 3"
        />
        <text x={4} y={pad + 8} fill="#475569" fontSize="9">{yMax.toFixed(2)}</text>
        <text x={4} y={height - pad} fill="#475569" fontSize="9">{yMin.toFixed(2)}</text>
        <text x={pad} y={height - 8} fill="#475569" fontSize="9">Ep 1</text>
        <text x={width - pad} y={height - 8} fill="#475569" fontSize="9" textAnchor="end">Ep {xMax}</text>
        <text x={width / 2} y={height - 8} fill="#475569" fontSize="9" textAnchor="middle">{xLabel}</text>

        {!hasPoints && (
          <text x={width / 2} y={height / 2 + 4} fill="#64748B" fontSize="10" textAnchor="middle">
            Waiting for first epoch metric...
          </text>
        )}

        {series.map((s) => {
          const pts = buildPolyline(s.points, width, height, pad, yMin, yMax, xMin, xMax);
          return (
            <g key={s.label}>
              {s.points.length >= 2 && (
                <polyline fill="none" stroke={s.color} strokeWidth="2.2" points={pts} />
              )}
              {s.points.map((p) => {
                const px =
                  s.points.length === 1
                    ? width / 2
                    : pad + ((p.x - xMin) / Math.max(xMax - xMin, 1e-6)) * (width - pad * 2);
                const py = height - pad - ((p.y - yMin) / Math.max(yMax - yMin, 1e-6)) * (height - pad * 2);
                return <circle key={`${s.label}-${p.x}`} cx={px} cy={py} r="3.2" fill={s.color} />;
              })}
            </g>
          );
        })}
      </svg>
    </div>
  );
};

const MetricsBlock: React.FC<{
  title: string;
  subtitle: string;
  metrics: RetrainMetricsSummary;
  accentColor: string;
}> = ({ title, subtitle, metrics, accentColor }) => (
  <div className="ai-citation-card" style={{ borderLeftColor: accentColor, gap: 10 }}>
    <div>
      <div style={{ fontWeight: 700, fontSize: '0.84rem', color: 'var(--navy)' }}>{title}</div>
      <div style={{ fontSize: '0.72rem', color: 'var(--text-muted)' }}>
        {subtitle} • Threshold: <code>{metrics.threshold.toFixed(4)}</code> • Support: {metrics.support.total} (N={metrics.support.normal}, P={metrics.support.pneumonia})
      </div>
    </div>

    <div className="ai-grid-4">
      <div className="ai-stat-tile">
        <span className="ai-stat-label">Accuracy</span>
        <span className="ai-stat-value" style={{ fontSize: '0.95rem' }}>{formatMetric(metrics.accuracy)}</span>
      </div>
      <div className="ai-stat-tile">
        <span className="ai-stat-label">Precision</span>
        <span className="ai-stat-value" style={{ fontSize: '0.95rem' }}>{formatMetric(metrics.precision)}</span>
      </div>
      <div className="ai-stat-tile">
        <span className="ai-stat-label">Recall / Sens</span>
        <span className="ai-stat-value" style={{ fontSize: '0.95rem' }}>{formatMetric(metrics.sensitivity)}</span>
      </div>
      <div className="ai-stat-tile">
        <span className="ai-stat-label">Specificity</span>
        <span className="ai-stat-value" style={{ fontSize: '0.95rem' }}>{formatMetric(metrics.specificity)}</span>
      </div>
      <div className="ai-stat-tile">
        <span className="ai-stat-label">F1 Score</span>
        <span className="ai-stat-value" style={{ fontSize: '0.95rem' }}>{formatMetric(metrics.f1)}</span>
      </div>
      <div className="ai-stat-tile">
        <span className="ai-stat-label">AUROC</span>
        <span className="ai-stat-value" style={{ fontSize: '0.95rem' }}>{formatMetric(metrics.auroc)}</span>
      </div>
      <div className="ai-stat-tile">
        <span className="ai-stat-label">AUPRC</span>
        <span className="ai-stat-value" style={{ fontSize: '0.95rem' }}>{formatMetric(metrics.auprc)}</span>
      </div>
      <div className="ai-stat-tile">
        <span className="ai-stat-label">TN / FP / FN / TP</span>
        <span className="ai-stat-value" style={{ fontSize: '0.78rem', fontFamily: 'var(--font-mono)' }}>
          {metrics.confusion_matrix.tn}/{metrics.confusion_matrix.fp}/{metrics.confusion_matrix.fn}/{metrics.confusion_matrix.tp}
        </span>
      </div>
    </div>

    <table style={{ width: '100%', borderCollapse: 'collapse', fontSize: '0.75rem', fontFamily: 'var(--font-mono)' }}>
      <thead>
        <tr>
          <th style={{ textAlign: 'left', padding: 5, color: 'var(--text-muted)' }}>Actual \ Pred</th>
          <th style={{ padding: 5 }}>NORMAL</th>
          <th style={{ padding: 5 }}>PNEUMONIA</th>
        </tr>
      </thead>
      <tbody>
        <tr>
          <td style={{ padding: 5, fontWeight: 700 }}>NORMAL</td>
          <td style={{ padding: 6, textAlign: 'center', background: 'rgba(16,185,129,0.14)' }}>
            TN: {metrics.confusion_matrix.tn}
          </td>
          <td style={{ padding: 6, textAlign: 'center', background: 'rgba(244,63,94,0.12)' }}>
            FP: {metrics.confusion_matrix.fp}
          </td>
        </tr>
        <tr>
          <td style={{ padding: 5, fontWeight: 700 }}>PNEUMONIA</td>
          <td style={{ padding: 6, textAlign: 'center', background: 'rgba(244,63,94,0.12)' }}>
            FN: {metrics.confusion_matrix.fn}
          </td>
          <td style={{ padding: 6, textAlign: 'center', background: 'rgba(16,185,129,0.14)' }}>
            TP: {metrics.confusion_matrix.tp}
          </td>
        </tr>
      </tbody>
    </table>

    {metrics.metric_notes && metrics.metric_notes.length > 0 && (
      <div style={{ fontSize: '0.72rem', color: '#92400E', background: '#FEF3C7', padding: '6px 9px', borderRadius: 6 }}>
        {metrics.metric_notes.join(' ')}
      </div>
    )}
  </div>
);

export const LiveRetrainingPanel: React.FC = () => {
  // Datasets & upload state
  const [datasets, setDatasets] = useState<RetrainDatasetSummary[]>([]);
  const [selectedDatasetId, setSelectedDatasetId] = useState<string>('');
  const [uploadFile, setUploadFile] = useState<File | null>(null);
  const [datasetName, setDatasetName] = useState('');
  const [valRatio, setValRatio] = useState(0.2);
  const [uploadSeed, setUploadSeed] = useState(42);
  const [uploading, setUploading] = useState(false);
  const [uploadError, setUploadError] = useState<string | null>(null);
  const [uploadSuccess, setUploadSuccess] = useState<string | null>(null);
  const fileInputRef = useRef<HTMLInputElement | null>(null);

  // Training config state (safe defaults for Mac M1 8 GB RAM)
  const [epochs, setEpochs] = useState(3);
  const [batchSize, setBatchSize] = useState<4 | 8 | 16 | 32>(8);
  const [learningRate, setLearningRate] = useState(0.0001);
  const [trainSeed, setTrainSeed] = useState(42);
  const [usePretrained, setUsePretrained] = useState(true);
  const [evalOriginalTest, setEvalOriginalTest] = useState(true);
  const [starting, setStarting] = useState(false);
  const [trainError, setTrainError] = useState<string | null>(null);

  // Live jobs & stream state
  const [jobs, setJobs] = useState<RetrainJobResponse[]>([]);
  const [activeJobId, setActiveJobId] = useState<string | null>(null);
  const [selectedJob, setSelectedJob] = useState<RetrainJobResponse | null>(null);
  const [streamMode, setStreamMode] = useState<'idle' | 'sse' | 'poll'>('idle');

  // Checkpoints state
  const [checkpoints, setCheckpoints] = useState<CheckpointListResponse | null>(null);
  const [ckptBusy, setCkptBusy] = useState<string | null>(null);
  const [ckptMessage, setCkptMessage] = useState<string | null>(null);
  const [ckptError, setCkptError] = useState<string | null>(null);

  const [initialLoading, setInitialLoading] = useState(true);

  const refreshAll = useCallback(async () => {
    try {
      const [dsResp, jobsResp, ckptResp] = await Promise.all([
        LuminaRadAPI.ai.listRetrainDatasets(),
        LuminaRadAPI.ai.listRetrainJobs(),
        LuminaRadAPI.ai.listCheckpoints(),
      ]);
      setDatasets(dsResp.datasets || []);
      setSelectedDatasetId((prev) => prev || dsResp.datasets?.[0]?.dataset_id || '');
      setJobs(jobsResp.jobs || []);
      setActiveJobId(jobsResp.active_job_id || null);
      setCheckpoints(ckptResp);
      setSelectedJob((prev) => {
        if (jobsResp.active_job_id) {
          return jobsResp.jobs.find((j) => j.job_id === jobsResp.active_job_id) || prev;
        }
        if (prev) {
          return jobsResp.jobs.find((j) => j.job_id === prev.job_id) || prev;
        }
        return jobsResp.jobs?.[0] || null;
      });
    } catch (err) {
      setTrainError(
        err instanceof AIApiError ? `${err.errorCode}: ${err.message}` : 'Failed to load retraining workspace.'
      );
    } finally {
      setInitialLoading(false);
    }
  }, []);

  useEffect(() => {
    void refreshAll();
  }, [refreshAll]);

  // Live SSE stream with automatic polling fallback for any active job
  const monitoredJobId = selectedJob && ACTIVE_JOB_STATUSES.has(selectedJob.status)
    ? selectedJob.job_id
    : activeJobId;

  useEffect(() => {
    if (!monitoredJobId) {
      setStreamMode('idle');
      return;
    }

    let cancelled = false;
    let pollTimer: number | null = null;
    let es: EventSource | null = null;

    const handleJobUpdate = (updated: RetrainJobResponse) => {
      if (cancelled) return;
      setSelectedJob(updated);
      setJobs((prev) => {
        const idx = prev.findIndex((j) => j.job_id === updated.job_id);
        if (idx === -1) return [updated, ...prev];
        const next = [...prev];
        next[idx] = updated;
        return next;
      });
      if (!ACTIVE_JOB_STATUSES.has(updated.status)) {
        setActiveJobId(null);
        setStreamMode('idle');
        if (es) {
          es.close();
          es = null;
        }
        if (pollTimer !== null) {
          window.clearInterval(pollTimer);
          pollTimer = null;
        }
        // Refresh checkpoint list once a job completes
        void LuminaRadAPI.ai.listCheckpoints().then((c) => {
          if (!cancelled) setCheckpoints(c);
        }).catch(() => {});
      }
    };

    const startPolling = () => {
      if (cancelled || pollTimer !== null) return;
      setStreamMode('poll');
      pollTimer = window.setInterval(() => {
        void LuminaRadAPI.ai.getRetrainJob(monitoredJobId)
          .then(handleJobUpdate)
          .catch(() => {});
      }, 1500);
    };

    if (typeof EventSource !== 'undefined') {
      try {
        es = new EventSource(LuminaRadAPI.ai.getRetrainStreamUrl(monitoredJobId));
        setStreamMode('sse');
        es.onmessage = (evt) => {
          try {
            const parsed = JSON.parse(evt.data) as RetrainJobResponse;
            handleJobUpdate(parsed);
          } catch {
            // ignore malformed heartbeat
          }
        };
        es.onerror = () => {
          if (es) {
            es.close();
            es = null;
          }
          startPolling();
        };
      } catch {
        startPolling();
      }
    } else {
      startPolling();
    }

    return () => {
      cancelled = true;
      if (es) es.close();
      if (pollTimer !== null) window.clearInterval(pollTimer);
    };
  }, [monitoredJobId]);

  const handleUpload = async () => {
    if (!uploadFile) {
      setUploadError('Select a .zip archive containing NORMAL/ and PNEUMONIA/ folders.');
      return;
    }
    setUploading(true);
    setUploadError(null);
    setUploadSuccess(null);
    try {
      const summary = await LuminaRadAPI.ai.uploadRetrainDataset(uploadFile, {
        datasetName: datasetName.trim() || undefined,
        valRatio,
        seed: uploadSeed,
      });
      setDatasets((prev) => [summary, ...prev]);
      setSelectedDatasetId(summary.dataset_id);
      setUploadSuccess(
        `Validated '${summary.dataset_name}': ${summary.prepared_counts.total} unique images ` +
        `(train=${summary.prepared_counts.train}, val=${summary.prepared_counts.val}).`
      );
      setUploadFile(null);
      setDatasetName('');
      if (fileInputRef.current) fileInputRef.current.value = '';
    } catch (err) {
      setUploadError(
        err instanceof AIApiError ? `${err.errorCode}: ${err.message}` : 'Dataset upload failed.'
      );
    } finally {
      setUploading(false);
    }
  };

  const handleStartTraining = async () => {
    if (!selectedDatasetId) {
      setTrainError('Upload and select a validated dataset before starting training.');
      return;
    }
    setStarting(true);
    setTrainError(null);
    setCkptMessage(null);
    try {
      const job = await LuminaRadAPI.ai.startRetraining({
        dataset_id: selectedDatasetId,
        epochs,
        batch_size: batchSize,
        learning_rate: learningRate,
        seed: trainSeed,
        use_pretrained: usePretrained,
        evaluate_on_original_test: evalOriginalTest,
        device: 'auto',
      });
      setActiveJobId(job.job_id);
      setSelectedJob(job);
      setJobs((prev) => [job, ...prev]);
    } catch (err) {
      setTrainError(
        err instanceof AIApiError ? `${err.errorCode}: ${err.message}` : 'Could not start training job.'
      );
    } finally {
      setStarting(false);
    }
  };

  const handleActivate = async (versionId: string) => {
    if (
      !window.confirm(
        `Activate checkpoint '${versionId}' for live DenseNet-121 chest X-ray inference? ` +
        'The current checkpoint will be kept as the rollback target.'
      )
    ) {
      return;
    }
    setCkptBusy(versionId);
    setCkptError(null);
    setCkptMessage(null);
    try {
      const status = await LuminaRadAPI.ai.activateCheckpoint(versionId);
      const list = await LuminaRadAPI.ai.listCheckpoints();
      setCheckpoints(list);
      setCkptMessage(
        `Activated '${status.active_version_id}' for live /api/analyze inference ` +
        `(threshold=${status.selected_validation_threshold.toFixed(4)}).`
      );
    } catch (err) {
      setCkptError(
        err instanceof AIApiError ? `${err.errorCode}: ${err.message}` : 'Failed to activate checkpoint.'
      );
    } finally {
      setCkptBusy(null);
    }
  };

  const handleRollback = async () => {
    setCkptBusy('__rollback__');
    setCkptError(null);
    setCkptMessage(null);
    try {
      const status = await LuminaRadAPI.ai.rollbackCheckpoint();
      const list = await LuminaRadAPI.ai.listCheckpoints();
      setCheckpoints(list);
      setCkptMessage(`Rolled back active inference checkpoint to '${status.active_version_id}'.`);
    } catch (err) {
      setCkptError(
        err instanceof AIApiError ? `${err.errorCode}: ${err.message}` : 'Rollback failed.'
      );
    } finally {
      setCkptBusy(null);
    }
  };

  const selectedDataset = useMemo(
    () => datasets.find((d) => d.dataset_id === selectedDatasetId) || null,
    [datasets, selectedDatasetId]
  );

  const epochRows = selectedJob?.epochs || [];
  const maxLoss = epochRows.length
    ? Math.max(0.2, ...epochRows.flatMap((e) => [e.train_loss, e.val_loss]))
    : 1.0;

  const isTrainingBusy = Boolean(activeJobId) || starting;

  return (
    <div style={{ padding: 20, display: 'flex', flexDirection: 'column', gap: 16 }}>
      {/* Header & Active Checkpoint Strip */}
      <div className="ai-card">
        <div className="ai-card-header">
          <div>
            <div className="ai-card-title">
              <Cpu size={17} color="var(--blue-primary)" />
              <span>Live DenseNet-121 Model Retraining Studio</span>
            </div>
            <div className="ai-card-subtitle">
              Upload a validated <code>NORMAL/</code> + <code>PNEUMONIA/</code> ZIP dataset, run genuine two-stage transfer learning on MPS/CPU, inspect live metrics, and safely manage versioned checkpoints.
            </div>
          </div>
          <div className="ai-row">
            <button
              type="button"
              className="btn-secondary ai-btn-sm"
              onClick={() => void refreshAll()}
              disabled={initialLoading}
            >
              <RefreshCw size={12} /> Refresh
            </button>
          </div>
        </div>

        <div className="ai-draft-banner">
          <AlertTriangle size={14} />
          <span>
            Educational pediatric chest X-ray retraining workflow (<code>NORMAL</code> vs <code>PNEUMONIA</code> only).
            Retrained checkpoints stay staged and NEVER replace the active inference model until you explicitly activate them.
          </span>
        </div>

        {checkpoints && (
          <div
            className="ai-citation-card"
            style={{
              borderLeftColor: 'var(--navy)',
              flexDirection: 'row',
              alignItems: 'center',
              justifyContent: 'space-between',
              flexWrap: 'wrap',
              gap: 10,
            }}
          >
            <div style={{ display: 'flex', flexDirection: 'column', gap: 3 }}>
              <span style={{ fontSize: '0.7rem', textTransform: 'uppercase', letterSpacing: '0.04em', color: 'var(--text-muted)', fontWeight: 700 }}>
                Currently Active Inference Checkpoint
              </span>
              <div className="ai-row" style={{ gap: 8 }}>
                <ShieldCheck size={15} color="#059669" />
                <strong className="font-mono" style={{ fontSize: '0.88rem', color: 'var(--navy)' }}>
                  {checkpoints.active_version_id}
                </strong>
                {checkpoints.previous_version_id && (
                  <span style={{ fontSize: '0.74rem', color: 'var(--text-muted)' }}>
                    (Previous: <code className="font-mono">{checkpoints.previous_version_id}</code>)
                  </span>
                )}
              </div>
            </div>
            {checkpoints.can_rollback && (
              <button
                type="button"
                className="btn-secondary ai-btn-sm"
                disabled={ckptBusy !== null}
                onClick={() => void handleRollback()}
              >
                <RotateCcw size={12} />
                {ckptBusy === '__rollback__' ? 'Rolling back...' : 'Rollback to Previous'}
              </button>
            )}
          </div>
        )}
      </div>

      {/* Step 1: Dataset Upload & Validation */}
      <div className="ai-card">
        <div className="ai-card-header">
          <div>
            <div className="ai-card-title">
              <Upload size={16} color="var(--blue-primary)" />
              <span>1. Upload Labelled Dataset (.zip)</span>
            </div>
            <div className="ai-card-subtitle">
              Required ZIP structure: <code>dataset.zip → NORMAL/ , PNEUMONIA/</code> (flat <code>.jpg</code>, <code>.jpeg</code>, or <code>.png</code> files only; SHA-256 deduplicated &amp; checked against original test set).
            </div>
          </div>
        </div>

        <div className="ai-grid-4">
          <div style={{ gridColumn: 'span 2' }}>
            <label htmlFor="retrain-zip-input" className="ai-label">Dataset ZIP Archive</label>
            <input
              id="retrain-zip-input"
              name="datasetZip"
              ref={fileInputRef}
              type="file"
              accept=".zip"
              className="ai-input"
              onChange={(e) => {
                setUploadFile(e.target.files?.[0] || null);
                setUploadError(null);
                setUploadSuccess(null);
              }}
            />
          </div>
          <div>
            <label htmlFor="retrain-dataset-name" className="ai-label">Dataset Name (optional)</label>
            <input
              id="retrain-dataset-name"
              name="datasetName"
              type="text"
              className="ai-input"
              placeholder="e.g., Mentor Pediatric Batch"
              value={datasetName}
              onChange={(e) => setDatasetName(e.target.value)}
            />
          </div>
          <div className="ai-row" style={{ gap: 8 }}>
            <div style={{ flex: 1 }}>
              <label htmlFor="retrain-val-ratio" className="ai-label">Val Split</label>
              <input
                id="retrain-val-ratio"
                name="valRatio"
                type="number"
                min={0.1}
                max={0.4}
                step={0.05}
                className="ai-input"
                value={valRatio}
                onChange={(e) => setValRatio(Number(e.target.value))}
              />
            </div>
            <div style={{ flex: 1 }}>
              <label htmlFor="retrain-upload-seed" className="ai-label">Split Seed</label>
              <input
                id="retrain-upload-seed"
                name="uploadSeed"
                type="number"
                min={0}
                max={999999}
                className="ai-input"
                value={uploadSeed}
                onChange={(e) => setUploadSeed(Number(e.target.value))}
              />
            </div>
          </div>
        </div>

        <div className="ai-row" style={{ justifyContent: 'space-between', flexWrap: 'wrap' }}>
          <button
            type="button"
            className="btn-primary ai-btn-sm"
            disabled={!uploadFile || uploading}
            onClick={() => void handleUpload()}
          >
            {uploading ? <Loader2 size={13} className="spin" /> : <Upload size={13} />}
            {uploading ? 'Validating & Splitting...' : 'Upload & Validate Dataset'}
          </button>
          {uploadFile && (
            <span style={{ fontSize: '0.75rem', color: 'var(--text-muted)' }}>
              Selected: <strong>{uploadFile.name}</strong> ({(uploadFile.size / 1024 / 1024).toFixed(2)} MB)
            </span>
          )}
        </div>

        {uploadError && <div className="ai-error-box"><span>{uploadError}</span></div>}
        {uploadSuccess && (
          <div style={{ padding: '8px 12px', borderRadius: 6, background: '#ECFDF5', border: '1px solid #A7F3D0', color: '#065F46', fontSize: '0.78rem', display: 'flex', alignItems: 'center', gap: 8 }}>
            <CheckCircle2 size={14} /> {uploadSuccess}
          </div>
        )}

        {/* Selected / Available Validated Datasets */}
        {datasets.length > 0 && (
          <div style={{ display: 'flex', flexDirection: 'column', gap: 8 }}>
            <label htmlFor="retrain-dataset-select" className="ai-label">Select Validated Dataset for Retraining</label>
            <select
              id="retrain-dataset-select"
              name="selectedDatasetId"
              className="ai-select"
              value={selectedDatasetId}
              onChange={(e) => setSelectedDatasetId(e.target.value)}
            >
              {datasets.map((d) => (
                <option key={d.dataset_id} value={d.dataset_id}>
                  {d.dataset_name} — {d.prepared_counts.total} unique imgs (Train {d.prepared_counts.train} / Val {d.prepared_counts.val}) [{d.dataset_id}]
                </option>
              ))}
            </select>

            {selectedDataset && (
              <div className="ai-citation-card" style={{ borderLeftColor: '#059669' }}>
                <div className="ai-row" style={{ justifyContent: 'space-between', flexWrap: 'wrap' }}>
                  <span style={{ display: 'inline-flex', alignItems: 'center', gap: 6, fontWeight: 700, color: 'var(--navy)' }}>
                    <Database size={14} /> {selectedDataset.dataset_name}
                  </span>
                  <span className="ai-pill ai-pill-pass">{selectedDataset.validation_status}</span>
                </div>
                <div className="ai-grid-4">
                  <div className="ai-stat-tile">
                    <span className="ai-stat-label">NORMAL (Total)</span>
                    <span className="ai-stat-value" style={{ fontSize: '0.95rem' }}>{selectedDataset.class_distribution.total.NORMAL}</span>
                  </div>
                  <div className="ai-stat-tile">
                    <span className="ai-stat-label">PNEUMONIA (Total)</span>
                    <span className="ai-stat-value" style={{ fontSize: '0.95rem' }}>{selectedDataset.class_distribution.total.PNEUMONIA}</span>
                  </div>
                  <div className="ai-stat-tile">
                    <span className="ai-stat-label">Train Split</span>
                    <span className="ai-stat-value" style={{ fontSize: '0.88rem' }}>
                      {selectedDataset.prepared_counts.train} (N={selectedDataset.class_distribution.train.NORMAL}, P={selectedDataset.class_distribution.train.PNEUMONIA})
                    </span>
                  </div>
                  <div className="ai-stat-tile">
                    <span className="ai-stat-label">Val Split</span>
                    <span className="ai-stat-value" style={{ fontSize: '0.88rem' }}>
                      {selectedDataset.prepared_counts.val} (N={selectedDataset.class_distribution.val.NORMAL}, P={selectedDataset.class_distribution.val.PNEUMONIA})
                    </span>
                  </div>
                </div>
                <div style={{ fontSize: '0.72rem', color: 'var(--text-muted)' }}>
                  Corrupt removed: {selectedDataset.integrity.corrupt_removed} • Duplicates removed: {selectedDataset.integrity.duplicates_removed} •
                  Original test overlap excluded: {selectedDataset.integrity.test_overlap_excluded} • Train/Val SHA-256 overlap: {selectedDataset.integrity.train_val_sha256_overlap}
                </div>
              </div>
            )}
          </div>
        )}
      </div>

      {/* Step 2: Training Configuration & Start */}
      <div className="ai-card">
        <div className="ai-card-header">
          <div>
            <div className="ai-card-title">
              <Play size={16} color="var(--blue-primary)" />
              <span>2. Training Configuration (Mac M1 8 GB RAM Safe)</span>
            </div>
            <div className="ai-card-subtitle">
              Two-stage DenseNet-121 transfer learning (<code>head</code> then <code>finetune</code> of denseblock4 + norm5), auto-selecting Apple MPS with CPU fallback.
            </div>
          </div>
        </div>

        <div className="ai-grid-4">
          <div>
            <label htmlFor="retrain-epochs" className="ai-label">Epochs (1–30)</label>
            <input
              id="retrain-epochs"
              name="epochs"
              type="number"
              min={1}
              max={30}
              className="ai-input"
              value={epochs}
              onChange={(e) => setEpochs(Math.max(1, Math.min(30, Number(e.target.value) || 1)))}
            />
          </div>
          <div>
            <label htmlFor="retrain-batch-size" className="ai-label">Batch Size</label>
            <select
              id="retrain-batch-size"
              name="batchSize"
              className="ai-select"
              value={batchSize}
              onChange={(e) => setBatchSize(Number(e.target.value) as 4 | 8 | 16 | 32)}
            >
              <option value={4}>4 (lowest RAM)</option>
              <option value={8}>8 (recommended M1 8GB)</option>
              <option value={16}>16 (balanced)</option>
              <option value={32}>32 (larger dataset)</option>
            </select>
          </div>
          <div>
            <label htmlFor="retrain-lr" className="ai-label">Fine-tune Learning Rate</label>
            <input
              id="retrain-lr"
              name="learningRate"
              type="number"
              min={0.000001}
              max={0.1}
              step="any"
              className="ai-input"
              value={learningRate}
              onChange={(e) => setLearningRate(Number(e.target.value))}
            />
          </div>
          <div>
            <label htmlFor="retrain-seed" className="ai-label">Random Seed</label>
            <input
              id="retrain-seed"
              name="trainSeed"
              type="number"
              min={0}
              max={999999}
              className="ai-input"
              value={trainSeed}
              onChange={(e) => setTrainSeed(Number(e.target.value))}
            />
          </div>
        </div>

        <div className="ai-row" style={{ flexWrap: 'wrap', gap: 18 }}>
          <label style={{ display: 'inline-flex', alignItems: 'center', gap: 6, fontSize: '0.78rem', color: 'var(--text-secondary)', cursor: 'pointer' }}>
            <input
              id="retrain-pretrained"
              type="checkbox"
              checked={usePretrained}
              onChange={(e) => setUsePretrained(e.target.checked)}
            />
            Use ImageNet-1K pretrained DenseNet-121 backbone
          </label>
          <label style={{ display: 'inline-flex', alignItems: 'center', gap: 6, fontSize: '0.78rem', color: 'var(--text-secondary)', cursor: 'pointer' }}>
            <input
              id="retrain-eval-test"
              type="checkbox"
              checked={evalOriginalTest}
              onChange={(e) => setEvalOriginalTest(e.target.checked)}
            />
            Evaluate on untouched original held-out test set (if present)
          </label>
        </div>

        <div className="ai-row" style={{ gap: 12, flexWrap: 'wrap' }}>
          <button
            type="button"
            className="btn-primary"
            disabled={!selectedDatasetId || isTrainingBusy}
            onClick={() => void handleStartTraining()}
          >
            {isTrainingBusy ? <Loader2 size={14} className="spin" /> : <Play size={14} />}
            {activeJobId ? 'Training In Progress...' : starting ? 'Starting...' : 'Start Real Training'}
          </button>
          {streamMode !== 'idle' && (
            <span className="ai-pill ai-pill-pass" style={{ fontSize: '0.68rem' }}>
              Live updates: {streamMode === 'sse' ? 'SSE Stream' : 'Polling Fallback'}
            </span>
          )}
        </div>

        {trainError && <div className="ai-error-box"><span>{trainError}</span></div>}
      </div>

      {/* Step 3: Live Progress, Charts & Evaluation */}
      {selectedJob && (
        <div className="ai-card">
          <div className="ai-card-header">
            <div>
              <div className="ai-card-title">
                <Layers size={16} color="var(--blue-primary)" />
                <span>3. Live Training Progress — {selectedJob.dataset_name}</span>
              </div>
              <div className="ai-card-subtitle font-mono">
                Job: {selectedJob.job_id} → Staged version: {selectedJob.version_id}
              </div>
            </div>
            <span
              className={`ai-pill ${
                selectedJob.status === 'completed'
                  ? 'ai-pill-pass'
                  : selectedJob.status === 'failed'
                  ? 'ai-pill-block'
                  : 'ai-pill-warn'
              }`}
            >
              {selectedJob.status.toUpperCase()}
            </span>
          </div>

          {jobs.length > 1 && (
            <div style={{ maxWidth: 460 }}>
              <label htmlFor="retrain-job-select" className="ai-label">Inspect Training Run</label>
              <select
                id="retrain-job-select"
                className="ai-select"
                value={selectedJob.job_id}
                onChange={(e) => {
                  const found = jobs.find((j) => j.job_id === e.target.value);
                  if (found) setSelectedJob(found);
                }}
              >
                {jobs.map((j) => (
                  <option key={j.job_id} value={j.job_id}>
                    {j.dataset_name} — {j.status.toUpperCase()} ({j.current_epoch}/{j.total_epochs} ep) [{j.version_id}]
                  </option>
                ))}
              </select>
            </div>
          )}

          {/* Status Metrics */}
          <div className="ai-grid-4">
            <div className="ai-stat-tile">
              <span className="ai-stat-label">Epoch Progress</span>
              <span className="ai-stat-value" style={{ fontSize: '0.96rem' }}>
                {selectedJob.current_epoch} / {selectedJob.total_epochs} ({selectedJob.stage})
              </span>
            </div>
            <div className="ai-stat-tile">
              <span className="ai-stat-label">Device Used</span>
              <span className="ai-stat-value" style={{ fontSize: '0.96rem', textTransform: 'uppercase' }}>
                {selectedJob.device_used || 'Pending...'}
              </span>
            </div>
            <div className="ai-stat-tile">
              <span className="ai-stat-label">Elapsed Duration</span>
              <span className="ai-stat-value" style={{ fontSize: '0.96rem' }}>
                {selectedJob.elapsed_sec.toFixed(1)}s
              </span>
            </div>
            <div className="ai-stat-tile">
              <span className="ai-stat-label">Best Checkpoint Epoch</span>
              <span className="ai-stat-value" style={{ fontSize: '0.96rem' }}>
                {selectedJob.best_epoch ? `Ep ${selectedJob.best_epoch} (${selectedJob.best_stage})` : '—'}
              </span>
            </div>
          </div>

          {/* Real Progress Bar */}
          <div style={{ width: '100%', height: 10, background: '#E2E8F0', borderRadius: 999, overflow: 'hidden' }}>
            <div
              style={{
                width: `${Math.min(100, Math.max(0, selectedJob.progress_percent))}%`,
                height: '100%',
                background:
                  selectedJob.status === 'failed'
                    ? '#DC2626'
                    : selectedJob.status === 'completed'
                    ? '#059669'
                    : '#2563EB',
                transition: 'width 0.35s ease',
              }}
            />
          </div>

          {selectedJob.device_fallback_note && (
            <div style={{ fontSize: '0.73rem', color: '#92400E', background: '#FEF3C7', padding: '6px 10px', borderRadius: 6 }}>
              {selectedJob.device_fallback_note}
            </div>
          )}

          {selectedJob.warnings && selectedJob.warnings.length > 0 && (
            <div style={{ fontSize: '0.73rem', color: '#92400E', background: '#FEF3C7', padding: '6px 10px', borderRadius: 6 }}>
              {selectedJob.warnings.join(' | ')}
            </div>
          )}

          {selectedJob.status === 'failed' && (
            <div className="ai-error-box">
              <span style={{ display: 'inline-flex', alignItems: 'center', gap: 6 }}>
                <XCircle size={14} /> Training failed: {selectedJob.error_message || 'Unknown error'} (active inference checkpoint was NOT changed).
              </span>
            </div>
          )}

          {selectedJob.status === 'completed' && (
            <div style={{ padding: '8px 12px', borderRadius: 6, background: '#ECFDF5', border: '1px solid #A7F3D0', color: '#065F46', fontSize: '0.79rem', display: 'flex', alignItems: 'center', gap: 8 }}>
              <CheckCircle2 size={14} />
              <span>
                Training complete in {selectedJob.elapsed_sec.toFixed(1)}s. Saved staged checkpoint <code>{selectedJob.version_id}</code>
                {selectedJob.validation_passed ? ' (CPU reload validation PASSED).' : ' (CPU reload validation FAILED — do not activate).'}
              </span>
            </div>
          )}

          {/* 3 Live Updating Charts */}
          <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(260px, 1fr))', gap: 12 }}>
            <LiveMetricChart
              title="Training Loss"
              xLabel="Epoch"
              yMin={0}
              yMax={Number((maxLoss * 1.1).toFixed(2))}
              totalEpochs={selectedJob.total_epochs}
              series={[
                {
                  label: 'Train Loss',
                  color: '#2563EB',
                  points: epochRows.map((e) => ({ x: e.epoch, y: e.train_loss })),
                },
              ]}
            />
            <LiveMetricChart
              title="Validation Loss"
              xLabel="Epoch"
              yMin={0}
              yMax={Number((maxLoss * 1.1).toFixed(2))}
              totalEpochs={selectedJob.total_epochs}
              series={[
                {
                  label: 'Val Loss',
                  color: '#E11D48',
                  points: epochRows.map((e) => ({ x: e.epoch, y: e.val_loss })),
                },
              ]}
            />
            <LiveMetricChart
              title="Accuracy & Val AUROC"
              xLabel="Epoch"
              yMin={0}
              yMax={1}
              totalEpochs={selectedJob.total_epochs}
              series={[
                {
                  label: 'Train Acc',
                  color: '#2563EB',
                  points: epochRows.map((e) => ({ x: e.epoch, y: e.train_acc_at_0_5 })),
                },
                {
                  label: 'Val Acc',
                  color: '#059669',
                  points: epochRows.map((e) => ({ x: e.epoch, y: e.val_acc_at_0_5 })),
                },
                {
                  label: 'Val AUROC',
                  color: '#0B2545',
                  points: epochRows
                    .filter((e) => e.val_auroc !== null)
                    .map((e) => ({ x: e.epoch, y: e.val_auroc as number })),
                },
              ]}
            />
          </div>

          {/* Real Post-Training Evaluation: Validation vs Held-Out Test */}
          {(selectedJob.validation_metrics || selectedJob.test_metrics) && (
            <div className="ai-grid-2">
              {selectedJob.validation_metrics && (
                <MetricsBlock
                  title="Validation Split Metrics"
                  subtitle={`Uploaded dataset validation split (${selectedJob.dataset_name})`}
                  metrics={selectedJob.validation_metrics}
                  accentColor="#0B2545"
                />
              )}
              {selectedJob.test_metrics ? (
                <MetricsBlock
                  title="Held-Out Official Test Metrics"
                  subtitle={
                    selectedJob.test_evaluation_source === 'original_kermany_test'
                      ? 'Untouched original Kermany test set'
                      : 'Held-out test set'
                  }
                  metrics={selectedJob.test_metrics}
                  accentColor="#2563EB"
                />
              ) : (
                <div className="ai-citation-card" style={{ borderLeftColor: '#94A3B8' }}>
                  <div style={{ fontWeight: 700, fontSize: '0.84rem', color: 'var(--navy)' }}>
                    Held-Out Original Test Metrics
                  </div>
                  <div style={{ fontSize: '0.78rem', color: 'var(--text-muted)' }}>
                    {selectedJob.test_evaluation_note || 'Held-out test evaluation unavailable for this run.'}
                  </div>
                </div>
              )}
            </div>
          )}
        </div>
      )}

      {/* Step 4: Versioned Checkpoint Management */}
      <div className="ai-card">
        <div className="ai-card-header">
          <div>
            <div className="ai-card-title">
              <ShieldCheck size={16} color="#059669" />
              <span>4. Versioned Checkpoints &amp; Safe Inference Activation</span>
            </div>
            <div className="ai-card-subtitle">
              Original Phase DL-2 weights (<code>baseline-dl2</code>) are permanently preserved. Every activation validates CPU model load before swapping live <code>/api/analyze</code>.
            </div>
          </div>
        </div>

        {ckptError && <div className="ai-error-box"><span>{ckptError}</span></div>}
        {ckptMessage && (
          <div style={{ padding: '8px 12px', borderRadius: 6, background: '#ECFDF5', border: '1px solid #A7F3D0', color: '#065F46', fontSize: '0.78rem', display: 'flex', alignItems: 'center', gap: 8 }}>
            <CheckCircle2 size={14} /> {ckptMessage}
          </div>
        )}

        {!checkpoints || checkpoints.versions.length === 0 ? (
          <div className="ai-empty-state">No trained checkpoints found on disk.</div>
        ) : (
          <div style={{ overflowX: 'auto' }}>
            <table style={{ width: '100%', borderCollapse: 'collapse', fontSize: '0.76rem' }}>
              <thead>
                <tr style={{ borderBottom: '1px solid var(--border-subtle)', color: 'var(--text-secondary)', textAlign: 'left' }}>
                  <th style={{ padding: 7 }}>Version ID</th>
                  <th style={{ padding: 7 }}>Dataset</th>
                  <th style={{ padding: 7 }}>Status</th>
                  <th style={{ padding: 7 }}>Size</th>
                  <th style={{ padding: 7 }}>Val AUROC</th>
                  <th style={{ padding: 7 }}>Test AUROC</th>
                  <th style={{ padding: 7 }}>Test Acc</th>
                  <th style={{ padding: 7, textAlign: 'right' }}>Action</th>
                </tr>
              </thead>
              <tbody>
                {checkpoints.versions.map((v) => (
                  <tr key={v.version_id} style={{ borderBottom: '1px solid rgba(148,163,184,0.16)' }}>
                    <td style={{ padding: 7, fontFamily: 'var(--font-mono)', fontWeight: 700, color: 'var(--navy)' }}>
                      {v.version_id}
                    </td>
                    <td style={{ padding: 7 }}>{v.dataset_name || (v.is_baseline ? 'Kermany Pediatric CXR (DL-2)' : '—')}</td>
                    <td style={{ padding: 7 }}>
                      {v.is_active ? (
                        <span className="ai-pill ai-pill-pass">ACTIVE</span>
                      ) : v.is_previous ? (
                        <span className="ai-pill ai-pill-warn">PREVIOUS</span>
                      ) : (
                        <span className="ai-pill" style={{ background: '#EAF2FF', color: '#1E40AF' }}>STAGED</span>
                      )}
                    </td>
                    <td style={{ padding: 7, fontFamily: 'var(--font-mono)' }}>
                      {(v.checkpoint_size_bytes / 1024 / 1024).toFixed(1)} MB
                    </td>
                    <td style={{ padding: 7, fontFamily: 'var(--font-mono)' }}>
                      {formatMetric(v.validation_metrics?.auroc ?? v.best_val_auroc)}
                    </td>
                    <td style={{ padding: 7, fontFamily: 'var(--font-mono)' }}>
                      {formatMetric(v.test_metrics?.auroc)}
                    </td>
                    <td style={{ padding: 7, fontFamily: 'var(--font-mono)' }}>
                      {formatMetric(v.test_metrics?.accuracy)}
                    </td>
                    <td style={{ padding: 7, textAlign: 'right' }}>
                      {v.is_active ? (
                        <span style={{ fontSize: '0.72rem', color: '#059669', fontWeight: 600 }}>In Use</span>
                      ) : (
                        <button
                          type="button"
                          className="btn-secondary ai-btn-sm"
                          disabled={!v.validation_passed || ckptBusy !== null}
                          onClick={() => void handleActivate(v.version_id)}
                        >
                          {ckptBusy === v.version_id ? 'Activating...' : 'Activate'}
                        </button>
                      )}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </div>

      <style>{`
        .spin {
          animation: lr-spin 1s linear infinite;
        }
        @keyframes lr-spin {
          from { transform: rotate(0deg); }
          to { transform: rotate(360deg); }
        }
      `}</style>
    </div>
  );
};
