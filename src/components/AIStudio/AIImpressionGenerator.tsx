import React, { useEffect, useRef, useState } from 'react';
import { Mic, MicOff, Sparkles, GitPullRequest, AlertTriangle, RefreshCw, Activity } from 'lucide-react';
import type { ClinicalStudy } from '../../types';
import type {
  AIMeasurementInput,
  DLPredictionResult,
  ImpressionGenerateResponse,
  LLMMode,
  RadiologistProfile,
  StyleProfileId,
  WorkflowStateResponse,
} from '../../types/ai';
import { AIApiError, LuminaRadAPI } from '../../services/api';
import { GuardrailAuditPanel } from './GuardrailAuditPanel';
import './aiStudioStyles.css';

interface SpeechRecognitionLike {
  continuous: boolean;
  interimResults: boolean;
  lang: string;
  onresult: ((ev: { results: ArrayLike<{ 0: { transcript: string }; isFinal: boolean }> }) => void) | null;
  onerror: ((ev: { error: string }) => void) | null;
  onend: (() => void) | null;
  start: () => void;
  stop: () => void;
  abort?: () => void;
}

function getSpeechRecognitionCtor(): (new () => SpeechRecognitionLike) | null {
  const w = window as unknown as {
    SpeechRecognition?: new () => SpeechRecognitionLike;
    webkitSpeechRecognition?: new () => SpeechRecognitionLike;
  };
  return w.SpeechRecognition || w.webkitSpeechRecognition || null;
}

interface AIImpressionGeneratorProps {
  study: ClinicalStudy;
  onImpressionGenerated: (resp: ImpressionGenerateResponse, findingsText: string) => void;
  onWorkflowStarted: (wf: WorkflowStateResponse) => void;
  editableDraft: string;
  setEditableDraft: (val: string) => void;
  latestResponse: ImpressionGenerateResponse | null;
}

export const AIImpressionGenerator: React.FC<AIImpressionGeneratorProps> = ({
  study,
  onImpressionGenerated,
  onWorkflowStarted,
  editableDraft,
  setEditableDraft,
  latestResponse,
}) => {
  const [findingsText, setFindingsText] = useState(study.findings.join('\n'));
  const [styleProfile, setStyleProfile] = useState<StyleProfileId>('concise');
  const [profiles, setProfiles] = useState<RadiologistProfile[]>([]);
  const [selectedProfileId, setSelectedProfileId] = useState<string>('dr-ananya-rao');
  const [llmMode, setLlmMode] = useState<LLMMode>('auto');
  const [useRag, setUseRag] = useState(true);
  const [loading, setLoading] = useState(false);
  const [startingWf, setStartingWf] = useState(false);
  const [analyzingDl, setAnalyzingDl] = useState(false);
  const [dlResult, setDlResult] = useState<{
    inferenceSource: string;
    modelUsed: string;
    inferenceTimeMs: number;
    dlPrediction?: DLPredictionResult;
    disclaimer?: string;
  } | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [isDictating, setIsDictating] = useState(false);
  const [speechNotice, setSpeechNotice] = useState<string | null>(null);
  const recognitionRef = useRef<SpeechRecognitionLike | null>(null);
  const isListeningRef = useRef(false);
  const speechSupported = typeof window !== 'undefined' && getSpeechRecognitionCtor() !== null;

  useEffect(() => {
    LuminaRadAPI.ai
      .listProfiles(false)
      .then((list) => {
        setProfiles(list);
        if (list.length > 0) {
          setSelectedProfileId((curr) => (list.some((p) => p.id === curr) ? curr : list[0].id));
        }
      })
      .catch(() => {});
  }, []);

  useEffect(() => {
    setFindingsText(study.findings.join('\n'));
    setDlResult(null);
    setError(null);
  }, [study.id, study.findings]);

  useEffect(() => {
    return () => {
      isListeningRef.current = false;
      try {
        if (recognitionRef.current?.abort) {
          recognitionRef.current.abort();
        } else {
          recognitionRef.current?.stop();
        }
      } catch {
        // ignore cleanup error
      }
    };
  }, []);

  const buildMeasurements = (): AIMeasurementInput[] =>
    (study.boundingBoxes || []).map((box) => ({
      label: box.label,
      diameter_mm: box.diameterMm > 0 ? box.diameterMm : undefined,
      density_hu: Number.isFinite(box.densityHu) ? box.densityHu : undefined,
    }));

  const parseFindingsLines = (): string[] =>
    findingsText
      .split('\n')
      .map((l) => l.trim())
      .filter(Boolean);

  const toggleDictation = () => {
    const Ctor = getSpeechRecognitionCtor();
    if (!Ctor) {
      setSpeechNotice('Browser voice recognition is unavailable; please type findings below.');
      return;
    }
    if (isDictating) {
      isListeningRef.current = false;
      try {
        if (recognitionRef.current?.abort) {
          recognitionRef.current.abort();
        } else {
          recognitionRef.current?.stop();
        }
      } catch {
        // ignore stop error
      }
      recognitionRef.current = null;
      setIsDictating(false);
      return;
    }
    try {
      const rec = new Ctor();
      rec.continuous = true;
      rec.interimResults = false;
      rec.lang = 'en-US';
      isListeningRef.current = true;
      rec.onresult = (ev) => {
        if (!isListeningRef.current) return;
        const parts: string[] = [];
        for (let i = 0; i < ev.results.length; i += 1) {
          if (ev.results[i].isFinal) {
            parts.push(ev.results[i][0].transcript.trim());
          }
        }
        if (parts.length > 0) {
          setFindingsText((prev) => `${prev.trim()}${prev.trim() ? '\n' : ''}${parts.join(' ')}`);
        }
      };
      rec.onerror = (ev) => {
        isListeningRef.current = false;
        setSpeechNotice(`Voice dictation stopped (${ev.error}). Text input remains available.`);
        setIsDictating(false);
      };
      rec.onend = () => {
        isListeningRef.current = false;
        setIsDictating(false);
      };
      recognitionRef.current = rec;
      rec.start();
      setSpeechNotice(null);
      setIsDictating(true);
    } catch {
      isListeningRef.current = false;
      setSpeechNotice('Could not start microphone dictation. Please type findings directly.');
      setIsDictating(false);
    }
  };

  const handleGenerate = async () => {
    const lines = parseFindingsLines();
    if (lines.length === 0) {
      setError('Please enter at least one finding line before generating a draft.');
      return;
    }
    setLoading(true);
    setError(null);
    try {
      const resp = await LuminaRadAPI.ai.generateImpression({
        study_id: study.id,
        study_body_part: study.bodyPart,
        study_modality: study.modality,
        current_study_date: study.metadata.studyDate,
        findings: lines,
        measurements: buildMeasurements(),
        style_profile: styleProfile,
        profile_id: selectedProfileId || undefined,
        llm_mode: llmMode,
        use_rag: useRag,
      });
      setEditableDraft(resp.impression_text);
      onImpressionGenerated(resp, findingsText);
    } catch (err) {
      const msg =
        err instanceof AIApiError
          ? `${err.errorCode}: ${err.message}`
          : 'Failed to reach FastAPI AI service (:8008).';
      setError(msg);
    } finally {
      setLoading(false);
    }
  };

  const handleStartWorkflow = async () => {
    const lines = parseFindingsLines();
    if (lines.length === 0) {
      setError('Please enter at least one finding line before starting a review workflow.');
      return;
    }
    setStartingWf(true);
    setError(null);
    try {
      const wf = await LuminaRadAPI.ai.startWorkflow({
        study_id: study.id,
        patient_id: study.metadata.patientId,
        study_body_part: study.bodyPart,
        study_modality: study.modality,
        current_study_date: study.metadata.studyDate,
        findings: lines,
        measurements: buildMeasurements(),
        style_profile: styleProfile,
        profile_id: selectedProfileId || undefined,
        llm_mode: llmMode,
        use_rag: useRag,
      });
      onWorkflowStarted(wf);
    } catch (err) {
      const msg =
        err instanceof AIApiError
          ? `${err.errorCode}: ${err.message}`
          : 'Could not start LangGraph approval workflow.';
      setError(msg);
    } finally {
      setStartingWf(false);
    }
  };

  const handleRunDLInference = async () => {
    setAnalyzingDl(true);
    setError(null);
    try {
      const res = await LuminaRadAPI.ai.analyzeChestXRay(study.id);
      setDlResult(res);
    } catch {
      setError('Failed to run DenseNet-121 inference on backend (:8008).');
    } finally {
      setAnalyzingDl(false);
    }
  };

  return (
    <div style={{ display: 'flex', flexDirection: 'column', gap: 14 }}>
      <div className="ai-card">
        <div className="ai-card-header">
          <div>
            <div className="ai-card-title">
              <Sparkles size={16} color="var(--cyan-bright)" />
              <span>AI Impression Generator</span>
            </div>
            <div className="ai-card-subtitle">
              Active study lock: <strong className="font-mono">{study.modality} {study.bodyPart}</strong>
            </div>
          </div>
          {latestResponse && (
            <div className="ai-row">
              <span className="badge badge-purple">
                Source: {latestResponse.generation_source}
              </span>
              <span
                className={`badge ${
                  latestResponse.guardrail_audit.overall_status === 'PASS'
                    ? 'ai-pill-pass'
                    : latestResponse.guardrail_audit.overall_status === 'WARN'
                    ? 'ai-pill-warn'
                    : 'ai-pill-block'
                }`}
              >
                Guardrails: {latestResponse.guardrail_audit.overall_status}
              </span>
            </div>
          )}
        </div>

        <div className="ai-draft-banner">
          <AlertTriangle size={14} />
          <span>
            AI-Assisted Draft Only — Not a Confirmed Medical Diagnosis. All outputs require qualified radiologist review and approval.
          </span>
        </div>

        {/* Distinct Model Prediction Section (Binary CXR Only — Never Invents Findings) */}
        <div className="ai-citation-card" style={{ borderLeftColor: 'var(--purple-ai)' }}>
          <div className="ai-row" style={{ justifyContent: 'space-between' }}>
            <div>
              <strong style={{ fontSize: '0.82rem' }}>Step 1 — Binary DL Model Prediction (Optional, Separate from Confirmed Findings)</strong>
              <div style={{ fontSize: '0.73rem', color: 'var(--text-secondary)' }}>
                Runs trained DenseNet-121 (NORMAL/PNEUMONIA) on supported Chest X-rays only. Never auto-invents anatomical locations or findings.
              </div>
            </div>
            <button
              type="button"
              className="btn-secondary ai-btn-sm"
              onClick={() => void handleRunDLInference()}
              disabled={analyzingDl}
            >
              <Activity size={13} />
              <span>{analyzingDl ? 'Running Model...' : 'Run DenseNet-121 Check'}</span>
            </button>
          </div>
          {dlResult && (
            <div style={{ display: 'flex', flexDirection: 'column', gap: 8, marginTop: 6 }}>
              <div className="ai-row">
                <span className="badge badge-cyan">Source: {dlResult.inferenceSource}</span>
                <span className="badge badge-purple">{dlResult.inferenceTimeMs.toFixed(1)} ms</span>
                {dlResult.dlPrediction?.predicted_label && (
                  <span className={`badge ${dlResult.dlPrediction.predicted_label === 'PNEUMONIA' ? 'ai-pill-warn' : 'ai-pill-pass'}`}>
                    Predicted: {dlResult.dlPrediction.predicted_label}
                  </span>
                )}
              </div>
              {dlResult.dlPrediction?.probabilities ? (
                <div className="font-mono" style={{ fontSize: '0.75rem' }}>
                  NORMAL: {(dlResult.dlPrediction.probabilities.NORMAL * 100).toFixed(2)}% •
                  PNEUMONIA: {(dlResult.dlPrediction.probabilities.PNEUMONIA * 100).toFixed(2)}% •
                  Val Threshold: {dlResult.dlPrediction.threshold?.toFixed(4)}
                </div>
              ) : (
                <div style={{ fontSize: '0.75rem', color: 'var(--text-secondary)' }}>
                  {dlResult.dlPrediction?.reason || 'Model unavailable for this study.'}
                </div>
              )}
              {dlResult.dlPrediction?.gradcam?.available && dlResult.dlPrediction.gradcam.blended_data_url && (
                <div style={{ display: 'flex', gap: 12, flexWrap: 'wrap', alignItems: 'center' }}>
                  <img
                    src={dlResult.dlPrediction.gradcam.blended_data_url}
                    alt="Qualitative Grad-CAM model attention overlay"
                    style={{ width: 150, height: 150, objectFit: 'contain', borderRadius: 6, border: '1px solid var(--border-subtle)', background: '#000' }}
                  />
                  <div style={{ maxWidth: 420, fontSize: '0.74rem', color: 'var(--status-warn)', fontWeight: 500 }}>
                    <strong>Grad-CAM Attention ({dlResult.dlPrediction.gradcam.layer}):</strong>{' '}
                    {dlResult.dlPrediction.gradcam.disclaimer}
                  </div>
                </div>
              )}
            </div>
          )}
        </div>

        <div className="ai-grid-2">
          <div>
            <label className="ai-label" htmlFor="ai-profile-select">Radiologist Profile (Demo Identities)</label>
            <select
              id="ai-profile-select"
              name="profileId"
              className="ai-select"
              value={selectedProfileId}
              onChange={(e) => setSelectedProfileId(e.target.value)}
            >
              <option value="">Built-in preset only</option>
              {profiles.map((p) => (
                <option key={p.id} value={p.id}>
                  {p.display_name} ({p.reporting_style} • v{p.version})
                </option>
              ))}
            </select>
          </div>
          <div>
            <label className="ai-label" htmlFor="ai-style-select">Fallback Style Preset</label>
            <select
              id="ai-style-select"
              name="styleProfile"
              className="ai-select"
              value={styleProfile}
              onChange={(e) => setStyleProfile(e.target.value as StyleProfileId)}
            >
              <option value="concise">Concise Attending</option>
              <option value="academic">Detailed Academic</option>
              <option value="action_first">Action-First Structured</option>
            </select>
          </div>
        </div>

        <div>
          <label className="ai-label" htmlFor="ai-mode-select">Generation Provider Mode</label>
          <select
            id="ai-mode-select"
            name="llmMode"
            className="ai-select"
            value={llmMode}
            onChange={(e) => setLlmMode(e.target.value as LLMMode)}
          >
            <option value="auto">Auto (Gemini if configured, else Offline)</option>
            <option value="offline">Offline Hybrid (Deterministic, Zero API)</option>
            <option value="gemini">Gemini via LangChain (with Offline Fallback)</option>
          </select>
        </div>

        <div>
          <div className="ai-row" style={{ justifyContent: 'space-between', marginBottom: 5 }}>
            <label className="ai-label" htmlFor="ai-findings-input" style={{ marginBottom: 0 }}>
              Structured or Dictated Findings (one line per finding)
            </label>
            <button
              type="button"
              className={isDictating ? 'btn-danger ai-btn-sm' : 'btn-secondary ai-btn-sm'}
              onClick={toggleDictation}
              title={speechSupported ? 'Toggle Web Speech API dictation' : 'Voice recognition unavailable in this browser'}
            >
              {isDictating ? <MicOff size={13} /> : <Mic size={13} />}
              <span>{isDictating ? 'Stop Dictation' : speechSupported ? 'Voice Dictate' : 'Voice Unavailable'}</span>
            </button>
          </div>
          <textarea
            id="ai-findings-input"
            name="findingsText"
            className="ai-textarea"
            rows={5}
            value={findingsText}
            onChange={(e) => setFindingsText(e.target.value)}
            placeholder="Enter imaging findings (e.g., Right upper lobe solitary solid pulmonary nodule measuring 7.2 mm.)"
          />
          {speechNotice && (
            <div style={{ fontSize: '0.74rem', color: 'var(--amber-warn)', marginTop: 4 }}>
              {speechNotice}
            </div>
          )}
        </div>

        <div className="ai-row" style={{ justifyContent: 'space-between' }}>
          <label htmlFor="ai-use-rag" style={{ display: 'flex', alignItems: 'center', gap: 7, fontSize: '0.8rem', color: 'var(--text-secondary)' }}>
            <input
              id="ai-use-rag"
              name="useRag"
              type="checkbox"
              checked={useRag}
              onChange={(e) => setUseRag(e.target.checked)}
            />
            <span>Include local medical RAG guideline citations</span>
          </label>

          <div className="ai-row">
            <button
              type="button"
              className="btn-primary ai-btn-sm"
              onClick={handleGenerate}
              disabled={loading || startingWf}
            >
              <Sparkles size={14} />
              <span>{loading ? 'Generating Draft...' : 'Generate Impression Draft'}</span>
            </button>
            <button
              type="button"
              className="btn-secondary ai-btn-sm"
              onClick={handleStartWorkflow}
              disabled={loading || startingWf}
              title="Launch persistent LangGraph workflow paused for radiologist approval"
            >
              <GitPullRequest size={14} />
              <span>{startingWf ? 'Starting Workflow...' : 'Send to Approval Workflow'}</span>
            </button>
          </div>
        </div>

        {error && (
          <div className="ai-error-box">
            <span>{error}</span>
            <button type="button" className="btn-secondary ai-btn-sm" onClick={handleGenerate}>
              <RefreshCw size={12} /> Retry
            </button>
          </div>
        )}

        {latestResponse?.fallback_reason && (
          <div style={{ fontSize: '0.74rem', color: 'var(--text-secondary)' }}>
            Provider note: <span className="font-mono">{latestResponse.fallback_reason}</span>
          </div>
        )}

        <div>
          <label className="ai-label" htmlFor="ai-editable-draft">
            Editable Draft Impression {latestResponse?.draft_id ? `(ID: ${latestResponse.draft_id})` : ''}
          </label>
          {loading ? (
            <div style={{ display: 'flex', flexDirection: 'column', gap: 8, padding: 8 }}>
              <div className="ai-skeleton" />
              <div className="ai-skeleton" style={{ width: '85%' }} />
              <div className="ai-skeleton" style={{ width: '65%' }} />
            </div>
          ) : (
            <textarea
              id="ai-editable-draft"
              name="editableDraft"
              className="ai-textarea ai-draft-textarea"
              rows={10}
              value={editableDraft}
              onChange={(e) => setEditableDraft(e.target.value)}
              placeholder="Generated draft Impression will appear here and remains fully editable before clinician sign-off."
            />
          )}
        </div>

        {latestResponse && latestResponse.guidelines.length > 0 && (
          <div style={{ display: 'flex', flexDirection: 'column', gap: 6 }}>
            <span className="ai-label">Matched Deterministic Guideline Rules</span>
            {latestResponse.guidelines.map((g) => (
              <div key={g.guideline_id} className="ai-citation-card">
                <div className="ai-row" style={{ justifyContent: 'space-between' }}>
                  <strong>{g.title} ({g.version})</strong>
                  <span className="badge badge-cyan">{g.category}</span>
                </div>
                <div>{g.recommendation}</div>
                <a className="ai-citation-link" href={g.source_url} target="_blank" rel="noreferrer">
                  {g.source_name}
                </a>
              </div>
            ))}
          </div>
        )}
      </div>

      <GuardrailAuditPanel
        audit={latestResponse?.guardrail_audit || null}
        loading={loading}
      />
    </div>
  );
};
