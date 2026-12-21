import React, { useState } from 'react';
import { BookOpen, Search, RefreshCw } from 'lucide-react';
import type { ClinicalStudy } from '../../types';
import type { LLMMode, RagQueryResponse } from '../../types/ai';
import { AIApiError, LuminaRadAPI } from '../../services/api';
import './aiStudioStyles.css';

interface MedicalRAGAssistantProps {
  study: ClinicalStudy;
}

const SAMPLE_QUESTIONS_BY_PART: Record<string, string> = {
  CHEST: 'What is the Fleischner 2017 follow-up interval for a 6 to 8 mm solid pulmonary nodule?',
  KNEE: 'Describe Kellgren-Lawrence Grade 3 vs Grade 4 knee osteoarthritis criteria.',
  BRAIN: 'What are the key RANO 2.0 baseline MRI principles for glioblastoma?',
  SPINE: 'What is the difference between a lumbar disc protrusion and extrusion in v2.0?',
  LIVER: 'What criteria define LR-5 definitely HCC in ACR LI-RADS v2018?',
  THYROID: 'What are the ACR TI-RADS TR4 and TR5 FNA size thresholds?',
};

export const MedicalRAGAssistant: React.FC<MedicalRAGAssistantProps> = ({ study }) => {
  const defaultQ =
    SAMPLE_QUESTIONS_BY_PART[study.bodyPart] ||
    'What reporting safety safeguards apply to AI-assisted radiology drafts?';
  const [question, setQuestion] = useState(defaultQ);
  const [includeSafety, setIncludeSafety] = useState(false);
  const [llmMode, setLlmMode] = useState<LLMMode>('auto');
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [result, setResult] = useState<RagQueryResponse | null>(null);

  const handleSearch = async () => {
    if (question.trim().length < 5) {
      setError('Enter a guideline question of at least 5 characters.');
      return;
    }
    setLoading(true);
    setError(null);
    try {
      const resp = await LuminaRadAPI.ai.queryRag({
        question: question.trim(),
        study_body_part: study.bodyPart,
        study_modality: study.modality,
        top_k: 3,
        include_safety_standards: includeSafety,
        llm_mode: llmMode,
      });
      setResult(resp);
    } catch (err) {
      setError(
        err instanceof AIApiError
          ? `${err.errorCode}: ${err.message}`
          : 'Failed to reach Medical RAG endpoint.'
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
            <BookOpen size={16} color="var(--cyan-bright)" />
            <span>Medical RAG Guideline Assistant</span>
          </div>
          <div className="ai-card-subtitle">
            Metadata-locked to <strong className="font-mono">{study.modality} {study.bodyPart}</strong> (prevents cross-organ leakage).
          </div>
        </div>
        <div>
          <label className="ai-sr-only" htmlFor="rag-mode-select">RAG LLM Mode</label>
          <select
            id="rag-mode-select"
            name="ragLlmMode"
            className="ai-select"
            style={{ width: 160 }}
            value={llmMode}
            onChange={(e) => setLlmMode(e.target.value as LLMMode)}
          >
            <option value="auto">Auto Mode</option>
            <option value="offline">Offline Excerpts</option>
            <option value="gemini">Gemini Synthesized</option>
          </select>
        </div>
      </div>

      <div className="ai-row">
        <label className="ai-sr-only" htmlFor="rag-question-input">Guideline question</label>
        <input
          id="rag-question-input"
          name="ragQuestion"
          className="ai-input"
          style={{ flex: 1, minWidth: 200 }}
          value={question}
          onChange={(e) => setQuestion(e.target.value)}
          placeholder="Ask a radiology guideline question..."
          onKeyDown={(e) => {
            if (e.key === 'Enter') void handleSearch();
          }}
        />
        <button type="button" className="btn-primary ai-btn-sm" onClick={handleSearch} disabled={loading}>
          <Search size={14} />
          <span>{loading ? 'Searching...' : 'Query Guidelines'}</span>
        </button>
      </div>

      <label htmlFor="rag-include-safety" style={{ display: 'flex', alignItems: 'center', gap: 7, fontSize: '0.79rem', color: 'var(--text-secondary)' }}>
        <input
          id="rag-include-safety"
          name="includeSafetyStandards"
          type="checkbox"
          checked={includeSafety}
          onChange={(e) => setIncludeSafety(e.target.checked)}
        />
        <span>Include cross-organ ACR reporting safety & communication standards</span>
      </label>

      {error && (
        <div className="ai-error-box">
          <span>{error}</span>
          <button type="button" className="btn-secondary ai-btn-sm" onClick={handleSearch}>
            <RefreshCw size={12} /> Retry
          </button>
        </div>
      )}

      {loading ? (
        <div style={{ display: 'flex', flexDirection: 'column', gap: 8 }}>
          <div className="ai-skeleton" />
          <div className="ai-skeleton" style={{ width: '80%' }} />
        </div>
      ) : !result ? (
        <div className="ai-empty-state">
          Ask a question about approved guidelines for <strong>{study.modality} {study.bodyPart}</strong> to view cited passages and similarity scores.
        </div>
      ) : (
        <div style={{ display: 'flex', flexDirection: 'column', gap: 12 }}>
          <div className="ai-row" style={{ justifyContent: 'space-between' }}>
            <span className="badge badge-purple">Source: {result.generation_source}</span>
            <span
              className={`badge ${
                result.guardrail_status === 'PASS'
                  ? 'ai-pill-pass'
                  : result.guardrail_status === 'WARN'
                  ? 'ai-pill-warn'
                  : 'ai-pill-block'
              }`}
            >
              Guardrail: {result.guardrail_status}
            </span>
          </div>

          {result.blocked ? (
            <div className="ai-error-box">
              <div>
                <strong>Blocked by Guardrails:</strong>{' '}
                {result.guardrail_issues.map((i) => `${i.code}: ${i.message}`).join(' | ')}
              </div>
            </div>
          ) : (
            <div
              style={{
                background: 'var(--surface-subtle)',
                border: '1px solid var(--border-subtle)',
                borderRadius: 'var(--radius-sm)',
                padding: 12,
                fontSize: '0.82rem',
                whiteSpace: 'pre-wrap',
                lineHeight: 1.5,
              }}
            >
              {result.answer_text}
            </div>
          )}

          <div style={{ fontSize: '0.72rem', color: 'var(--text-muted)' }}>{result.disclaimer}</div>

          {result.citations.length === 0 ? (
            <div className="ai-empty-state">
              No matching reference passages passed the calibrated similarity floor for this organ/modality.
            </div>
          ) : (
            <div style={{ display: 'flex', flexDirection: 'column', gap: 8 }}>
              <span className="ai-label">Retrieved Source Citations ({result.citations.length})</span>
              {result.citations.map((cit) => (
                <div key={cit.chunk_id} className="ai-citation-card">
                  <div className="ai-row" style={{ justifyContent: 'space-between' }}>
                    <strong>
                      {cit.title} ({cit.version})
                    </strong>
                    <span className="badge badge-cyan">
                      Score: {cit.score.toFixed(4)} • {cit.embedding_provider}
                    </span>
                  </div>
                  <div className="font-mono" style={{ fontSize: '0.71rem', color: 'var(--text-secondary)' }}>
                    {cit.guideline_id} • {cit.publication_date} • {cit.content_type} • [{cit.modalities.join(', ')}] / [{cit.body_parts.join(', ')}]
                  </div>
                  <div style={{ color: 'var(--text-primary)', fontSize: '0.77rem' }}>
                    {cit.snippet.slice(0, 320)}
                    {cit.snippet.length > 320 ? '...' : ''}
                  </div>
                  <a className="ai-citation-link" href={cit.source_url} target="_blank" rel="noreferrer">
                    {cit.source_name}
                  </a>
                </div>
              ))}
            </div>
          )}
        </div>
      )}
    </div>
  );
};
