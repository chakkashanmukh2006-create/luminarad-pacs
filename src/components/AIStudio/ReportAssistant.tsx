import React, { useState } from 'react';
import { Wand2, RefreshCw } from 'lucide-react';
import type { ClinicalStudy } from '../../types';
import type { AssistantRefineResponse, LLMMode } from '../../types/ai';
import { AIApiError, LuminaRadAPI } from '../../services/api';
import { GuardrailAuditPanel } from './GuardrailAuditPanel';
import './aiStudioStyles.css';

interface ReportAssistantProps {
  study: ClinicalStudy;
  findingsText: string;
  currentDraft: string;
  onApplyRefinedDraft: (text: string) => void;
}

const QUICK_INSTRUCTIONS = [
  'Shorten to concise bullet points',
  'Expand with academic phrasing',
  'Format action-first with recommendation first',
  'Format cleanly as numbered impression list',
];

export const ReportAssistant: React.FC<ReportAssistantProps> = ({
  study,
  findingsText,
  currentDraft,
  onApplyRefinedDraft,
}) => {
  const [instruction, setInstruction] = useState(QUICK_INSTRUCTIONS[0]);
  const [llmMode, setLlmMode] = useState<LLMMode>('auto');
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [result, setResult] = useState<AssistantRefineResponse | null>(null);

  const handleRefine = async (customInstruction?: string) => {
    const activeInst = (customInstruction ?? instruction).trim();
    if (!currentDraft.trim()) {
      setError('Generate or enter a draft Impression first before refining.');
      return;
    }
    if (activeInst.length < 3) {
      setError('Please enter a refinement instruction.');
      return;
    }
    setLoading(true);
    setError(null);
    try {
      const resp = await LuminaRadAPI.ai.refineDraft({
        study_body_part: study.bodyPart,
        study_modality: study.modality,
        findings_text: findingsText || study.findings.join('\n'),
        current_draft: currentDraft,
        instruction: activeInst,
        measurements: study.boundingBoxes.map((b) => ({
          label: b.label,
          diameter_mm: b.diameterMm > 0 ? b.diameterMm : undefined,
        })),
        llm_mode: llmMode,
      });
      setResult(resp);
    } catch (err) {
      setError(
        err instanceof AIApiError
          ? `${err.errorCode}: ${err.message}`
          : 'Failed to contact AI Report Assistant endpoint.'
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
              <Wand2 size={16} color="var(--purple-ai)" />
              <span>AI Radiology Report Assistant</span>
            </div>
            <div className="ai-card-subtitle">
              Refines wording & structure while re-running all 5 safety guardrails on {study.modality} {study.bodyPart}.
            </div>
          </div>
          <div>
            <label className="ai-sr-only" htmlFor="assistant-mode-select">Assistant LLM Mode</label>
            <select
              id="assistant-mode-select"
              name="assistantLlmMode"
              className="ai-select"
              style={{ width: 170 }}
              value={llmMode}
              onChange={(e) => setLlmMode(e.target.value as LLMMode)}
            >
              <option value="auto">Auto Mode</option>
              <option value="offline">Offline Hybrid</option>
              <option value="gemini">Gemini (with fallback)</option>
            </select>
          </div>
        </div>

        <div className="ai-row">
          {QUICK_INSTRUCTIONS.map((preset) => (
            <button
              key={preset}
              type="button"
              className="btn-secondary ai-btn-sm"
              onClick={() => {
                setInstruction(preset);
                void handleRefine(preset);
              }}
              disabled={loading}
            >
              {preset}
            </button>
          ))}
        </div>

        <div>
          <label className="ai-label" htmlFor="assistant-instruction">Custom Refinement Instruction</label>
          <div className="ai-row">
            <input
              id="assistant-instruction"
              name="assistantInstruction"
              className="ai-input"
              style={{ flex: 1, minWidth: 200 }}
              value={instruction}
              onChange={(e) => setInstruction(e.target.value)}
              placeholder="e.g., Make more concise and preserve all measurements"
            />
            <button
              type="button"
              className="btn-primary ai-btn-sm"
              onClick={() => void handleRefine()}
              disabled={loading}
            >
              <Wand2 size={14} />
              <span>{loading ? 'Refining...' : 'Refine Draft'}</span>
            </button>
          </div>
        </div>

        {error && (
          <div className="ai-error-box">
            <span>{error}</span>
            <button type="button" className="btn-secondary ai-btn-sm" onClick={() => void handleRefine()}>
              <RefreshCw size={12} /> Retry
            </button>
          </div>
        )}

        {loading ? (
          <div className="ai-skeleton" style={{ height: 90 }} />
        ) : !result ? (
          <div className="ai-empty-state">
            Choose a quick action or type an instruction to revise the current Impression draft.
          </div>
        ) : (
          <div style={{ display: 'flex', flexDirection: 'column', gap: 10 }}>
            <div className="ai-row" style={{ justifyContent: 'space-between' }}>
              <span className="badge badge-purple">Source: {result.generation_source}</span>
              {!result.blocked && result.refined_impression && (
                <button
                  type="button"
                  className="btn-secondary ai-btn-sm"
                  onClick={() => onApplyRefinedDraft(result.refined_impression)}
                >
                  Apply to Editable Draft
                </button>
              )}
            </div>
            {result.fallback_reason && (
              <div style={{ fontSize: '0.73rem', color: 'var(--text-secondary)' }}>
                {result.fallback_reason}
              </div>
            )}
            <label className="ai-sr-only" htmlFor="assistant-refined-output">Refined draft output</label>
            <textarea
              id="assistant-refined-output"
              name="refinedImpression"
              className="ai-textarea"
              rows={7}
              readOnly
              value={result.refined_impression || 'Refinement blocked by clinical guardrails.'}
            />
          </div>
        )}
      </div>

      {result && <GuardrailAuditPanel audit={result.guardrail_audit} title="Refined Draft Guardrail Audit" />}
    </div>
  );
};
