import React from 'react';
import { ShieldCheck, ShieldAlert, AlertTriangle, CheckCircle2, MinusCircle } from 'lucide-react';
import type { GuardrailAuditResult, GuardrailStatus } from '../../types/ai';
import './aiStudioStyles.css';

interface GuardrailAuditPanelProps {
  audit: GuardrailAuditResult | null;
  title?: string;
  loading?: boolean;
}

const LAYER_LABELS: Record<string, string> = {
  domain_gate: 'Layer 1: Domain Gate',
  anatomy_lock: 'Layer 2: Anatomy & Modality Lock',
  grounding: 'Layer 3: Source-Text Grounding',
  discrepancies: 'Layer 4: Laterality / Negation / Size / Omission',
  signoff_gate: 'Layer 5: Human Sign-Off Gate',
};

function statusClass(s: GuardrailStatus): string {
  if (s === 'PASS') return 'ai-pill-pass';
  if (s === 'WARN') return 'ai-pill-warn';
  if (s === 'BLOCK') return 'ai-pill-block';
  return 'ai-pill-skip';
}

function StatusIcon({ status }: { status: GuardrailStatus }) {
  if (status === 'PASS') return <CheckCircle2 size={13} />;
  if (status === 'WARN') return <AlertTriangle size={13} />;
  if (status === 'BLOCK') return <ShieldAlert size={13} />;
  return <MinusCircle size={13} />;
}

export const GuardrailAuditPanel: React.FC<GuardrailAuditPanelProps> = ({
  audit,
  title = '5-Layer Clinical Guardrail Audit',
  loading = false,
}) => {
  return (
    <div className="ai-card">
      <div className="ai-card-header">
        <div className="ai-card-title">
          <ShieldCheck size={16} color="var(--cyan-bright)" />
          <span>{title}</span>
        </div>
        {audit && (
          <span className={`badge ${statusClass(audit.overall_status)}`}>
            <StatusIcon status={audit.overall_status} />
            <span>{audit.overall_status}</span>
          </span>
        )}
      </div>

      {loading ? (
        <div style={{ display: 'flex', flexDirection: 'column', gap: 8 }}>
          <div className="ai-skeleton" style={{ width: '90%' }} />
          <div className="ai-skeleton" style={{ width: '72%' }} />
          <div className="ai-skeleton" style={{ width: '80%' }} />
        </div>
      ) : !audit ? (
        <div className="ai-empty-state">
          No audit result yet. Generate an Impression draft or run a guardrail test to inspect all 5 safety layers.
        </div>
      ) : (
        <>
          {typeof audit.metrics?.grounded_ratio === 'number' && (
            <div className="ai-grid-2">
              <div className="ai-stat-tile">
                <span className="ai-stat-label">Groundedness Score</span>
                <span className="ai-stat-value">
                  {Math.round(audit.metrics.grounded_ratio * 100)}%
                </span>
              </div>
              <div className="ai-stat-tile">
                <span className="ai-stat-label">Grounded Statements</span>
                <span className="ai-stat-value">
                  {audit.metrics.grounded_statements ?? 0} / {audit.metrics.total_statements ?? 0}
                </span>
              </div>
            </div>
          )}

          {audit.layers && audit.layers.length > 0 && (
            <div style={{ display: 'flex', flexDirection: 'column', gap: 8 }}>
              {audit.layers.map((layer) => (
                <div
                  key={layer.layer}
                  style={{
                    display: 'flex',
                    justifyContent: 'space-between',
                    alignItems: 'center',
                    padding: '8px 10px',
                    background: 'var(--surface-subtle)',
                    border: '1px solid var(--border-subtle)',
                    borderRadius: 'var(--radius-sm)',
                    gap: 10,
                  }}
                >
                  <span style={{ fontSize: '0.8rem', fontWeight: 600 }}>
                    {LAYER_LABELS[layer.layer] || layer.layer}
                  </span>
                  <span className={`badge ${statusClass(layer.status)}`}>
                    <StatusIcon status={layer.status} />
                    <span>{layer.status}</span>
                  </span>
                </div>
              ))}
            </div>
          )}

          {audit.issues && audit.issues.length > 0 && (
            <div style={{ display: 'flex', flexDirection: 'column', gap: 6 }}>
              <span className="ai-label">Detected Findings & Explanations</span>
              {audit.issues.map((issue, idx) => (
                <div
                  key={`${issue.code}-${idx}`}
                  className={issue.severity === 'CRITICAL' ? 'ai-error-box' : 'ai-draft-banner'}
                >
                  <div>
                    <strong className="font-mono" style={{ fontSize: '0.73rem' }}>
                      [{issue.layer} • {issue.code}]
                    </strong>{' '}
                    {issue.message}
                  </div>
                </div>
              ))}
            </div>
          )}

          {audit.metrics?.traceability && audit.metrics.traceability.length > 0 && (
            <div style={{ display: 'flex', flexDirection: 'column', gap: 6 }}>
              <span className="ai-label">Statement Evidence Traceability</span>
              {audit.metrics.traceability.map((entry, idx) => (
                <div key={idx} className="ai-citation-card">
                  <div className="ai-row" style={{ justifyContent: 'space-between' }}>
                    <span style={{ fontWeight: 600, fontSize: '0.77rem' }}>
                      {entry.statement}
                    </span>
                    <span className={`badge ${entry.grounded ? 'ai-pill-pass' : 'ai-pill-block'}`}>
                      {entry.grounded ? `Grounded (${Math.round(entry.token_overlap * 100)}%)` : 'Ungrounded'}
                    </span>
                  </div>
                  <div className="font-mono" style={{ fontSize: '0.7rem', color: 'var(--text-secondary)' }}>
                    Evidence: {entry.evidence_ids.length > 0 ? entry.evidence_ids.join(', ') : 'None matched'}
                  </div>
                </div>
              ))}
            </div>
          )}
        </>
      )}
    </div>
  );
};
