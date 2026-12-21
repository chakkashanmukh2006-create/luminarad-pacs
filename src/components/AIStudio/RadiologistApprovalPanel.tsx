import React, { useState } from 'react';
import { CheckCircle2, XCircle, Edit3, Lock, RefreshCw, AlertTriangle } from 'lucide-react';
import type { WorkflowStateResponse } from '../../types/ai';
import { AIApiError, LuminaRadAPI } from '../../services/api';
import { GuardrailAuditPanel } from './GuardrailAuditPanel';
import './aiStudioStyles.css';

interface RadiologistApprovalPanelProps {
  workflows: WorkflowStateResponse[];
  activeThreadId: string | null;
  onSelectThread: (threadId: string) => void;
  onWorkflowUpdated: (wf: WorkflowStateResponse) => void;
  authToken: string;
  onAuthTokenChange: (token: string) => void;
}

function formatAuthError(err: unknown): string {
  if (err instanceof AIApiError) {
    if (err.status === 503) {
      return 'HTTP 503 — Clinician authentication is not configured on the server (set CLINICIAN_AUTH_TOKENS in .env).';
    }
    if (err.status === 401) {
      return `HTTP 401 — Authentication failed: ${err.message}`;
    }
    if (err.status === 403) {
      return `HTTP 403 — Authorization denied: ${err.message}`;
    }
    if (err.status === 409) {
      return `HTTP 409 — Conflict: ${err.message}`;
    }
    return `HTTP ${err.status} (${err.errorCode}): ${err.message}`;
  }
  return 'Unexpected error communicating with workflow approval endpoint.';
}

export const RadiologistApprovalPanel: React.FC<RadiologistApprovalPanelProps> = ({
  workflows,
  activeThreadId,
  onSelectThread,
  onWorkflowUpdated,
  authToken,
  onAuthTokenChange,
}) => {
  const activeWf = workflows.find((w) => w.thread_id === activeThreadId) || workflows[0] || null;
  const [editedText, setEditedText] = useState(activeWf?.impression_text || '');
  const [overrideReason, setOverrideReason] = useState('');
  const [rejectReason, setRejectReason] = useState('');
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [notice, setNotice] = useState<string | null>(null);

  React.useEffect(() => {
    setEditedText(activeWf?.impression_text || '');
    setError(null);
    setNotice(null);
  }, [activeWf?.thread_id, activeWf?.impression_text]);

  const handleRefresh = async () => {
    if (!activeWf) return;
    setLoading(true);
    setError(null);
    try {
      const fresh = await LuminaRadAPI.ai.getWorkflow(activeWf.thread_id);
      onWorkflowUpdated(fresh);
      setNotice('Refreshed latest persisted workflow state from SQLite.');
    } catch (err) {
      setError(formatAuthError(err));
    } finally {
      setLoading(false);
    }
  };

  const handleEditReaudit = async () => {
    if (!activeWf) return;
    if (!authToken.trim()) {
      setError('Enter your clinician Bearer token below before editing/re-auditing.');
      return;
    }
    setLoading(true);
    setError(null);
    setNotice(null);
    try {
      const updated = await LuminaRadAPI.ai.reviewEditWorkflow(
        activeWf.thread_id,
        editedText,
        authToken
      );
      onWorkflowUpdated(updated);
      setNotice(`Draft edited & re-audited (${updated.guardrail_status}). Still paused for explicit sign-off.`);
    } catch (err) {
      setError(formatAuthError(err));
    } finally {
      setLoading(false);
    }
  };

  const handleApprove = async () => {
    if (!activeWf) return;
    if (!authToken.trim()) {
      setError('Enter an attending or radiologist Bearer token to approve.');
      return;
    }
    setLoading(true);
    setError(null);
    setNotice(null);
    try {
      const updated = await LuminaRadAPI.ai.approveWorkflow(
        activeWf.thread_id,
        {
          edited_impression: editedText !== activeWf.impression_text ? editedText : undefined,
          override_reason: overrideReason.trim() || undefined,
        },
        authToken
      );
      onWorkflowUpdated(updated);
      setNotice(`Approved by authenticated clinician: ${updated.clinician_name || 'Verified Reviewer'}.`);
    } catch (err) {
      setError(formatAuthError(err));
    } finally {
      setLoading(false);
    }
  };

  const handleReject = async () => {
    if (!activeWf) return;
    if (!authToken.trim()) {
      setError('Enter an attending or radiologist Bearer token to reject.');
      return;
    }
    if (rejectReason.trim().length < 5) {
      setError('Enter a rejection reason (at least 5 characters).');
      return;
    }
    setLoading(true);
    setError(null);
    setNotice(null);
    try {
      const updated = await LuminaRadAPI.ai.rejectWorkflow(
        activeWf.thread_id,
        rejectReason.trim(),
        authToken
      );
      onWorkflowUpdated(updated);
      setNotice(`Rejected by authenticated clinician: ${updated.clinician_name || 'Verified Reviewer'}.`);
    } catch (err) {
      setError(formatAuthError(err));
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
              <Lock size={16} color="var(--cyan-bright)" />
              <span>Radiologist Approval Panel (Human-in-the-Loop)</span>
            </div>
            <div className="ai-card-subtitle">
              Protected by backend Bearer token RBAC — frontend never trusts unauthenticated names or roles.
            </div>
          </div>
          {activeWf && (
            <button type="button" className="btn-secondary ai-btn-sm" onClick={handleRefresh} disabled={loading}>
              <RefreshCw size={12} /> Refresh State
            </button>
          )}
        </div>

        {/* Runtime-only auth token input (NEVER hardcoded or persisted!) */}
        <form
          className="ai-citation-card"
          style={{ borderLeftColor: 'var(--purple-ai)' }}
          onSubmit={(e) => e.preventDefault()}
          autoComplete="off"
        >
          <label className="ai-label" htmlFor="clinician-bearer-input">
            Clinician Bearer Token (In-Memory Only — Never Stored or Committed)
          </label>
          <input
            id="clinician-bearer-input"
            name="clinicianBearerToken"
            type="password"
            className="ai-input font-mono"
            value={authToken}
            onChange={(e) => onAuthTokenChange(e.target.value)}
            placeholder="Paste token from server CLINICIAN_AUTH_TOKENS env var..."
            autoComplete="new-password"
          />
          <div style={{ fontSize: '0.72rem', color: 'var(--text-muted)' }}>
            Only <code>attending</code> / <code>radiologist</code> tokens may approve or reject. <code>resident</code> tokens may edit &amp; re-audit.
          </div>
        </form>

        {workflows.length === 0 ? (
          <div className="ai-empty-state">
            No workflow threads started in this session yet. Go to <strong>Impression Generator</strong> and click{' '}
            <strong>Send to Approval Workflow</strong> to launch a persistent LangGraph review.
          </div>
        ) : (
          <>
            <div style={{ display: 'flex', flexDirection: 'column', gap: 6 }}>
              <span className="ai-label">Session Workflow Queue ({workflows.length})</span>
              <div className="ai-row">
                {workflows.map((wf) => (
                  <button
                    key={wf.thread_id}
                    type="button"
                    className={activeWf?.thread_id === wf.thread_id ? 'btn-primary ai-btn-sm' : 'btn-secondary ai-btn-sm'}
                    onClick={() => onSelectThread(wf.thread_id)}
                  >
                    <span className="font-mono">{wf.thread_id}</span>
                    <span>• {wf.approval_status}</span>
                  </button>
                ))}
              </div>
            </div>

            {activeWf && (
              <>
                <div className="ai-grid-4">
                  <div className="ai-stat-tile">
                    <span className="ai-stat-label">Workflow Status</span>
                    <span className="ai-stat-value" style={{ fontSize: '0.82rem' }}>
                      {activeWf.approval_status}
                    </span>
                  </div>
                  <div className="ai-stat-tile">
                    <span className="ai-stat-label">Guardrails</span>
                    <span className="ai-stat-value" style={{ fontSize: '0.9rem' }}>
                      {activeWf.guardrail_status || 'PENDING'}
                    </span>
                  </div>
                  <div className="ai-stat-tile">
                    <span className="ai-stat-label">Auto-Repairs Used</span>
                    <span className="ai-stat-value">{activeWf.repair_attempts} / 1</span>
                  </div>
                  <div className="ai-stat-tile">
                    <span className="ai-stat-label">Authenticated Clinician</span>
                    <span className="ai-stat-value" style={{ fontSize: '0.78rem' }}>
                      {activeWf.clinician_name || 'Pending Review'}
                    </span>
                  </div>
                </div>

                {activeWf.is_paused && (
                  <div className="ai-draft-banner">
                    <AlertTriangle size={14} />
                    <span>Paused at LangGraph <code>human_review_gate</code>. {activeWf.review_message}</span>
                  </div>
                )}

                <div>
                  <label className="ai-label" htmlFor="approval-editable-draft">Reviewable / Editable Impression Draft</label>
                  <textarea
                    id="approval-editable-draft"
                    name="approvalEditedDraft"
                    className="ai-textarea ai-draft-textarea"
                    rows={8}
                    value={editedText}
                    onChange={(e) => setEditedText(e.target.value)}
                    disabled={!activeWf.is_paused}
                  />
                </div>

                <div className="ai-grid-2">
                  <div>
                    <label className="ai-label" htmlFor="approval-override-reason">Override Justification (Required if Critical Flag Unresolved)</label>
                    <input
                      id="approval-override-reason"
                      name="overrideReason"
                      className="ai-input"
                      value={overrideReason}
                      onChange={(e) => setOverrideReason(e.target.value)}
                      placeholder=">= 10 chars if overriding critical flag..."
                      disabled={!activeWf.is_paused}
                    />
                  </div>
                  <div>
                    <label className="ai-label" htmlFor="approval-reject-reason">Rejection Reason (For Reject Action)</label>
                    <input
                      id="approval-reject-reason"
                      name="rejectReason"
                      className="ai-input"
                      value={rejectReason}
                      onChange={(e) => setRejectReason(e.target.value)}
                      placeholder="Reason for rejecting this draft..."
                      disabled={!activeWf.is_paused}
                    />
                  </div>
                </div>

                {error && <div className="ai-error-box">{error}</div>}
                {notice && <div className="ai-success-box">{notice}</div>}

                <div className="ai-row">
                  <button
                    type="button"
                    className="btn-secondary ai-btn-sm"
                    onClick={handleEditReaudit}
                    disabled={loading || !activeWf.is_paused}
                  >
                    <Edit3 size={13} /> Save Edit &amp; Re-Audit
                  </button>
                  <button
                    type="button"
                    className="btn-primary ai-btn-sm"
                    onClick={handleApprove}
                    disabled={loading || !activeWf.is_paused}
                  >
                    <CheckCircle2 size={13} /> Approve Report
                  </button>
                  <button
                    type="button"
                    className="btn-danger ai-btn-sm"
                    onClick={handleReject}
                    disabled={loading || !activeWf.is_paused}
                  >
                    <XCircle size={13} /> Reject Draft
                  </button>
                </div>
              </>
            )}
          </>
        )}
      </div>

      {activeWf && (
        <GuardrailAuditPanel
          audit={activeWf.guardrail_audit}
          title={`Workflow Guardrail Audit (${activeWf.thread_id})`}
        />
      )}
    </div>
  );
};
