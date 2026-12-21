import React, { useEffect, useState } from 'react';
import { Activity, RefreshCw } from 'lucide-react';
import type { EvaluationBenchmarkResponse, WorkflowStateResponse } from '../../types/ai';
import { LuminaRadAPI } from '../../services/api';
import './aiStudioStyles.css';

interface AIStudioOverviewProps {
  activeGenerationSource: string | null;
  workflows: WorkflowStateResponse[];
}

export const AIStudioOverview: React.FC<AIStudioOverviewProps> = ({
  activeGenerationSource,
  workflows,
}) => {
  const [evalData, setEvalData] = useState<EvaluationBenchmarkResponse | null>(null);
  const [loading, setLoading] = useState(false);

  const loadEval = async () => {
    setLoading(true);
    try {
      const data = await LuminaRadAPI.ai.getEvaluation();
      setEvalData(data);
    } catch {
      setEvalData(null);
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    void loadEval();
  }, []);

  const pendingCount = workflows.filter((w) => w.approval_status === 'PENDING_RADIOLOGIST_APPROVAL').length;
  const approvedCount = workflows.filter((w) => w.approval_status === 'APPROVED').length;

  return (
    <div className="ai-card" style={{ padding: 14 }}>
      <div className="ai-card-header" style={{ paddingBottom: 8 }}>
        <div className="ai-card-title" style={{ fontSize: '0.86rem' }}>
          <Activity size={15} color="var(--cyan-bright)" />
          <span>AI Studio Overview</span>
          <span className="badge badge-purple">Synthetic Metrics</span>
        </div>
        <button type="button" className="btn-secondary ai-btn-sm" onClick={loadEval} disabled={loading}>
          <RefreshCw size={12} /> Refresh
        </button>
      </div>

      <div className="ai-grid-4">
        <div className="ai-stat-tile">
          <span className="ai-stat-label">Generation Source</span>
          <span className="ai-stat-value" style={{ fontSize: '0.86rem' }}>
            {activeGenerationSource || evalData?.metrics.active_llm_mode || 'offline_hybrid'}
          </span>
        </div>
        <div className="ai-stat-tile">
          <span className="ai-stat-label">Pending Approvals</span>
          <span className="ai-stat-value" style={{ color: pendingCount > 0 ? 'var(--amber-warn)' : '#ffffff' }}>
            {pendingCount}
          </span>
        </div>
        <div className="ai-stat-tile">
          <span className="ai-stat-label">Approved (Session)</span>
          <span className="ai-stat-value" style={{ color: 'var(--emerald-success)' }}>
            {approvedCount}
          </span>
        </div>
        <div className="ai-stat-tile">
          <span className="ai-stat-label">Trap Detection (Synthetic)</span>
          <span className="ai-stat-value" style={{ color: 'var(--cyan-bright)' }}>
            {evalData ? `${evalData.metrics.guardrail_trap_detection_percent}%` : loading ? '...' : '—'}
          </span>
        </div>
      </div>
    </div>
  );
};
