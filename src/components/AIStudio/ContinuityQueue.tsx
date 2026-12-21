import React, { useCallback, useEffect, useState } from 'react';
import { CalendarClock, Plus, RefreshCw } from 'lucide-react';
import type { ClinicalStudy } from '../../types';
import type { ContinuityItem, ContinuityPriority, ContinuityStatus } from '../../types/ai';
import { AIApiError, LuminaRadAPI } from '../../services/api';
import './aiStudioStyles.css';

interface ContinuityQueueProps {
  study: ClinicalStudy;
  authToken: string;
}

export const ContinuityQueue: React.FC<ContinuityQueueProps> = ({ study, authToken }) => {
  const [items, setItems] = useState<ContinuityItem[]>([]);
  const [total, setTotal] = useState(0);
  const [offset, setOffset] = useState(0);
  const [statusFilter, setStatusFilter] = useState<ContinuityStatus | ''>('');
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [findingSummary, setFindingSummary] = useState(study.primaryAnomaly);
  const [recommendationText, setRecommendationText] = useState(
    study.recommendations[0] || 'Follow-up imaging per applicable consensus guideline.'
  );
  const [priority, setPriority] = useState<ContinuityPriority>('HIGH');
  const limit = 5;

  useEffect(() => {
    setFindingSummary(study.primaryAnomaly);
    setRecommendationText(
      study.recommendations[0] || 'Follow-up imaging per applicable consensus guideline.'
    );
  }, [study.id, study.primaryAnomaly, study.recommendations]);

  const fetchItems = useCallback(async () => {
    setLoading(true);
    setError(null);
    try {
      const resp = await LuminaRadAPI.ai.listContinuity({
        status: statusFilter || undefined,
        limit,
        offset,
      });
      setItems(resp.items);
      setTotal(resp.total);
    } catch (err) {
      setError(
        err instanceof AIApiError ? `${err.errorCode}: ${err.message}` : 'Failed to load continuity queue.'
      );
    } finally {
      setLoading(false);
    }
  }, [statusFilter, offset]);

  useEffect(() => {
    void fetchItems();
  }, [fetchItems]);

  const handleCreate = async () => {
    if (findingSummary.trim().length < 3) {
      setError('Finding summary must be at least 3 characters.');
      return;
    }
    setError(null);
    try {
      await LuminaRadAPI.ai.createContinuity({
        study_id: study.id,
        patient_id: study.metadata.patientId,
        finding_summary: findingSummary.trim(),
        recommendation_text: recommendationText.trim(),
        priority,
      });
      setOffset(0);
      await fetchItems();
    } catch (err) {
      setError(
        err instanceof AIApiError ? `${err.errorCode}: ${err.message}` : 'Could not add continuity item.'
      );
    }
  };

  const handleStatusChange = async (itemId: string, nextStatus: ContinuityStatus) => {
    if (!authToken.trim()) {
      setError('Enter your clinician Bearer token in the Approval Panel before updating follow-up status.');
      return;
    }
    setError(null);
    try {
      await LuminaRadAPI.ai.updateContinuityStatus(itemId, nextStatus, authToken);
      await fetchItems();
    } catch (err) {
      setError(
        err instanceof AIApiError ? `HTTP ${err.status}: ${err.message}` : 'Could not update item status.'
      );
    }
  };

  return (
    <div className="ai-card">
      <div className="ai-card-header">
        <div>
          <div className="ai-card-title">
            <CalendarClock size={16} color="var(--cyan-bright)" />
            <span>Continuity Follow-Up Queue</span>
          </div>
          <div className="ai-card-subtitle">
            Tracks incidental &amp; critical follow-up recommendations in SQLite ({total} total items).
          </div>
        </div>
        <div className="ai-row">
          <label htmlFor="continuity-status-filter" className="ai-sr-only">Filter continuity items by status</label>
          <select
            id="continuity-status-filter"
            name="continuityStatusFilter"
            className="ai-select"
            style={{ width: 140 }}
            value={statusFilter}
            onChange={(e) => {
              setOffset(0);
              setStatusFilter(e.target.value as ContinuityStatus | '');
            }}
          >
            <option value="">All Statuses</option>
            <option value="PENDING">PENDING</option>
            <option value="ORDERED">ORDERED</option>
            <option value="SCHEDULED">SCHEDULED</option>
            <option value="CLOSED">CLOSED</option>
          </select>
          <button type="button" className="btn-secondary ai-btn-sm" onClick={() => void fetchItems()}>
            <RefreshCw size={12} /> Refresh
          </button>
        </div>
      </div>

      {/* Add new follow-up item */}
      <div className="ai-citation-card" style={{ borderLeftColor: 'var(--emerald-success)' }}>
        <span className="ai-label">Log Follow-Up Item for Active Study ({study.id})</span>
        <div className="ai-grid-2">
          <div>
            <label htmlFor="continuity-finding-summary" className="ai-sr-only">Finding summary</label>
            <input
              id="continuity-finding-summary"
              name="findingSummary"
              className="ai-input"
              value={findingSummary}
              onChange={(e) => setFindingSummary(e.target.value)}
              placeholder="Finding summary..."
            />
          </div>
          <div>
            <label htmlFor="continuity-priority" className="ai-sr-only">Follow-up priority</label>
            <select
              id="continuity-priority"
              name="continuityPriority"
              className="ai-select"
              value={priority}
              onChange={(e) => setPriority(e.target.value as ContinuityPriority)}
            >
              <option value="URGENT">URGENT</option>
              <option value="HIGH">HIGH</option>
              <option value="ROUTINE">ROUTINE</option>
            </select>
          </div>
        </div>
        <div className="ai-row">
          <label htmlFor="continuity-recommendation" className="ai-sr-only">Recommended follow-up action</label>
          <input
            id="continuity-recommendation"
            name="recommendationText"
            className="ai-input"
            style={{ flex: 1, minWidth: 200 }}
            value={recommendationText}
            onChange={(e) => setRecommendationText(e.target.value)}
            placeholder="Recommended follow-up action..."
          />
          <button type="button" className="btn-primary ai-btn-sm" onClick={handleCreate}>
            <Plus size={13} /> Log Follow-Up
          </button>
        </div>
      </div>

      {error && <div className="ai-error-box">{error}</div>}

      {loading ? (
        <div className="ai-skeleton" style={{ height: 70 }} />
      ) : items.length === 0 ? (
        <div className="ai-empty-state">
          No continuity follow-up items match the current filter. Log a follow-up item above to track it.
        </div>
      ) : (
        <div style={{ display: 'flex', flexDirection: 'column', gap: 8 }}>
          {items.map((item) => (
            <div key={item.id} className="ai-citation-card">
              <div className="ai-row" style={{ justifyContent: 'space-between' }}>
                <strong>{item.finding_summary}</strong>
                <div className="ai-row">
                  <span
                    className={`badge ${
                      item.priority === 'URGENT'
                        ? 'ai-pill-block'
                        : item.priority === 'HIGH'
                        ? 'ai-pill-warn'
                        : 'badge-cyan'
                    }`}
                  >
                    {item.priority}
                  </span>
                  <select
                    id={`continuity-item-status-${item.id}`}
                    name={`status-${item.id}`}
                    aria-label={`Status for ${item.finding_summary}`}
                    className="ai-select"
                    style={{ width: 125, padding: '3px 6px', fontSize: '0.72rem' }}
                    value={item.status}
                    onChange={(e) => void handleStatusChange(item.id, e.target.value as ContinuityStatus)}
                    title="Requires authenticated clinician Bearer token"
                  >
                    <option value="PENDING">PENDING</option>
                    <option value="ORDERED">ORDERED</option>
                    <option value="SCHEDULED">SCHEDULED</option>
                    <option value="CLOSED">CLOSED</option>
                  </select>
                </div>
              </div>
              <div style={{ fontSize: '0.77rem', color: 'var(--text-primary)' }}>{item.recommendation_text}</div>
              <div className="font-mono" style={{ fontSize: '0.69rem', color: 'var(--text-muted)' }}>
                {item.id} • Study: {item.study_id} • Patient: {item.patient_id}
              </div>
            </div>
          ))}
        </div>
      )}

      <div className="ai-row" style={{ justifyContent: 'space-between' }}>
        <span style={{ fontSize: '0.74rem', color: 'var(--text-muted)' }}>
          Showing {items.length > 0 ? offset + 1 : 0}–{offset + items.length} of {total}
        </span>
        <div className="ai-row">
          <button
            type="button"
            className="btn-secondary ai-btn-sm"
            disabled={offset === 0}
            onClick={() => setOffset((v) => Math.max(0, v - limit))}
          >
            Previous
          </button>
          <button
            type="button"
            className="btn-secondary ai-btn-sm"
            disabled={offset + limit >= total}
            onClick={() => setOffset((v) => v + limit)}
          >
            Next
          </button>
        </div>
      </div>
    </div>
  );
};
