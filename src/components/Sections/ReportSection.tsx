import React, { useEffect, useState } from 'react';
import type { ClinicalStudy } from '../../types';
import type { ImpressionGenerateResponse, WorkflowStateResponse } from '../../types/ai';
import { LuminaRadAPI } from '../../services/api';
import { DicomMetadataTab } from '../AnalysisTabs/DicomMetadataTab';
import {
  AIImpressionGenerator,
  AIStudioOverview,
  CompareStylesPanel,
  ContinuityQueue,
  GuardrailTrapDemos,
  MedicalRAGAssistant,
  PriorStudyComparison,
  RadiologistApprovalPanel,
  RadiologistProfilesPanel,
  ReportAssistant,
} from '../AIStudio';
import {
  User,
  FileText,
  Activity,
  Sparkles,
  Wand2,
  BookOpen,
  GitCompare,
  Lock,
  CalendarClock,
  FlaskConical,
  UserCog,
  Columns2,
} from 'lucide-react';

interface ReportSectionProps {
  studies: ClinicalStudy[];
  selectedStudy: ClinicalStudy;
  onSelectStudy: (study: ClinicalStudy) => void;
  onOpenWorkstation: (study: ClinicalStudy) => void;
}

type StudioTab =
  | 'impression'
  | 'compare_styles'
  | 'profiles'
  | 'assistant'
  | 'rag'
  | 'compare'
  | 'approval'
  | 'continuity'
  | 'traps'
  | 'report_tags';

export const ReportSection: React.FC<ReportSectionProps> = ({
  studies,
  selectedStudy,
  onSelectStudy,
  onOpenWorkstation,
}) => {
  const [activeTab, setActiveTab] = useState<StudioTab>('impression');
  const [latestDraftResp, setLatestDraftResp] = useState<ImpressionGenerateResponse | null>(null);
  const [editableDraft, setEditableDraft] = useState<string>('');
  const [latestFindingsText, setLatestFindingsText] = useState<string>(
    selectedStudy.findings.join('\n')
  );
  const [workflows, setWorkflows] = useState<WorkflowStateResponse[]>([]);
  const [activeThreadId, setActiveThreadId] = useState<string | null>(null);
  // Runtime-only clinician Bearer token (never hardcoded, never persisted to disk)
  const [clinicianToken, setClinicianToken] = useState<string>('');

  // Hydrate persisted LangGraph workflow threads from SQLite on mount
  useEffect(() => {
    let active = true;
    LuminaRadAPI.ai
      .listWorkflows({ limit: 25 })
      .then((res) => {
        if (!active || !res.items.length) return;
        setWorkflows((prev) => {
          const seen = new Set(prev.map((w) => w.thread_id));
          return [...prev, ...res.items.filter((item) => !seen.has(item.thread_id))];
        });
        setActiveThreadId((curr) => curr || res.items[0].thread_id);
      })
      .catch(() => {
        // Offline / backend unreachable — keep session queue gracefully empty
      });
    return () => {
      active = false;
    };
  }, []);

  const handleImpressionGenerated = (resp: ImpressionGenerateResponse, findingsText: string) => {
    setLatestDraftResp(resp);
    setLatestFindingsText(findingsText);
  };

  const handleWorkflowStarted = (wf: WorkflowStateResponse) => {
    setWorkflows((prev) => [wf, ...prev.filter((item) => item.thread_id !== wf.thread_id)]);
    setActiveThreadId(wf.thread_id);
    setActiveTab('approval');
  };

  const handleWorkflowUpdated = (wf: WorkflowStateResponse) => {
    setWorkflows((prev) => prev.map((item) => (item.thread_id === wf.thread_id ? wf : item)));
  };

  const pendingApprovals = workflows.filter(
    (w) => w.approval_status === 'PENDING_RADIOLOGIST_APPROVAL'
  ).length;

  return (
    <div className="report-section-container">
      {/* Patient Header & Quick Switcher (Preserved) */}
      <div className="report-header-banner glass-panel">
        <div className="patient-active-badge">
          <div className="patient-avatar-circle">
            <User size={20} />
          </div>
          <div>
            <div className="header-patient-name">{selectedStudy.metadata.patientName}</div>
            <div className="header-patient-meta font-mono">
              ID: {selectedStudy.metadata.patientId} • {selectedStudy.metadata.patientAge} •{' '}
              {selectedStudy.metadata.patientSex} • {selectedStudy.metadata.institutionName}
            </div>
          </div>
        </div>

        <div className="patient-switcher-wrap">
          <label htmlFor="report-patient-select" className="sr-only" style={{ position: 'absolute', width: 1, height: 1, overflow: 'hidden', clip: 'rect(0,0,0,0)' }}>
            Select patient study
          </label>
          <select
            id="report-patient-select"
            name="patientStudy"
            value={selectedStudy.id}
            onChange={(e) => {
              const found = studies.find((s) => s.id === e.target.value);
              if (found) {
                onSelectStudy(found);
                setLatestDraftResp(null);
                setEditableDraft('');
                setLatestFindingsText(found.findings.join('\n'));
              }
            }}
            className="patient-select-dropdown font-mono"
          >
            {studies.map((s) => (
              <option key={s.id} value={s.id}>
                {s.metadata.patientName} ({s.bodyPart})
              </option>
            ))}
          </select>

          <button className="btn-secondary" onClick={() => onOpenWorkstation(selectedStudy)}>
            <Activity size={14} />
            <span>Open in Viewport</span>
          </button>
        </div>
      </div>

      {/* AI Studio Overview Strip */}
      <AIStudioOverview
        activeGenerationSource={latestDraftResp?.generation_source || null}
        workflows={workflows}
      />

      {/* AI Studio & Classic Report Sub-Navigation */}
      <div className="ai-studio-tabs glass-panel" role="tablist" aria-label="AI Studio Modules">
        <button
          type="button"
          className={`studio-tab-btn ${activeTab === 'impression' ? 'active' : ''}`}
          onClick={() => setActiveTab('impression')}
        >
          <Sparkles size={14} />
          <span>Impression Generator</span>
        </button>
        <button
          type="button"
          className={`studio-tab-btn ${activeTab === 'compare_styles' ? 'active' : ''}`}
          onClick={() => setActiveTab('compare_styles')}
        >
          <Columns2 size={14} />
          <span>Compare Styles</span>
        </button>
        <button
          type="button"
          className={`studio-tab-btn ${activeTab === 'profiles' ? 'active' : ''}`}
          onClick={() => setActiveTab('profiles')}
        >
          <UserCog size={14} />
          <span>Profiles</span>
        </button>
        <button
          type="button"
          className={`studio-tab-btn ${activeTab === 'assistant' ? 'active' : ''}`}
          onClick={() => setActiveTab('assistant')}
        >
          <Wand2 size={14} />
          <span>Report Assistant</span>
        </button>
        <button
          type="button"
          className={`studio-tab-btn ${activeTab === 'rag' ? 'active' : ''}`}
          onClick={() => setActiveTab('rag')}
        >
          <BookOpen size={14} />
          <span>Medical RAG</span>
        </button>
        <button
          type="button"
          className={`studio-tab-btn ${activeTab === 'compare' ? 'active' : ''}`}
          onClick={() => setActiveTab('compare')}
        >
          <GitCompare size={14} />
          <span>Prior Compare</span>
        </button>
        <button
          type="button"
          className={`studio-tab-btn ${activeTab === 'approval' ? 'active' : ''}`}
          onClick={() => setActiveTab('approval')}
        >
          <Lock size={14} />
          <span>Approval Panel</span>
          {pendingApprovals > 0 && <span className="pending-count-pill">{pendingApprovals}</span>}
        </button>
        <button
          type="button"
          className={`studio-tab-btn ${activeTab === 'continuity' ? 'active' : ''}`}
          onClick={() => setActiveTab('continuity')}
        >
          <CalendarClock size={14} />
          <span>Continuity</span>
        </button>
        <button
          type="button"
          className={`studio-tab-btn ${activeTab === 'traps' ? 'active' : ''}`}
          onClick={() => setActiveTab('traps')}
        >
          <FlaskConical size={14} />
          <span>Guardrail Traps</span>
        </button>
        <button
          type="button"
          className={`studio-tab-btn ${activeTab === 'report_tags' ? 'active' : ''}`}
          onClick={() => setActiveTab('report_tags')}
        >
          <FileText size={14} />
          <span>Report &amp; DICOM Tags</span>
        </button>
      </div>

      {/* Active Studio Panel */}
      {activeTab === 'impression' && (
        <AIImpressionGenerator
          study={selectedStudy}
          onImpressionGenerated={handleImpressionGenerated}
          onWorkflowStarted={handleWorkflowStarted}
          editableDraft={editableDraft}
          setEditableDraft={setEditableDraft}
          latestResponse={latestDraftResp}
        />
      )}

      {activeTab === 'compare_styles' && (
        <CompareStylesPanel
          study={selectedStudy}
          findingsText={latestFindingsText}
        />
      )}

      {activeTab === 'profiles' && <RadiologistProfilesPanel />}

      {activeTab === 'assistant' && (
        <ReportAssistant
          study={selectedStudy}
          findingsText={latestFindingsText}
          currentDraft={editableDraft || selectedStudy.pathologySummary}
          onApplyRefinedDraft={(text) => {
            setEditableDraft(text);
            setActiveTab('impression');
          }}
        />
      )}

      {activeTab === 'rag' && <MedicalRAGAssistant study={selectedStudy} />}

      {activeTab === 'compare' && <PriorStudyComparison study={selectedStudy} />}

      {activeTab === 'approval' && (
        <RadiologistApprovalPanel
          workflows={workflows}
          activeThreadId={activeThreadId}
          onSelectThread={setActiveThreadId}
          onWorkflowUpdated={handleWorkflowUpdated}
          authToken={clinicianToken}
          onAuthTokenChange={setClinicianToken}
        />
      )}

      {activeTab === 'continuity' && (
        <ContinuityQueue study={selectedStudy} authToken={clinicianToken} />
      )}

      {activeTab === 'traps' && <GuardrailTrapDemos />}

      {/* Preserved Original Printable Summary & Searchable DICOM Metadata Registry */}
      {activeTab === 'report_tags' && (
        <>
          <div className="clinical-summary-box glass-panel">
            <div className="summary-header">
              <FileText size={18} className="text-cyan" />
              <h3>Official Radiological Examination Report</h3>
              <span className="confidential-stamp">CONFIDENTIAL • MEDICAL RECORD</span>
            </div>

            <div className="summary-grid">
              <div className="summary-item">
                <span className="lbl">Examined Region:</span>
                <span className="val">
                  {selectedStudy.bodyPart} ({selectedStudy.modality}{' '}
                  {selectedStudy.metadata.viewPosition})
                </span>
              </div>
              <div className="summary-item">
                <span className="lbl">Date of Examination:</span>
                <span className="val font-mono">{selectedStudy.metadata.studyDate}</span>
              </div>
              <div className="summary-item">
                <span className="lbl">DL Diagnosis:</span>
                <span className="val text-cyan font-bold">{selectedStudy.primaryAnomaly}</span>
              </div>
              <div className="summary-item">
                <span className="lbl">Confidence Index:</span>
                <span className="val font-bold">
                  {(selectedStudy.confidenceScore * 100).toFixed(1)}%
                </span>
              </div>
            </div>

            <div className="impression-block">
              <h4>Radiological Impression</h4>
              <p>{editableDraft || selectedStudy.pathologySummary}</p>
            </div>
          </div>

          <div className="report-content-wrapper glass-panel">
            <DicomMetadataTab study={selectedStudy} />
          </div>
        </>
      )}

      <style>{`
        .report-section-container {
          display: flex;
          flex-direction: column;
          gap: 16px;
          padding: 22px 26px;
          max-width: 1320px;
          margin: 0 auto;
          width: 100%;
          min-width: 0;
          box-sizing: border-box;
        }

        .report-section-container > * {
          min-width: 0;
          max-width: 100%;
          box-sizing: border-box;
        }

        .report-header-banner {
          display: flex;
          align-items: center;
          justify-content: space-between;
          padding: 15px 18px;
          border-radius: var(--radius-lg);
          gap: 14px;
          flex-wrap: wrap;
          min-width: 0;
          background: #FFFFFF;
          border: 1px solid var(--border-color);
        }

        .patient-active-badge {
          display: flex;
          align-items: center;
          gap: 12px;
          min-width: 0;
          flex: 1 1 260px;
        }

        .patient-active-badge > div {
          min-width: 0;
        }

        .patient-avatar-circle {
          width: 40px;
          height: 40px;
          border-radius: 50%;
          background: var(--blue-pale);
          color: var(--blue-primary);
          border: 1px solid var(--blue-pale-strong);
          display: flex;
          align-items: center;
          justify-content: center;
          flex-shrink: 0;
        }

        .header-patient-name {
          font-size: 1.05rem;
          font-weight: 700;
          color: var(--navy);
          overflow-wrap: anywhere;
        }

        .header-patient-meta {
          font-size: 0.76rem;
          color: var(--text-secondary);
          overflow-wrap: anywhere;
        }

        .patient-switcher-wrap {
          display: flex;
          align-items: center;
          gap: 10px;
          flex-wrap: wrap;
          min-width: 0;
          max-width: 100%;
        }

        .patient-select-dropdown {
          background: #FFFFFF;
          border: 1px solid var(--border-strong);
          border-radius: var(--radius-md);
          padding: 7px 11px;
          color: var(--text-primary);
          font-size: 0.82rem;
          outline: none;
          min-width: 0;
          max-width: 100%;
          flex: 1 1 220px;
        }

        .ai-studio-tabs {
          display: flex;
          flex-wrap: wrap;
          gap: 6px;
          padding: 8px;
          width: 100%;
          max-width: 100%;
          min-width: 0;
          border-radius: var(--radius-lg);
          background: #FFFFFF;
          border: 1px solid var(--border-color);
          box-sizing: border-box;
        }

        .studio-tab-btn {
          display: inline-flex;
          align-items: center;
          gap: 6px;
          padding: 7px 11px;
          background: transparent;
          border: 1px solid transparent;
          border-radius: 7px;
          color: var(--text-secondary);
          font-size: 0.8rem;
          font-weight: 500;
          cursor: pointer;
          white-space: nowrap;
          transition: background-color 0.14s ease, color 0.14s ease;
        }

        .studio-tab-btn:hover {
          color: var(--navy);
          background: var(--surface-subtle);
        }

        .studio-tab-btn.active {
          color: var(--blue-primary);
          background: var(--blue-pale);
          border-color: var(--blue-pale-strong);
          font-weight: 600;
        }

        .pending-count-pill {
          background: var(--status-warn);
          color: #FFFFFF;
          font-size: 0.66rem;
          font-weight: 700;
          padding: 1px 6px;
          border-radius: 999px;
        }

        .clinical-summary-box {
          padding: 20px;
          border-radius: var(--radius-lg);
          display: flex;
          flex-direction: column;
          gap: 14px;
          min-width: 0;
          background: #FFFFFF;
          border: 1px solid var(--border-color);
          overflow-wrap: anywhere;
        }

        .summary-header {
          display: flex;
          align-items: center;
          gap: 10px;
          flex-wrap: wrap;
          border-bottom: 1px solid var(--border-color);
          padding-bottom: 12px;
        }

        .summary-header h3 {
          font-size: 1.02rem;
          font-weight: 700;
          color: var(--navy);
          flex: 1 1 200px;
          min-width: 0;
        }

        .confidential-stamp {
          font-size: 0.65rem;
          font-family: var(--font-mono);
          background: var(--status-critical-bg);
          color: var(--status-critical);
          border: 1px solid var(--status-critical-border);
          padding: 2px 8px;
          border-radius: 4px;
          font-weight: 700;
        }

        .summary-grid {
          display: grid;
          grid-template-columns: repeat(4, minmax(0, 1fr));
          gap: 12px;
          background: var(--surface-subtle);
          border: 1px solid var(--border-color);
          padding: 12px 16px;
          border-radius: var(--radius-md);
          min-width: 0;
        }

        .summary-item {
          display: flex;
          flex-direction: column;
          gap: 2px;
          min-width: 0;
        }

        .lbl {
          font-size: 0.69rem;
          font-weight: 600;
          color: var(--text-muted);
          text-transform: uppercase;
        }

        .val {
          font-size: 0.85rem;
          color: var(--navy);
          overflow-wrap: anywhere;
          word-break: break-word;
        }

        .font-bold {
          font-weight: 700;
        }

        .impression-block h4 {
          font-size: 0.78rem;
          font-weight: 700;
          text-transform: uppercase;
          letter-spacing: 0.4px;
          color: var(--text-secondary);
          margin-bottom: 6px;
        }

        .impression-block p {
          font-size: 0.86rem;
          line-height: 1.6;
          color: var(--text-primary);
          white-space: pre-wrap;
          overflow-wrap: anywhere;
          word-break: break-word;
          background: var(--surface-subtle);
          border: 1px solid var(--border-color);
          border-radius: var(--radius-md);
          padding: 12px 14px;
        }

        .report-content-wrapper {
          border-radius: var(--radius-lg);
          overflow-x: auto;
          background: #FFFFFF;
          border: 1px solid var(--border-color);
          min-width: 0;
        }

        @media (max-width: 1024px) {
          .summary-grid {
            grid-template-columns: repeat(2, minmax(0, 1fr));
          }
        }

        @media (max-width: 640px) {
          .report-section-container {
            padding: 12px;
            gap: 12px;
          }

          .report-header-banner {
            padding: 12px 14px;
          }

          .patient-switcher-wrap {
            width: 100%;
          }

          .patient-select-dropdown {
            width: 100%;
            flex: 1 0 100%;
          }

          .summary-grid {
            grid-template-columns: minmax(0, 1fr);
          }

          .clinical-summary-box {
            padding: 14px;
          }
        }
      `}</style>
    </div>
  );
};
