import React, { useEffect, useRef, useState } from 'react';
import type { ClinicalStudy } from '../../types';
import { LuminaRadAPI, type BackendHealth } from '../../services/api';
import {
  Upload,
  Activity,
  ArrowRight,
  Clock,
  FileText,
  FolderOpen,
  AlertCircle,
  Cpu,
  BookOpen,
} from 'lucide-react';

interface PatientHubSectionProps {
  studies: ClinicalStudy[];
  selectedStudy: ClinicalStudy;
  onSelectStudy: (study: ClinicalStudy) => void;
  onOpenWorkstation: (study: ClinicalStudy) => void;
  onOpenPrognosis: (study: ClinicalStudy) => void;
  onOpenReports?: () => void;
  onOpenTraining?: () => void;
  onUploadCustomImage: (file: File) => void;
  backendHealth?: BackendHealth | null;
}

export const PatientHubSection: React.FC<PatientHubSectionProps> = ({
  studies,
  selectedStudy,
  onSelectStudy,
  onOpenWorkstation,
  onOpenPrognosis,
  onOpenReports,
  onOpenTraining,
  onUploadCustomImage,
  backendHealth,
}) => {
  const fileInputRef = useRef<HTMLInputElement>(null);
  const [pendingReports, setPendingReports] = useState<number | null>(null);
  const [filterModality, setFilterModality] = useState<string>('ALL');

  useEffect(() => {
    let active = true;
    LuminaRadAPI.ai
      .listWorkflows({ approval_status: 'PENDING_RADIOLOGIST_APPROVAL', limit: 50 })
      .then((res) => {
        if (active) setPendingReports(res.total);
      })
      .catch(() => {
        if (active) setPendingReports(null);
      });
    return () => {
      active = false;
    };
  }, []);

  const handleFileChange = (e: React.ChangeEvent<HTMLInputElement>) => {
    if (e.target.files && e.target.files[0]) {
      onUploadCustomImage(e.target.files[0]);
      e.target.value = '';
    }
  };

  const dlAvailable = Boolean(backendHealth?.dlModelStatus?.available);
  const criticalCount = studies.filter((s) => s.severity === 'critical').length;
  const modalities = ['ALL', ...Array.from(new Set(studies.map((s) => s.modality)))];
  const filteredStudies =
    filterModality === 'ALL' ? studies : studies.filter((s) => s.modality === filterModality);

  return (
    <div className="dash-container">
      {/* Header & Quick Actions */}
      <div className="dash-header">
        <div>
          <h1 className="dash-title">Clinical Dashboard</h1>
          <p className="dash-subtitle">
            Local radiology workstation, binary pediatric CXR screening (DenseNet-121), RAG guidelines, and human-reviewed reporting.
          </p>
        </div>
        <div className="dash-actions">
          <button
            type="button"
            className="btn-secondary"
            onClick={() => onOpenReports?.()}
          >
            <FileText size={14} />
            <span>AI Studio</span>
          </button>
          <button
            type="button"
            className="btn-secondary"
            onClick={() => onOpenTraining?.()}
          >
            <Cpu size={14} />
            <span>Training Metrics</span>
          </button>
          <button
            type="button"
            className="btn-primary"
            onClick={() => fileInputRef.current?.click()}
          >
            <Upload size={14} />
            <span>Upload DICOM / Scan</span>
          </button>
        </div>
      </div>

      {/* Honest Summary KPI Row */}
      <div className="dash-kpi-grid">
        <div className="dash-kpi-card">
          <div className="dash-kpi-top">
            <span className="dash-kpi-label">Registered Studies</span>
            <FolderOpen size={15} className="dash-kpi-icon" />
          </div>
          <div className="dash-kpi-value">{studies.length}</div>
          <div className="dash-kpi-meta">{criticalCount} flagged high-priority demo cases</div>
        </div>

        <div className="dash-kpi-card">
          <div className="dash-kpi-top">
            <span className="dash-kpi-label">Pending Approvals</span>
            <FileText size={15} className="dash-kpi-icon" />
          </div>
          <div className="dash-kpi-value">{pendingReports ?? '—'}</div>
          <div className="dash-kpi-meta">Persisted LangGraph drafts awaiting review</div>
        </div>

        <div className="dash-kpi-card">
          <div className="dash-kpi-top">
            <span className="dash-kpi-label">Trained DL Model</span>
            <Cpu size={15} className="dash-kpi-icon" />
          </div>
          <div className="dash-kpi-value" style={{ fontSize: '1.05rem' }}>
            {dlAvailable ? 'DenseNet-121' : backendHealth ? 'Unavailable' : 'Checking…'}
          </div>
          <div className="dash-kpi-meta">
            {dlAvailable ? 'Binary CXR: NORMAL / PNEUMONIA' : 'Fallback / review mode'}
          </div>
        </div>

        <div className="dash-kpi-card">
          <div className="dash-kpi-top">
            <span className="dash-kpi-label">RAG Knowledge Base</span>
            <BookOpen size={15} className="dash-kpi-icon" />
          </div>
          <div className="dash-kpi-value">8 Docs</div>
          <div className="dash-kpi-meta">ChromaDB · BGE-small / TF-IDF fallback</div>
        </div>
      </div>

      {/* Honest Clinical Scope Alert */}
      <div className="dash-scope-alert">
        <AlertCircle size={16} />
        <div>
          <strong>Educational Prototype Notice:</strong> The trained DenseNet-121 checkpoint classifies <strong>pediatric chest X-rays only</strong> (<code>NORMAL</code> vs <code>PNEUMONIA</code>, Kermany et al., 2018). Grad-CAM shows qualitative attention only. Non-chest studies use demonstration profiles and all reports remain drafts until clinician approval.
        </div>
      </div>

      {/* Upload Dropzone */}
      <div
        className="dash-dropzone"
        onClick={() => fileInputRef.current?.click()}
        onDragOver={(e) => e.preventDefault()}
        onDrop={(e) => {
          e.preventDefault();
          if (e.dataTransfer.files && e.dataTransfer.files[0]) {
            onUploadCustomImage(e.dataTransfer.files[0]);
          }
        }}
      >
        <input
          ref={fileInputRef}
          type="file"
          accept="image/*,.dcm,.dicom,.pdf,application/pdf"
          style={{ display: 'none' }}
          onChange={handleFileChange}
        />
        <div className="dash-drop-icon">
          <Upload size={18} />
        </div>
        <div className="dash-drop-copy">
          <strong>Import Medical Scan or Document</strong>
          <span>Drag and drop DICOM (.dcm), PNG, JPG, WebP, or PDF to persist and inspect in the Workstation</span>
        </div>
        <button
          type="button"
          className="btn-secondary"
          onClick={(e) => {
            e.stopPropagation();
            fileInputRef.current?.click();
          }}
        >
          Browse File
        </button>
      </div>

      {/* Recent Studies Section */}
      <div className="dash-section-bar">
        <div>
          <h2 className="dash-section-title">Patient Studies ({filteredStudies.length})</h2>
          <p className="dash-section-sub">Select a study to open in the 3-panel Diagnostic Workstation or review prognosis.</p>
        </div>
        <div className="dash-filter-pills">
          {modalities.map((m) => (
            <button
              key={m}
              type="button"
              className={`dash-pill ${filterModality === m ? 'active' : ''}`}
              onClick={() => setFilterModality(m)}
            >
              {m}
            </button>
          ))}
        </div>
      </div>

      <div className="dash-study-grid">
        {filteredStudies.map((study) => {
          const isSelected = study.id === selectedStudy.id;
          const sevClass =
            study.severity === 'critical'
              ? 'badge-critical'
              : study.severity === 'high'
              ? 'badge-high'
              : 'badge-normal';
          return (
            <article
              key={study.id}
              className={`dash-study-card ${isSelected ? 'selected' : ''}`}
              onClick={() => onSelectStudy(study)}
            >
              <div className="dash-study-thumb">
                <img src={study.thumbnailUrl || study.imageUrl} alt={study.title} loading="lazy" />
                <span className="dash-mod-badge font-mono">
                  {study.modality} · {study.bodyPart}
                </span>
              </div>
              <div className="dash-study-body">
                <div className="dash-study-top">
                  <div className="dash-patient-title">{study.metadata.patientName}</div>
                  <span className={`badge ${sevClass}`}>{study.severity}</span>
                </div>
                <div className="dash-study-meta font-mono">
                  {study.metadata.patientId} · {study.metadata.patientAge} · {study.metadata.studyDate}
                </div>
                <div className="dash-study-desc">{study.shortDesc}</div>
                <div className="dash-study-actions">
                  <button
                    type="button"
                    className="btn-primary dash-card-btn"
                    onClick={(e) => {
                      e.stopPropagation();
                      onOpenWorkstation(study);
                    }}
                  >
                    <Activity size={13} />
                    <span>Workstation</span>
                    <ArrowRight size={12} />
                  </button>
                  <button
                    type="button"
                    className="btn-secondary dash-card-btn"
                    onClick={(e) => {
                      e.stopPropagation();
                      onOpenPrognosis(study);
                    }}
                  >
                    <Clock size={13} />
                    <span>Prognosis</span>
                  </button>
                </div>
              </div>
            </article>
          );
        })}
      </div>

      <style>{`
        .dash-container {
          max-width: 1320px;
          width: 100%;
          margin: 0 auto;
          padding: 24px 28px 36px;
          display: flex;
          flex-direction: column;
          gap: 18px;
        }

        .dash-header {
          display: flex;
          align-items: flex-start;
          justify-content: space-between;
          gap: 16px;
          flex-wrap: wrap;
        }

        .dash-title {
          font-size: 1.45rem;
          font-weight: 700;
          color: var(--navy);
          letter-spacing: -0.3px;
        }

        .dash-subtitle {
          font-size: 0.86rem;
          color: var(--text-secondary);
          margin-top: 3px;
        }

        .dash-actions {
          display: flex;
          gap: 8px;
          flex-wrap: wrap;
        }

        .dash-kpi-grid {
          display: grid;
          grid-template-columns: repeat(4, minmax(0, 1fr));
          gap: 14px;
        }

        .dash-kpi-card {
          background: #FFFFFF;
          border: 1px solid var(--border-color);
          border-radius: var(--radius-lg);
          padding: 15px 16px;
          box-shadow: var(--shadow-xs);
        }

        .dash-kpi-top {
          display: flex;
          align-items: center;
          justify-content: space-between;
          margin-bottom: 6px;
        }

        .dash-kpi-label {
          font-size: 0.72rem;
          font-weight: 600;
          text-transform: uppercase;
          letter-spacing: 0.35px;
          color: var(--text-muted);
        }

        .dash-kpi-icon {
          color: var(--blue-primary);
        }

        .dash-kpi-value {
          font-size: 1.5rem;
          font-weight: 700;
          color: var(--navy);
          font-family: var(--font-mono);
          line-height: 1.2;
        }

        .dash-kpi-meta {
          font-size: 0.74rem;
          color: var(--text-secondary);
          margin-top: 4px;
        }

        .dash-scope-alert {
          display: flex;
          align-items: flex-start;
          gap: 10px;
          padding: 11px 14px;
          background: var(--blue-pale);
          border: 1px solid var(--blue-pale-strong);
          border-radius: var(--radius-md);
          color: var(--navy);
          font-size: 0.81rem;
          line-height: 1.45;
        }

        .dash-scope-alert code {
          font-family: var(--font-mono);
          font-size: 0.76rem;
          background: #FFFFFF;
          padding: 1px 4px;
          border-radius: 4px;
          border: 1px solid var(--blue-pale-strong);
        }

        .dash-dropzone {
          display: flex;
          align-items: center;
          gap: 14px;
          padding: 14px 18px;
          background: #FFFFFF;
          border: 1px dashed var(--blue-secondary);
          border-radius: var(--radius-lg);
          cursor: pointer;
          transition: background-color 0.15s ease, border-color 0.15s ease;
        }

        .dash-dropzone:hover {
          background: var(--blue-pale);
          border-color: var(--blue-primary);
        }

        .dash-drop-icon {
          width: 38px;
          height: 38px;
          border-radius: 8px;
          background: var(--blue-pale);
          color: var(--blue-primary);
          display: flex;
          align-items: center;
          justify-content: center;
          flex-shrink: 0;
        }

        .dash-drop-copy {
          flex: 1;
          min-width: 0;
          display: flex;
          flex-direction: column;
        }

        .dash-drop-copy strong {
          font-size: 0.88rem;
          color: var(--navy);
        }

        .dash-drop-copy span {
          font-size: 0.78rem;
          color: var(--text-secondary);
        }

        .dash-section-bar {
          display: flex;
          align-items: flex-end;
          justify-content: space-between;
          gap: 12px;
          flex-wrap: wrap;
          margin-top: 4px;
        }

        .dash-section-title {
          font-size: 1.05rem;
          font-weight: 700;
          color: var(--navy);
        }

        .dash-section-sub {
          font-size: 0.79rem;
          color: var(--text-secondary);
        }

        .dash-filter-pills {
          display: flex;
          gap: 6px;
          flex-wrap: wrap;
        }

        .dash-pill {
          padding: 5px 11px;
          border-radius: 6px;
          border: 1px solid var(--border-strong);
          background: #FFFFFF;
          color: var(--text-secondary);
          font-size: 0.75rem;
          font-weight: 600;
          font-family: var(--font-mono);
          cursor: pointer;
        }

        .dash-pill.active {
          background: var(--navy);
          border-color: var(--navy);
          color: #FFFFFF;
        }

        .dash-study-grid {
          display: grid;
          grid-template-columns: repeat(3, minmax(0, 1fr));
          gap: 14px;
        }

        .dash-study-card {
          background: #FFFFFF;
          border: 1px solid var(--border-color);
          border-radius: var(--radius-lg);
          overflow: hidden;
          display: flex;
          flex-direction: column;
          box-shadow: var(--shadow-xs);
          cursor: pointer;
          transition: border-color 0.15s ease, box-shadow 0.15s ease;
        }

        .dash-study-card:hover {
          border-color: var(--blue-secondary);
          box-shadow: var(--shadow-sm);
        }

        .dash-study-card.selected {
          border-color: var(--blue-primary);
          box-shadow: 0 0 0 2px rgba(37, 99, 235, 0.14);
        }

        .dash-study-thumb {
          position: relative;
          height: 148px;
          background: var(--surface-viewer);
          overflow: hidden;
        }

        .dash-study-thumb img {
          width: 100%;
          height: 100%;
          object-fit: cover;
          opacity: 0.94;
        }

        .dash-mod-badge {
          position: absolute;
          bottom: 8px;
          left: 8px;
          background: rgba(11, 37, 69, 0.88);
          color: #FFFFFF;
          font-size: 0.68rem;
          font-weight: 600;
          padding: 3px 7px;
          border-radius: 5px;
        }

        .dash-study-body {
          padding: 13px 14px;
          display: flex;
          flex-direction: column;
          gap: 7px;
          flex: 1;
        }

        .dash-study-top {
          display: flex;
          align-items: center;
          justify-content: space-between;
          gap: 8px;
        }

        .dash-patient-title {
          font-weight: 700;
          font-size: 0.9rem;
          color: var(--navy);
          overflow: hidden;
          text-overflow: ellipsis;
          white-space: nowrap;
        }

        .dash-study-meta {
          font-size: 0.72rem;
          color: var(--text-muted);
        }

        .dash-study-desc {
          font-size: 0.78rem;
          color: var(--text-secondary);
          display: -webkit-box;
          -webkit-line-clamp: 2;
          -webkit-box-orient: vertical;
          overflow: hidden;
          flex: 1;
        }

        .dash-study-actions {
          display: flex;
          gap: 8px;
          margin-top: 6px;
        }

        .dash-card-btn {
          flex: 1;
          padding: 6px 10px;
          font-size: 0.77rem;
        }

        @media (max-width: 1120px) {
          .dash-kpi-grid {
            grid-template-columns: repeat(2, minmax(0, 1fr));
          }
          .dash-study-grid {
            grid-template-columns: repeat(2, minmax(0, 1fr));
          }
        }

        @media (max-width: 680px) {
          .dash-container {
            padding: 14px;
          }
          .dash-kpi-grid,
          .dash-study-grid {
            grid-template-columns: minmax(0, 1fr);
          }
          .dash-dropzone {
            flex-wrap: wrap;
          }
        }
      `}</style>
    </div>
  );
};
