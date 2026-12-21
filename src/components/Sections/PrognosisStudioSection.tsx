import React from 'react';
import type { ClinicalStudy } from '../../types';
import { PrognosisTab } from '../AnalysisTabs/PrognosisTab';
import { Activity, ArrowRight, User } from 'lucide-react';

interface PrognosisStudioSectionProps {
  studies: ClinicalStudy[];
  selectedStudy: ClinicalStudy;
  onSelectStudy: (study: ClinicalStudy) => void;
  onOpenWorkstation: (study: ClinicalStudy) => void;
}

export const PrognosisStudioSection: React.FC<PrognosisStudioSectionProps> = ({
  studies,
  selectedStudy,
  onSelectStudy,
  onOpenWorkstation,
}) => {
  return (
    <div className="prognosis-studio-container">
      {/* Patient Header & Quick Switcher */}
      <div className="prognosis-header-banner glass-panel">
        <div className="patient-active-badge">
          <div className="patient-avatar-circle">
            <User size={20} />
          </div>
          <div>
            <div className="header-patient-name">{selectedStudy.metadata.patientName}</div>
            <div className="header-patient-meta font-mono">
              ID: {selectedStudy.metadata.patientId} • {selectedStudy.metadata.patientAge} • {selectedStudy.metadata.patientSex} • {selectedStudy.bodyPart} ({selectedStudy.modality})
            </div>
          </div>
        </div>

        <div className="patient-switcher-wrap">
          <label htmlFor="prognosis-patient-select" className="switcher-label font-mono">SWITCH PATIENT:</label>
          <select
            id="prognosis-patient-select"
            name="patientStudy"
            value={selectedStudy.id}
            onChange={(e) => {
              const found = studies.find((s) => s.id === e.target.value);
              if (found) onSelectStudy(found);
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
            <span>Open in DICOM Workstation</span>
            <ArrowRight size={13} />
          </button>
        </div>
      </div>

      {/* Main Spacious Prognosis Content */}
      <div className="prognosis-content-wrapper glass-panel">
        <PrognosisTab
          study={selectedStudy}
          hasAnalyzed={true}
          onRunAnalysis={() => {}}
        />
      </div>

      <style>{`
        .prognosis-studio-container {
          display: flex;
          flex-direction: column;
          gap: 20px;
          padding: 24px;
          max-width: 1200px;
          margin: 0 auto;
          width: 100%;
          min-width: 0;
          box-sizing: border-box;
        }

        .prognosis-header-banner {
          display: flex;
          align-items: center;
          justify-content: space-between;
          padding: 16px 20px;
          border: 1px solid var(--border-subtle);
          border-radius: var(--radius-lg);
          gap: 16px;
          flex-wrap: wrap;
          min-width: 0;
        }

        .patient-active-badge {
          display: flex;
          align-items: center;
          gap: 12px;
          min-width: 0;
          flex: 1 1 240px;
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

        .switcher-label {
          font-size: 0.72rem;
          color: var(--text-muted);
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
          flex: 1 1 200px;
        }

        .prognosis-content-wrapper {
          border: 1px solid var(--border-color);
          border-radius: var(--radius-lg);
          overflow: hidden;
          background: #FFFFFF;
          min-width: 0;
          width: 100%;
          box-sizing: border-box;
        }

        @media (max-width: 640px) {
          .prognosis-studio-container {
            padding: 12px;
            gap: 12px;
          }

          .prognosis-header-banner {
            padding: 12px 14px;
          }

          .patient-switcher-wrap {
            width: 100%;
          }

          .patient-select-dropdown {
            width: 100%;
            flex: 1 0 100%;
          }
        }
      `}</style>
    </div>
  );
};
