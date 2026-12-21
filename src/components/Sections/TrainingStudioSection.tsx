import React, { useState } from 'react';
import { BarChart3, Cpu } from 'lucide-react';
import { TrainingConsoleTab } from '../AnalysisTabs/TrainingConsoleTab';
import { AIEvaluationBenchmark } from '../AIStudio';

interface TrainingStudioSectionProps {
  onSelectStudyById: (studyId: string) => void;
}

export const TrainingStudioSection: React.FC<TrainingStudioSectionProps> = ({ onSelectStudyById }) => {
  const [subTab, setSubTab] = useState<'kaggle' | 'evaluation'>('kaggle');

  return (
    <div className="training-studio-section-container">
      <div className="training-subtabs glass-panel">
        <button
          type="button"
          className={`training-subtab-btn ${subTab === 'kaggle' ? 'active' : ''}`}
          onClick={() => setSubTab('kaggle')}
        >
          <Cpu size={14} />
          <span>DenseNet-121 Training Artifacts</span>
        </button>
        <button
          type="button"
          className={`training-subtab-btn ${subTab === 'evaluation' ? 'active' : ''}`}
          onClick={() => setSubTab('evaluation')}
        >
          <BarChart3 size={14} />
          <span>AI Evaluation &amp; Guardrail Benchmarks</span>
        </button>
      </div>

      <div className="training-studio-wrapper glass-panel">
        {subTab === 'kaggle' ? (
          <TrainingConsoleTab onSelectStudyById={onSelectStudyById} />
        ) : (
          <AIEvaluationBenchmark />
        )}
      </div>

      <style>{`
        .training-studio-section-container {
          padding: 24px;
          max-width: 1300px;
          margin: 0 auto;
          width: 100%;
          box-sizing: border-box;
          display: flex;
          flex-direction: column;
          gap: 14px;
        }

        .training-subtabs {
          display: inline-flex;
          gap: 6px;
          padding: 5px;
          border-radius: var(--radius-md);
          align-self: flex-start;
        }

        .training-subtab-btn {
          display: inline-flex;
          align-items: center;
          gap: 7px;
          padding: 8px 14px;
          border: 1px solid transparent;
          border-radius: var(--radius-sm);
          background: transparent;
          color: var(--text-secondary);
          font-size: 0.8rem;
          font-weight: 600;
          cursor: pointer;
          transition: all 0.15s ease;
        }

        .training-subtab-btn:hover {
          color: var(--navy);
          background: var(--surface-subtle);
        }

        .training-subtab-btn.active {
          background: var(--blue-pale);
          color: var(--blue-primary);
          border-color: var(--blue-pale-strong);
        }

        .training-studio-wrapper {
          border: 1px solid var(--border-color);
          border-radius: var(--radius-lg);
          overflow: hidden;
          background: #FFFFFF;
        }
      `}</style>
    </div>
  );
};
