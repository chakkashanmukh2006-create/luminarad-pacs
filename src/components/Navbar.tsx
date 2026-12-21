import React, { useState } from 'react';
import {
  Activity,
  LayoutDashboard,
  Users,
  Clock,
  BarChart3,
  FileText,
  PanelLeftClose,
  PanelLeftOpen,
  Menu,
  X,
  Server,
} from 'lucide-react';
import type { BackendHealth } from '../services/api';

export type AppSection = 'patients' | 'workstation' | 'prognosis' | 'training' | 'report';

interface NavbarProps {
  activeSection: AppSection;
  setActiveSection: (section: AppSection) => void;
  isAnalyzing: boolean;
  selectedPatientName: string;
  backendHealth?: BackendHealth | null;
  onRefreshHealth?: () => void;
}

interface NavGroup {
  label: string;
  items: Array<{
    id: AppSection;
    label: string;
    icon: React.ComponentType<{ size?: number }>;
  }>;
}

const NAV_GROUPS: NavGroup[] = [
  {
    label: 'Clinical Workflow',
    items: [
      { id: 'patients', label: 'Dashboard & Cases', icon: Users },
      { id: 'workstation', label: 'Diagnostic Workstation', icon: LayoutDashboard },
      { id: 'prognosis', label: '5-Yr Prognosis', icon: Clock },
    ],
  },
  {
    label: 'AI & Reporting',
    items: [
      { id: 'report', label: 'Reports & AI Studio', icon: FileText },
      { id: 'training', label: 'Training Studio', icon: BarChart3 },
    ],
  },
];

export const Navbar: React.FC<NavbarProps> = ({
  activeSection,
  setActiveSection,
  isAnalyzing,
  selectedPatientName,
  backendHealth,
  onRefreshHealth,
}) => {
  const [collapsed, setCollapsed] = useState(false);
  const [mobileOpen, setMobileOpen] = useState(false);
  const isBackendOnline = backendHealth?.status === 'online';
  const dlAvailable = Boolean(backendHealth?.dlModelStatus?.available);

  const handleNav = (section: AppSection) => {
    setActiveSection(section);
    setMobileOpen(false);
  };

  return (
    <>
      {/* Mobile Compact Header (<900px) */}
      <div className="pacs-mobile-topbar">
        <button
          type="button"
          className="pacs-mobile-menu-btn"
          onClick={() => setMobileOpen((v) => !v)}
          aria-label="Toggle navigation menu"
        >
          {mobileOpen ? <X size={18} /> : <Menu size={18} />}
        </button>
        <div className="pacs-mobile-brand" onClick={() => handleNav('patients')}>
          <Activity size={17} />
          <span>LuminaRad PACS</span>
        </div>
        <button
          type="button"
          className={`pacs-mobile-status ${isBackendOnline ? 'online' : 'offline'}`}
          onClick={onRefreshHealth}
          title="Backend status"
        >
          <span className="pacs-status-dot" />
          <span>{isBackendOnline ? ':8008' : 'Offline'}</span>
        </button>
      </div>

      {mobileOpen && (
        <div
          className="pacs-sidebar-backdrop"
          onClick={() => setMobileOpen(false)}
          aria-hidden="true"
        />
      )}

      {/* Collapsible Deep Navy Clinical Sidebar */}
      <aside className={`pacs-sidebar ${collapsed ? 'collapsed' : ''} ${mobileOpen ? 'mobile-open' : ''}`}>
        <div className="pacs-sidebar-header">
          <div
            className="pacs-brand"
            onClick={() => handleNav('patients')}
            title="LuminaRad PACS"
          >
            <div className="pacs-brand-icon">
              <Activity size={18} />
            </div>
            {!collapsed && (
              <div className="pacs-brand-text">
                <div className="pacs-brand-title">LuminaRad</div>
                <div className="pacs-brand-sub">Clinical PACS Workstation</div>
              </div>
            )}
          </div>
          <button
            type="button"
            className="pacs-collapse-btn"
            onClick={() => setCollapsed((c) => !c)}
            aria-label={collapsed ? 'Expand sidebar' : 'Collapse sidebar'}
            title={collapsed ? 'Expand sidebar' : 'Collapse sidebar'}
          >
            {collapsed ? <PanelLeftOpen size={15} /> : <PanelLeftClose size={15} />}
          </button>
        </div>

        <nav className="pacs-sidebar-nav" aria-label="Main navigation">
          {NAV_GROUPS.map((group) => (
            <div key={group.label} className="pacs-nav-group">
              {!collapsed && <div className="pacs-nav-group-label">{group.label}</div>}
              {group.items.map((item) => {
                const Icon = item.icon;
                const active = activeSection === item.id;
                return (
                  <button
                    key={item.id}
                    type="button"
                    className={`pacs-nav-item ${active ? 'active' : ''}`}
                    onClick={() => handleNav(item.id)}
                    title={collapsed ? item.label : undefined}
                    aria-current={active ? 'page' : undefined}
                  >
                    <Icon size={17} />
                    {!collapsed && <span className="pacs-nav-label">{item.label}</span>}
                  </button>
                );
              })}
            </div>
          ))}
        </nav>

        <div className="pacs-sidebar-footer">
          {!collapsed ? (
            <>
              <div
                className="pacs-status-box"
                onClick={onRefreshHealth}
                role="button"
                tabIndex={0}
                onKeyDown={(e) => {
                  if (e.key === 'Enter' || e.key === ' ') onRefreshHealth?.();
                }}
                title="Click to re-check FastAPI backend status"
              >
                <div className="pacs-status-row">
                  <span className={`pacs-status-dot ${isBackendOnline ? 'online' : 'offline'}`} />
                  <Server size={12} />
                  <span className="pacs-status-title">
                    {isBackendOnline ? `FastAPI :8008 (${backendHealth?.latencyMs ?? 0}ms)` : 'Backend Offline'}
                  </span>
                </div>
                <div className="pacs-status-meta">
                  Model: {dlAvailable ? 'DenseNet-121 (CXR)' : 'Unavailable'}
                </div>
                {isAnalyzing && (
                  <div className="pacs-analyzing-chip blink-dot">Running inference…</div>
                )}
              </div>

              <div className="pacs-patient-chip" onClick={() => handleNav('workstation')}>
                <div className="pacs-patient-label">Active Study Patient</div>
                <div className="pacs-patient-name font-mono">{selectedPatientName}</div>
              </div>
            </>
          ) : (
            <button
              type="button"
              className="pacs-collapsed-status"
              onClick={onRefreshHealth}
              title={
                isBackendOnline
                  ? `FastAPI :8008 online (${backendHealth?.latencyMs ?? 0}ms)`
                  : 'Backend offline — click to retry'
              }
            >
              <span className={`pacs-status-dot ${isBackendOnline ? 'online' : 'offline'}`} />
            </button>
          )}
        </div>
      </aside>

      <style>{`
        .pacs-sidebar {
          width: 244px;
          flex-shrink: 0;
          height: 100vh;
          background: var(--navy);
          color: #E2E8F0;
          display: flex;
          flex-direction: column;
          border-right: 1px solid #081C34;
          transition: width 0.18s ease;
          z-index: 90;
        }

        .pacs-sidebar.collapsed {
          width: 68px;
        }

        .pacs-sidebar-header {
          display: flex;
          align-items: center;
          justify-content: space-between;
          padding: 16px 14px;
          border-bottom: 1px solid rgba(255, 255, 255, 0.08);
          gap: 8px;
          min-height: 64px;
        }

        .pacs-sidebar.collapsed .pacs-sidebar-header {
          flex-direction: column;
          padding: 12px 8px;
          gap: 10px;
        }

        .pacs-brand {
          display: flex;
          align-items: center;
          gap: 10px;
          cursor: pointer;
          min-width: 0;
        }

        .pacs-brand-icon {
          width: 34px;
          height: 34px;
          border-radius: 8px;
          background: var(--blue-primary);
          color: #FFFFFF;
          display: flex;
          align-items: center;
          justify-content: center;
          flex-shrink: 0;
        }

        .pacs-brand-text {
          min-width: 0;
        }

        .pacs-brand-title {
          font-size: 0.98rem;
          font-weight: 700;
          color: #FFFFFF;
          letter-spacing: -0.2px;
          line-height: 1.15;
        }

        .pacs-brand-sub {
          font-size: 0.68rem;
          color: #93C5FD;
          white-space: nowrap;
        }

        .pacs-collapse-btn {
          background: rgba(255, 255, 255, 0.06);
          border: 1px solid rgba(255, 255, 255, 0.12);
          color: #CBD5E1;
          border-radius: 6px;
          width: 28px;
          height: 28px;
          display: flex;
          align-items: center;
          justify-content: center;
          cursor: pointer;
          flex-shrink: 0;
        }

        .pacs-collapse-btn:hover {
          background: rgba(255, 255, 255, 0.14);
          color: #FFFFFF;
        }

        .pacs-sidebar-nav {
          flex: 1;
          padding: 14px 10px;
          display: flex;
          flex-direction: column;
          gap: 18px;
          overflow-y: auto;
        }

        .pacs-nav-group {
          display: flex;
          flex-direction: column;
          gap: 4px;
        }

        .pacs-nav-group-label {
          font-size: 0.66rem;
          font-weight: 600;
          text-transform: uppercase;
          letter-spacing: 0.6px;
          color: #93C5FD;
          opacity: 0.78;
          padding: 0 10px 4px;
        }

        .pacs-nav-item {
          display: flex;
          align-items: center;
          gap: 10px;
          width: 100%;
          padding: 9px 11px;
          background: transparent;
          border: 1px solid transparent;
          border-radius: 8px;
          color: #CBD5E1;
          font-family: var(--font-sans);
          font-size: 0.85rem;
          font-weight: 500;
          cursor: pointer;
          text-align: left;
          transition: background-color 0.14s ease, color 0.14s ease;
        }

        .pacs-sidebar.collapsed .pacs-nav-item {
          justify-content: center;
          padding: 10px;
        }

        .pacs-nav-item:hover {
          background: var(--navy-hover);
          color: #FFFFFF;
        }

        .pacs-nav-item.active {
          background: var(--blue-primary);
          color: #FFFFFF;
          font-weight: 600;
        }

        .pacs-nav-label {
          white-space: nowrap;
          overflow: hidden;
          text-overflow: ellipsis;
        }

        .pacs-sidebar-footer {
          padding: 12px 10px 14px;
          border-top: 1px solid rgba(255, 255, 255, 0.08);
          display: flex;
          flex-direction: column;
          gap: 8px;
        }

        .pacs-status-box {
          background: rgba(255, 255, 255, 0.05);
          border: 1px solid rgba(255, 255, 255, 0.1);
          border-radius: 8px;
          padding: 9px 10px;
          cursor: pointer;
        }

        .pacs-status-box:hover {
          background: rgba(255, 255, 255, 0.09);
        }

        .pacs-status-row {
          display: flex;
          align-items: center;
          gap: 6px;
          font-size: 0.74rem;
          font-weight: 600;
          color: #FFFFFF;
          font-family: var(--font-mono);
        }

        .pacs-status-meta {
          font-size: 0.69rem;
          color: #93C5FD;
          margin-top: 3px;
        }

        .pacs-analyzing-chip {
          margin-top: 5px;
          font-size: 0.68rem;
          color: #FDE68A;
          font-weight: 600;
        }

        .pacs-status-dot {
          width: 8px;
          height: 8px;
          border-radius: 50%;
          flex-shrink: 0;
          background: #F59E0B;
        }

        .pacs-status-dot.online {
          background: #10B981;
        }

        .pacs-status-dot.offline {
          background: #F59E0B;
        }

        .pacs-patient-chip {
          background: rgba(96, 165, 250, 0.12);
          border: 1px solid rgba(96, 165, 250, 0.25);
          border-radius: 8px;
          padding: 8px 10px;
          cursor: pointer;
        }

        .pacs-patient-label {
          font-size: 0.64rem;
          text-transform: uppercase;
          letter-spacing: 0.4px;
          color: #93C5FD;
        }

        .pacs-patient-name {
          font-size: 0.78rem;
          font-weight: 600;
          color: #FFFFFF;
          overflow: hidden;
          text-overflow: ellipsis;
          white-space: nowrap;
        }

        .pacs-collapsed-status {
          width: 100%;
          height: 36px;
          background: rgba(255, 255, 255, 0.06);
          border: 1px solid rgba(255, 255, 255, 0.1);
          border-radius: 8px;
          display: flex;
          align-items: center;
          justify-content: center;
          cursor: pointer;
        }

        .pacs-mobile-topbar {
          display: none;
        }

        .pacs-sidebar-backdrop {
          display: none;
        }

        @media (max-width: 900px) {
          .pacs-mobile-topbar {
            display: flex;
            align-items: center;
            justify-content: space-between;
            padding: 10px 14px;
            background: var(--navy);
            color: #FFFFFF;
            flex-shrink: 0;
            z-index: 95;
          }

          .pacs-mobile-menu-btn {
            background: rgba(255, 255, 255, 0.1);
            border: none;
            color: #FFFFFF;
            width: 34px;
            height: 34px;
            border-radius: 7px;
            display: flex;
            align-items: center;
            justify-content: center;
            cursor: pointer;
          }

          .pacs-mobile-brand {
            display: flex;
            align-items: center;
            gap: 8px;
            font-weight: 700;
            font-size: 0.95rem;
            cursor: pointer;
          }

          .pacs-mobile-status {
            display: inline-flex;
            align-items: center;
            gap: 5px;
            padding: 4px 8px;
            border-radius: 999px;
            border: 1px solid rgba(255, 255, 255, 0.18);
            background: rgba(255, 255, 255, 0.08);
            color: #FFFFFF;
            font-size: 0.72rem;
            font-family: var(--font-mono);
            cursor: pointer;
          }

          .pacs-sidebar {
            position: fixed;
            top: 0;
            left: 0;
            bottom: 0;
            transform: translateX(-100%);
            transition: transform 0.2s ease;
            z-index: 120;
            width: 256px !important;
          }

          .pacs-sidebar.mobile-open {
            transform: translateX(0);
          }

          .pacs-collapse-btn {
            display: none;
          }

          .pacs-sidebar-backdrop {
            display: block;
            position: fixed;
            inset: 0;
            background: rgba(11, 37, 69, 0.45);
            z-index: 110;
          }
        }
      `}</style>
    </>
  );
};
