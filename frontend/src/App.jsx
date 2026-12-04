import React, { useState, useEffect } from 'react';
import { 
  Activity, 
  Zap, 
  FileSearch, 
  Sliders, 
  Cpu, 
  FileSpreadsheet,
  ChevronLeft,
  ChevronRight,
  RefreshCw,
  Layers
} from 'lucide-react';
import Overview from './components/Overview';
import ThreatIntelligence from './components/ThreatIntelligence';
import TransactionScorer from './components/TransactionScorer';
import DatasetStudio from './components/DatasetStudio';
import InvestigationQueue from './components/InvestigationQueue';
import RulesManager from './components/RulesManager';
import ModelOps from './components/ModelOps';
import { fetchHealth } from './api';

export default function App() {
  const [activeTab, setActiveTab] = useState('overview');
  const [collapsed, setCollapsed] = useState(false);
  const [apiHealth, setApiHealth] = useState({ status: 'checking', model_loaded: false });
  const [refreshing, setRefreshing] = useState(false);

  const checkConnection = async () => {
    setRefreshing(true);
    const health = await fetchHealth();
    setApiHealth(health);
    setTimeout(() => setRefreshing(false), 500);
  };

  useEffect(() => {
    checkConnection();
    const timer = setInterval(checkConnection, 12000);
    return () => clearInterval(timer);
  }, []);

  const navItems = [
    {
      id: 'overview',
      label: 'Security Overview',
      shortLabel: 'Overview',
      icon: Activity
    },
    {
      id: 'threat',
      label: 'Threat Matrix & Theory',
      shortLabel: 'Matrix',
      icon: Layers
    },
    {
      id: 'dataset',
      label: 'Dataset Studio',
      shortLabel: 'Datasets',
      icon: FileSpreadsheet
    },
    {
      id: 'scorer',
      label: 'Live Realtime Scorer',
      shortLabel: 'Scorer',
      icon: Zap
    },
    {
      id: 'queue',
      label: 'Investigation Queue',
      shortLabel: 'Queue',
      icon: FileSearch
    },
    {
      id: 'rules',
      label: 'Business Rules Engine',
      shortLabel: 'Rules',
      icon: Sliders
    },
    {
      id: 'model',
      label: 'Model Ops & AI Health',
      shortLabel: 'Model Ops',
      icon: Cpu
    }
  ];

  const currentNav = navItems.find(item => item.id === activeTab) || navItems[0];

  return (
    <div className="app-layout">
      {/* ══════════════════════════════════════════════════════════════════
          SIDEBAR NAVIGATION (CRIMSON CYBER THEME)
          ══════════════════════════════════════════════════════════════════ */}
      <aside className={`sidebar ${collapsed ? 'collapsed' : ''}`}>
        <div>
          {/* Sidebar Header / Brand */}
          <div className="sidebar-header">
            <div className="sidebar-brand">
              <div className="sidebar-logo">
                <img
                  className="sidebar-logo-image"
                  src="/fraudshield-logo.png"
                  alt="FraudShield Logo"
                />
              </div>
              {!collapsed && (
                <div style={{ overflow: 'hidden' }}>
                  <div style={{
                    fontWeight: 900,
                    fontSize: '1.05rem',
                    letterSpacing: '-0.02em',
                    whiteSpace: 'nowrap',
                    display: 'flex',
                    alignItems: 'center',
                    gap: '0.4rem'
                  }}>
                    <span className="gradient-text-hero">FraudShield</span>
                  </div>
                  <div style={{ fontSize: '0.72rem', color: 'var(--text-dim)', whiteSpace: 'nowrap' }}>
                    Enterprise Defense Hub
                  </div>
                </div>
              )}
            </div>

            <button 
              className="sidebar-toggle-btn"
              onClick={() => setCollapsed(!collapsed)}
              title={collapsed ? "Expand Sidebar" : "Collapse Sidebar"}
              aria-label="Toggle Sidebar"
            >
              {collapsed ? <ChevronRight size={16} /> : <ChevronLeft size={16} />}
            </button>
          </div>

          {/* Navigation Items */}
          <nav className="sidebar-nav">
            {!collapsed && (
              <div style={{ 
                fontSize: '0.68rem', 
                fontWeight: 800, 
                textTransform: 'uppercase', 
                letterSpacing: '0.08em', 
                color: 'var(--text-dim)', 
                padding: '0.5rem 0.75rem 0.25rem 0.75rem' 
              }}>
                Platform Controls
              </div>
            )}

            {navItems.map((item) => {
              const Icon = item.icon;
              const isActive = activeTab === item.id;
              return (
                <button
                  key={item.id}
                  className={`sidebar-item ${isActive ? 'active' : ''}`}
                  onClick={() => setActiveTab(item.id)}
                  title={collapsed ? item.label : undefined}
                >
                  <div style={{ 
                    display: 'flex', 
                    alignItems: 'center', 
                    justifyContent: 'center',
                    position: 'relative',
                    color: isActive ? '#ff3366' : 'inherit'
                  }}>
                    <Icon size={19} />
                  </div>

                  {!collapsed && (
                    <div className="sidebar-item-label" style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', width: '100%' }}>
                      <span>{item.label}</span>
                    </div>
                  )}
                </button>
              );
            })}
          </nav>
        </div>

        {/* Sidebar Footer / Telemetry Pod */}
        <div className="sidebar-footer">
          {!collapsed ? (
            <div className="sidebar-telemetry-card shimmer-card">
              <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', marginBottom: '0.6rem' }}>
                <div style={{ display: 'flex', alignItems: 'center', gap: '0.45rem' }}>
                  <div style={{
                    width: 9,
                    height: 9,
                    borderRadius: '50%',
                    background: apiHealth.status === 'ok' ? '#ff003c' : '#f59e0b',
                    boxShadow: apiHealth.status === 'ok' ? '0 0 12px #ff003c' : '0 0 10px #f59e0b'
                  }} className="animate-sonar" />
                  <span style={{ fontSize: '0.72rem', fontWeight: 800, letterSpacing: '0.04em', color: 'var(--text-sub)' }}>
                    RISK ENGINE HUD
                  </span>
                </div>
                <span style={{ fontSize: '0.65rem', color: '#ff3366', fontWeight: 700 }}>
                  LIVE
                </span>
              </div>

              <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr', gap: '0.5rem', fontSize: '0.72rem' }}>
                <div style={{ background: 'rgba(255, 255, 255, 0.03)', padding: '0.45rem', borderRadius: '8px', border: '1px solid rgba(255, 255, 255, 0.05)' }}>
                  <div style={{ color: 'var(--text-dim)', fontSize: '0.62rem' }}>INFERENCE</div>
                  <div style={{ fontWeight: 800, color: '#ff3366' }}>8.2 ms</div>
                </div>
                <div style={{ background: 'rgba(255, 255, 255, 0.03)', padding: '0.45rem', borderRadius: '8px', border: '1px solid rgba(255, 255, 255, 0.05)' }}>
                  <div style={{ color: 'var(--text-dim)', fontSize: '0.62rem' }}>ENGINE</div>
                  <div style={{ fontWeight: 800, color: '#ff003c' }}>XGBoost</div>
                </div>
              </div>

              <div style={{ marginTop: '0.7rem', display: 'flex', alignItems: 'center', justifyContent: 'space-between', fontSize: '0.68rem', color: 'var(--text-dim)' }}>
                <span>Backend Sync:</span>
                <span style={{ color: apiHealth.status === 'ok' ? '#34d399' : '#f59e0b', fontWeight: 700 }}>
                  {apiHealth.status === 'ok' ? 'Active' : 'Connecting...'}
                </span>
              </div>
            </div>
          ) : (
            <div style={{ display: 'flex', flexDirection: 'column', alignItems: 'center', gap: '0.75rem', padding: '0.5rem 0' }}>
              <div 
                className="animate-sonar"
                style={{
                  width: 12,
                  height: 12,
                  borderRadius: '50%',
                  background: apiHealth.status === 'ok' ? '#ff003c' : '#f59e0b',
                  boxShadow: '0 0 10px #ff003c'
                }} 
                title={`Engine Status: ${apiHealth.status === 'ok' ? 'Online' : 'Reconnecting'}`}
              />
            </div>
          )}
        </div>
      </aside>

      {/* ══════════════════════════════════════════════════════════════════
          MAIN CONTENT AREA & TOPBAR
          ══════════════════════════════════════════════════════════════════ */}
      <main className="main-content">
        {/* Top Header Bar */}
        <header className="main-topbar">
          <div style={{ display: 'flex', alignItems: 'center', gap: '1rem' }}>
            <h1 style={{ fontSize: '1.25rem', fontWeight: 800, margin: 0, letterSpacing: '-0.02em', color: '#fff' }}>
              {currentNav.label}
            </h1>
          </div>

          {/* Right Status Controls */}
          <div style={{ display: 'flex', alignItems: 'center', gap: '0.85rem' }}>
            {/* Live Status Pill with Sonar Ring */}
            <div className="status-pill float-hover" style={{ cursor: 'pointer' }} onClick={checkConnection}>
              <span className={`status-dot ${apiHealth.status === 'ok' ? 'dot-red' : apiHealth.status === 'checking' ? 'dot-amber' : 'dot-red'}`} />
              <span style={{ fontWeight: 700, fontSize: '0.78rem' }}>
                {apiHealth.status === 'ok' ? 'FastAPI Online' : apiHealth.status === 'checking' ? 'Connecting...' : 'API Offline'}
              </span>
              <RefreshCw size={12} className={refreshing ? 'animate-radar' : ''} style={{ marginLeft: '0.2rem', opacity: 0.7 }} />
            </div>
          </div>
        </header>

        {/* Dynamic Screen View Container with Fade-In Animation */}
        <div className="main-body">
          <div key={activeTab} className="tab-fade-in">
            {activeTab === 'overview' && (
              <Overview 
                onNavigateToScorer={() => setActiveTab('scorer')} 
                onNavigateToQueue={() => setActiveTab('queue')}
                onNavigateToDataset={() => setActiveTab('dataset')}
                onNavigateToThreatIntel={() => setActiveTab('threat')}
              />
            )}
            {activeTab === 'threat' && (
              <ThreatIntelligence 
                onNavigateToScorer={() => setActiveTab('scorer')} 
                onNavigateToDataset={() => setActiveTab('dataset')} 
              />
            )}
            {activeTab === 'dataset' && <DatasetStudio />}
            {activeTab === 'scorer' && <TransactionScorer />}
            {activeTab === 'queue' && <InvestigationQueue />}
            {activeTab === 'rules' && <RulesManager />}
            {activeTab === 'model' && <ModelOps />}
          </div>

          {/* Persistent Footer */}
          <footer style={{ 
            marginTop: '4rem', 
            paddingTop: '1.75rem', 
            borderTop: '1px solid var(--border-subtle)', 
            display: 'flex', 
            justifyContent: 'space-between', 
            alignItems: 'center', 
            fontSize: '0.825rem', 
            color: 'var(--text-dim)',
            flexWrap: 'wrap',
            gap: '1rem'
          }}>
            <div style={{ display: 'flex', alignItems: 'center', gap: '0.6rem' }}>
              <div style={{ width: 8, height: 8, borderRadius: '50%', background: '#ff003c', boxShadow: '0 0 10px #ff003c' }} />
              <span>Highland Fraud Shield • Autonomous AI Risk Decisioning & Threat Defense Hub</span>
            </div>
            <div style={{ display: 'flex', gap: '1.75rem' }}>
              <span>XGBoost Gradient Boosting</span>
              <span>ULB 284k PCA Latent Space</span>
              <span>Zero-Day Policy Engine</span>
            </div>
          </footer>
        </div>
      </main>
    </div>
  );
}
