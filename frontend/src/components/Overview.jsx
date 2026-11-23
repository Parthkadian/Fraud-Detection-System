import React, { useEffect, useState } from 'react';
import { 
  ShieldCheck, 
  AlertTriangle, 
  Clock, 
  Activity, 
  TrendingUp, 
  Zap,
  CheckCircle2, 
  XCircle, 
  FileSearch, 
  FileSpreadsheet, 
  RefreshCw,
  Cpu,
  Lock,
  ArrowUpRight,
  ShieldAlert,
  Radio,
  Layers,
  Sparkles
} from 'lucide-react';
import { fetchDashboardSummary, fetchRecentAlerts } from '../api';

export default function Overview({ onNavigateToScorer, onNavigateToQueue, onNavigateToDataset, onNavigateToThreatIntel }) {
  const [summary, setSummary] = useState(null);
  const [alerts, setAlerts] = useState([]);
  const [loading, setLoading] = useState(true);

  const loadData = async () => {
    setLoading(true);
    const sum = await fetchDashboardSummary();
    const alt = await fetchRecentAlerts(6);
    if (sum) setSummary(sum);
    if (alt) setAlerts(alt);
    setLoading(false);
  };

  useEffect(() => {
    loadData();
    const interval = setInterval(loadData, 10000);
    return () => clearInterval(interval);
  }, []);

  const total = summary?.total_predictions_today || 1;
  const lowCount = summary?.low_risk_today ?? 0;
  const medCount = summary?.medium_risk_today ?? 0;
  const highCount = summary?.high_risk_today ?? 0;

  // Doughnut chart math
  const lowPct = (lowCount / total) * 100;
  const medPct = (medCount / total) * 100;
  const highPct = (highCount / total) * 100;

  // Circumference for r=38 is ~238.76
  const circ = 238.76;
  const lowStroke = (lowPct / 100) * circ;
  const medStroke = (medPct / 100) * circ;
  const highStroke = (highPct / 100) * circ;

  return (
    <div className="tab-fade-in">
      {/* ══════════════════════════════════════════════════════════════════
          HERO FRAUD DETECTION COMMAND BANNER (Inspired by Reference Design)
          ══════════════════════════════════════════════════════════════════ */}
      <div 
        className="glass-panel" 
        style={{ 
          padding: '2.5rem 2.5rem', 
          marginBottom: '2rem', 
          position: 'relative', 
          overflow: 'hidden',
          background: 'linear-gradient(135deg, rgba(22, 5, 14, 0.95) 0%, rgba(8, 2, 6, 0.98) 100%)',
          borderColor: 'rgba(255, 0, 60, 0.35)',
          boxShadow: '0 20px 45px -10px rgba(255, 0, 60, 0.22)'
        }}
      >
        {/* Cyber Circuit Corners */}
        <div className="cyber-circuit-corner-tl" />
        <div className="cyber-circuit-corner-tr" />

        {/* Central Glowing Red Energy Portal with Electric Arcs */}
        <div style={{
          position: 'absolute',
          top: '50%',
          right: '5%',
          transform: 'translateY(-50%)',
          width: '230px',
          height: '230px',
          display: 'flex',
          alignItems: 'center',
          justifyContent: 'center',
          pointerEvents: 'none'
        }}>
          {/* Outer Pulsing Crimson Ring */}
          <div className="crimson-portal-ring" style={{ width: '210px', height: '210px', position: 'absolute' }} />
          
          {/* Inner Dashed Radar Ring */}
          <div style={{
            position: 'absolute',
            width: '160px',
            height: '160px',
            borderRadius: '50%',
            border: '2px dashed rgba(255, 0, 60, 0.65)',
            animation: 'radar-sweep 10s linear infinite'
          }} />

          {/* Electric Lightning Aura */}
          <div className="animate-lightning" style={{
            position: 'absolute',
            width: '250px',
            height: '250px',
            borderRadius: '50%',
            background: 'radial-gradient(circle, rgba(255, 0, 60, 0.3) 0%, transparent 70%)'
          }} />

          {/* Center Emblem */}
          <div style={{
            width: '70px',
            height: '70px',
            borderRadius: '50%',
            background: 'linear-gradient(135deg, #ff003c 0%, #991b1b 100%)',
            display: 'flex',
            alignItems: 'center',
            justifyContent: 'center',
            boxShadow: '0 0 35px #ff003c',
            border: '2px solid #ffffff'
          }}>
            <ShieldAlert size={36} color="#ffffff" />
          </div>
        </div>

        <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', flexWrap: 'wrap', gap: '1.5rem', position: 'relative', zIndex: 2, maxWidth: '820px' }}>
          <div>
            <div style={{ 
              display: 'inline-flex', 
              alignItems: 'center', 
              gap: '0.6rem', 
              background: 'rgba(255, 0, 60, 0.12)', 
              border: '1px solid rgba(255, 0, 60, 0.4)', 
              padding: '0.35rem 0.85rem', 
              borderRadius: '9999px', 
              fontSize: '0.8rem', 
              color: '#ff3366', 
              fontWeight: 800, 
              marginBottom: '0.85rem', 
              boxShadow: '0 0 15px rgba(255, 0, 60, 0.25)' 
            }}>
              <span className="status-dot dot-red" />
              <span>AUTONOMOUS THREAT INTERCEPTION • ZERO-DAY ML DEFENSE</span>
            </div>

            <h1 style={{ fontSize: '2.8rem', fontWeight: 900, letterSpacing: '-0.04em', marginBottom: '0.6rem', lineHeight: 1.15, color: '#fff' }}>
              Fraud <span className="gradient-text-crimson">Detection</span>
            </h1>
            <p style={{ color: 'var(--text-sub)', fontSize: '0.975rem', maxWidth: '720px', lineHeight: 1.6 }}>
              Enterprise real-time decisioning combining XGBoost gradient boosting with 28-dimensional PCA latent anomaly discovery. Intercepts payment fraud and account takeovers in under 12 milliseconds.
            </p>
          </div>

          {/* Quick Action Buttons */}
          <div style={{ display: 'flex', gap: '0.85rem', flexWrap: 'wrap', marginTop: '0.5rem' }}>
            <button className="btn-secondary" onClick={loadData} title="Refresh real-time metrics">
              <RefreshCw size={15} className={loading ? 'animate-radar' : ''} /> Sync
            </button>
            {onNavigateToThreatIntel && (
              <button 
                className="btn-secondary" 
                onClick={onNavigateToThreatIntel}
                style={{ borderColor: 'rgba(255, 0, 60, 0.45)', color: '#ff3366', background: 'rgba(255, 0, 60, 0.08)' }}
              >
                <Layers size={16} /> Threat Matrix & Theory
              </button>
            )}
            <button 
              className="btn-secondary" 
              onClick={onNavigateToDataset}
              style={{ borderColor: 'rgba(56, 189, 248, 0.45)', color: '#38bdf8', background: 'rgba(56, 189, 248, 0.08)' }}
            >
              <FileSpreadsheet size={16} /> Dataset Studio
            </button>
            <button className="btn-primary" onClick={onNavigateToScorer}>
              <Zap size={16} /> Live Scorer
            </button>
          </div>
        </div>
      </div>

      {/* KPI Cards with Neon Crimson Accents */}
      <div className="stat-grid">
        <div className="glass-panel stat-card stat-emerald float-hover">
          <div className="stat-header">
            <span>Evaluated Today</span>
            <div style={{ width: 32, height: 32, borderRadius: 10, background: 'rgba(16, 185, 129, 0.15)', display: 'flex', alignItems: 'center', justifyContent: 'center' }}>
              <Activity size={18} color="#34d399" />
            </div>
          </div>
          <div className="stat-value">{summary?.total_predictions_today ?? 0}</div>
          <div className="stat-footer">
            <span style={{ color: '#10b981', fontWeight: 700 }}>● 100%</span> Automated AI Ingestion
          </div>
        </div>

        <div className="glass-panel stat-card stat-crimson float-hover">
          <div className="stat-header">
            <span>Threats Intercepted</span>
            <div style={{ width: 32, height: 32, borderRadius: 10, background: 'rgba(255, 0, 60, 0.18)', display: 'flex', alignItems: 'center', justifyContent: 'center' }}>
              <ShieldAlert size={18} color="#ff3366" />
            </div>
          </div>
          <div className="stat-value" style={{ color: '#ff3366' }}>{summary?.high_risk_today ?? 0}</div>
          <div className="stat-footer">
            <span style={{ color: '#ff003c' }}>● Critical risk</span> blocked & mitigated
          </div>
        </div>

        <div className="glass-panel stat-card stat-amber float-hover">
          <div className="stat-header">
            <span>Pending Review</span>
            <div style={{ width: 32, height: 32, borderRadius: 10, background: 'rgba(245, 158, 11, 0.15)', display: 'flex', alignItems: 'center', justifyContent: 'center' }}>
              <FileSearch size={18} color="#fbbf24" />
            </div>
          </div>
          <div className="stat-value" style={{ color: '#fbbf24' }}>{summary?.review_queue_size ?? 0}</div>
          <div className="stat-footer" style={{ cursor: 'pointer', textDecoration: 'underline', color: '#fbbf24' }} onClick={onNavigateToQueue}>
            Open analyst queue &rarr;
          </div>
        </div>

        <div className="glass-panel stat-card float-hover">
          <div className="stat-header">
            <span>Inference Latency</span>
            <div style={{ width: 32, height: 32, borderRadius: 10, background: 'rgba(255, 0, 60, 0.15)', display: 'flex', alignItems: 'center', justifyContent: 'center' }}>
              <Clock size={18} color="#ff3366" />
            </div>
          </div>
          <div className="stat-value" style={{ color: '#ff3366' }}>
            {summary?.average_latency_ms ? `${summary.average_latency_ms.toFixed(1)}ms` : '< 12ms'}
          </div>
          <div className="stat-footer">
            <span style={{ color: '#ff003c' }}>● Real-time</span> sub-millisecond scoring
          </div>
        </div>
      </div>

      {/* Main Grid: Visual Risk Analytics & Live Alert Stream */}
      <div className="dashboard-grid">
        {/* Visual Risk Distribution & Doughnut Chart */}
        <div className="glass-panel" style={{ padding: '1.75rem' }}>
          <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: '1.5rem' }}>
            <div>
              <h3 style={{ fontSize: '1.15rem', fontWeight: 800, display: 'flex', alignItems: 'center', gap: '0.5rem', color: '#fff' }}>
                <TrendingUp size={18} color="#ff003c" /> Threat Risk Distribution
              </h3>
              <p style={{ fontSize: '0.8rem', color: 'var(--text-dim)', marginTop: '0.15rem' }}>
                Multi-tier transaction classification breakdown
              </p>
            </div>
            <span className="status-pill" style={{ fontSize: '0.75rem', color: '#ff3366' }}>
              <span className="status-dot dot-red" />
              Live AI Stream
            </span>
          </div>

          {/* Interactive Visual Breakdown */}
          <div style={{ display: 'grid', gridTemplateColumns: 'auto 1fr', gap: '2rem', alignItems: 'center', marginBottom: '1.5rem' }}>
            {/* SVG Doughnut Ring */}
            <div style={{ position: 'relative', width: 110, height: 110, display: 'flex', alignItems: 'center', justifyContent: 'center' }}>
              <svg width="110" height="110" viewBox="0 0 100 100" style={{ transform: 'rotate(-90deg)' }}>
                {/* Background Track */}
                <circle cx="50" cy="50" r="38" fill="transparent" stroke="rgba(255,255,255,0.06)" strokeWidth="12" />
                {/* Low Risk Arc */}
                <circle
                  cx="50" cy="50" r="38" fill="transparent"
                  stroke="#10b981" strokeWidth="12"
                  strokeDasharray={`${lowStroke} ${circ}`}
                  strokeDashoffset="0"
                  strokeLinecap="round"
                />
                {/* Medium Risk Arc */}
                <circle
                  cx="50" cy="50" r="38" fill="transparent"
                  stroke="#f59e0b" strokeWidth="12"
                  strokeDasharray={`${medStroke} ${circ}`}
                  strokeDashoffset={-lowStroke}
                  strokeLinecap="round"
                />
                {/* High Risk Arc (Crimson) */}
                <circle
                  cx="50" cy="50" r="38" fill="transparent"
                  stroke="#ff003c" strokeWidth="12"
                  strokeDasharray={`${highStroke} ${circ}`}
                  strokeDashoffset={-(lowStroke + medStroke)}
                  strokeLinecap="round"
                />
              </svg>
              <div style={{ position: 'absolute', textAlign: 'center' }}>
                <div style={{ fontSize: '1.15rem', fontWeight: 900, color: '#fff' }}>
                  {summary?.total_predictions_today ?? 0}
                </div>
                <div style={{ fontSize: '0.65rem', color: 'var(--text-dim)', textTransform: 'uppercase' }}>Total</div>
              </div>
            </div>

            {/* Progress Bars */}
            <div style={{ display: 'flex', flexDirection: 'column', gap: '1rem' }}>
              <div>
                <div style={{ display: 'flex', justifyContent: 'space-between', fontSize: '0.85rem', marginBottom: '0.35rem' }}>
                  <span style={{ display: 'flex', alignItems: 'center', gap: '0.4rem', color: '#34d399', fontWeight: 600 }}>
                    <CheckCircle2 size={14} /> Low Risk (Auto-Approved)
                  </span>
                  <span className="mono" style={{ fontWeight: 700 }}>{lowCount}</span>
                </div>
                <div style={{ height: '7px', background: 'rgba(255,255,255,0.06)', borderRadius: '9999px', overflow: 'hidden' }}>
                  <div style={{ height: '100%', width: `${lowPct || 100}%`, background: 'linear-gradient(90deg, #10b981, #059669)', borderRadius: '9999px' }} />
                </div>
              </div>

              <div>
                <div style={{ display: 'flex', justifyContent: 'space-between', fontSize: '0.85rem', marginBottom: '0.35rem' }}>
                  <span style={{ display: 'flex', alignItems: 'center', gap: '0.4rem', color: '#fbbf24', fontWeight: 600 }}>
                    <AlertTriangle size={14} /> Medium Risk (Analyst Triage)
                  </span>
                  <span className="mono" style={{ fontWeight: 700 }}>{medCount}</span>
                </div>
                <div style={{ height: '7px', background: 'rgba(255,255,255,0.06)', borderRadius: '9999px', overflow: 'hidden' }}>
                  <div style={{ height: '100%', width: `${medPct}%`, background: 'linear-gradient(90deg, #f59e0b, #d97706)', borderRadius: '9999px' }} />
                </div>
              </div>

              <div>
                <div style={{ display: 'flex', justifyContent: 'space-between', fontSize: '0.85rem', marginBottom: '0.35rem' }}>
                  <span style={{ display: 'flex', alignItems: 'center', gap: '0.4rem', color: '#ff3366', fontWeight: 600 }}>
                    <XCircle size={14} /> High Risk (Blocked & Alerted)
                  </span>
                  <span className="mono" style={{ fontWeight: 700, color: '#ff3366' }}>{highCount}</span>
                </div>
                <div style={{ height: '7px', background: 'rgba(255,255,255,0.06)', borderRadius: '9999px', overflow: 'hidden' }}>
                  <div style={{ height: '100%', width: `${highPct}%`, background: 'linear-gradient(90deg, #ff003c, #991b1b)', borderRadius: '9999px' }} />
                </div>
              </div>
            </div>
          </div>

          {/* Model Telemetry Pods */}
          <div style={{ padding: '1.1rem', background: 'rgba(10, 3, 7, 0.75)', borderRadius: '14px', border: '1px solid var(--border-subtle)', display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(130px, 1fr))', gap: '0.85rem', fontSize: '0.8rem' }}>
            <div>
              <div style={{ color: 'var(--text-dim)', fontSize: '0.72rem', textTransform: 'uppercase' }}>Model Engine</div>
              <div className="mono" style={{ fontWeight: 700, color: '#ff3366' }}>XGBoost v2.0</div>
            </div>
            <div>
              <div style={{ color: 'var(--text-dim)', fontSize: '0.72rem', textTransform: 'uppercase' }}>Feature Drift</div>
              <div style={{ fontWeight: 700, color: '#34d399' }}>0.00% (Optimal)</div>
            </div>
            <div>
              <div style={{ color: 'var(--text-dim)', fontSize: '0.72rem', textTransform: 'uppercase' }}>Rule Overrides</div>
              <div className="mono" style={{ fontWeight: 700, color: '#fbbf24' }}>5 Active</div>
            </div>
            <div>
              <div style={{ color: 'var(--text-dim)', fontSize: '0.72rem', textTransform: 'uppercase' }}>Database Engine</div>
              <div className="mono" style={{ fontWeight: 700, color: '#fff' }}>SQLite / Wal</div>
            </div>
          </div>
        </div>

        {/* Live Threat Activity Stream */}
        <div className="glass-panel" style={{ padding: '1.75rem', display: 'flex', flexDirection: 'column', justifyContent: 'space-between' }}>
          <div>
            <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: '1.5rem' }}>
              <div>
                <h3 style={{ fontSize: '1.15rem', fontWeight: 800, display: 'flex', alignItems: 'center', gap: '0.5rem', color: '#fff' }}>
                  <Radio size={18} color="#ff003c" /> Threat Activity Feed
                </h3>
                <p style={{ fontSize: '0.8rem', color: 'var(--text-dim)', marginTop: '0.15rem' }}>
                  Live security audit trail & alerts
                </p>
              </div>
              <span className="status-dot dot-red" />
            </div>

            {alerts && alerts.length > 0 ? (
              <div style={{ display: 'flex', flexDirection: 'column', gap: '0.85rem' }}>
                {alerts.map((alt, idx) => (
                  <div key={idx} style={{ 
                    padding: '0.95rem 1.1rem', 
                    borderRadius: '12px', 
                    background: alt.severity === 'CRITICAL' ? 'rgba(255, 0, 60, 0.1)' : 'rgba(255, 255, 255, 0.03)', 
                    border: `1px solid ${alt.severity === 'CRITICAL' ? 'rgba(255, 0, 60, 0.35)' : 'rgba(255, 255, 255, 0.06)'}`,
                    fontSize: '0.85rem'
                  }}>
                    <div style={{ display: 'flex', justifyContent: 'space-between', marginBottom: '0.35rem' }}>
                      <span style={{ fontWeight: 800, color: alt.severity === 'CRITICAL' ? '#ff3366' : '#fbbf24' }}>
                        {alt.rule_name || alt.alert_type || 'Suspicious Transaction Alert'}
                      </span>
                      <span style={{ fontSize: '0.72rem', color: 'var(--text-dim)' }}>
                        {alt.created_at ? new Date(alt.created_at).toLocaleTimeString() : 'Recently'}
                      </span>
                    </div>
                    <div style={{ color: 'var(--text-sub)', fontSize: '0.8rem', lineHeight: 1.4 }}>
                      {alt.message || `Case ${alt.case_id || 'FLAGGED'} required human review triage.`}
                    </div>
                  </div>
                ))}
              </div>
            ) : (
              <div style={{ textAlign: 'center', padding: '3.5rem 1rem', color: 'var(--text-dim)' }}>
                <ShieldCheck size={48} color="#10b981" style={{ margin: '0 auto 0.85rem auto', opacity: 0.8, filter: 'drop-shadow(0 0 15px rgba(16, 185, 129, 0.3))' }} />
                <div style={{ fontWeight: 700, fontSize: '0.95rem', color: 'var(--text-main)' }}>Zero Unresolved High Threats</div>
                <div style={{ fontSize: '0.8rem', marginTop: '0.35rem', color: 'var(--text-sub)' }}>All incoming card activity verified within authorized baseline.</div>
              </div>
            )}
          </div>

          <div style={{ marginTop: '1.5rem', paddingTop: '1rem', borderTop: '1px solid rgba(255, 255, 255, 0.06)', display: 'flex', justifyContent: 'space-between', alignItems: 'center' }}>
            <span style={{ fontSize: '0.75rem', color: 'var(--text-dim)' }}>Auto-monitoring refreshed every 10s</span>
            <button 
              className="btn-secondary" 
              onClick={onNavigateToQueue}
              style={{ fontSize: '0.78rem', padding: '0.35rem 0.75rem' }}
            >
              Open Full Queue <ArrowUpRight size={13} />
            </button>
          </div>
        </div>
      </div>
    </div>
  );
}
