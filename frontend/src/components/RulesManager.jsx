import React, { useEffect, useState } from 'react';
import { 
  ShieldAlert, 
  CheckCircle, 
  Sliders, 
  ListOrdered, 
  RefreshCw,
  Lock,
  Layers
} from 'lucide-react';
import { fetchRules } from '../api';

export default function RulesManager() {
  const [rules, setRules] = useState([]);
  const [loading, setLoading] = useState(true);

  const loadRules = async () => {
    setLoading(true);
    const data = await fetchRules();
    if (data && data.rules) {
      setRules(data.rules);
    }
    setLoading(false);
  };

  useEffect(() => {
    loadRules();
  }, []);

  return (
    <div>
      <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: '1.5rem', flexWrap: 'wrap', gap: '1rem' }}>
        <div>
          <h2 style={{ fontSize: '1.5rem', fontWeight: 800, marginBottom: '0.25rem' }}>
            Deterministic Business Rules & Heuristics
          </h2>
          <p style={{ color: 'var(--text-secondary)', fontSize: '0.9rem' }}>
            Instant rule overrides that execute before and alongside ML inference to prevent zero-day attacks.
          </p>
        </div>

        <button className="btn-secondary" onClick={loadRules}>
          <RefreshCw size={14} className={loading ? 'animate-spin' : ''} /> Refresh Rules
        </button>
      </div>

      <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(320px, 1fr))', gap: '1.25rem', marginBottom: '2rem' }}>
        {rules.map((rule, idx) => (
          <div key={idx} className="glass-panel" style={{ padding: '1.25rem', position: 'relative' }}>
            <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'flex-start', marginBottom: '0.75rem' }}>
              <div style={{ fontWeight: 800, fontSize: '1rem', color: '#fff' }}>
                {rule.name}
              </div>
              <span className={rule.severity === 'CRITICAL' ? 'badge-high' : 'badge-medium'}>
                {rule.severity}
              </span>
            </div>

            <p style={{ fontSize: '0.85rem', color: 'var(--text-secondary)', marginBottom: '1rem', lineHeight: 1.45 }}>
              {rule.description}
            </p>

            <div style={{ padding: '0.65rem 0.85rem', borderRadius: '8px', background: 'rgba(0,0,0,0.3)', border: '1px solid var(--border-card)', fontSize: '0.75rem' }}>
              <div style={{ display: 'flex', justifyContent: 'space-between', marginBottom: '0.3rem' }}>
                <span style={{ color: 'var(--text-muted)' }}>Condition:</span>
                <span className="mono" style={{ color: '#38bdf8' }}>
                  {rule.field} {rule.operator} {rule.value}
                </span>
              </div>
              <div style={{ display: 'flex', justifyContent: 'space-between' }}>
                <span style={{ color: 'var(--text-muted)' }}>Action:</span>
                <span className="mono" style={{ color: rule.action === 'override_high' ? '#fb7185' : '#fbbf24', fontWeight: 700 }}>
                  {rule.action}
                </span>
              </div>
            </div>

            <div style={{ display: 'flex', alignItems: 'center', gap: '0.35rem', marginTop: '0.75rem', fontSize: '0.75rem', color: rule.active ? '#34d399' : 'var(--text-muted)' }}>
              <span className="status-dot dot-green" style={{ width: '6px', height: '6px' }} />
              {rule.active ? 'Rule Active in Pipeline' : 'Disabled'}
            </div>
          </div>
        ))}
      </div>

      {/* Defense Strategy Info Banner */}
      <div className="glass-panel" style={{ padding: '1.5rem', background: 'linear-gradient(135deg, rgba(99, 102, 241, 0.08), rgba(15, 23, 42, 0.6))' }}>
        <h3 style={{ fontSize: '1.1rem', fontWeight: 700, display: 'flex', alignItems: 'center', gap: '0.5rem', marginBottom: '0.5rem' }}>
          <Layers size={18} color="#6366f1" /> Hybrid Defense-in-Depth Architecture
        </h3>
        <p style={{ fontSize: '0.88rem', color: 'var(--text-secondary)', lineHeight: 1.6 }}>
          Highland Fraud Shield utilizes a 2-tier evaluation architecture. First, fast deterministic rules test transactions against hard velocity and dollar limits (e.g. transactions &gt; $5,000 or night bursts). Second, the gradient-boosted XGBoost model computes an anomaly probability score. When both agree or when hard overrides trigger, the system protects merchants in sub-15ms latency.
        </p>
      </div>
    </div>
  );
}
