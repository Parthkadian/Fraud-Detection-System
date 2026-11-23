import React, { useState } from 'react';
import { 
  Zap, 
  RotateCcw, 
  ShieldCheck, 
  AlertTriangle, 
  XOctagon, 
  ChevronDown, 
  ChevronUp, 
  DollarSign, 
  Clock, 
  Cpu, 
  Info,
  CheckCircle,
  Sparkles,
  Shield,
  Layers,
  ArrowRight
} from 'lucide-react';
import confetti from 'canvas-confetti';
import { predictTransaction } from '../api';

const PRESETS = {
  low_risk: {
    name: '🟢 Routine Grocery Purchase',
    tag: 'Safe Persona',
    color: '#10b981',
    description: 'Everyday in-store purchase. Normal daylight hours, standard localized merchant category.',
    data: {
      Time: 52000.0, Amount: 23.40,
      V1: 1.19, V2: 0.26, V3: 0.17, V4: 0.45, V5: -0.34,
      V6: -0.07, V7: 0.10, V8: 0.08, V9: 0.36, V10: -0.15,
      V11: 0.29, V12: -0.10, V13: 0.07, V14: 0.18, V15: 0.24,
      V16: -0.03, V17: 0.06, V18: 0.02, V19: -0.09, V20: 0.01,
      V21: -0.01, V22: 0.04, V23: -0.01, V24: 0.12, V25: -0.04,
      V26: 0.02, V27: 0.01, V28: -0.003
    }
  },
  high_risk: {
    name: '🔴 High-Value Overnight CNP Attack',
    tag: 'Critical Threat',
    color: '#f43f5e',
    description: '$4,980 charge at 3 AM with severe negative V14/V17 deviations indicating stolen account takeover.',
    data: {
      Time: 3600.0, Amount: 4980.0,
      V1: -4.77, V2: 3.45, V3: -5.21, V4: 2.98, V5: -3.11,
      V6: 1.82, V7: -4.15, V8: 0.93, V9: -1.72, V10: -4.28,
      V11: 2.01, V12: -6.31, V13: 0.44, V14: -9.50, V15: -0.82,
      V16: -0.72, V17: -8.10, V18: -0.22, V19: 0.11, V20: 0.26,
      V21: 0.61, V22: -0.49, V23: -0.04, V24: -0.28, V25: 0.34,
      V26: -0.18, V27: 0.10, V28: 0.05
    }
  },
  suspicious_night: {
    name: '🟡 Suspicious Night Transfer',
    tag: 'Rule Escalation',
    color: '#f59e0b',
    description: 'Midnight transaction with elevated spend pattern triggering hard compliance heuristic review.',
    data: {
      Time: 7200.0, Amount: 650.0,
      V1: -1.80, V2: 1.22, V3: -0.95, V4: 1.04, V5: -0.78,
      V6: 0.55, V7: -1.10, V8: 0.33, V9: -0.60, V10: -1.30,
      V11: 0.70, V12: -2.10, V13: 0.20, V14: -2.80, V15: -0.30,
      V16: -0.25, V17: -2.60, V18: -0.08, V19: 0.05, V20: 0.09,
      V21: 0.21, V22: -0.17, V23: -0.02, V24: -0.10, V25: 0.12,
      V26: -0.06, V27: 0.04, V28: 0.02
    }
  },
  micro_probing: {
    name: '⚡ Micro-Transaction Bot Probe',
    tag: 'Card Testing',
    color: '#38bdf8',
    description: '$0.35 probe charge used by credential stuffing botnets to test card validity before drain.',
    data: {
      Time: 12000.0, Amount: 0.35,
      V1: -0.5, V2: 0.2, V3: -0.3, V4: 0.8, V5: -0.1,
      V6: 0.0, V7: -0.2, V8: 0.1, V9: -0.4, V10: -0.5,
      V11: 0.3, V12: -0.8, V13: 0.1, V14: -1.2, V15: -0.1,
      V16: -0.3, V17: -1.0, V18: -0.05, V19: 0.02, V20: 0.03,
      V21: 0.1, V22: -0.08, V23: -0.01, V24: -0.05, V25: 0.06,
      V26: -0.02, V27: 0.02, V28: 0.01
    }
  }
};

export default function TransactionScorer() {
  const [formData, setFormData] = useState({ ...PRESETS.low_risk.data });
  const [showAdvanced, setShowAdvanced] = useState(false);
  const [scoring, setScoring] = useState(false);
  const [result, setResult] = useState(null);
  const [error, setError] = useState(null);

  const handleInputChange = (field, value) => {
    setFormData(prev => ({
      ...prev,
      [field]: parseFloat(value) || 0
    }));
  };

  const handleLoadPreset = (presetKey) => {
    setFormData({ ...PRESETS[presetKey].data });
    setResult(null);
    setError(null);
  };

  const handleScore = async (e) => {
    if (e) e.preventDefault();
    setScoring(true);
    setError(null);
    try {
      const res = await predictTransaction(formData);
      setResult(res);

      if (res.decision === 'APPROVE') {
        confetti({
          particleCount: 50,
          spread: 60,
          origin: { y: 0.65 },
          colors: ['#10b981', '#34d399', '#38bdf8']
        });
      }
    } catch (err) {
      setError(err.message || 'Scoring failed');
    } finally {
      setScoring(false);
    }
  };

  const prob = result?.fraud_probability ?? 0;

  return (
    <div>
      <div style={{ marginBottom: '1.5rem' }}>
        <h2 style={{ fontSize: '1.5rem', fontWeight: 800, marginBottom: '0.25rem' }}>
          Real-Time Transaction Risk Engine
        </h2>
        <p style={{ color: 'var(--text-sub)', fontSize: '0.9rem' }}>
          Evaluate any raw transaction against production neural ensembles, PCA vectors, and hard compliance rules.
        </p>
      </div>

      {/* Preset Selector Grid */}
      <div className="glass-panel" style={{ padding: '1.4rem', marginBottom: '1.75rem' }}>
        <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: '0.85rem' }}>
          <div style={{ fontSize: '0.8rem', fontWeight: 800, textTransform: 'uppercase', color: 'var(--text-dim)', letterSpacing: '0.08em' }}>
            Scenario Simulation Presets
          </div>
          <span style={{ fontSize: '0.75rem', color: 'var(--text-dim)' }}>Select to auto-populate</span>
        </div>

        <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(240px, 1fr))', gap: '0.85rem' }}>
          {Object.entries(PRESETS).map(([key, preset]) => (
            <div
              key={key}
              onClick={() => handleLoadPreset(key)}
              style={{
                textAlign: 'left',
                padding: '1rem',
                borderRadius: '14px',
                background: 'rgba(4, 9, 20, 0.5)',
                border: '1px solid rgba(255, 255, 255, 0.07)',
                color: 'var(--text-main)',
                cursor: 'pointer',
                transition: 'all 0.22s cubic-bezier(0.16, 1, 0.3, 1)',
                position: 'relative'
              }}
              onMouseEnter={(e) => {
                e.currentTarget.style.borderColor = preset.color;
                e.currentTarget.style.transform = 'translateY(-2px)';
                e.currentTarget.style.boxShadow = `0 8px 25px -5px ${preset.color}33`;
              }}
              onMouseLeave={(e) => {
                e.currentTarget.style.borderColor = 'rgba(255, 255, 255, 0.07)';
                e.currentTarget.style.transform = 'translateY(0)';
                e.currentTarget.style.boxShadow = 'none';
              }}
            >
              <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: '0.35rem' }}>
                <span style={{ fontWeight: 800, fontSize: '0.875rem' }}>{preset.name}</span>
                <span style={{ 
                  fontSize: '0.65rem', 
                  padding: '0.15rem 0.45rem', 
                  borderRadius: '4px', 
                  background: `${preset.color}22`, 
                  color: preset.color, 
                  fontWeight: 800 
                }}>
                  {preset.tag}
                </span>
              </div>
              <div style={{ fontSize: '0.75rem', color: 'var(--text-sub)', lineHeight: 1.45 }}>
                {preset.description}
              </div>
            </div>
          ))}
        </div>
      </div>

      {/* Main Scoring Grid */}
      <div className="dashboard-grid">
        {/* Form Inputs */}
        <div className="glass-panel" style={{ padding: '1.75rem' }}>
          <form onSubmit={handleScore}>
            <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: '1.5rem' }}>
              <h3 style={{ fontSize: '1.15rem', fontWeight: 800, display: 'flex', alignItems: 'center', gap: '0.5rem' }}>
                <DollarSign size={18} color="#10b981" /> Transaction Parameters
              </h3>
              <button 
                type="button" 
                className="btn-secondary" 
                style={{ fontSize: '0.78rem', padding: '0.35rem 0.75rem' }}
                onClick={() => setFormData({ ...PRESETS.low_risk.data })}
              >
                <RotateCcw size={13} /> Reset Defaults
              </button>
            </div>

            <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr', gap: '1.15rem', marginBottom: '1.35rem' }}>
              <div>
                <label className="input-label">Transaction Amount ($)</label>
                <div style={{ position: 'relative' }}>
                  <input
                    type="number"
                    step="0.01"
                    min="0"
                    className="input-field"
                    value={formData.Amount}
                    onChange={(e) => handleInputChange('Amount', e.target.value)}
                    style={{ paddingLeft: '2.2rem', fontWeight: 700, fontSize: '1rem' }}
                  />
                  <span style={{ position: 'absolute', left: '0.85rem', top: '50%', transform: 'translateY(-50%)', color: 'var(--text-dim)', fontWeight: 700 }}>$</span>
                </div>
              </div>

              <div>
                <label className="input-label">Elapsed Time (Seconds)</label>
                <div style={{ position: 'relative' }}>
                  <input
                    type="number"
                    step="1"
                    min="0"
                    className="input-field"
                    value={formData.Time}
                    onChange={(e) => handleInputChange('Time', e.target.value)}
                    style={{ paddingLeft: '2.2rem', fontFamily: 'JetBrains Mono', fontSize: '0.9rem' }}
                  />
                  <Clock size={16} style={{ position: 'absolute', left: '0.85rem', top: '50%', transform: 'translateY(-50%)', color: 'var(--text-dim)' }} />
                </div>
              </div>
            </div>

            {/* Dominant Anomaly Signals */}
            <div style={{ marginBottom: '1.35rem' }}>
              <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: '0.65rem' }}>
                <span style={{ fontSize: '0.8rem', fontWeight: 700, color: 'var(--text-dim)', textTransform: 'uppercase', letterSpacing: '0.05em' }}>
                  Dominant PCA Signals (ULB Model)
                </span>
                <span style={{ fontSize: '0.72rem', color: 'var(--text-dim)' }}>Negative = Anomaly</span>
              </div>

              <div style={{ display: 'grid', gridTemplateColumns: 'repeat(4, 1fr)', gap: '0.85rem' }}>
                {[
                  { key: 'V14', label: 'V14 (Amount)', hint: 'Strongest single predictor' },
                  { key: 'V17', label: 'V17 (Session)', hint: 'Bot & headless browser' },
                  { key: 'V12', label: 'V12 (Cross-Border)', hint: 'Location mismatch' },
                  { key: 'V4', label: 'V4 (Merchant)', hint: 'High-risk business code' }
                ].map((item) => (
                  <div key={item.key} style={{ background: 'rgba(4, 9, 20, 0.45)', padding: '0.7rem', borderRadius: '10px', border: '1px solid rgba(255, 255, 255, 0.06)' }}>
                    <label className="input-label" style={{ fontSize: '0.72rem', marginBottom: '0.2rem', fontWeight: 700 }}>
                      {item.key}
                    </label>
                    <input
                      type="number"
                      step="0.01"
                      className="input-field"
                      style={{ fontSize: '0.85rem', padding: '0.4rem 0.55rem', fontFamily: 'JetBrains Mono' }}
                      value={formData[item.key]}
                      onChange={(e) => handleInputChange(item.key, e.target.value)}
                    />
                    <div style={{ fontSize: '0.65rem', color: 'var(--text-dim)', marginTop: '0.25rem', whiteSpace: 'nowrap', overflow: 'hidden', textOverflow: 'ellipsis' }}>
                      {item.hint}
                    </div>
                  </div>
                ))}
              </div>
            </div>

            {/* Advanced 28 PCA Vectors */}
            <div style={{ marginBottom: '1.6rem' }}>
              <button
                type="button"
                onClick={() => setShowAdvanced(!showAdvanced)}
                style={{
                  background: 'none',
                  border: 'none',
                  color: '#38bdf8',
                  fontSize: '0.85rem',
                  fontWeight: 700,
                  display: 'inline-flex',
                  alignItems: 'center',
                  gap: '0.4rem',
                  cursor: 'pointer',
                  padding: 0
                }}
              >
                {showAdvanced ? <ChevronUp size={16} /> : <ChevronDown size={16} />}
                {showAdvanced ? 'Collapse Latent Dimensions' : 'Expand All 28 PCA Latent Components (V1 – V28)'}
              </button>

              {showAdvanced && (
                <div style={{ 
                  marginTop: '1rem', 
                  padding: '1.1rem', 
                  borderRadius: '14px', 
                  background: 'rgba(4, 9, 20, 0.75)', 
                  border: '1px solid var(--border-subtle)',
                  display: 'grid',
                  gridTemplateColumns: 'repeat(4, 1fr)',
                  gap: '0.75rem'
                }}>
                  {Array.from({ length: 28 }, (_, i) => `V${i + 1}`).map((vKey) => (
                    <div key={vKey}>
                      <label className="input-label" style={{ fontSize: '0.68rem', margin: 0 }}>{vKey}</label>
                      <input
                        type="number"
                        step="0.01"
                        className="input-field"
                        style={{ fontSize: '0.78rem', padding: '0.35rem 0.5rem', fontFamily: 'JetBrains Mono' }}
                        value={formData[vKey] ?? 0}
                        onChange={(e) => handleInputChange(vKey, e.target.value)}
                      />
                    </div>
                  ))}
                </div>
              )}
            </div>

            {/* Submit Scoring Button */}
            <button 
              type="submit" 
              className="btn-primary" 
              style={{ width: '100%', padding: '0.95rem', fontSize: '1.025rem' }}
              disabled={scoring}
            >
              {scoring ? (
                <>
                  <Zap size={18} className="animate-spin" /> Evaluating Neural Defense Model...
                </>
              ) : (
                <>
                  <Zap size={18} /> Score Transaction in Sub-12ms
                </>
              )}
            </button>
          </form>
        </div>

        {/* Prediction Results HUD */}
        <div className="glass-panel" style={{ padding: '1.75rem', display: 'flex', flexDirection: 'column', justifyContent: 'space-between' }}>
          <div>
            <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: '1.35rem' }}>
              <h3 style={{ fontSize: '1.15rem', fontWeight: 800, display: 'flex', alignItems: 'center', gap: '0.5rem' }}>
                <Cpu size={18} color="#38bdf8" /> Real-Time Risk Verdict
              </h3>
              {result && (
                <span className="mono" style={{ fontSize: '0.75rem', color: '#34d399', background: 'rgba(16, 185, 129, 0.1)', padding: '0.2rem 0.5rem', borderRadius: '4px' }}>
                  {result.latency_ms?.toFixed(1)}ms
                </span>
              )}
            </div>

            {error && (
              <div style={{ padding: '1rem', borderRadius: '12px', background: 'rgba(244, 63, 94, 0.1)', border: '1px solid rgba(244, 63, 94, 0.3)', color: '#fb7185', fontSize: '0.85rem' }}>
                ⚠️ {error}
              </div>
            )}

            {result ? (
              <div style={{ display: 'flex', flexDirection: 'column', gap: '1.35rem' }}>
                {/* Decision Banner */}
                <div style={{
                  padding: '1.4rem',
                  borderRadius: '16px',
                  background: result.decision === 'BLOCK' 
                    ? 'linear-gradient(135deg, rgba(244, 63, 94, 0.25), rgba(190, 18, 60, 0.15))'
                    : result.decision === 'REVIEW'
                    ? 'linear-gradient(135deg, rgba(245, 158, 11, 0.25), rgba(217, 119, 6, 0.15))'
                    : 'linear-gradient(135deg, rgba(16, 185, 129, 0.25), rgba(4, 120, 87, 0.15))',
                  border: `1px solid ${
                    result.decision === 'BLOCK' ? 'rgba(244, 63, 94, 0.5)' : result.decision === 'REVIEW' ? 'rgba(245, 158, 11, 0.5)' : 'rgba(16, 185, 129, 0.5)'
                  }`,
                  textAlign: 'center',
                  boxShadow: result.decision === 'BLOCK' ? '0 0 30px rgba(244, 63, 94, 0.2)' : result.decision === 'REVIEW' ? '0 0 30px rgba(245, 158, 11, 0.2)' : '0 0 30px rgba(16, 185, 129, 0.2)'
                }}>
                  <div style={{ display: 'flex', justifyContent: 'center', marginBottom: '0.65rem' }}>
                    {result.decision === 'BLOCK' ? (
                      <XOctagon size={48} color="#f43f5e" />
                    ) : result.decision === 'REVIEW' ? (
                      <AlertTriangle size={48} color="#f59e0b" />
                    ) : (
                      <ShieldCheck size={48} color="#10b981" />
                    )}
                  </div>
                  <div style={{ 
                    fontSize: '1.75rem', 
                    fontWeight: 900, 
                    letterSpacing: '0.04em',
                    color: result.decision === 'BLOCK' ? '#fb7185' : result.decision === 'REVIEW' ? '#fbbf24' : '#34d399'
                  }}>
                    {result.decision === 'BLOCK' ? 'TRANSACTION BLOCKED' : result.decision === 'REVIEW' ? 'FLAGGED FOR REVIEW' : 'AUTO-APPROVED'}
                  </div>
                  <div style={{ fontSize: '0.85rem', color: 'var(--text-sub)', marginTop: '0.35rem' }}>
                    Threat Tier: <strong style={{ color: '#fff' }}>{result.risk_level} RISK</strong>
                  </div>
                </div>

                {/* Probability Meter */}
                <div>
                  <div style={{ display: 'flex', justifyContent: 'space-between', fontSize: '0.85rem', marginBottom: '0.5rem' }}>
                    <span style={{ fontWeight: 700, color: 'var(--text-sub)' }}>Fraud Probability Score</span>
                    <span className="mono" style={{ fontWeight: 900, fontSize: '1.1rem', color: prob > 0.5 ? '#fb7185' : '#34d399' }}>
                      {(prob * 100).toFixed(1)}%
                    </span>
                  </div>
                  <div style={{ height: '10px', background: 'rgba(255,255,255,0.08)', borderRadius: '9999px', overflow: 'hidden' }}>
                    <div style={{
                      height: '100%',
                      width: `${(prob * 100).toFixed(1)}%`,
                      background: prob > 0.6 
                        ? 'linear-gradient(90deg, #f59e0b, #f43f5e)' 
                        : prob > 0.25
                        ? 'linear-gradient(90deg, #10b981, #f59e0b)'
                        : 'linear-gradient(90deg, #10b981, #059669)',
                      borderRadius: '9999px',
                      transition: 'width 0.5s cubic-bezier(0.16, 1, 0.3, 1)'
                    }} />
                  </div>
                </div>

                {/* Triggered Rule & Case ID */}
                <div style={{ padding: '0.95rem 1.1rem', borderRadius: '12px', background: 'rgba(4, 9, 20, 0.5)', border: '1px solid rgba(255, 255, 255, 0.07)', fontSize: '0.85rem' }}>
                  <div style={{ marginBottom: '0.5rem' }}>
                    <span style={{ color: 'var(--text-dim)' }}>Triggered Rule: </span>
                    <span style={{ fontWeight: 700, color: result.rule_triggered ? '#fbbf24' : 'var(--text-sub)' }}>
                      {result.rule_triggered || 'None (Model Autonomous Decision)'}
                    </span>
                  </div>

                  {result.case_id && (
                    <div style={{ marginBottom: '0.5rem' }}>
                      <span style={{ color: 'var(--text-dim)' }}>Case ID: </span>
                      <span className="mono" style={{ color: '#38bdf8', fontWeight: 700 }}>{result.case_id}</span>
                    </div>
                  )}

                  {result.reason_codes && result.reason_codes.length > 0 && (
                    <div>
                      <span style={{ color: 'var(--text-dim)', display: 'block', marginBottom: '0.35rem' }}>Reason Attribution:</span>
                      <div style={{ display: 'flex', flexWrap: 'wrap', gap: '0.4rem' }}>
                        {result.reason_codes.map((rc, i) => (
                          <span key={i} className="mono" style={{ 
                            fontSize: '0.72rem', 
                            padding: '0.25rem 0.55rem', 
                            borderRadius: '6px', 
                            background: 'rgba(255,255,255,0.06)',
                            border: '1px solid rgba(255,255,255,0.1)'
                          }}>
                            {rc}
                          </span>
                        ))}
                      </div>
                    </div>
                  )}
                </div>

                {/* Financial Loss Pods */}
                <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr', gap: '0.85rem', fontSize: '0.8rem' }}>
                  <div style={{ padding: '0.85rem', borderRadius: '10px', background: 'rgba(244, 63, 94, 0.07)', border: '1px solid rgba(244, 63, 94, 0.2)' }}>
                    <div style={{ color: 'var(--text-dim)' }}>Potential Loss</div>
                    <div className="mono" style={{ fontSize: '1.25rem', fontWeight: 900, color: '#fb7185' }}>
                      ${result.potential_loss?.toFixed(2) ?? '0.00'}
                    </div>
                  </div>
                  <div style={{ padding: '0.85rem', borderRadius: '10px', background: 'rgba(16, 185, 129, 0.07)', border: '1px solid rgba(16, 185, 129, 0.2)' }}>
                    <div style={{ color: 'var(--text-dim)' }}>Protected Savings</div>
                    <div className="mono" style={{ fontSize: '1.25rem', fontWeight: 900, color: '#34d399' }}>
                      ${result.blocked_loss?.toFixed(2) ?? '0.00'}
                    </div>
                  </div>
                </div>
              </div>
            ) : (
              <div style={{ textAlign: 'center', padding: '4rem 1rem', color: 'var(--text-dim)' }}>
                <Zap size={44} color="#38bdf8" style={{ margin: '0 auto 0.85rem auto', opacity: 0.6, filter: 'drop-shadow(0 0 15px rgba(56, 189, 248, 0.3))' }} />
                <div style={{ fontWeight: 700, color: 'var(--text-main)', fontSize: '1rem' }}>Inference Engine Idle</div>
                <div style={{ fontSize: '0.8rem', marginTop: '0.35rem', color: 'var(--text-sub)' }}>
                  Select a preset above or input custom attributes to test detection.
                </div>
              </div>
            )}
          </div>

          <div style={{ marginTop: '1.5rem', paddingTop: '1rem', borderTop: '1px solid rgba(255, 255, 255, 0.06)', fontSize: '0.75rem', color: 'var(--text-dim)', display: 'flex', justifyContent: 'space-between' }}>
            <span>Model: XGBoost Ensemble</span>
            <span>SHAP Explainability Active</span>
          </div>
        </div>
      </div>
    </div>
  );
}
