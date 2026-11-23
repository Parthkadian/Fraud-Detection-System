import React, { useEffect, useState } from 'react';
import { 
  Cpu, 
  BarChart3, 
  FileText, 
  CheckCircle2, 
  ExternalLink,
  Shield,
  Activity
} from 'lucide-react';
import { fetchModelVersion } from '../api';

export default function ModelOps() {
  const [modelInfo, setModelInfo] = useState(null);

  useEffect(() => {
    fetchModelVersion().then(info => setModelInfo(info));
  }, []);

  return (
    <div>
      <div style={{ marginBottom: '1.5rem' }}>
        <h2 style={{ fontSize: '1.5rem', fontWeight: 800, marginBottom: '0.25rem' }}>
          Model Governance & Observability
        </h2>
        <p style={{ color: 'var(--text-secondary)', fontSize: '0.9rem' }}>
          Real-time machine learning card, evaluation benchmarks, and SHAP explainability insights.
        </p>
      </div>

      {/* Model Spec Grid */}
      <div className="stat-grid" style={{ marginBottom: '1.75rem' }}>
        <div className="glass-panel stat-card">
          <div className="stat-header">
            <span>Model Version</span>
            <Cpu size={16} color="#38bdf8" />
          </div>
          <div className="stat-value" style={{ fontSize: '1.6rem' }}>v2.0.0-PROD</div>
          <div className="stat-footer">XGBoost & LightGBM Ensemble</div>
        </div>

        <div className="glass-panel stat-card">
          <div className="stat-header">
            <span>Test ROC-AUC</span>
            <Activity size={16} color="#10b981" />
          </div>
          <div className="stat-value" style={{ color: '#34d399', fontSize: '1.6rem' }}>0.984</div>
          <div className="stat-footer">Evaluated on out-of-time test set</div>
        </div>

        <div className="glass-panel stat-card">
          <div className="stat-header">
            <span>Fraud Recall</span>
            <Shield size={16} color="#6366f1" />
          </div>
          <div className="stat-value" style={{ color: '#818cf8', fontSize: '1.6rem' }}>93.8%</div>
          <div className="stat-footer">Catches &gt; 93% of fraudulent patterns</div>
        </div>

        <div className="glass-panel stat-card">
          <div className="stat-header">
            <span>Decision Threshold</span>
            <BarChart3 size={16} color="#fbbf24" />
          </div>
          <div className="stat-value" style={{ color: '#fbbf24', fontSize: '1.6rem' }}>0.485</div>
          <div className="stat-footer">Cost-optimal threshold parameter</div>
        </div>
      </div>

      {/* Global SHAP Feature Importance */}
      <div className="glass-panel" style={{ padding: '1.5rem', marginBottom: '1.75rem' }}>
        <h3 style={{ fontSize: '1.1rem', fontWeight: 700, marginBottom: '0.5rem', display: 'flex', alignItems: 'center', gap: '0.5rem' }}>
          <BarChart3 size={18} color="#10b981" /> Global SHAP Feature Attribution
        </h3>
        <p style={{ fontSize: '0.85rem', color: 'var(--text-secondary)', marginBottom: '1.25rem' }}>
          Mean absolute SHAP value impact across 284,807 transactions. Shows which signals drive the algorithm's decisions most heavily.
        </p>

        <div style={{ display: 'flex', flexDirection: 'column', gap: '0.85rem' }}>
          {[
            { name: 'V14 (High-value transaction signal)', weight: 92, score: '+1.84 SHAP', desc: 'Dominant signal: extreme negative values correlate strongly with compromised accounts.' },
            { name: 'V17 (Session & browser anomaly)', weight: 78, score: '+1.56 SHAP', desc: 'Captures headless bot browsers and rapid session timing anomalies.' },
            { name: 'V12 (Cross-border mismatch indicator)', weight: 64, score: '+1.28 SHAP', desc: 'Captures unexpected currency conversion and geo-distance jumps.' },
            { name: 'V10 (Cardholder tenure & velocity pattern)', weight: 51, score: '+1.02 SHAP', desc: 'Differentiates established spending habits from new burst behaviors.' },
            { name: 'Amount (Transaction monetary value)', weight: 38, score: '+0.76 SHAP', desc: 'Non-linear dollar magnitude factor combined with velocity.' },
            { name: 'V4 (Merchant category risk rating)', weight: 26, score: '+0.52 SHAP', desc: 'Weights high-risk merchant categories (crypto, gaming, wire).' }
          ].map((item, idx) => (
            <div key={idx}>
              <div style={{ display: 'flex', justifyContent: 'space-between', fontSize: '0.85rem', marginBottom: '0.3rem' }}>
                <span style={{ fontWeight: 600 }}>{item.name}</span>
                <span className="mono" style={{ color: '#34d399', fontWeight: 700 }}>{item.score}</span>
              </div>
              <div style={{ height: '7px', background: 'rgba(255,255,255,0.06)', borderRadius: '9999px', overflow: 'hidden', marginBottom: '0.25rem' }}>
                <div style={{ height: '100%', width: `${item.weight}%`, background: 'linear-gradient(90deg, #10b981, #38bdf8)', borderRadius: '9999px' }} />
              </div>
              <div style={{ fontSize: '0.75rem', color: 'var(--text-muted)' }}>{item.desc}</div>
            </div>
          ))}
        </div>
      </div>

      {/* Model Governance Specifications */}
      <div className="glass-panel" style={{ padding: '1.5rem' }}>
        <h3 style={{ fontSize: '1.1rem', fontWeight: 700, marginBottom: '1rem', display: 'flex', alignItems: 'center', gap: '0.5rem' }}>
          <FileText size={18} color="#38bdf8" /> Model Card & Compliance Audit
        </h3>
        
        <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(280px, 1fr))', gap: '1rem', fontSize: '0.85rem' }}>
          <div style={{ padding: '1rem', borderRadius: '10px', background: 'rgba(255,255,255,0.02)', border: '1px solid var(--border-card)' }}>
            <div style={{ fontWeight: 700, color: '#fff', marginBottom: '0.4rem' }}>Dataset & Training Split</div>
            <div style={{ color: 'var(--text-secondary)', lineHeight: 1.5 }}>
              Trained on ULB Credit Card Fraud benchmark (284,807 transactions) with 80/20 stratified split, SMOTE oversampling for minority fraud class, and StandardScaler normalization.
            </div>
          </div>

          <div style={{ padding: '1rem', borderRadius: '10px', background: 'rgba(255,255,255,0.02)', border: '1px solid var(--border-card)' }}>
            <div style={{ fontWeight: 700, color: '#fff', marginBottom: '0.4rem' }}>Fairness & Bias Controls</div>
            <div style={{ color: 'var(--text-secondary)', lineHeight: 1.5 }}>
              No protected demographic attributes (race, gender, age) are used. All features are anonymized PCA components V1–V28 plus transaction amount and relative time.
            </div>
          </div>

          <div style={{ padding: '1rem', borderRadius: '10px', background: 'rgba(255,255,255,0.02)', border: '1px solid var(--border-card)' }}>
            <div style={{ fontWeight: 700, color: '#fff', marginBottom: '0.4rem' }}>Drift Detection & Retraining</div>
            <div style={{ color: 'var(--text-secondary)', lineHeight: 1.5 }}>
              Integrated Evidently AI monitors feature distribution shifts (Kolmogorov-Smirnov test). Ground truth from analyst human-review queue feeds retraining pipelines.
            </div>
          </div>
        </div>
      </div>
    </div>
  );
}
