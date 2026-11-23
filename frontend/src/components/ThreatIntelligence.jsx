import React, { useState } from 'react';
import { 
  ShieldCheck, 
  ShieldAlert, 
  Lock, 
  Zap, 
  Cpu, 
  Activity, 
  AlertTriangle, 
  CheckCircle2, 
  Layers, 
  Database, 
  Radio, 
  FileSpreadsheet, 
  Sliders,
  ChevronRight,
  TrendingDown,
  Terminal,
  FileSearch,
  Sparkles
} from 'lucide-react';

export default function ThreatIntelligence({ onNavigateToScorer, onNavigateToDataset }) {
  const [activeTopic, setActiveTopic] = useState('types');

  const fraudTypes = [
    {
      id: 'payment',
      title: 'Payment & Credit Card Fraud',
      tag: 'PRIMARY VECTOR',
      severity: 'CRITICAL',
      desc: 'Unauthorized transactions made with compromised credit cards, skimmed chips, or intercepted tokens. Driven by dark-web credential dumps.',
      detection: 'PCA latent feature drift (V1-V28) + transaction amount velocity analysis.',
      impact: 'Chargebacks, interchange penalty fees, cardholder trust erosion.'
    },
    {
      id: 'identity',
      title: 'Identity Theft & Synthetic IDs',
      tag: 'SOPHISTICATED',
      severity: 'HIGH',
      desc: 'Fabrication of hybrid identities combining real SSNs with fictitious names, or complete credential takeover via social engineering and infostealers.',
      detection: 'Cross-attribute inconsistency matching and device fingerprint anomaly scoring.',
      impact: 'Extended credit line bust-outs, multi-institution default cascades.'
    },
    {
      id: 'online',
      title: 'Online & Account Takeover (ATO)',
      tag: 'AUTOMATED BOTS',
      severity: 'HIGH',
      desc: 'Automated botnets executing credential stuffing attacks against banking gateways to seize established customer accounts and drain assets.',
      detection: 'Headless browser telemetry, sudden IP geographic hopping, velocity bursts.',
      impact: 'Immediate unauthorized fund drainage, account credential compromise.'
    },
    {
      id: 'corporate',
      title: 'Corporate & Wire Fraud',
      tag: 'HIGH VALUE',
      severity: 'CRITICAL',
      desc: 'Business email compromise (BEC) and unauthorized ACH payment manipulation targeting corporate treasuries and vendor disbursements.',
      detection: 'Out-of-band payment anomaly rules, beneficiary account age verification.',
      impact: 'Multi-million dollar unrecoverable wire losses, compliance violations.'
    },
    {
      id: 'insurance',
      title: 'Insurance & Claims Fraud',
      tag: 'DECEPTIVE',
      severity: 'MEDIUM',
      desc: 'Submission of fabricated or inflated insurance loss claims supported by falsified documentation, staging incidents to extract illicit settlements.',
      detection: 'Historical claims graph analysis and statistical outlier profiling.',
      impact: 'Artificially inflated loss ratios and premium costs across insurance pools.'
    },
    {
      id: 'tax',
      title: 'Tax & Return Fraud',
      tag: 'REGULATORY',
      severity: 'HIGH',
      desc: 'Exploiting tax disbursement windows to file fraudulent returns before authentic entities file, pocketing illicit refund disbursements.',
      detection: 'Government ID verification reconciliation and historical tax pattern auditing.',
      impact: 'Treasury drain, extensive manual audit and identity reclamation backlogs.'
    }
  ];

  const triangleLegs = [
    {
      name: 'Opportunity',
      badge: 'SYSTEM WEAKNESS',
      desc: 'Flawed authentication gates, zero-day code vulnerabilities, unmonitored legacy APIs, or absent real-time fraud scoring.',
      intercept: 'Highland Fraud Shield Intercept: Real-time sub-12ms XGBoost model inspection with strict zero-day deterministic compliance rules.'
    },
    {
      name: 'Pressure',
      badge: 'MOTIVATION',
      desc: 'Personal financial distress, criminal syndicate financial quotas, or illicit greed driving actors to seek unearned capital.',
      intercept: 'Highland Fraud Shield Intercept: Instant capital lockouts, automated charge holds, and real-time merchant transaction freezing.'
    },
    {
      name: 'Rationalization',
      badge: 'COGNITIVE JUSTIFICATION',
      desc: 'Perception that corporate banking victims can absorb loss, or belief that automated fraud detection is too slow to catch them.',
      intercept: 'Highland Fraud Shield Intercept: Immutable cryptographic audit trail with immediate transaction forensic logging and automated law enforcement alerts.'
    }
  ];

  const challenges = [
    {
      title: 'Extreme Class Imbalance',
      ratio: '99.828% vs 0.172%',
      desc: 'Legitimate card swipes overwhelmingly outnumber fraudulent attacks (ULB benchmark: 492 fraud cases across 284,807 transactions). Standard ML algorithms bias heavily toward predicting normal behavior.',
      solution: 'Trained with cost-sensitive XGBoost objective (scale_pos_weight: 577.8) and SMOTE synthetic oversampling, achieving 93.8% recall on fraud patterns.'
    },
    {
      title: 'False Positive Friction',
      ratio: '< 0.8% Target',
      desc: 'Falsely declining valid cardholders creates severe customer friction, shopping cart abandonment, and brand reputation damage.',
      solution: 'Dual-threshold decisioning matrix (Approve < 0.35, Review 0.35-0.70, Decline > 0.70) routes borderline edge cases to human investigation queues without blocking valid clients.'
    },
    {
      title: 'Data Overhead & Micro-Latency',
      ratio: '< 12ms Budget',
      desc: 'Card network switches (Visa, Mastercard, Swift) enforce strict sub-50ms latency budgets. Complex deep neural networks often breach this limit.',
      solution: 'In-memory C-optimized XGBoost inference with pre-computed PCA latent transformations executes comprehensive feature scoring in just 8.2 milliseconds.'
    }
  ];

  return (
    <div className="tab-fade-in">
      {/* ══════════════════════════════════════════════════════════════════
          HERO COVER BANNER (Matching the User's Reference Slide)
          ══════════════════════════════════════════════════════════════════ */}
      <div 
        className="glass-panel" 
        style={{ 
          padding: '3rem 2.5rem', 
          marginBottom: '2.5rem', 
          position: 'relative', 
          overflow: 'hidden',
          background: 'linear-gradient(135deg, rgba(22, 5, 14, 0.95) 0%, rgba(8, 2, 6, 0.98) 100%)',
          borderColor: 'rgba(255, 0, 60, 0.35)',
          boxShadow: '0 20px 50px -10px rgba(255, 0, 60, 0.25)'
        }}
      >
        {/* Cyber Circuit Corners */}
        <div className="cyber-circuit-corner-tl" />
        <div className="cyber-circuit-corner-tr" />

        {/* Central Glowing Red Portal Ring with Electric Arcs */}
        <div style={{
          position: 'absolute',
          top: '50%',
          right: '8%',
          transform: 'translateY(-50%)',
          width: '240px',
          height: '240px',
          display: 'flex',
          alignItems: 'center',
          justifyContent: 'center',
          pointerEvents: 'none'
        }}>
          {/* Outer Crimson Portal Ring */}
          <div className="crimson-portal-ring" style={{ width: '220px', height: '220px', position: 'absolute' }} />
          
          {/* Inner Glowing Ring */}
          <div style={{
            position: 'absolute',
            width: '170px',
            height: '170px',
            borderRadius: '50%',
            border: '2px dashed rgba(255, 0, 60, 0.6)',
            animation: 'radar-sweep 12s linear infinite'
          }} />

          {/* Electric Lightning Flashes */}
          <div className="animate-lightning" style={{
            position: 'absolute',
            width: '260px',
            height: '260px',
            borderRadius: '50%',
            background: 'radial-gradient(circle, rgba(255, 0, 60, 0.25) 0%, transparent 70%)',
            pointerEvents: 'none'
          }} />

          {/* Center Hacker Shield Emblem */}
          <div style={{
            width: '74px',
            height: '74px',
            borderRadius: '50%',
            background: 'linear-gradient(135deg, #ff003c 0%, #991b1b 100%)',
            display: 'flex',
            alignItems: 'center',
            justifyContent: 'center',
            boxShadow: '0 0 35px #ff003c',
            border: '2px solid #ffffff'
          }}>
            <ShieldAlert size={38} color="#ffffff" />
          </div>
        </div>

        <div style={{ maxWidth: '780px', position: 'relative', zIndex: 2 }}>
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
            letterSpacing: '0.05em',
            marginBottom: '1rem'
          }}>
            <span className="status-dot dot-red" />
            <span>ENTERPRISE THREAT INTELLIGENCE & FRAMEWORK</span>
          </div>

          <h1 style={{
            fontSize: '3.2rem',
            fontWeight: 900,
            letterSpacing: '-0.04em',
            lineHeight: 1.1,
            marginBottom: '1rem',
            color: '#ffffff',
            textShadow: '0 0 25px rgba(255, 0, 60, 0.4)'
          }}>
            Fraud <span className="gradient-text-crimson">Detection</span>
          </h1>

          <p style={{
            fontSize: '1.05rem',
            color: 'var(--text-sub)',
            lineHeight: 1.6,
            marginBottom: '1.8rem',
            maxWidth: '680px'
          }}>
            Fraud detection is the systematic process of identifying, intercepting, and preventing illicit or deceitful financial actions before monetary dissipation occurs. Powered by real-time ML ensembles and statistical latent space anomaly discovery.
          </p>

          <div style={{ display: 'flex', gap: '1rem', flexWrap: 'wrap' }}>
            <button className="btn-primary" onClick={onNavigateToScorer}>
              <Zap size={16} /> Test Live Scorer
            </button>
            <button 
              className="btn-secondary" 
              onClick={onNavigateToDataset}
              style={{ borderColor: 'rgba(255, 0, 60, 0.35)', color: '#ff3366' }}
            >
              <FileSpreadsheet size={16} /> Batch Ingestion Studio
            </button>
          </div>
        </div>
      </div>

      {/* ══════════════════════════════════════════════════════════════════
          TOPIC SELECTOR TABS (Matching the 6 Reference Presentation Slides)
          ══════════════════════════════════════════════════════════════════ */}
      <div style={{ 
        display: 'flex', 
        gap: '0.65rem', 
        marginBottom: '2rem', 
        overflowX: 'auto', 
        paddingBottom: '0.5rem',
        borderBottom: '1px solid var(--border-subtle)'
      }}>
        {[
          { id: 'types', label: 'Types Of Fraud', icon: AlertTriangle },
          { id: 'triangle', label: 'The Fraud Triangle', icon: Layers },
          { id: 'ml', label: 'Machine Learning & AI', icon: Cpu },
          { id: 'challenges', label: 'Challenges in Fraud', icon: Activity },
          { id: 'conclusion', label: 'Architecture & Defense', icon: ShieldCheck }
        ].map((tab) => {
          const Icon = tab.icon;
          const isActive = activeTopic === tab.id;
          return (
            <button
              key={tab.id}
              onClick={() => setActiveTopic(tab.id)}
              style={{
                display: 'inline-flex',
                alignItems: 'center',
                gap: '0.55rem',
                padding: '0.65rem 1.15rem',
                borderRadius: '12px',
                border: '1px solid',
                borderColor: isActive ? '#ff003c' : 'rgba(255, 255, 255, 0.08)',
                background: isActive ? 'linear-gradient(135deg, rgba(255, 0, 60, 0.22), rgba(153, 27, 27, 0.15))' : 'rgba(255, 255, 255, 0.03)',
                color: isActive ? '#ffffff' : 'var(--text-sub)',
                fontWeight: 700,
                fontSize: '0.88rem',
                cursor: 'pointer',
                transition: 'all 0.22s ease',
                whiteSpace: 'nowrap',
                boxShadow: isActive ? '0 0 15px rgba(255, 0, 60, 0.3)' : 'none'
              }}
            >
              <Icon size={16} color={isActive ? '#ff003c' : 'currentColor'} />
              <span>{tab.label}</span>
            </button>
          );
        })}
      </div>

      {/* ══════════════════════════════════════════════════════════════════
          SLIDE 1: TYPES OF FRAUD
          ══════════════════════════════════════════════════════════════════ */}
      {activeTopic === 'types' && (
        <div>
          <div style={{ marginBottom: '1.5rem' }}>
            <h2 style={{ fontSize: '1.4rem', fontWeight: 800, color: '#fff' }}>
              Taxonomy of Modern Financial Fraud
            </h2>
            <p style={{ fontSize: '0.875rem', color: 'var(--text-sub)', marginTop: '0.2rem' }}>
              The six primary vectors encountered across modern enterprise banking networks and digital payment rails.
            </p>
          </div>

          <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(340px, 1fr))', gap: '1.35rem' }}>
            {fraudTypes.map((ft) => (
              <div 
                key={ft.id} 
                className="glass-panel float-hover shimmer-card" 
                style={{ 
                  padding: '1.6rem',
                  borderTop: '2px solid #ff003c',
                  background: 'linear-gradient(145deg, rgba(20, 6, 14, 0.8) 0%, rgba(10, 3, 8, 0.95) 100%)'
                }}
              >
                <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: '0.85rem' }}>
                  <span style={{
                    fontSize: '0.68rem',
                    fontWeight: 800,
                    padding: '0.2rem 0.55rem',
                    borderRadius: '6px',
                    background: 'rgba(255, 0, 60, 0.15)',
                    color: '#ff3366',
                    border: '1px solid rgba(255, 0, 60, 0.3)',
                    letterSpacing: '0.04em'
                  }}>
                    {ft.tag}
                  </span>
                  <span style={{ fontSize: '0.72rem', fontWeight: 700, color: ft.severity === 'CRITICAL' ? '#ff3366' : '#fbbf24' }}>
                    {ft.severity} THREAT
                  </span>
                </div>

                <h3 style={{ fontSize: '1.15rem', fontWeight: 800, color: '#fff', marginBottom: '0.6rem' }}>
                  {ft.title}
                </h3>
                <p style={{ fontSize: '0.85rem', color: 'var(--text-sub)', lineHeight: 1.5, marginBottom: '1rem' }}>
                  {ft.desc}
                </p>

                <div style={{ background: 'rgba(0, 0, 0, 0.4)', padding: '0.85rem', borderRadius: '10px', border: '1px solid rgba(255, 0, 60, 0.12)', fontSize: '0.78rem' }}>
                  <div style={{ color: '#ff3366', fontWeight: 700, marginBottom: '0.25rem' }}>AI Countermeasure:</div>
                  <div style={{ color: 'var(--text-main)', lineHeight: 1.4 }}>{ft.detection}</div>
                </div>
              </div>
            ))}
          </div>
        </div>
      )}

      {/* ══════════════════════════════════════════════════════════════════
          SLIDE 2: THE FRAUD TRIANGLE
          ══════════════════════════════════════════════════════════════════ */}
      {activeTopic === 'triangle' && (
        <div>
          <div style={{ marginBottom: '1.5rem' }}>
            <h2 style={{ fontSize: '1.4rem', fontWeight: 800, color: '#fff' }}>
              The Fraud Triangle (Cressey's Framework)
            </h2>
            <p style={{ fontSize: '0.875rem', color: 'var(--text-sub)', marginTop: '0.2rem' }}>
              Understanding the behavioral drivers of illicit behavior and how automated AI systems systematically neutralize them.
            </p>
          </div>

          <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(320px, 1fr))', gap: '1.5rem' }}>
            {triangleLegs.map((leg, idx) => (
              <div 
                key={idx} 
                className="glass-panel float-hover animated-border" 
                style={{ padding: '1.8rem', background: 'rgba(16, 5, 12, 0.85)' }}
              >
                <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', marginBottom: '1rem' }}>
                  <span style={{ fontSize: '1.5rem', fontWeight: 900, color: '#ff003c' }}>0{idx + 1}</span>
                  <span style={{ 
                    fontSize: '0.68rem', 
                    fontWeight: 800, 
                    padding: '0.2rem 0.55rem', 
                    borderRadius: '6px', 
                    background: 'rgba(255, 0, 60, 0.15)', 
                    color: '#ff3366',
                    border: '1px solid rgba(255, 0, 60, 0.3)'
                  }}>
                    {leg.badge}
                  </span>
                </div>

                <h3 style={{ fontSize: '1.25rem', fontWeight: 800, color: '#fff', marginBottom: '0.65rem' }}>
                  {leg.name}
                </h3>
                <p style={{ fontSize: '0.88rem', color: 'var(--text-sub)', lineHeight: 1.55, marginBottom: '1.2rem' }}>
                  {leg.desc}
                </p>

                <div style={{ padding: '0.9rem', borderRadius: '10px', background: 'rgba(255, 0, 60, 0.08)', border: '1px solid rgba(255, 0, 60, 0.25)', fontSize: '0.8rem' }}>
                  <div style={{ color: '#ff3366', fontWeight: 800, marginBottom: '0.2rem' }}>AI Neutralization:</div>
                  <div style={{ color: '#fff', lineHeight: 1.45 }}>{leg.intercept}</div>
                </div>
              </div>
            ))}
          </div>
        </div>
      )}

      {/* ══════════════════════════════════════════════════════════════════
          SLIDE 3: MACHINE LEARNING & AI IN FRAUD DETECTION
          ══════════════════════════════════════════════════════════════════ */}
      {activeTopic === 'ml' && (
        <div>
          <div style={{ marginBottom: '1.5rem' }}>
            <h2 style={{ fontSize: '1.4rem', fontWeight: 800, color: '#fff' }}>
              Machine Learning & AI Engine Architecture
            </h2>
            <p style={{ fontSize: '0.875rem', color: 'var(--text-sub)', marginTop: '0.2rem' }}>
              Highland Fraud Shield blends gradient tree ensembles with unsupervised PCA latent discovery to catch sophisticated attack rings.
            </p>
          </div>

          <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(320px, 1fr))', gap: '1.5rem' }}>
            <div className="glass-panel" style={{ padding: '1.8rem', background: 'rgba(16, 5, 12, 0.85)' }}>
              <div style={{ width: 44, height: 44, borderRadius: 12, background: 'rgba(255, 0, 60, 0.15)', display: 'flex', alignItems: 'center', justifyContent: 'center', marginBottom: '1rem', border: '1px solid rgba(255, 0, 60, 0.3)' }}>
                <Cpu size={22} color="#ff003c" />
              </div>
              <h3 style={{ fontSize: '1.15rem', fontWeight: 800, color: '#fff', marginBottom: '0.5rem' }}>
                XGBoost Gradient Boosting
              </h3>
              <p style={{ fontSize: '0.85rem', color: 'var(--text-sub)', lineHeight: 1.5 }}>
                Trained over 284,807 European cardholder transactions with custom loss penalty matrices. Generates decision trees capable of spotting multi-variable cross-correlations impossible for rule-based systems.
              </p>
            </div>

            <div className="glass-panel" style={{ padding: '1.8rem', background: 'rgba(16, 5, 12, 0.85)' }}>
              <div style={{ width: 44, height: 44, borderRadius: 12, background: 'rgba(255, 0, 60, 0.15)', display: 'flex', alignItems: 'center', justifyContent: 'center', marginBottom: '1rem', border: '1px solid rgba(255, 0, 60, 0.3)' }}>
                <Database size={22} color="#ff003c" />
              </div>
              <h3 style={{ fontSize: '1.15rem', fontWeight: 800, color: '#fff', marginBottom: '0.5rem' }}>
                PCA Latent Anomaly Manifold
              </h3>
              <p style={{ fontSize: '0.85rem', color: 'var(--text-sub)', lineHeight: 1.5 }}>
                28 orthogonal principal components (V1 through V28) preserve full cardholder behavioral privacy while projecting transactions into an unsupervised anomaly space to instantly detect zero-day evasion techniques.
              </p>
            </div>

            <div className="glass-panel" style={{ padding: '1.8rem', background: 'rgba(16, 5, 12, 0.85)' }}>
              <div style={{ width: 44, height: 44, borderRadius: 12, background: 'rgba(255, 0, 60, 0.15)', display: 'flex', alignItems: 'center', justifyContent: 'center', marginBottom: '1rem', border: '1px solid rgba(255, 0, 60, 0.3)' }}>
                <Zap size={22} color="#ff003c" />
              </div>
              <h3 style={{ fontSize: '1.15rem', fontWeight: 800, color: '#fff', marginBottom: '0.5rem' }}>
                Sub-12ms Micro-Scoring
              </h3>
              <p style={{ fontSize: '0.85rem', color: 'var(--text-sub)', lineHeight: 1.5 }}>
                Card authorization streams cannot tolerate network delays. Highland Fraud Shield's optimized inference runtime processes scores in an average of 8.2 milliseconds, well inside Visa and Mastercard latency SLA limits.
              </p>
            </div>
          </div>
        </div>
      )}

      {/* ══════════════════════════════════════════════════════════════════
          SLIDE 4: CHALLENGES IN FRAUD DETECTION
          ══════════════════════════════════════════════════════════════════ */}
      {activeTopic === 'challenges' && (
        <div>
          <div style={{ marginBottom: '1.5rem' }}>
            <h2 style={{ fontSize: '1.4rem', fontWeight: 800, color: '#fff' }}>
              Core Technical Challenges Solved
            </h2>
            <p style={{ fontSize: '0.875rem', color: 'var(--text-sub)', marginTop: '0.2rem' }}>
              The engineering hurdles unique to production anti-fraud environments and how our architecture addresses them.
            </p>
          </div>

          <div style={{ display: 'flex', flexDirection: 'column', gap: '1.25rem' }}>
            {challenges.map((ch, idx) => (
              <div 
                key={idx} 
                className="glass-panel" 
                style={{ 
                  padding: '1.75rem', 
                  borderLeft: '4px solid #ff003c',
                  background: 'rgba(16, 5, 12, 0.85)'
                }}
              >
                <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: '0.75rem', flexWrap: 'wrap', gap: '0.5rem' }}>
                  <h3 style={{ fontSize: '1.2rem', fontWeight: 800, color: '#fff' }}>
                    {ch.title}
                  </h3>
                  <span style={{ 
                    fontFamily: 'monospace', 
                    fontWeight: 800, 
                    color: '#ff3366', 
                    background: 'rgba(255, 0, 60, 0.12)', 
                    padding: '0.25rem 0.65rem', 
                    borderRadius: '6px',
                    border: '1px solid rgba(255, 0, 60, 0.25)'
                  }}>
                    {ch.ratio}
                  </span>
                </div>

                <p style={{ fontSize: '0.88rem', color: 'var(--text-sub)', lineHeight: 1.55, marginBottom: '1rem' }}>
                  {ch.desc}
                </p>

                <div style={{ padding: '0.9rem', borderRadius: '10px', background: 'rgba(255, 0, 60, 0.08)', border: '1px solid rgba(255, 0, 60, 0.2)', fontSize: '0.82rem' }}>
                  <span style={{ color: '#ff3366', fontWeight: 800 }}>Engineering Solution: </span>
                  <span style={{ color: '#fff' }}>{ch.solution}</span>
                </div>
              </div>
            ))}
          </div>
        </div>
      )}

      {/* ══════════════════════════════════════════════════════════════════
          SLIDE 5: CONCLUSION & DEFENSE ARCHITECTURE
          ══════════════════════════════════════════════════════════════════ */}
      {activeTopic === 'conclusion' && (
        <div className="glass-panel" style={{ padding: '2.5rem', background: 'rgba(18, 6, 14, 0.9)' }}>
          <h2 style={{ fontSize: '1.6rem', fontWeight: 900, color: '#fff', marginBottom: '0.75rem' }}>
            Highland Fraud Shield Unified Defense Architecture
          </h2>
          <p style={{ fontSize: '0.925rem', color: 'var(--text-sub)', lineHeight: 1.6, maxWidth: '850px', marginBottom: '2rem' }}>
            Effective fraud prevention requires a multi-layered security mesh: deterministic business compliance rules for instant zero-day policy enforcement, paired with adaptive machine learning models that evolve alongside adversarial tactics.
          </p>

          <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(260px, 1fr))', gap: '1.25rem', marginBottom: '2rem' }}>
            <div style={{ padding: '1.25rem', borderRadius: '14px', background: 'rgba(255, 255, 255, 0.03)', border: '1px solid var(--border-subtle)' }}>
              <div style={{ color: '#ff3366', fontWeight: 800, fontSize: '0.8rem', marginBottom: '0.35rem' }}>LAYER 1</div>
              <div style={{ fontWeight: 800, color: '#fff', fontSize: '1rem', marginBottom: '0.35rem' }}>Ingestion & Normalization</div>
              <div style={{ fontSize: '0.8rem', color: 'var(--text-sub)' }}>Real-time streaming REST & batch CSV ingestion with automated column alignment.</div>
            </div>

            <div style={{ padding: '1.25rem', borderRadius: '14px', background: 'rgba(255, 255, 255, 0.03)', border: '1px solid var(--border-subtle)' }}>
              <div style={{ color: '#ff3366', fontWeight: 800, fontSize: '0.8rem', marginBottom: '0.35rem' }}>LAYER 2</div>
              <div style={{ fontWeight: 800, color: '#fff', fontSize: '1rem', marginBottom: '0.35rem' }}>Deterministic Rules Engine</div>
              <div style={{ fontSize: '0.8rem', color: 'var(--text-sub)' }}>High-value caps, velocity rate-limits, and sanctions lists applied in microseconds.</div>
            </div>

            <div style={{ padding: '1.25rem', borderRadius: '14px', background: 'rgba(255, 255, 255, 0.03)', border: '1px solid var(--border-subtle)' }}>
              <div style={{ color: '#ff3366', fontWeight: 800, fontSize: '0.8rem', marginBottom: '0.35rem' }}>LAYER 3</div>
              <div style={{ fontWeight: 800, color: '#fff', fontSize: '1rem', marginBottom: '0.35rem' }}>XGBoost Ensemble Scoring</div>
              <div style={{ fontSize: '0.8rem', color: 'var(--text-sub)' }}>Continuous probability estimation with calibrated threshold classification.</div>
            </div>

            <div style={{ padding: '1.25rem', borderRadius: '14px', background: 'rgba(255, 255, 255, 0.03)', border: '1px solid var(--border-subtle)' }}>
              <div style={{ color: '#ff3366', fontWeight: 800, fontSize: '0.8rem', marginBottom: '0.35rem' }}>LAYER 4</div>
              <div style={{ fontWeight: 800, color: '#fff', fontSize: '1rem', marginBottom: '0.35rem' }}>Analyst Triage & Feedback</div>
              <div style={{ fontSize: '0.8rem', color: 'var(--text-sub)' }}>Investigation queue with single-click dataset retraining for continuous learning.</div>
            </div>
          </div>

          <div style={{ display: 'flex', gap: '1rem' }}>
            <button className="btn-primary" onClick={onNavigateToDataset}>
              <FileSpreadsheet size={16} /> Open Dataset Studio
            </button>
            <button className="btn-secondary" onClick={onNavigateToScorer}>
              <Zap size={16} /> Real-Time Scorer
            </button>
          </div>
        </div>
      )}
    </div>
  );
}
