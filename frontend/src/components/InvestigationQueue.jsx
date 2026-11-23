import React, { useEffect, useState } from 'react';
import { 
  FileSearch, 
  CheckCircle, 
  XCircle, 
  AlertCircle, 
  RefreshCw, 
  MessageSquare,
  Filter,
  ShieldAlert
} from 'lucide-react';
import confetti from 'canvas-confetti';
import { fetchReviewQueue, submitDecision } from '../api';

export default function InvestigationQueue() {
  const [queue, setQueue] = useState([]);
  const [loading, setLoading] = useState(true);
  const [filter, setFilter] = useState('ALL');
  const [selectedCase, setSelectedCase] = useState(null);
  const [analystNote, setAnalystNote] = useState('');
  const [actionSuccess, setActionSuccess] = useState(null);
  const [submitting, setSubmitting] = useState(false);

  const loadQueue = async () => {
    setLoading(true);
    const data = await fetchReviewQueue(50);
    if (data && data.queue) {
      setQueue(data.queue);
    }
    setLoading(false);
  };

  useEffect(() => {
    loadQueue();
  }, []);

  const handleDecision = async (caseId, decision) => {
    setSubmitting(true);
    try {
      const canonicalDecision = decision === 'APPROVE' ? 'APPROVED' : decision === 'CONFIRM_FRAUD' ? 'CONFIRMED_FRAUD' : decision;
      await submitDecision(caseId, {
        decision: canonicalDecision,
        notes: analystNote || `Analyst evaluated and marked as ${canonicalDecision}`,
        analyst_id: 'analyst_current'
      });
      setActionSuccess(`Case ${caseId} updated with decision: ${canonicalDecision}`);
      if (canonicalDecision === 'APPROVED') {
        confetti({
          particleCount: 50,
          spread: 60,
          origin: { y: 0.6 }
        });
      }
      setAnalystNote('');
      setSelectedCase(null);
      await loadQueue();
    } catch (err) {
      alert(`Error submitting decision: ${err.message}`);
    } finally {
      setSubmitting(false);
      setTimeout(() => setActionSuccess(null), 4000);
    }
  };

  const filteredQueue = queue.filter(item => {
    if (filter === 'ALL') return true;
    if (filter === 'PENDING') return item.status === 'PENDING' || !item.status;
    if (filter === 'HIGH') return item.risk_level === 'HIGH';
    if (filter === 'MEDIUM') return item.risk_level === 'MEDIUM';
    return true;
  });

  return (
    <div>
      <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: '1.5rem', flexWrap: 'wrap', gap: '1rem' }}>
        <div>
          <h2 style={{ fontSize: '1.5rem', fontWeight: 800, marginBottom: '0.25rem' }}>
            Human-in-the-Loop Investigation Queue
          </h2>
          <p style={{ color: 'var(--text-secondary)', fontSize: '0.9rem' }}>
            Review borderline and high-risk flagged transactions requiring analyst intervention.
          </p>
        </div>

        <div style={{ display: 'flex', gap: '0.75rem', alignItems: 'center' }}>
          <div style={{ display: 'flex', background: 'rgba(15, 23, 42, 0.6)', padding: '0.25rem', borderRadius: '10px', border: '1px solid var(--border-card)' }}>
            {['ALL', 'PENDING', 'HIGH', 'MEDIUM'].map(f => (
              <button
                key={f}
                onClick={() => setFilter(f)}
                style={{
                  background: filter === f ? 'rgba(255,255,255,0.1)' : 'transparent',
                  border: 'none',
                  color: filter === f ? '#fff' : 'var(--text-muted)',
                  padding: '0.35rem 0.75rem',
                  borderRadius: '6px',
                  fontSize: '0.75rem',
                  fontWeight: 700,
                  cursor: 'pointer'
                }}
              >
                {f}
              </button>
            ))}
          </div>

          <button className="btn-secondary" onClick={loadQueue}>
            <RefreshCw size={14} className={loading ? 'animate-spin' : ''} /> Refresh
          </button>
        </div>
      </div>

      {actionSuccess && (
        <div style={{ padding: '0.85rem 1.25rem', borderRadius: '10px', background: 'rgba(16, 185, 129, 0.15)', border: '1px solid rgba(16, 185, 129, 0.3)', color: '#34d399', fontSize: '0.85rem', marginBottom: '1.25rem', display: 'flex', alignItems: 'center', gap: '0.5rem' }}>
          <CheckCircle size={16} /> {actionSuccess}
        </div>
      )}

      {/* Main Review Table */}
      <div className="glass-panel" style={{ overflow: 'hidden' }}>
        {filteredQueue.length > 0 ? (
          <div style={{ overflowX: 'auto' }}>
            <table className="data-table">
              <thead>
                <tr>
                  <th>Case ID</th>
                  <th>Amount</th>
                  <th>Risk Score</th>
                  <th>Status</th>
                  <th>Flagged Reason</th>
                  <th>Time</th>
                  <th style={{ textAlign: 'right' }}>Actions</th>
                </tr>
              </thead>
              <tbody>
                {filteredQueue.map((item, idx) => {
                  const caseId = item.id || item.case_id || `CASE-${idx + 1}`;
                  return (
                    <tr key={caseId}>
                      <td className="mono" style={{ fontWeight: 700, color: '#38bdf8' }}>
                        {caseId}
                      </td>
                      <td className="mono" style={{ fontWeight: 700, color: '#fff' }}>
                        ${typeof item.amount === 'number' ? item.amount.toFixed(2) : (item.amount || '—')}
                      </td>
                      <td>
                        <span className={item.risk_level === 'HIGH' ? 'badge-high' : item.risk_level === 'MEDIUM' ? 'badge-medium' : 'badge-low'}>
                          {item.fraud_probability ? `${(item.fraud_probability * 100).toFixed(0)}%` : item.risk_level || 'REVIEW'}
                        </span>
                      </td>
                      <td>
                        <span style={{ fontSize: '0.8rem', fontWeight: 600, color: item.status === 'APPROVED' ? '#34d399' : item.status === 'CONFIRMED_FRAUD' ? '#fb7185' : '#fbbf24' }}>
                          {item.status || 'PENDING'}
                        </span>
                      </td>
                      <td style={{ maxWidth: '280px', overflow: 'hidden', textOverflow: 'ellipsis', whiteSpace: 'nowrap' }}>
                        {item.reason || item.rule_triggered || 'Score exceeded threshold'}
                      </td>
                      <td style={{ fontSize: '0.8rem', color: 'var(--text-muted)' }}>
                        {item.created_at ? new Date(item.created_at).toLocaleTimeString() : 'Recently'}
                      </td>
                      <td style={{ textAlign: 'right' }}>
                        <div style={{ display: 'inline-flex', gap: '0.4rem' }}>
                          <button
                            className="btn-secondary"
                            style={{ padding: '0.35rem 0.65rem', fontSize: '0.75rem', borderColor: 'rgba(16, 185, 129, 0.4)' }}
                            onClick={() => handleDecision(caseId, 'APPROVE')}
                            disabled={submitting}
                            title="Approve transaction as legitimate"
                          >
                            <CheckCircle size={13} color="#34d399" /> Approve
                          </button>
                          <button
                            className="btn-danger"
                            style={{ padding: '0.35rem 0.65rem' }}
                            onClick={() => handleDecision(caseId, 'CONFIRM_FRAUD')}
                            disabled={submitting}
                            title="Confirm as fraud and block card"
                          >
                            <XCircle size={13} /> Confirm Fraud
                          </button>
                        </div>
                      </td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
        ) : (
          <div style={{ textAlign: 'center', padding: '3.5rem 1rem', color: 'var(--text-muted)' }}>
            <FileSearch size={40} color="#38bdf8" style={{ margin: '0 auto 0.75rem auto', opacity: 0.6 }} />
            <div style={{ fontWeight: 600, color: 'var(--text-secondary)' }}>Review Queue Clear</div>
            <div style={{ fontSize: '0.8rem', marginTop: '0.25rem' }}>No transactions are currently awaiting manual human investigation.</div>
          </div>
        )}
      </div>
    </div>
  );
}
