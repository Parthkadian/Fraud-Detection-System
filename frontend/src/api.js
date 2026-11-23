// API client for Fraud Detection Platform
const API_BASE = '/api';

export async function fetchHealth() {
  try {
    const res = await fetch(`${API_BASE}/health`, { signal: AbortSignal.timeout(4000) });
    if (!res.ok) throw new Error(`HTTP ${res.status}`);
    return await res.json();
  } catch (err) {
    console.warn('Health check failed:', err);
    return { status: 'down', model_loaded: false, error: err.message };
  }
}

export async function fetchDashboardSummary() {
  try {
    const res = await fetch(`${API_BASE}/dashboard/summary`, { signal: AbortSignal.timeout(5000) });
    if (!res.ok) throw new Error(`HTTP ${res.status}`);
    return await res.json();
  } catch (err) {
    console.warn('Summary fetch failed:', err);
    return null;
  }
}

export async function predictTransaction(payload) {
  const res = await fetch(`${API_BASE}/predict`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(payload),
  });
  if (!res.ok) {
    const errData = await res.json().catch(() => ({}));
    throw new Error(errData.detail || `Prediction failed with status ${res.status}`);
  }
  return await res.json();
}

export async function fetchReviewQueue(limit = 50) {
  try {
    const res = await fetch(`${API_BASE}/review/queue?limit=${limit}`);
    if (!res.ok) throw new Error(`HTTP ${res.status}`);
    return await res.json();
  } catch (err) {
    console.warn('Queue fetch failed:', err);
    return { queue: [], total: 0 };
  }
}

export async function submitDecision(caseId, payload) {
  const res = await fetch(`${API_BASE}/review/${caseId}/decision`, {
    method: 'PATCH',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(payload),
  });
  if (!res.ok) {
    const errData = await res.json().catch(() => ({}));
    const detailMsg = typeof errData.detail === 'object' 
      ? (errData.detail.details || errData.detail.error) 
      : errData.detail;
    throw new Error(detailMsg || `Failed to submit decision: ${res.status}`);
  }
  return await res.json();
}

export async function fetchRules() {
  try {
    const res = await fetch(`${API_BASE}/rules`);
    if (!res.ok) throw new Error(`HTTP ${res.status}`);
    return await res.json();
  } catch (err) {
    console.warn('Rules fetch failed:', err);
    return { rules: [], total: 0 };
  }
}

export async function fetchModelVersion() {
  try {
    const res = await fetch(`${API_BASE}/model/version`);
    if (!res.ok) throw new Error(`HTTP ${res.status}`);
    return await res.json();
  } catch (err) {
    return { model_version: '2.0.0', algorithm: 'XGBoost / Random Forest' };
  }
}

export async function fetchRecentAlerts(limit = 10) {
  try {
    const res = await fetch(`${API_BASE}/alerts/recent?limit=${limit}`);
    if (!res.ok) throw new Error(`HTTP ${res.status}`);
    return await res.json();
  } catch (err) {
    return [];
  }
}

// ── Dataset Operations ─────────────────────────────────────────────────────

export async function scoreDataset(file) {
  const formData = new FormData();
  formData.append('file', file);

  const res = await fetch(`${API_BASE}/dataset/score`, {
    method: 'POST',
    body: formData,
  });

  if (!res.ok) {
    const errData = await res.json().catch(() => ({}));
    throw new Error(errData.detail || `Dataset scoring failed with status ${res.status}`);
  }
  return await res.json();
}

export async function scoreSampleDataset() {
  const res = await fetch(`${API_BASE}/dataset/sample`, {
    method: 'POST',
  });
  if (!res.ok) {
    const errData = await res.json().catch(() => ({}));
    throw new Error(errData.detail || `Sample scoring failed with status ${res.status}`);
  }
  return await res.json();
}

export function getDownloadUrl(fileId) {
  return `${API_BASE}/dataset/download/${fileId}`;
}

export async function trainOnDataset(file) {
  const formData = new FormData();
  formData.append('file', file);

  const res = await fetch(`${API_BASE}/dataset/train`, {
    method: 'POST',
    body: formData,
  });

  if (!res.ok) {
    const errData = await res.json().catch(() => ({}));
    throw new Error(errData.detail || `Training failed with status ${res.status}`);
  }
  return await res.json();
}
