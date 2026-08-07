/**
 * frontend/src/api/index.js — Centralized API Client Module for AdaptWeld
 * Source of Truth REST Client connecting to backend/main.py (Port 8000).
 */

const API_BASE = window.ENV_API_BASE || "http://127.0.0.1:8000";

/**
 * Health check endpoint.
 */
export async function getHealth() {
  const res = await fetch(`${API_BASE}/health`);
  if (!res.ok) throw new Error(`Health Check Error: ${res.statusText}`);
  return await res.json();
}

/**
 * Quality Prediction & Safety Gating endpoint.
 */
export async function predictWeld(weldInput) {
  const res = await fetch(`${API_BASE}/predict`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(weldInput)
  });
  if (!res.ok) throw new Error(`Predict API Error: ${res.statusText}`);
  return await res.json();
}

/**
 * WPS Parameter & Energy Optimization endpoint.
 */
export async function recommendSetpoints(recommendInput) {
  const res = await fetch(`${API_BASE}/recommend`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(recommendInput)
  });
  if (!res.ok) throw new Error(`Recommend API Error: ${res.statusText}`);
  return await res.json();
}

/**
 * SHAP Feature Attribution Explainability endpoint.
 */
export async function explainPrediction(weldInput) {
  const res = await fetch(`${API_BASE}/explain`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(weldInput)
  });
  if (!res.ok) throw new Error(`Explain API Error: ${res.statusText}`);
  return await res.json();
}

/**
 * Batch Weld QA Evaluation endpoint.
 */
export async function processBatch(batchItems) {
  const res = await fetch(`${API_BASE}/batch`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(batchItems)
  });
  if (!res.ok) throw new Error(`Batch API Error: ${res.statusText}`);
  return await res.json();
}

/**
 * Production Analytics & Model Audit endpoint.
 */
export async function getAnalytics() {
  const res = await fetch(`${API_BASE}/analytics`);
  if (!res.ok) throw new Error(`Analytics API Error: ${res.statusText}`);
  return await res.json();
}

/**
 * Grounded RAG AI Assistant endpoint.
 */
export async function sendChatMessage(userQuery, weldContext) {
  const res = await fetch(`${API_BASE}/chat`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ user_query: userQuery, weld_context: weldContext })
  });
  if (!res.ok) throw new Error(`Chat API Error: ${res.statusText}`);
  return await res.json();
}
