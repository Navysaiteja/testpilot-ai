import type {
  AgentEvent,
  AgentRunState,
  DashboardSummary,
  EvaluationSuiteResult,
  QAReport,
  RunMetrics,
  StartRunPayload,
} from "../types/api";

export const API_BASE =
  (import.meta.env.VITE_API_BASE_URL as string | undefined) ??
  (import.meta.env.DEV ? "/api" : "");

export class ApiError extends Error {
  status: number;

  constructor(status: number, message: string) {
    super(message);
    this.status = status;
  }
}

async function requestJson<T>(path: string, init?: RequestInit): Promise<T> {
  const resp = await fetch(`${API_BASE}${path}`, {
    headers: {
      "Content-Type": "application/json",
      ...(init?.headers ?? {}),
    },
    ...init,
  });
  if (!resp.ok) {
    let detail = `HTTP ${resp.status}`;
    try {
      const body = (await resp.json()) as { detail?: string };
      if (body.detail) detail = body.detail;
    } catch {
      // ignore non-JSON error bodies
    }
    throw new ApiError(resp.status, detail);
  }
  return (await resp.json()) as T;
}

export const apiClient = {
  getHealth: () => requestJson<{ status: string; version: string }>("/health"),
  getDashboard: () => requestJson<DashboardSummary>("/dashboard"),
  listRuns: () => requestJson<AgentRunState[]>("/runs"),
  getRun: (runId: string) => requestJson<AgentRunState>(`/runs/${runId}`),
  getTraces: (runId: string, afterSeq = 0) =>
    requestJson<AgentEvent[]>(`/runs/${runId}/traces?after_sequence=${afterSeq}`),
  getMetrics: (runId: string) => requestJson<RunMetrics>(`/runs/${runId}/metrics`),
  getReport: (runId: string) => requestJson<QAReport>(`/runs/${runId}/report`),
  getEvaluation: () => requestJson<EvaluationSuiteResult>("/evaluation"),
  startRun: (payload: StartRunPayload) =>
    requestJson<{ run_id: string; status: string }>("/runs", {
      method: "POST",
      body: JSON.stringify(payload),
    }),
  cancelRun: (runId: string) =>
    requestJson<{ run_id: string; cancel_requested: boolean }>(
      `/runs/${runId}/cancel`,
      { method: "POST" }
    ),
  getStreamUrl: (runId: string, afterSequence = 0) =>
    `${API_BASE}/runs/${runId}/stream?after_sequence=${afterSequence}`,
  getScreenshotUrl: (runId: string, filename: string) =>
    `${API_BASE}/runs/${runId}/screenshots/${encodeURIComponent(filename)}`,
};
