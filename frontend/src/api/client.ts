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

const VISITOR_ID_KEY = "testpilot_visitor_id";
const ACCESS_TOKEN_KEY = "testpilot_access_token";

export function getOrCreateVisitorId(): string {
  try {
    const existing = window.localStorage.getItem(VISITOR_ID_KEY);
    if (existing && existing.trim()) {
      return existing.trim();
    }
    const generated =
      typeof crypto !== "undefined" && typeof crypto.randomUUID === "function"
        ? crypto.randomUUID()
        : `visitor-${Date.now()}-${Math.random().toString(36).slice(2, 10)}`;
    window.localStorage.setItem(VISITOR_ID_KEY, generated);
    return generated;
  } catch {
    return "visitor-anonymous";
  }
}

export function getStoredAccessToken(): string | null {
  try {
    const raw = window.localStorage.getItem(ACCESS_TOKEN_KEY);
    return raw && raw.trim() ? raw.trim() : null;
  } catch {
    return null;
  }
}

export function setStoredAccessToken(token: string): void {
  try {
    const trimmed = token.trim();
    if (trimmed) {
      window.localStorage.setItem(ACCESS_TOKEN_KEY, trimmed);
    } else {
      window.localStorage.removeItem(ACCESS_TOKEN_KEY);
    }
  } catch {
    // ignore storage errors
  }
}

export function clearStoredAccessToken(): void {
  try {
    window.localStorage.removeItem(ACCESS_TOKEN_KEY);
  } catch {
    // ignore storage errors
  }
}

async function requestJson<T>(path: string, init?: RequestInit): Promise<T> {
  const token = getStoredAccessToken();
  const authHeaders: Record<string, string> = {
    "X-Visitor-Id": getOrCreateVisitorId(),
  };
  if (token) {
    authHeaders["Authorization"] = `Bearer ${token}`;
  }
  const resp = await fetch(`${API_BASE}${path}`, {
    ...init,
    headers: {
      "Content-Type": "application/json",
      ...authHeaders,
      ...(init?.headers ?? {}),
    },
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
  getStreamUrl: (runId: string, afterSequence = 0) => {
    const params = new URLSearchParams({
      after_sequence: String(afterSequence),
      visitor_id: getOrCreateVisitorId(),
    });
    const token = getStoredAccessToken();
    if (token) {
      params.set("token", token);
    }
    return `${API_BASE}/runs/${runId}/stream?${params.toString()}`;
  },
  getScreenshotUrl: (runId: string, filename: string) => {
    const params = new URLSearchParams({
      visitor_id: getOrCreateVisitorId(),
    });
    const token = getStoredAccessToken();
    if (token) {
      params.set("token", token);
    }
    return `${API_BASE}/runs/${runId}/screenshots/${encodeURIComponent(filename)}?${params.toString()}`;
  },
};
