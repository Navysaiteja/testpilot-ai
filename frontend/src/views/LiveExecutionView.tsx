import { useCallback, useEffect, useState } from "react";
import {
  Activity,
  AlertTriangle,
  CheckCircle2,
  Cpu,
  FileText,
  Play,
  RefreshCw,
  ShieldAlert,
  Square,
  Wrench,
  XCircle,
} from "lucide-react";
import { apiClient } from "../api/client";
import {
  Card,
  EmptyState,
  ErrorBanner,
  StatusBadge,
} from "../components/ui";
import { useRunStream } from "../hooks/useRunStream";
import type { AgentEvent, AgentEventType, AgentRunState } from "../types/api";

function EventIcon({ type }: { type: AgentEventType }) {
  switch (type) {
    case "run_started":
      return <Play className="h-3.5 w-3.5 text-indigo-600" />;
    case "llm_requested":
    case "llm_responded":
      return <Cpu className="h-3.5 w-3.5 text-zinc-600" />;
    case "llm_retried":
      return <RefreshCw className="h-3.5 w-3.5 text-amber-600" />;
    case "tool_call_started":
    case "tool_call_completed":
      return <Wrench className="h-3.5 w-3.5 text-indigo-600" />;
    case "validation_failed":
      return <AlertTriangle className="h-3.5 w-3.5 text-amber-600" />;
    case "guardrail_triggered":
      return <ShieldAlert className="h-3.5 w-3.5 text-rose-600" />;
    case "run_finished":
      return <CheckCircle2 className="h-3.5 w-3.5 text-emerald-600" />;
    case "run_failed":
    case "run_cancelled":
      return <XCircle className="h-3.5 w-3.5 text-rose-600" />;
    default:
      return <Activity className="h-3.5 w-3.5 text-zinc-400" />;
  }
}

export function LiveExecutionView({
  runId,
  onOpenReport,
  onOpenDiagnostics,
}: {
  runId: string | null;
  onOpenReport: (runId: string) => void;
  onOpenDiagnostics: (runId: string) => void;
}) {
  const { events, connectionState } = useRunStream(runId);
  const [runState, setRunState] = useState<AgentRunState | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [cancelling, setCancelling] = useState(false);

  const fetchRunState = useCallback(async () => {
    if (!runId) return;
    try {
      setRunState(await apiClient.getRun(runId));
      setError(null);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to load run status.");
    }
  }, [runId]);

  useEffect(() => {
    void fetchRunState();
  }, [fetchRunState, events.length]);

  if (!runId) {
    return (
      <EmptyState
        title="No active run selected"
        description="Start a new QA test or select a previous run from Run History to inspect its execution timeline."
      />
    );
  }

  const isActive =
    runState?.status === "pending" || runState?.status === "running";

  const handleCancel = async () => {
    setCancelling(true);
    try {
      await apiClient.cancelRun(runId);
      await fetchRunState();
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to cancel run.");
    } finally {
      setCancelling(false);
    }
  };

  const visibleEvents = events.filter(
    (e: AgentEvent) => e.event_type !== "state_persisted"
  );

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-start justify-between gap-4">
        <div>
          <div className="flex items-center gap-2.5">
            <h1 className="text-lg font-semibold text-zinc-900">
              Live Agent Execution
            </h1>
            {runState && <StatusBadge value={runState.status} />}
            <span className="rounded border border-zinc-200 bg-white px-2 py-0.5 text-xs text-zinc-500">
              SSE: {connectionState}
            </span>
          </div>
          <p className="mt-1 text-sm text-zinc-600">
            {runState?.objective ?? `Run ${runId}`}
          </p>
        </div>

        <div className="flex items-center gap-2">
          {isActive && (
            <button
              type="button"
              disabled={cancelling}
              onClick={() => void handleCancel()}
              className="inline-flex items-center gap-1.5 rounded-md border border-rose-300 bg-white px-3 py-1.5 text-xs font-medium text-rose-700 hover:bg-rose-50 disabled:opacity-50"
            >
              <Square className="h-3.5 w-3.5" />
              {cancelling ? "Cancelling..." : "Cancel Run"}
            </button>
          )}
          <button
            type="button"
            onClick={() => onOpenDiagnostics(runId)}
            className="rounded-md border border-zinc-300 bg-white px-3 py-1.5 text-xs font-medium text-zinc-700 hover:bg-zinc-50"
          >
            Diagnostics
          </button>
          <button
            type="button"
            onClick={() => onOpenReport(runId)}
            className="inline-flex items-center gap-1.5 rounded-md bg-indigo-600 px-3 py-1.5 text-xs font-medium text-white hover:bg-indigo-700"
          >
            <FileText className="h-3.5 w-3.5" />
            QA Report
          </button>
        </div>
      </div>

      {error && <ErrorBanner message={error} onRetry={() => void fetchRunState()} />}

      {runState && (
        <div className="grid grid-cols-2 gap-3 sm:grid-cols-4">
          <Card className="p-3.5">
            <p className="text-xs text-zinc-500">Current Step</p>
            <p className="mt-1 text-lg font-semibold text-zinc-900">
              {runState.current_step} / {runState.config.max_steps}
            </p>
          </Card>
          <Card className="p-3.5">
            <p className="text-xs text-zinc-500">Tool Calls</p>
            <p className="mt-1 text-lg font-semibold text-zinc-900">
              {runState.tool_results.length}
            </p>
          </Card>
          <Card className="p-3.5">
            <p className="text-xs text-zinc-500">Tokens Used</p>
            <p className="mt-1 text-lg font-semibold text-zinc-900">
              {runState.total_tokens_used}
            </p>
          </Card>
          <Card className="p-3.5">
            <p className="text-xs text-zinc-500">Model</p>
            <p className="mt-1 truncate text-sm font-medium text-zinc-900">
              {runState.config.model}
            </p>
          </Card>
        </div>
      )}

      {runState?.error && (
        <div className="space-y-2">
          <ErrorBanner message={`Run halted: ${runState.error}`} />
          {(runState.error.includes("LLM_QUOTA_EXHAUSTED") ||
            runState.error.includes("LLM_TRANSIENT_ERROR") ||
            runState.error.includes("LLM_RATE_LIMIT")) && (
            <p className="rounded-md border border-amber-200 bg-amber-50 px-3 py-2 text-xs text-amber-800">
              Google&apos;s Gemini API returned a quota or capacity limit for your API key. You can
              use <span className="font-semibold">Offline Demo Mode</span> in{" "}
              <span className="font-semibold">New Test</span> to run the full Playwright + QA
              Report pipeline without consuming Gemini API quota.
            </p>
          )}
        </div>
      )}

      <Card className="overflow-hidden">
        <div className="border-b border-zinc-200 bg-zinc-50 px-4 py-2.5">
          <h2 className="text-xs font-medium uppercase tracking-wider text-zinc-500">
            Execution Timeline ({visibleEvents.length} events)
          </h2>
        </div>

        {visibleEvents.length === 0 ? (
          <div className="px-4 py-8 text-center text-sm text-zinc-500">
            Waiting for agent events...
          </div>
        ) : (
          <ul className="divide-y divide-zinc-200">
            {visibleEvents.map((ev) => (
              <li key={`${ev.run_id}-${ev.sequence}`} className="px-4 py-3">
                <div className="flex items-start justify-between gap-3">
                  <div className="flex items-start gap-3">
                    <div className="mt-0.5 flex h-6 w-6 shrink-0 items-center justify-center rounded-md border border-zinc-200 bg-zinc-50">
                      <EventIcon type={ev.event_type} />
                    </div>
                    <div className="min-w-0">
                      <div className="flex flex-wrap items-center gap-2">
                        <span className="font-mono text-xs text-zinc-400">
                          #{ev.sequence}
                        </span>
                        <span className="rounded bg-zinc-100 px-1.5 py-0.5 text-xs font-medium text-zinc-700">
                          Step {ev.step}
                        </span>
                        <span className="text-xs font-semibold text-zinc-900">
                          {ev.event_type.replace(/_/g, " ")}
                        </span>
                        {typeof ev.data.tool_name === "string" && (
                          <span className="rounded border border-indigo-200 bg-indigo-50 px-1.5 py-0.5 font-mono text-xs text-indigo-700">
                            {ev.data.tool_name}
                          </span>
                        )}
                        {ev.data.error_code != null && (
                          <span className="rounded border border-rose-200 bg-rose-50 px-1.5 py-0.5 font-mono text-xs text-rose-700">
                            {String(ev.data.error_code)}
                          </span>
                        )}
                      </div>
                      {ev.message && (
                        <p className="mt-1 text-sm text-zinc-700">{ev.message}</p>
                      )}
                      {Object.keys(ev.data).length > 0 && (
                        <pre className="mt-1.5 overflow-x-auto rounded bg-zinc-50 px-2.5 py-1.5 font-mono text-xs text-zinc-600">
                          {JSON.stringify(ev.data)}
                        </pre>
                      )}
                    </div>
                  </div>
                  <span className="shrink-0 font-mono text-xs text-zinc-400">
                    {new Date(ev.timestamp).toLocaleTimeString()}
                  </span>
                </div>
              </li>
            ))}
          </ul>
        )}
      </Card>
    </div>
  );
}
