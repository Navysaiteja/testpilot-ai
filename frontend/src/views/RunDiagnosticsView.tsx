import { useCallback, useEffect, useState } from "react";
import { apiClient } from "../api/client";
import {
  Card,
  EmptyState,
  ErrorBanner,
  LoadingState,
  MetricTile,
  StatusBadge,
} from "../components/ui";
import type { AgentEvent, RunMetrics } from "../types/api";

export function RunDiagnosticsView({ runId }: { runId: string | null }) {
  const [metrics, setMetrics] = useState<RunMetrics | null>(null);
  const [events, setEvents] = useState<AgentEvent[]>([]);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const load = useCallback(async () => {
    if (!runId) return;
    setLoading(true);
    setError(null);
    try {
      const [m, t] = await Promise.all([
        apiClient.getMetrics(runId),
        apiClient.getTraces(runId),
      ]);
      setMetrics(m);
      setEvents(t);
    } catch (err) {
      setError(
        err instanceof Error ? err.message : "Failed to load run diagnostics."
      );
    } finally {
      setLoading(false);
    }
  }, [runId]);

  useEffect(() => {
    void load();
  }, [load]);

  if (!runId) {
    return (
      <EmptyState
        title="No run selected"
        description="Select a run from Dashboard or Run History to inspect token usage, retries, and guardrail diagnostics."
      />
    );
  }
  if (loading) return <LoadingState label="Loading diagnostics..." />;
  if (error) return <ErrorBanner message={error} onRetry={() => void load()} />;
  if (!metrics) return null;

  const diagnosticEvents = events.filter((e) =>
    [
      "llm_retried",
      "validation_failed",
      "guardrail_triggered",
      "run_failed",
      "run_cancelled",
    ].includes(e.event_type)
  );

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div>
          <h1 className="text-lg font-semibold text-zinc-900">
            Run Diagnostics
          </h1>
          <p className="font-mono text-xs text-zinc-500">{metrics.run_id}</p>
        </div>
        <StatusBadge value={metrics.status} />
      </div>

      <div className="grid grid-cols-1 gap-4 sm:grid-cols-2 lg:grid-cols-4">
        <MetricTile
          label="Total Tokens"
          value={metrics.total_tokens}
          subtext={`${metrics.input_tokens} in · ${metrics.output_tokens} out`}
        />
        <MetricTile
          label="Execution Duration"
          value={
            metrics.total_duration_ms !== null
              ? `${Math.round(metrics.total_duration_ms)} ms`
              : "N/A"
          }
          subtext={`${metrics.steps_executed} steps executed`}
        />
        <MetricTile
          label="Tool Success Rate"
          value={`${Math.round(metrics.tool_success_rate * 100)}%`}
          subtext={`${metrics.tool_calls_succeeded} / ${metrics.tool_calls_total} succeeded`}
        />
        <MetricTile
          label="Retries & Guardrails"
          value={`${metrics.llm_retries} / ${metrics.guardrail_violations}`}
          subtext={`${metrics.validation_errors} validation errors`}
        />
      </div>

      <div className="grid grid-cols-1 gap-4 md:grid-cols-2">
        <Card className="p-5">
          <h2 className="text-sm font-semibold text-zinc-900">
            Error Counts by Code
          </h2>
          {Object.keys(metrics.error_counts_by_code).length === 0 ? (
            <p className="mt-2 text-sm text-zinc-500">
              No tool error codes recorded.
            </p>
          ) : (
            <ul className="mt-3 space-y-2 text-sm">
              {Object.entries(metrics.error_counts_by_code).map(([code, cnt]) => (
                <li
                  key={code}
                  className="flex items-center justify-between rounded border border-zinc-200 bg-zinc-50 px-3 py-2"
                >
                  <span className="font-mono text-xs text-zinc-800">{code}</span>
                  <span className="font-semibold text-zinc-900">{cnt}</span>
                </li>
              ))}
            </ul>
          )}
        </Card>

        <Card className="p-5">
          <h2 className="text-sm font-semibold text-zinc-900">
            Guardrail, Retry & Failure Events ({diagnosticEvents.length})
          </h2>
          {diagnosticEvents.length === 0 ? (
            <p className="mt-2 text-sm text-zinc-500">
              No retries, validation failures, or guardrail violations occurred.
            </p>
          ) : (
            <ul className="mt-3 space-y-2 text-sm">
              {diagnosticEvents.map((ev) => (
                <li
                  key={ev.sequence}
                  className="rounded border border-zinc-200 bg-zinc-50 px-3 py-2"
                >
                  <div className="flex items-center justify-between text-xs">
                    <span className="font-semibold text-zinc-900">
                      #{ev.sequence} {ev.event_type.replace(/_/g, " ")}
                    </span>
                    <span className="text-zinc-500">Step {ev.step}</span>
                  </div>
                  {ev.message && (
                    <p className="mt-1 text-xs text-zinc-600">{ev.message}</p>
                  )}
                </li>
              ))}
            </ul>
          )}
        </Card>
      </div>
    </div>
  );
}
