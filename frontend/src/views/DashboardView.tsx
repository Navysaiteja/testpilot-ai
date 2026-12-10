import { useCallback, useEffect, useState } from "react";
import { ArrowRight, Plus } from "lucide-react";
import { apiClient } from "../api/client";
import {
  Card,
  EmptyState,
  ErrorBanner,
  LoadingState,
  MetricTile,
  StatusBadge,
} from "../components/ui";
import type { DashboardSummary } from "../types/api";

export function DashboardView({
  onSelectRun,
  onNavigateNewTest,
}: {
  onSelectRun: (runId: string, tab: "live" | "report" | "diagnostics") => void;
  onNavigateNewTest: () => void;
}) {
  const [data, setData] = useState<DashboardSummary | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);

  const load = useCallback(async () => {
    setLoading(true);
    setError(null);
    try {
      setData(await apiClient.getDashboard());
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to load dashboard.");
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    void load();
  }, [load]);

  if (loading) return <LoadingState label="Loading dashboard..." />;
  if (error) return <ErrorBanner message={error} onRetry={() => void load()} />;
  if (!data) return null;

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div>
          <h1 className="text-lg font-semibold text-zinc-900">Dashboard</h1>
          <p className="text-sm text-zinc-500">
            Overview of autonomous QA runs, verified findings, and tool reliability.
          </p>
        </div>
        <button
          type="button"
          onClick={onNavigateNewTest}
          className="inline-flex items-center gap-1.5 rounded-md bg-indigo-600 px-3.5 py-2 text-sm font-medium text-white hover:bg-indigo-700"
        >
          <Plus className="h-4 w-4" />
          New Test
        </button>
      </div>

      <div className="grid grid-cols-1 gap-4 sm:grid-cols-2 lg:grid-cols-4">
        <MetricTile
          label="Total Runs"
          value={data.total_runs}
          subtext={`${data.completed_runs} completed · ${data.active_runs} active`}
        />
        <MetricTile
          label="Verified Bugs"
          value={data.total_verified_bugs}
          subtext={`${data.total_unverified_findings} unverified findings`}
        />
        <MetricTile
          label="Avg Tool Success"
          value={`${Math.round(data.avg_tool_success_rate * 100)}%`}
          subtext="Across runs with tool calls"
        />
        <MetricTile
          label="Non-Completed Runs"
          value={data.failed_runs}
          subtext="Failed, cancelled, or guardrail-halted"
        />
      </div>

      <div>
        <h2 className="mb-3 text-sm font-medium text-zinc-900">Recent Activity</h2>
        {data.recent_runs.length === 0 ? (
          <EmptyState
            title="No QA runs yet"
            description="Start your first autonomous website test to inspect live tool execution and bug reports."
            action={
              <button
                type="button"
                onClick={onNavigateNewTest}
                className="rounded-md bg-indigo-600 px-3 py-1.5 text-sm font-medium text-white hover:bg-indigo-700"
              >
                Start a Test Run
              </button>
            }
          />
        ) : (
          <Card className="overflow-hidden">
            <div className="overflow-x-auto">
              <table className="w-full text-left text-sm">
                <thead className="border-b border-zinc-200 bg-zinc-50 text-xs font-medium text-zinc-500">
                  <tr>
                    <th className="px-4 py-2.5">Objective</th>
                    <th className="px-4 py-2.5">Status</th>
                    <th className="px-4 py-2.5">Steps</th>
                    <th className="px-4 py-2.5">Verified Bugs</th>
                    <th className="px-4 py-2.5">Tool Success</th>
                    <th className="px-4 py-2.5 text-right">Inspect</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-zinc-200">
                  {data.recent_runs.map((run) => (
                    <tr key={run.run_id} className="hover:bg-zinc-50/70">
                      <td className="max-w-xs px-4 py-3">
                        <p className="truncate font-medium text-zinc-900">
                          {run.objective}
                        </p>
                        <p className="truncate text-xs text-zinc-500">
                          {run.target_url || run.run_id}
                        </p>
                      </td>
                      <td className="px-4 py-3">
                        <StatusBadge value={run.status} />
                      </td>
                      <td className="px-4 py-3 text-zinc-600">{run.current_step}</td>
                      <td className="px-4 py-3 text-zinc-600">
                        {run.verified_bugs}
                      </td>
                      <td className="px-4 py-3 text-zinc-600">
                        {Math.round(run.tool_success_rate * 100)}%
                      </td>
                      <td className="px-4 py-3 text-right">
                        <div className="inline-flex items-center gap-2">
                          <button
                            type="button"
                            onClick={() => onSelectRun(run.run_id, "live")}
                            className="text-xs font-medium text-zinc-600 hover:text-zinc-900"
                          >
                            Trace
                          </button>
                          <button
                            type="button"
                            onClick={() => onSelectRun(run.run_id, "report")}
                            className="inline-flex items-center gap-1 text-xs font-medium text-indigo-600 hover:text-indigo-700"
                          >
                            Report
                            <ArrowRight className="h-3 w-3" />
                          </button>
                        </div>
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </Card>
        )}
      </div>
    </div>
  );
}
