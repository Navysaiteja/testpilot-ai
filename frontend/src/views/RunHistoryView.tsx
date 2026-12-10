import { useCallback, useEffect, useState } from "react";
import { Search } from "lucide-react";
import { apiClient } from "../api/client";
import {
  Card,
  EmptyState,
  ErrorBanner,
  LoadingState,
  StatusBadge,
} from "../components/ui";
import type { AgentRunState } from "../types/api";

export function RunHistoryView({
  onSelectRun,
}: {
  onSelectRun: (runId: string, tab: "live" | "report" | "diagnostics") => void;
}) {
  const [runs, setRuns] = useState<AgentRunState[]>([]);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);
  const [query, setQuery] = useState("");
  const [statusFilter, setStatusFilter] = useState("all");

  const load = useCallback(async () => {
    setLoading(true);
    setError(null);
    try {
      setRuns(await apiClient.listRuns());
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to load run history.");
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    void load();
  }, [load]);

  const filtered = runs.filter((r) => {
    const matchesStatus = statusFilter === "all" || r.status === statusFilter;
    const q = query.trim().toLowerCase();
    const matchesQuery =
      !q ||
      r.objective.toLowerCase().includes(q) ||
      r.run_id.toLowerCase().includes(q) ||
      (r.target_url ?? "").toLowerCase().includes(q);
    return matchesStatus && matchesQuery;
  });

  if (loading) return <LoadingState label="Loading run history..." />;
  if (error) return <ErrorBanner message={error} onRetry={() => void load()} />;

  return (
    <div className="space-y-5">
      <div>
        <h1 className="text-lg font-semibold text-zinc-900">Run History</h1>
        <p className="text-sm text-zinc-500">
          Browse persisted agent executions, traces, reports, and diagnostics.
        </p>
      </div>

      <div className="flex flex-wrap items-center gap-3">
        <div className="relative flex-1 min-w-[220px]">
          <Search className="pointer-events-none absolute left-3 top-2.5 h-4 w-4 text-zinc-400" />
          <input
            type="text"
            value={query}
            onChange={(e) => setQuery(e.target.value)}
            placeholder="Filter by objective, URL, or run ID..."
            className="w-full rounded-md border border-zinc-300 bg-white py-1.5 pl-9 pr-3 text-sm text-zinc-900 placeholder:text-zinc-400 focus:border-indigo-500 focus:outline-none focus:ring-1 focus:ring-indigo-500"
          />
        </div>
        <select
          aria-label="Filter by run status"
          value={statusFilter}
          onChange={(e) => setStatusFilter(e.target.value)}
          className="rounded-md border border-zinc-300 bg-white px-3 py-1.5 text-sm text-zinc-700 focus:border-indigo-500 focus:outline-none focus:ring-1 focus:ring-indigo-500"
        >
          <option value="all">All statuses</option>
          <option value="completed">Completed</option>
          <option value="running">Running</option>
          <option value="failed">Failed</option>
          <option value="cancelled">Cancelled</option>
          <option value="loop_detected">Loop detected</option>
          <option value="max_steps_reached">Max steps reached</option>
        </select>
      </div>

      {filtered.length === 0 ? (
        <EmptyState
          title="No matching runs"
          description="Try clearing your filters or launch a new QA test."
        />
      ) : (
        <Card className="overflow-hidden">
          <div className="overflow-x-auto">
            <table className="w-full text-left text-sm">
              <thead className="border-b border-zinc-200 bg-zinc-50 text-xs font-medium text-zinc-500">
                <tr>
                  <th className="px-4 py-2.5">Run / Objective</th>
                  <th className="px-4 py-2.5">Status</th>
                  <th className="px-4 py-2.5">Steps</th>
                  <th className="px-4 py-2.5">Tokens</th>
                  <th className="px-4 py-2.5">Updated</th>
                  <th className="px-4 py-2.5 text-right">Views</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-zinc-200">
                {filtered.map((run) => (
                  <tr key={run.run_id} className="hover:bg-zinc-50/70">
                    <td className="max-w-sm px-4 py-3">
                      <p className="truncate font-medium text-zinc-900">
                        {run.objective}
                      </p>
                      <p className="truncate font-mono text-xs text-zinc-500">
                        {run.run_id}
                      </p>
                    </td>
                    <td className="px-4 py-3">
                      <StatusBadge value={run.status} />
                    </td>
                    <td className="px-4 py-3 text-zinc-600">{run.current_step}</td>
                    <td className="px-4 py-3 text-zinc-600">
                      {run.total_tokens_used}
                    </td>
                    <td className="px-4 py-3 text-xs text-zinc-500">
                      {new Date(run.updated_at).toLocaleString()}
                    </td>
                    <td className="px-4 py-3 text-right">
                      <div className="inline-flex items-center gap-3 text-xs font-medium">
                        <button
                          type="button"
                          onClick={() => onSelectRun(run.run_id, "live")}
                          className="text-zinc-600 hover:text-zinc-900"
                        >
                          Trace
                        </button>
                        <button
                          type="button"
                          onClick={() => onSelectRun(run.run_id, "diagnostics")}
                          className="text-zinc-600 hover:text-zinc-900"
                        >
                          Diagnostics
                        </button>
                        <button
                          type="button"
                          onClick={() => onSelectRun(run.run_id, "report")}
                          className="text-indigo-600 hover:text-indigo-700"
                        >
                          Report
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
  );
}
