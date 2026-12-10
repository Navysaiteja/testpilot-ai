import { useCallback, useEffect, useState } from "react";
import { CheckCircle2, XCircle } from "lucide-react";
import { apiClient, ApiError } from "../api/client";
import {
  Card,
  EmptyState,
  ErrorBanner,
  LoadingState,
  MetricTile,
} from "../components/ui";
import type { EvaluationSuiteResult } from "../types/api";

export function EvaluationView() {
  const [data, setData] = useState<EvaluationSuiteResult | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);

  const load = useCallback(async () => {
    setLoading(true);
    setError(null);
    try {
      setData(await apiClient.getEvaluation());
    } catch (err) {
      if (err instanceof ApiError && err.status === 404) {
        setData(null);
      } else {
        setError(
          err instanceof Error ? err.message : "Failed to load evaluation results."
        );
      }
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    void load();
  }, [load]);

  if (loading) return <LoadingState label="Loading evaluation benchmarks..." />;
  if (error) return <ErrorBanner message={error} onRetry={() => void load()} />;
  if (!data) {
    return (
      <EmptyState
        title="No evaluation results found"
        description="Run 'python scripts/run_evaluation.py' to generate benchmarks/evaluation_results.json."
      />
    );
  }

  const enhanced = data.agent_evaluation[0];
  const harness = data.harness_evaluation;

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div>
          <h1 className="text-lg font-semibold text-zinc-900">Evaluation</h1>
          <p className="text-sm text-zinc-500">
            Repeatable Agent & Harness benchmark metrics ({data.ground_truth_bug_count} ground-truth bugs).
          </p>
        </div>
        <div className="flex items-center gap-2 text-xs text-zinc-600">
          <span className="rounded border border-zinc-200 bg-white px-2.5 py-1 font-medium">
            Mode: {data.mode}
          </span>
          <span className="rounded border border-zinc-200 bg-white px-2.5 py-1 font-mono">
            {data.model}
          </span>
        </div>
      </div>

      <div className="grid grid-cols-1 gap-4 sm:grid-cols-2 lg:grid-cols-4">
        <MetricTile
          label="Enhanced F1 Score"
          value={enhanced ? enhanced.avg_f1_score.toFixed(2) : "—"}
          subtext={
            enhanced
              ? `P=${enhanced.avg_precision.toFixed(2)} · R=${enhanced.avg_recall.toFixed(2)}`
              : undefined
          }
        />
        <MetricTile
          label="Enhanced False Positives"
          value={enhanced ? enhanced.total_false_positives : "—"}
          subtext={`Across ${enhanced?.num_trials ?? 0} trials`}
        />
        <MetricTile
          label="Harness Checks Passed"
          value={`${harness.passed_checks} / ${harness.total_checks}`}
          subtext={`${Math.round(harness.pass_rate * 100)}% pass rate`}
        />
        <MetricTile
          label="Harness Suite Duration"
          value={`${Math.round(harness.total_duration_ms)} ms`}
          subtext={`Generated ${new Date(data.generated_at).toLocaleDateString()}`}
        />
      </div>

      <section className="space-y-3">
        <h2 className="text-sm font-semibold text-zinc-900">
          Agent Evaluation: Enhanced Harness vs. Minimal Baseline
        </h2>
        <Card className="overflow-hidden">
          <div className="overflow-x-auto">
            <table className="w-full text-left text-sm">
              <thead className="border-b border-zinc-200 bg-zinc-50 text-xs font-medium text-zinc-500">
                <tr>
                  <th className="px-4 py-2.5">Variant</th>
                  <th className="px-4 py-2.5">Trials</th>
                  <th className="px-4 py-2.5">Precision</th>
                  <th className="px-4 py-2.5">Recall</th>
                  <th className="px-4 py-2.5">F1</th>
                  <th className="px-4 py-2.5">False Positives</th>
                  <th className="px-4 py-2.5">Coverage</th>
                  <th className="px-4 py-2.5">Avg Tokens</th>
                  <th className="px-4 py-2.5">Avg Time</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-zinc-200">
                {data.agent_evaluation.map((row) => (
                  <tr key={row.variant} className="hover:bg-zinc-50/70">
                    <td className="px-4 py-3 font-medium text-zinc-900">
                      {row.variant}
                    </td>
                    <td className="px-4 py-3 text-zinc-600">{row.num_trials}</td>
                    <td className="px-4 py-3 text-zinc-700">
                      {(row.avg_precision * 100).toFixed(1)}%
                    </td>
                    <td className="px-4 py-3 text-zinc-700">
                      {(row.avg_recall * 100).toFixed(1)}%
                    </td>
                    <td className="px-4 py-3 font-semibold text-zinc-900">
                      {(row.avg_f1_score * 100).toFixed(1)}%
                    </td>
                    <td className="px-4 py-3 text-zinc-700">
                      {row.total_false_positives}
                    </td>
                    <td className="px-4 py-3 text-zinc-700">
                      {(row.avg_coverage_rate * 100).toFixed(0)}%
                    </td>
                    <td className="px-4 py-3 text-zinc-600">{row.avg_tokens}</td>
                    <td className="px-4 py-3 text-zinc-600">
                      {Math.round(row.avg_duration_ms)} ms
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </Card>
      </section>

      <section className="space-y-3">
        <h2 className="text-sm font-semibold text-zinc-900">
          Harness Evaluation Checks
        </h2>
        <Card className="overflow-hidden">
          <ul className="divide-y divide-zinc-200">
            {harness.checks.map((chk) => (
              <li
                key={chk.check_name}
                className="flex items-start justify-between gap-4 px-4 py-3"
              >
                <div className="flex items-start gap-2.5">
                  {chk.passed ? (
                    <CheckCircle2 className="mt-0.5 h-4 w-4 shrink-0 text-emerald-600" />
                  ) : (
                    <XCircle className="mt-0.5 h-4 w-4 shrink-0 text-rose-600" />
                  )}
                  <div>
                    <p className="text-sm font-medium text-zinc-900">
                      {chk.check_name}
                      <span className="ml-2 rounded bg-zinc-100 px-1.5 py-0.5 text-xs font-normal text-zinc-600">
                        {chk.category}
                      </span>
                    </p>
                    <p className="mt-0.5 text-xs text-zinc-600">{chk.detail}</p>
                  </div>
                </div>
                <span className="shrink-0 font-mono text-xs text-zinc-400">
                  {chk.duration_ms.toFixed(1)} ms
                </span>
              </li>
            ))}
          </ul>
        </Card>
      </section>
    </div>
  );
}
