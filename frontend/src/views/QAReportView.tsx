import { useCallback, useEffect, useState } from "react";
import { CheckCircle2, HelpCircle, Image as ImageIcon, ShieldAlert } from "lucide-react";
import { apiClient, ApiError } from "../api/client";
import {
  Card,
  EmptyState,
  ErrorBanner,
  LoadingState,
  MetricTile,
  StatusBadge,
} from "../components/ui";
import type { AgentRunState, BugFinding, QAReport } from "../types/api";

function BugCard({ bug }: { bug: BugFinding }) {
  return (
    <Card className="p-5">
      <div className="flex flex-wrap items-start justify-between gap-2">
        <div>
          <h3 className="text-sm font-semibold text-zinc-900">{bug.title}</h3>
          <p className="mt-0.5 font-mono text-xs text-zinc-500">
            {bug.affected_page}
          </p>
        </div>
        <div className="flex items-center gap-2">
          <StatusBadge value={bug.severity} />
          <StatusBadge value={bug.status} />
        </div>
      </div>

      <div className="mt-4 grid grid-cols-1 gap-3 text-sm sm:grid-cols-2">
        <div className="rounded-md border border-zinc-200 bg-zinc-50 p-3">
          <p className="text-xs font-medium text-zinc-500">Expected Behavior</p>
          <p className="mt-1 text-zinc-800">{bug.expected_behavior}</p>
        </div>
        <div className="rounded-md border border-zinc-200 bg-zinc-50 p-3">
          <p className="text-xs font-medium text-zinc-500">Actual Behavior</p>
          <p className="mt-1 text-zinc-800">{bug.actual_behavior}</p>
        </div>
      </div>

      <div className="mt-4">
        <p className="text-xs font-medium text-zinc-500">Reproduction Steps</p>
        <ol className="mt-1.5 list-inside list-decimal space-y-1 text-sm text-zinc-700">
          {bug.reproduction_steps.map((step, idx) => (
            <li key={idx}>{step}</li>
          ))}
        </ol>
      </div>

      {bug.verification_notes && (
        <p className="mt-3 rounded bg-zinc-50 px-3 py-2 text-xs text-zinc-600">
          <span className="font-medium">Verification:</span> {bug.verification_notes}
        </p>
      )}
    </Card>
  );
}

export function QAReportView({ runId }: { runId: string | null }) {
  const [report, setReport] = useState<QAReport | null>(null);
  const [runState, setRunState] = useState<AgentRunState | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const load = useCallback(async () => {
    if (!runId) return;
    setLoading(true);
    setError(null);
    try {
      const [rep, st] = await Promise.all([
        apiClient.getReport(runId),
        apiClient.getRun(runId),
      ]);
      setReport(rep);
      setRunState(st);
    } catch (err) {
      if (err instanceof ApiError && err.status === 404) {
        setError(
          "QA report is not available yet. Wait for the run to complete or verify that this run produced a report."
        );
      } else {
        setError(err instanceof Error ? err.message : "Failed to load QA report.");
      }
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
        description="Select a completed run from Dashboard or Run History to inspect its verified bug report."
      />
    );
  }
  if (loading) return <LoadingState label="Loading QA report..." />;
  if (error) return <ErrorBanner message={error} onRetry={() => void load()} />;
  if (!report) return null;

  const screenshots: { filename: string; url: string; label: string }[] = [];
  if (runState) {
    for (const res of runState.tool_results) {
      if (
        res.success &&
        res.tool_name === "screenshot" &&
        res.output &&
        typeof res.output === "object"
      ) {
        const out = res.output as { path?: string; label?: string; url?: string };
        if (out.path) {
          const parts = out.path.split(/[/\\]/);
          const filename = parts[parts.length - 1];
          if (filename) {
            screenshots.push({
              filename,
              label: out.label ?? filename,
              url: out.url ?? "",
            });
          }
        }
      }
    }
  }

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div>
          <h1 className="text-lg font-semibold text-zinc-900">QA Report</h1>
          <p className="text-sm text-zinc-500">
            {report.target_url ?? report.run_id} · Report {report.report_id}
          </p>
        </div>
        {runState && <StatusBadge value={runState.status} />}
      </div>

      <div className="grid grid-cols-2 gap-4 lg:grid-cols-4">
        <MetricTile
          label="Verified Bugs"
          value={report.verified_bugs.length}
          subtext="Corroborated by tool evidence"
        />
        <MetricTile
          label="Unverified Findings"
          value={report.unverified_findings.length}
          subtext="Suspected or unable to verify"
        />
        <MetricTile
          label="Passed Checks"
          value={report.passed_tests.length}
          subtext="Verified working flows"
        />
        <MetricTile
          label="Pages Visited"
          value={String(report.testing_coverage.pages_visited_count ?? 0)}
          subtext={`${report.untested_features.length} untested features`}
        />
      </div>

      <section className="space-y-3">
        <h2 className="flex items-center gap-2 text-sm font-semibold text-zinc-900">
          <ShieldAlert className="h-4 w-4 text-rose-600" />
          Verified Bugs ({report.verified_bugs.length})
        </h2>
        {report.verified_bugs.length === 0 ? (
          <Card className="p-5 text-sm text-zinc-500">
            No verified bugs recorded for this run.
          </Card>
        ) : (
          <div className="space-y-3">
            {report.verified_bugs.map((b) => (
              <BugCard key={b.bug_id} bug={b} />
            ))}
          </div>
        )}
      </section>

      {report.unverified_findings.length > 0 && (
        <section className="space-y-3">
          <h2 className="flex items-center gap-2 text-sm font-semibold text-zinc-900">
            <HelpCircle className="h-4 w-4 text-amber-600" />
            Unverified Findings ({report.unverified_findings.length})
          </h2>
          <div className="space-y-3">
            {report.unverified_findings.map((b) => (
              <BugCard key={b.bug_id} bug={b} />
            ))}
          </div>
        </section>
      )}

      <div className="grid grid-cols-1 gap-4 md:grid-cols-2">
        <Card className="p-5">
          <h2 className="flex items-center gap-2 text-sm font-semibold text-zinc-900">
            <CheckCircle2 className="h-4 w-4 text-emerald-600" />
            Passed Checks ({report.passed_tests.length})
          </h2>
          {report.passed_tests.length === 0 ? (
            <p className="mt-2 text-sm text-zinc-500">None recorded.</p>
          ) : (
            <ul className="mt-2.5 list-inside list-disc space-y-1 text-sm text-zinc-700">
              {report.passed_tests.map((item, idx) => (
                <li key={idx}>{item}</li>
              ))}
            </ul>
          )}
        </Card>

        <Card className="p-5">
          <h2 className="text-sm font-semibold text-zinc-900">
            Untested Features ({report.untested_features.length})
          </h2>
          {report.untested_features.length === 0 ? (
            <p className="mt-2 text-sm text-zinc-500">All expected features covered.</p>
          ) : (
            <ul className="mt-2.5 list-inside list-disc space-y-1 text-sm text-zinc-600">
              {report.untested_features.map((item, idx) => (
                <li key={idx}>{item}</li>
              ))}
            </ul>
          )}
        </Card>
      </div>

      {screenshots.length > 0 && (
        <section className="space-y-3">
          <h2 className="flex items-center gap-2 text-sm font-semibold text-zinc-900">
            <ImageIcon className="h-4 w-4 text-zinc-600" />
            Screenshot Evidence ({screenshots.length})
          </h2>
          <div className="grid grid-cols-1 gap-4 sm:grid-cols-2">
            {screenshots.map((shot) => (
              <Card key={shot.filename} className="overflow-hidden">
                <img
                  src={apiClient.getScreenshotUrl(report.run_id, shot.filename)}
                  alt={shot.label}
                  className="h-56 w-full border-b border-zinc-200 bg-zinc-100 object-contain"
                />
                <div className="px-3.5 py-2.5 text-xs text-zinc-600">
                  <p className="font-medium text-zinc-900">{shot.label}</p>
                  {shot.url && <p className="truncate font-mono">{shot.url}</p>}
                </div>
              </Card>
            ))}
          </div>
        </section>
      )}
    </div>
  );
}
