import { useState } from "react";
import {
  Activity,
  BarChart3,
  FileCheck2,
  FlaskConical,
  History,
  LayoutDashboard,
  PlusCircle,
} from "lucide-react";
import { DashboardView } from "./views/DashboardView";
import { EvaluationView } from "./views/EvaluationView";
import { LiveExecutionView } from "./views/LiveExecutionView";
import { NewTestView } from "./views/NewTestView";
import { QAReportView } from "./views/QAReportView";
import { RunDiagnosticsView } from "./views/RunDiagnosticsView";
import { RunHistoryView } from "./views/RunHistoryView";

type NavTab =
  | "dashboard"
  | "new-test"
  | "live"
  | "report"
  | "history"
  | "diagnostics"
  | "evaluation";

const NAV_ITEMS: { id: NavTab; label: string; icon: typeof LayoutDashboard }[] = [
  { id: "dashboard", label: "Dashboard", icon: LayoutDashboard },
  { id: "new-test", label: "New Test", icon: PlusCircle },
  { id: "live", label: "Live Execution", icon: Activity },
  { id: "report", label: "QA Report", icon: FileCheck2 },
  { id: "history", label: "Run History", icon: History },
  { id: "diagnostics", label: "Diagnostics", icon: BarChart3 },
  { id: "evaluation", label: "Evaluation", icon: FlaskConical },
];

export default function App() {
  const [activeTab, setActiveTab] = useState<NavTab>("dashboard");
  const [selectedRunId, setSelectedRunId] = useState<string | null>(null);

  const handleSelectRun = (
    runId: string,
    tab: "live" | "report" | "diagnostics"
  ) => {
    setSelectedRunId(runId);
    setActiveTab(tab);
  };

  const handleRunStarted = (runId: string) => {
    setSelectedRunId(runId);
    setActiveTab("live");
  };

  return (
    <div className="flex min-h-screen flex-col bg-zinc-50 md:flex-row">
      {/* Sidebar */}
      <aside className="w-full shrink-0 border-b border-zinc-200 bg-white md:w-60 md:border-b-0 md:border-r">
        <div className="flex items-center justify-between border-b border-zinc-200 px-4 py-3.5">
          <div className="flex items-center gap-2">
            <div className="flex h-6 w-6 items-center justify-center rounded-md bg-indigo-600 text-xs font-bold text-white">
              TP
            </div>
            <span className="text-sm font-semibold tracking-tight text-zinc-900">
              TestPilot AI
            </span>
          </div>
          {selectedRunId && (
            <span className="rounded bg-zinc-100 px-1.5 py-0.5 font-mono text-[10px] text-zinc-500 md:hidden">
              {selectedRunId.slice(0, 8)}
            </span>
          )}
        </div>

        <nav
          aria-label="Primary navigation"
          className="flex gap-1 overflow-x-auto p-2 md:flex-col"
        >
          {NAV_ITEMS.map((item) => {
            const Icon = item.icon;
            const active = activeTab === item.id;
            return (
              <button
                key={item.id}
                type="button"
                onClick={() => setActiveTab(item.id)}
                className={`flex shrink-0 items-center gap-2.5 rounded-md px-3 py-2 text-sm font-medium transition-colors ${
                  active
                    ? "bg-zinc-100 text-zinc-900"
                    : "text-zinc-600 hover:bg-zinc-50 hover:text-zinc-900"
                }`}
              >
                <Icon
                  className={`h-4 w-4 ${
                    active ? "text-indigo-600" : "text-zinc-400"
                  }`}
                />
                <span>{item.label}</span>
              </button>
            );
          })}
        </nav>

        {selectedRunId && (
          <div className="hidden border-t border-zinc-200 p-4 md:block">
            <p className="text-[11px] font-medium uppercase tracking-wider text-zinc-400">
              Selected Run
            </p>
            <p className="mt-1 truncate font-mono text-xs text-zinc-700">
              {selectedRunId}
            </p>
          </div>
        )}
      </aside>

      {/* Main Content */}
      <main className="flex-1 overflow-y-auto px-4 py-6 sm:px-8">
        <div className="mx-auto max-w-5xl">
          {activeTab === "dashboard" && (
            <DashboardView
              onSelectRun={handleSelectRun}
              onNavigateNewTest={() => setActiveTab("new-test")}
            />
          )}
          {activeTab === "new-test" && (
            <NewTestView onRunStarted={handleRunStarted} />
          )}
          {activeTab === "live" && (
            <LiveExecutionView
              runId={selectedRunId}
              onOpenReport={(id) => handleSelectRun(id, "report")}
              onOpenDiagnostics={(id) => handleSelectRun(id, "diagnostics")}
            />
          )}
          {activeTab === "report" && <QAReportView runId={selectedRunId} />}
          {activeTab === "history" && (
            <RunHistoryView onSelectRun={handleSelectRun} />
          )}
          {activeTab === "diagnostics" && (
            <RunDiagnosticsView runId={selectedRunId} />
          )}
          {activeTab === "evaluation" && <EvaluationView />}
        </div>
      </main>
    </div>
  );
}
