import { useState, type FormEvent } from "react";
import { KeyRound, Play } from "lucide-react";
import { ApiError, apiClient } from "../api/client";
import { Card, ErrorBanner } from "../components/ui";

export function NewTestView({
  onRunStarted,
  onOpenTokenModal,
}: {
  onRunStarted: (runId: string) => void;
  onOpenTokenModal?: () => void;
}) {
  const [targetUrl, setTargetUrl] = useState("http://127.0.0.1:8001");
  const [objective, setObjective] = useState(
    "Explore the e-commerce site, test product search, add-to-cart, navigation links, and mobile responsiveness, and report verified bugs with evidence."
  );
  const [expectedFeatures, setExpectedFeatures] = useState(
    "Product Search, Add to Cart, Navigation, Mobile Responsiveness"
  );
  const [maxSteps, setMaxSteps] = useState(15);
  const [timeoutSeconds, setTimeoutSeconds] = useState(180);
  const [maxTotalTokens, setMaxTotalTokens] = useState<string>("");
  const [offlineDemo, setOfflineDemo] = useState(false);
  const [submitting, setSubmitting] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [authRequiredError, setAuthRequiredError] = useState(false);

  const handleSubmit = async (e: FormEvent) => {
    e.preventDefault();
    setError(null);
    setAuthRequiredError(false);
    setSubmitting(true);
    try {
      const features = expectedFeatures
        .split(",")
        .map((s) => s.trim())
        .filter(Boolean);
      const parsedTokens = maxTotalTokens.trim()
        ? Number.parseInt(maxTotalTokens.trim(), 10)
        : null;
      const res = await apiClient.startRun({
        target_url: targetUrl.trim(),
        objective: objective.trim(),
        max_steps: maxSteps,
        timeout_seconds: timeoutSeconds,
        max_total_tokens:
          parsedTokens && !Number.isNaN(parsedTokens) ? parsedTokens : null,
        expected_features: features,
        mode: offlineDemo ? "offline_demo" : "live",
      });
      onRunStarted(res.run_id);
    } catch (err) {
      if (err instanceof ApiError && (err.status === 401 || err.status === 403)) {
        setAuthRequiredError(true);
      }
      setError(err instanceof Error ? err.message : "Failed to start QA run.");
    } finally {
      setSubmitting(false);
    }
  };

  return (
    <div className="mx-auto max-w-2xl space-y-6">
      <div>
        <h1 className="text-lg font-semibold text-zinc-900">New QA Test</h1>
        <p className="text-sm text-zinc-500">
          Configure an authorized target URL and testing objective. Gemini API
          credentials remain strictly on the backend.
        </p>
      </div>

      {error && (
        <div className="space-y-2">
          <ErrorBanner message={error} />
          {authRequiredError && (
            <div className="flex flex-wrap items-center gap-2 rounded-md border border-zinc-200 bg-white px-4 py-3 text-xs text-zinc-700">
              <span className="mr-auto">
                Live Gemini runs require a valid API access token.
              </span>
              {onOpenTokenModal && (
                <button
                  type="button"
                  onClick={onOpenTokenModal}
                  className="inline-flex items-center gap-1.5 rounded-md bg-indigo-600 px-3 py-1.5 font-medium text-white hover:bg-indigo-700"
                >
                  <KeyRound className="h-3.5 w-3.5" />
                  Enter Access Token
                </button>
              )}
              <button
                type="button"
                onClick={() => {
                  setOfflineDemo(true);
                  setError(null);
                  setAuthRequiredError(false);
                }}
                className="rounded-md border border-zinc-200 px-3 py-1.5 font-medium text-zinc-700 hover:bg-zinc-50"
              >
                Use Offline Demo Mode
              </button>
            </div>
          )}
        </div>
      )}

      <Card className="p-6">
        <form onSubmit={(e) => void handleSubmit(e)} className="space-y-5">
          <div>
            <label
              htmlFor="target-url"
              className="block text-xs font-medium text-zinc-700"
            >
              Authorized Website URL
            </label>
            <input
              id="target-url"
              type="url"
              required
              value={targetUrl}
              onChange={(e) => setTargetUrl(e.target.value)}
              placeholder="http://127.0.0.1:8001"
              className="mt-1.5 w-full rounded-md border border-zinc-300 bg-white px-3 py-2 text-sm text-zinc-900 placeholder:text-zinc-400 focus:border-indigo-500 focus:outline-none focus:ring-1 focus:ring-indigo-500"
            />
            <p className="mt-1 text-xs text-zinc-500">
              Browser navigation and network requests are restricted to this
              origin by the backend security policy.
            </p>
          </div>

          <div>
            <label
              htmlFor="objective"
              className="block text-xs font-medium text-zinc-700"
            >
              Testing Objective
            </label>
            <textarea
              id="objective"
              required
              rows={3}
              value={objective}
              onChange={(e) => setObjective(e.target.value)}
              className="mt-1.5 w-full rounded-md border border-zinc-300 bg-white px-3 py-2 text-sm text-zinc-900 placeholder:text-zinc-400 focus:border-indigo-500 focus:outline-none focus:ring-1 focus:ring-indigo-500"
            />
          </div>

          <div>
            <label
              htmlFor="expected-features"
              className="block text-xs font-medium text-zinc-700"
            >
              Expected Features for Coverage Tracking (comma-separated)
            </label>
            <input
              id="expected-features"
              type="text"
              value={expectedFeatures}
              onChange={(e) => setExpectedFeatures(e.target.value)}
              className="mt-1.5 w-full rounded-md border border-zinc-300 bg-white px-3 py-2 text-sm text-zinc-900 focus:border-indigo-500 focus:outline-none focus:ring-1 focus:ring-indigo-500"
            />
          </div>

          <div className="grid grid-cols-1 gap-4 sm:grid-cols-3">
            <div>
              <label
                htmlFor="max-steps"
                className="block text-xs font-medium text-zinc-700"
              >
                Max Steps
              </label>
              <input
                id="max-steps"
                type="number"
                min={1}
                max={100}
                value={maxSteps}
                onChange={(e) => setMaxSteps(Number(e.target.value))}
                className="mt-1.5 w-full rounded-md border border-zinc-300 bg-white px-3 py-2 text-sm text-zinc-900 focus:border-indigo-500 focus:outline-none focus:ring-1 focus:ring-indigo-500"
              />
            </div>

            <div>
              <label
                htmlFor="timeout-seconds"
                className="block text-xs font-medium text-zinc-700"
              >
                Timeout (seconds)
              </label>
              <input
                id="timeout-seconds"
                type="number"
                min={10}
                max={900}
                value={timeoutSeconds}
                onChange={(e) => setTimeoutSeconds(Number(e.target.value))}
                className="mt-1.5 w-full rounded-md border border-zinc-300 bg-white px-3 py-2 text-sm text-zinc-900 focus:border-indigo-500 focus:outline-none focus:ring-1 focus:ring-indigo-500"
              />
            </div>

            <div>
              <label
                htmlFor="max-tokens"
                className="block text-xs font-medium text-zinc-700"
              >
                Token Budget (optional)
              </label>
              <input
                id="max-tokens"
                type="number"
                min={100}
                placeholder="Unlimited"
                value={maxTotalTokens}
                onChange={(e) => setMaxTotalTokens(e.target.value)}
                className="mt-1.5 w-full rounded-md border border-zinc-300 bg-white px-3 py-2 text-sm text-zinc-900 placeholder:text-zinc-400 focus:border-indigo-500 focus:outline-none focus:ring-1 focus:ring-indigo-500"
              />
            </div>
          </div>

          <div className="flex flex-wrap items-center justify-between gap-4 border-t border-zinc-200 pt-4">
            <label className="flex items-center gap-2 text-xs text-zinc-600">
              <input
                type="checkbox"
                checked={offlineDemo}
                onChange={(e) => setOfflineDemo(e.target.checked)}
                className="h-4 w-4 rounded border-zinc-300 text-indigo-600 focus:ring-indigo-500"
              />
              <span>
                Offline Demo Mode{" "}
                <span className="text-zinc-400">
                  (Simulated LLM + Real Playwright, bypasses Gemini API)
                </span>
              </span>
            </label>
            <button
              type="submit"
              disabled={submitting}
              className="inline-flex items-center gap-2 rounded-md bg-indigo-600 px-4 py-2 text-sm font-medium text-white hover:bg-indigo-700 disabled:opacity-50"
            >
              <Play className="h-4 w-4" />
              {submitting ? "Starting Run..." : "Start QA Run"}
            </button>
          </div>
        </form>
      </Card>
    </div>
  );
}
