export type AgentRunStatus =
  | "pending"
  | "running"
  | "completed"
  | "failed"
  | "cancelled"
  | "timed_out"
  | "max_steps_reached"
  | "token_budget_exceeded"
  | "tool_budget_exceeded"
  | "loop_detected";

export type AgentEventType =
  | "run_started"
  | "step_started"
  | "llm_requested"
  | "llm_responded"
  | "llm_retried"
  | "tool_call_started"
  | "tool_call_completed"
  | "validation_failed"
  | "state_persisted"
  | "guardrail_triggered"
  | "run_finished"
  | "run_failed"
  | "run_cancelled";

export interface AgentConfig {
  model: string;
  temperature: number;
  max_steps: number;
  max_tool_calls: number | null;
  timeout_seconds: number;
  max_total_tokens: number | null;
  max_repeated_tool_calls: number;
  max_consecutive_tool_failures: number;
  allowed_domains: string[];
}

export interface ToolCall {
  id: string;
  name: string;
  arguments: Record<string, unknown>;
  provider_call_id?: string | null;
}

export interface ToolExecutionResult {
  tool_call_id: string;
  tool_name: string;
  status?: string | null;
  success: boolean;
  output?: unknown;
  error?: string | null;
  error_code?: string | null;
  retryable: boolean;
  duration_ms?: number | null;
  metadata: Record<string, unknown>;
}

export interface AgentRunState {
  run_id: string;
  objective: string;
  target_url?: string | null;
  status: AgentRunStatus;
  config: AgentConfig;
  current_step: number;
  total_tokens_used: number;
  tool_calls: ToolCall[];
  tool_results: ToolExecutionResult[];
  summary?: string | null;
  error?: string | null;
  created_at: string;
  updated_at: string;
}

export interface AgentEvent {
  run_id: string;
  sequence: number;
  step: number;
  event_type: AgentEventType;
  timestamp: string;
  message: string;
  data: Record<string, unknown>;
}

export interface RunMetrics {
  run_id: string;
  status: AgentRunStatus;
  steps_executed: number;
  total_duration_ms: number | null;
  input_tokens: number;
  output_tokens: number;
  total_tokens: number;
  llm_requests: number;
  llm_retries: number;
  tool_calls_total: number;
  tool_calls_succeeded: number;
  tool_calls_failed: number;
  tool_success_rate: number;
  validation_errors: number;
  guardrail_violations: number;
  error_counts_by_code: Record<string, number>;
}

export type BugSeverity = "low" | "medium" | "high" | "critical";
export type BugVerificationStatus = "suspected" | "verified" | "unable_to_verify";

export interface BugFinding {
  bug_id: string;
  run_id: string;
  title: string;
  severity: BugSeverity;
  affected_page: string;
  expected_behavior: string;
  actual_behavior: string;
  reproduction_steps: string[];
  status: BugVerificationStatus;
  verification_notes?: string | null;
  evidence_ids: string[];
  reproduced: boolean;
  fingerprint: string;
  created_at: string;
}

export interface QAReport {
  report_id: string;
  run_id: string;
  target_url?: string | null;
  verified_bugs: BugFinding[];
  unverified_findings: BugFinding[];
  passed_tests: string[];
  untested_features: string[];
  testing_coverage: Record<string, unknown>;
  metrics?: RunMetrics | null;
  created_at: string;
}

export interface DashboardRunSummary {
  run_id: string;
  objective: string;
  target_url?: string | null;
  status: AgentRunStatus;
  current_step: number;
  total_tokens_used: number;
  verified_bugs: number;
  unverified_findings: number;
  tool_success_rate: number;
  created_at: string;
  updated_at: string;
}

export interface DashboardSummary {
  total_runs: number;
  completed_runs: number;
  active_runs: number;
  failed_runs: number;
  total_verified_bugs: number;
  total_unverified_findings: number;
  avg_tool_success_rate: number;
  recent_runs: DashboardRunSummary[];
}

export interface StartRunPayload {
  target_url: string;
  objective: string;
  max_steps: number;
  timeout_seconds: number;
  max_total_tokens?: number | null;
  expected_features: string[];
  mode?: "live" | "offline_demo";
}

export interface TrialEvaluationMetrics {
  trial_index: number;
  run_id: string;
  status: AgentRunStatus;
  true_positives: number;
  false_positives: number;
  false_negatives: number;
  unverified_findings_count: number;
  precision: number;
  recall: number;
  f1_score: number;
  task_completed: boolean;
  testing_coverage_rate: number;
  total_tokens: number;
  duration_ms: number;
}

export interface AgentEvaluationSummary {
  variant: string;
  num_trials: number;
  avg_precision: number;
  avg_recall: number;
  avg_f1_score: number;
  task_completion_rate: number;
  avg_coverage_rate: number;
  total_false_positives: number;
  avg_tokens: number;
  avg_duration_ms: number;
  trials: TrialEvaluationMetrics[];
}

export interface HarnessCheckResult {
  check_name: string;
  category: string;
  passed: boolean;
  duration_ms: number;
  detail: string;
}

export interface HarnessEvaluationSummary {
  total_checks: number;
  passed_checks: number;
  failed_checks: number;
  pass_rate: number;
  total_duration_ms: number;
  checks: HarnessCheckResult[];
}

export interface EvaluationSuiteResult {
  generated_at: string;
  mode: string;
  model: string;
  ground_truth_bug_count: number;
  agent_evaluation: AgentEvaluationSummary[];
  harness_evaluation: HarnessEvaluationSummary;
}
