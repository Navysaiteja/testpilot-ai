# TestPilot AI — System Architecture

## Design Philosophy

TestPilot AI is built around a **custom, framework-free agent harness**. The core design goal is strict separation of concerns:

1. **Agent Harness vs. Orchestrator**:
   - The **Agent Harness** (`testpilot.harness`) is the **runtime infrastructure** (wiring, lifecycle, persistence, observability, guardrails).
   - The **Orchestrator** (`testpilot.orchestrator`) is the **execution coordinator** that drives the perceive-reason-act loop.
2. **LLM Client Separation**:
   - `LLMClient` (`testpilot.llm.client`) is strictly a **model communication adapter**. It converts normalized `LLMMessage` and `ToolDefinition` objects into provider-specific requests and normalizes responses into `LLMResponse`.
   - It never executes tools, manages global memory, grants permissions, or controls the autonomous loop.
3. **Domain Independence**:
   - The harness, orchestrator, LLM client, registry, and executor know nothing about websites or QA heuristics. Browser capabilities will plug in via `testpilot.browser` and `ToolRegistry`.

## Component Status

| Component | Package | Status |
| --- | --- | --- |
| Centralized Configuration | `testpilot.config` | **Implemented (Phase 1, updated Phase 3 for Gemini)** |
| Foundational Data Models | `testpilot.models` | **Implemented (Phase 1, extended Phases 2–3)** |
| Backend API (`/health`) | `testpilot.api.app` | **Implemented (Phase 1)** |
| Tool Definition, Registry, Permissions & Executor | `testpilot.tools` | **Implemented (Phase 2)** |
| LLM Client, Gemini Adapter, Schema Converter & Fake Client | `testpilot.llm` | **Implemented (Phase 3)** |
| Memory Manager (SQLite) & Context Manager | `testpilot.memory`, `testpilot.context` | **Implemented** |
| Agent Harness & Orchestrator | `testpilot.harness`, `testpilot.orchestrator` | **Implemented** |
| Guardrails, Observability & Run Persistence | `testpilot.guardrails`, `testpilot.observability`, `testpilot.persistence` | **Implemented** |
| Browser Tools (Playwright) & Demo Site | `testpilot.browser`, `testpilot.demo_site` | **Implemented** |
| Bug Verification & QA Reports | `testpilot.evaluation` | **Implemented** |
| Frontend Dashboard | — | Planned |

---

## Why Google Gemini (`google-genai`)

TestPilot AI uses **Google Gemini** via the official `google-genai` Python SDK (`client.aio.models.generate_content`) for:
- Fast Flash-class models (`gemini-3.8-flash` default, configurable via `GEMINI_MODEL`) with **native structured function calling**.
- Explicit `types.Content` and `types.Part` conversation representation, giving our custom harness full control over history, token budgeting, and tool execution.
- Built-in usage metadata (`prompt_token_count`, `candidates_token_count`, `thoughts_token_count`, `cached_content_token_count`, `total_token_count`).

---

## Gemini Native Function Calling & Manual Execution

### How Gemini Discovers Available Tools

`ToolRegistry` stores provider-independent `ToolDefinition` objects. The Gemini schema adapter (`testpilot.llm.gemini_schema`) converts each tool's Pydantic `input_schema` into a `types.FunctionDeclaration` bundled inside `types.Tool`, mapping primitives, enums, arrays, nested objects (`$defs`/`$ref`), and `Optional[T]` (`nullable=True`) while rejecting unsupported schema constructs (`UnsupportedSchemaError`). Internal metadata (`func`, `timeout_seconds`, `requires_approval`, `side_effect`) is never sent to Gemini.

### Automatic vs. Manual Function Execution

The `google-genai` SDK supports automatic function execution when raw Python callables are passed in `tools`. **TestPilot AI explicitly disables this behavior**:
1. Only `types.FunctionDeclaration` schemas are sent—never Python callables.
2. `GenerateContentConfig.automatic_function_calling` is set to `types.AutomaticFunctionCallingConfig(disable=True)`.
3. `tool_config` uses `types.FunctionCallingConfig(mode=types.FunctionCallingConfigMode.AUTO)` so Gemini decides whether to reply with text or request a tool, while **all execution stays inside `ToolExecutor`**.

This guarantees Gemini can never bypass Pydantic argument validation, `ExecutionPolicy` permissions, human approval checks, or bounded timeouts.

### Conversation Protocol, IDs, and Continuation Metadata

- **Function-Call & Function-Response Parts**: Gemini represents tool requests as `Part(function_call=FunctionCall(...))` inside a `role="model"` `Content`, and tool observations as `Part(function_response=FunctionResponse(...))` inside a `role="tool"` `Content`.
- **Preserving Original Model Content & Thought Signatures**: Reasoning-capable Gemini models may attach opaque `thought_signature` bytes or continuation metadata to function-call parts. `GeminiLLMClient` stores the raw `candidate.content` in `LLMResponse.raw_model_content`, and `build_contents()` replays `LLMMessage.provider_content` verbatim on the next turn without altering, decoding, or exposing `thought_signature`s or `thought=True` reasoning text. Future Memory/Context compaction in Phase 4 must preserve valid `(model function_call -> tool function_response)` pairs and their continuation metadata.
- **Provider IDs vs. Internal Correlation IDs**: When Gemini supplies `FunctionCall.id`, we store it in both `ToolCall.id` and `ToolCall.provider_call_id`. When Gemini omits `FunctionCall.id`, we generate a synthetic `corr_<hex>` correlation ID for internal tracing while keeping `provider_call_id=None` so fabricated IDs are never injected into Gemini `FunctionResponse` payloads.

---

## Reliability, Retries, and Error Handling

TestPilot AI separates three distinct recovery layers:
1. **LLM API Request Retries (Implemented in Phase 3)**: `GeminiLLMClient` disables the SDK's built-in retries (`HttpRetryOptions(attempts=1)`) to avoid retry multiplication, and applies a bounded exponential backoff + jitter policy (respecting `Retry-After` headers) for transient failures (`429` rate limits, `5xx`, network errors, timeouts). Permanent failures (`LLMConfigurationError`, `401/403`, `404`, quota exhaustion `LLMQuotaExhaustedError`, `400` bad requests) are **never** retried.
2. **Tool Execution Retries (Policy metadata in Phase 2, scheduling planned for Phase 4)**: `ToolExecutor` marks `TOOL_TIMEOUT` as `retryable=True` only for `READ_ONLY` tools; `STATE_CHANGING` tools are never auto-retried.
3. **Agent-Level Intelligent Recovery (Planned for Phase 4)**: The Orchestrator will feed structured error observations back to Gemini so the agent can adapt its strategy.

---

## Sequence Diagram (Phase 3 Manual Flow & Planned Orchestrator)

> **Note**: In Phase 3, `scripts/demo_gemini_tools.py` manually coordinates one tool-calling round. The autonomous `Orchestrator` loop will be implemented in Phase 4.

```mermaid
sequenceDiagram
    participant User as User Objective
    participant Orch as Manual Demo [Phase 3] / Orchestrator [Planned]
    participant Client as GeminiLLMClient [Phase 3]
    participant Gemini as Google Gemini API
    participant Exec as ToolExecutor [Phase 2]
    participant Val as Argument Validator [Phase 2]
    participant Perm as ExecutionPolicy [Phase 2]
    participant Fn as Python Function [Phase 2]

    User->>Orch: Testing / Calculator Objective
    Orch->>Client: generate(messages, tools, system_instruction)
    Client->>Gemini: generate_content(contents, FunctionDeclarations, AFC=disabled)
    Gemini-->>Client: Model Content (FunctionCall + opaque thought_signature)
    Client-->>Orch: LLMResponse(tool_calls, raw_model_content, usage)

    Orch->>Exec: execute(ToolCall)
    Exec->>Val: Validate arguments against Pydantic schema
    Val-->>Exec: Validated kwargs
    Exec->>Perm: evaluate_permission(tool, call, policy)
    Perm-->>Exec: PermissionDecision(allowed=True)
    Exec->>Fn: Invoke Python function under timeout
    Fn-->>Exec: Output (or error/timeout)
    Exec-->>Orch: ToolExecutionResult (structured observation)

    Orch->>Client: generate([User, Model(raw_model_content), Tool(FunctionResponse)])
    Client->>Gemini: generate_content(updated contents)
    Gemini-->>Client: Final text Content + usage_metadata
    Client-->>Orch: LLMResponse(text, usage)
    Orch-->>User: Final Response
```

---

---

## Memory Manager & Context Manager

### Memory Manager (`testpilot.memory`)

`MemoryManager` provides persistent, chronological, per-session storage backed by SQLite (`session_messages` table indexed by `(session_id, seq, id)`):
- Stores user messages, model responses, tool calls, and tool observations separately for each `session_id`.
- Survives application restarts via SQLite file persistence.
- Serializes Gemini `types.Content` (including `function_call` parts and opaque `thought_signature` bytes) losslessly via Pydantic JSON serialization so continuation metadata is preserved across restarts.
- Exposes `add_message`, `add_user_message`, `add_model_response`, `add_tool_results`, `get_history`, `get_recent_messages`, `count_messages`, `list_sessions`, and `clear_session`.

### Context Manager (`testpilot.context`)

`ContextManager` prepares a token-budgeted `ContextWindow` from stored history without mutating `MemoryManager`:
1. **Preserves System Instructions & Original Goal**: `system_instruction` and the first `USER` message (the original testing objective) are always retained.
2. **Protocol-Safe Atomic Grouping**: Groups each `MODEL` function-call message with its immediately following `TOOL` observation message into an atomic unit. Compaction never splits a `(function_call, function_response)` pair, preventing orphaned parts that would violate Gemini's conversation protocol.
3. **Recency-First Token Budgeting**: Walks backwards from the newest atomic unit to older units within `max_context_tokens`, preserving opaque `provider_content` / `thought_signature` metadata on all retained turns.
4. **Full History Retained**: When compaction occurs (`was_compacted=True`), a concise note is appended to `system_instruction` while the complete history remains intact in SQLite.

---

---

## Playwright Browser Integration & Security (`testpilot.browser`)

`testpilot.browser` plugs website QA capabilities into the domain-independent `AgentHarness` through `ToolRegistry`:
1. **Isolated `BrowserSession`**: Each run creates a dedicated Playwright `BrowserContext` and `Page` with `async with BrowserSession(...)`, ensuring console/network logs and cookies are isolated per run and resources are closed even on failure or cancellation.
2. **9 Registered QA Tools (`register_browser_tools`)**: `navigate`, `inspect_page`, `click`, `fill`, `get_console_errors`, `get_network_errors`, `screenshot`, `resize_viewport`, and `reset_page`.
3. **Security Boundaries (`BrowserSecurityPolicy` & `testpilot.guardrails`)**:
   - **Code-Enforced Origin Allowlist & SSRF Protection**: `normalize_origin()` rejects non-`http(s)` schemes, embedded URL credentials (`user:pass@host`), link-local/cloud-metadata hosts (`169.254.169.254`, `169.254.0.0/16`, `metadata.google.internal`, `0.0.0.0`), and origins outside `allowed_origins`.
   - **Redirect & Network Interception**: Playwright's `context.route("**/*", ...)` aborts unauthorized external requests, unauthorized redirect targets, and destructive HTTP methods (`DELETE`, `PUT`, `PATCH`). `navigate()` and `click()` also verify post-navigation `page.url` against `BrowserSecurityPolicy`.
   - **Prompt Injection Defense**: `inspect_page()` strips invisible/control/bidi characters (`sanitize_untrusted_text`), tags output with an untrusted-data notice, and flags injection patterns (`detect_prompt_injection_signals`), while code-level policies prevent the LLM from bypassing permissions or allowed origins.
   - **Execution Budgets & Loop Detection**: `AgentConfig` and `testpilot.guardrails` enforce `max_steps`, `max_tool_calls`, `max_total_tokens`, `timeout_seconds`, `max_repeated_tool_calls`, and `max_consecutive_tool_failures`.
   - **Secret Redaction**: `EventCollector`, `ToolExecutor`, and `Orchestrator` scrub API key/bearer patterns (`AIza...`, `sk-...`, `Bearer ...`) and sensitive keys before recording events or persisting errors.

---

## Observability, Tracing & SSE Streaming (`testpilot.observability`, `testpilot.persistence`, `testpilot.api`)

1. **Decoupled Event Emission**: `Orchestrator` emits sequenced, redacted `AgentEvent`s (`sequence: 1, 2, 3...`) via `EventCollector.emit(...)` without depending on SQLite, logging sinks, or SSE transport.
2. **Trace & Metrics Coverage**: Every `RUN_STARTED`, `STEP_STARTED`, `LLM_REQUESTED`, `LLM_RETRIED`, `LLM_RESPONDED`, `TOOL_CALL_STARTED`, `TOOL_CALL_COMPLETED`, `VALIDATION_FAILED`, `STATE_PERSISTED`, `GUARDRAIL_TRIGGERED`, and terminal event is recorded—never logging hidden `thought=True` reasoning or unredacted secrets. `compute_run_metrics()` derives duration, token usage, LLM retries, tool success rate, validation errors, and error counts by code.
3. **SQLite Trace Persistence (`SQLiteTraceStore`)**: Persists all `AgentEvent`s in `execution_traces` indexed by `(run_id, sequence, id)` for post-run inspection.
4. **FastAPI REST & Real-Time SSE Endpoints**:
   - `GET /runs` — list persisted run history.
   - `GET /runs/{run_id}` — current run status & `AgentRunState`.
   - `GET /runs/{run_id}/traces` — persisted chronological `AgentEvent`s (`?after_sequence=...`).
   - `GET /runs/{run_id}/metrics` — aggregated `RunMetrics`.
   - `GET /runs/{run_id}/stream` — Server-Sent Events (`text/event-stream`) replaying persisted events and streaming live updates from `EventStreamBroker`, cleaning up subscriber queues on client disconnect.

---

## Bug Verification & Structured QA Reports (`testpilot.evaluation`)

1. **Reusable Harness Hook**: `AgentHarness.run_objective(..., post_run_hook=...)` invokes domain-supplied verification/reporting after the agent loop finishes without coupling `AgentHarness` to website-specific QA logic.
2. **Evidence-Backed Verification (`BugVerifier`)**: Suspected bugs recorded via `record_suspected_bug` start as `SUSPECTED`. `BugVerifier` independently cross-checks linked `EvidenceItem`s (`SCREENSHOT`, `CONSOLE_ERROR`, `NETWORK_ERROR`, `BROWSER_OBSERVATION`) against actual `AgentRunState.tool_results`. Claims lacking corroborated tool evidence are classified `UNABLE_TO_VERIFY` rather than `VERIFIED`, preventing LLM false positives.
3. **Deduplication & Persistence (`SQLiteQAReportStore`)**: Findings are deduplicated per `(run_id, fingerprint)` (normalized `(affected_page, title)`), merging evidence IDs on repeated reports. Findings, evidence, passed checks, and `QAReport`s are persisted in SQLite.
4. **Authorized Report & Screenshot Endpoints**: `GET /runs/{run_id}/findings`, `GET /runs/{run_id}/report`, and `GET /runs/{run_id}/screenshots/{filename}` enforce `X-Session-Token` / Bearer authorization (when `session_tokens` are configured) and strict per-run screenshot ownership checks.

---

## Current & Remaining Security Limitations

> **Note**: TestPilot AI is an evolving engineering prototype and is **not yet fully production-ready**. Remaining limitations include:

- **DNS Rebinding & Private-Network Allowlists**: `normalize_origin()` blocks well-known metadata/link-local IPs by hostname/IP literal, but does not perform custom DNS pinning to prevent TOCTOU DNS rebinding on external domains.
- **Heuristic Prompt-Injection Detection**: `detect_prompt_injection_signals()` catches common English injection patterns for auditing, not all possible adversarial phrasings; security relies primarily on code-enforced `ExecutionPolicy` and `BrowserSecurityPolicy` rather than text classification.
- **Sync Thread Cancellation**: Timed-out synchronous tools cannot be forcibly killed in Python threads; long-running external processes should use `async` I/O or subprocesses with explicit termination.
- **In-Memory Policy**: `ExecutionPolicy` is currently static in-memory configuration; persistent multi-tenant authorization and audit trails are not yet implemented.
- **Heuristic Bug Corroboration**: `BugVerifier` verifies that linked evidence types match actual tool observations in `AgentRunState.tool_results` (e.g., screenshot paths, console errors, network errors >= 400), but does not perform semantic vision inspection of screenshot pixels to confirm visual layout defects.
- **In-Memory SSE Broker**: `EventStreamBroker` is single-process in-memory pub/sub; multi-worker deployments would require Redis or a shared message bus for live SSE fan-out (though `SQLiteTraceStore` persists all traces across restarts).
- **Live Verification Requires Credentials**: Offline tests and offline demos use `FakeLLMClient` and mocked SDK transports; live Gemini API behavior is only exercised when a valid `GEMINI_API_KEY` is provided.
- **Schema Subset**: Complex JSON Schema constructs (`oneOf`, `allOf`, multi-type unions other than `T | None`, recursive `$ref`) are rejected by `gemini_schema.py` rather than silently weakened.
