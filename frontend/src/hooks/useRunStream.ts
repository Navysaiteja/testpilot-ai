import { useEffect, useRef, useState } from "react";
import { apiClient } from "../api/client";
import type { AgentEvent, AgentEventType } from "../types/api";

const TERMINAL_EVENTS = new Set<AgentEventType>([
  "run_finished",
  "run_failed",
  "run_cancelled",
  "guardrail_triggered",
]);

const ALL_EVENT_TYPES: AgentEventType[] = [
  "run_started",
  "step_started",
  "llm_requested",
  "llm_responded",
  "llm_retried",
  "tool_call_started",
  "tool_call_completed",
  "validation_failed",
  "state_persisted",
  "guardrail_triggered",
  "run_finished",
  "run_failed",
  "run_cancelled",
];

export type StreamConnectionState =
  | "idle"
  | "connecting"
  | "open"
  | "reconnecting"
  | "closed"
  | "error";

export function useRunStream(runId: string | null) {
  const [events, setEvents] = useState<AgentEvent[]>([]);
  const [connectionState, setConnectionState] =
    useState<StreamConnectionState>("idle");
  const lastSeqRef = useRef<number>(0);

  useEffect(() => {
    if (!runId) {
      setEvents([]);
      setConnectionState("idle");
      lastSeqRef.current = 0;
      return;
    }

    let cancelled = false;
    let source: EventSource | null = null;
    let reconnectTimer: number | null = null;
    let attempt = 0;

    setEvents([]);
    lastSeqRef.current = 0;

    const connect = () => {
      if (cancelled) return;
      setConnectionState(attempt === 0 ? "connecting" : "reconnecting");
      const url = apiClient.getStreamUrl(runId, lastSeqRef.current);
      source = new EventSource(url);

      source.onopen = () => {
        if (!cancelled) {
          attempt = 0;
          setConnectionState("open");
        }
      };

      const handleIncoming = (rawEvent: MessageEvent<string>) => {
        if (cancelled) return;
        try {
          const parsed = JSON.parse(rawEvent.data) as AgentEvent;
          if (parsed.sequence <= lastSeqRef.current) return;
          lastSeqRef.current = parsed.sequence;
          setEvents((prev) => [...prev, parsed]);

          if (TERMINAL_EVENTS.has(parsed.event_type)) {
            setConnectionState("closed");
            source?.close();
          }
        } catch {
          // ignore malformed frames
        }
      };

      for (const evtType of ALL_EVENT_TYPES) {
        source.addEventListener(evtType, handleIncoming as EventListener);
      }

      source.onerror = () => {
        if (cancelled) return;
        source?.close();
        if (attempt >= 5) {
          setConnectionState("error");
          return;
        }
        attempt += 1;
        setConnectionState("reconnecting");
        const delayMs = Math.min(1000 * 2 ** (attempt - 1), 8000);
        reconnectTimer = window.setTimeout(connect, delayMs);
      };
    };

    connect();

    return () => {
      cancelled = true;
      if (reconnectTimer !== null) window.clearTimeout(reconnectTimer);
      source?.close();
    };
  }, [runId]);

  return { events, connectionState };
}
