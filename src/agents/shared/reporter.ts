/**
 * shared/reporter.ts
 * ------------------
 * Cross-cutting logging, state and progress callbacks with no-op defaults.
 * Paper sweep ingestion uses LogFn and NOOP_LOG. A component emits through
 * these seams instead of importing an overlay or UI transport directly.
 */

import type { AgentType } from "./agent-types.js";

/** Human-readable log line. */
export type LogFn = (line: string) => void;

/** Lifecycle signal for one agent row. */
export type StateEvent = {
  agentType: AgentType;
  state: "running" | "idle" | "error";
  /** Optional short description of what the agent is currently doing. */
  currentTask?: string;
  /** Set to true when this transition should increment `tasksCompleted`. */
  completed?: boolean;
};

/** Callback that receives state updates. */
export type StateReporter = (event: StateEvent) => void;

/** No-op reporter for callers that do not observe state. */
export const NOOP_REPORTER: StateReporter = () => {};

/** No-op logger — same rationale as NOOP_REPORTER. */
export const NOOP_LOG: LogFn = () => {};

// ─────────────────────────────────────────────────────────────────────────────
// Progress / ETA broadcast — UI-facing channel separate from agent state.
// ─────────────────────────────────────────────────────────────────────────────

/** Top-level pipeline phase that the UI renders (progress bar, status text). */
export type ProgressStatus =
  | "designing"
  | "critiquing"
  | "simulating"
  | "evaluating"
  | "complete"
  | "error";

/** Single event the UI consumes to update its waiting interface. */
export type ProgressEvent = {
  status: ProgressStatus;
  /** 1-based current and total iteration count, when meaningful. */
  iteration?: { current: number; total: number };
  /** ETA in seconds, when known. */
  estimatedTimeRemaining?: number;
  /** Optional human-readable detail. */
  message?: string;
};

/** Callback that receives UI-visible progress events. */
export type ProgressReporter = (event: ProgressEvent) => void;

export const NOOP_PROGRESS: ProgressReporter = () => {};
