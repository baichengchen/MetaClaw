/**
 * shared/agent-types.ts
 * ---------------------
 * Agent identifiers used by the shared state and progress contracts in
 * reporter.ts. Moved here from the deleted TypeScript design loop so the
 * retained product-path modules own their types.
 */

export type AgentType =
  | "orchestrator"
  | "design"
  | "simulation"
  | "evaluation"
  | "fabrication"
  | "translation"
  | "interpolation";
