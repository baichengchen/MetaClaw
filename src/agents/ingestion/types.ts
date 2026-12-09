/**
 * ingestion/types.ts
 * ------------------
 * Schema for what the IngestionAgent extracts from a paper.
 *
 * The scope is intentionally narrow: a *parameter sweep* — i.e. the
 * design dimensions to vary and the discrete (or range-discretised)
 * values to try. Geometry-as-CAD reconstruction is out of scope.
 */

/** Hard cap on combinations after Cartesian expansion. */
export const MAX_SWEEP_COMBINATIONS = 50;

/** The five axes the LLM router is allowed to populate. */
export type AxisKind =
  | "frequency"
  | "phase"
  | "polarization"
  | "amplitude"
  | "geometry";

/**
 * A single parameter axis with its discrete values.
 *
 * `values` is the post-discretisation list. If the source is a range
 * ("60–70 GHz in 11 steps"), the LLM router is responsible for emitting
 * the numeric list — the rest of the pipeline never sees the original
 * range expression.
 */
export type ParameterAxis = {
  kind: AxisKind;
  /** The parameter key as it would appear in StandardGeometry / params. */
  name: string;
  /** Unit string, e.g. "GHz", "deg", "mm", "linear". */
  unit?: string;
  /** Discrete values for this axis. Strings for categorical (polarization). */
  values: Array<number | string>;
  /** Optional source quote from the paper for audit/debug. */
  citation?: string;
};

/** Output of the LLM extraction step before Cartesian expansion. */
export type SweepDescriptor = {
  /** Free-text title pulled from the paper. */
  paperTitle: string;
  /** Optional one-line summary. */
  summary?: string;
  /** All axes the LLM identified. May be empty if nothing extractable. */
  axes: ParameterAxis[];
};

/**
 * A single point in the Cartesian product of axes.
 * `params` keys are axis.name and values are typed strictly.
 */
export type SweepPoint = Record<string, number | string>;

/** Output of the Cartesian expansion step. */
export type ExpandedSweep = {
  descriptor: SweepDescriptor;
  /** All combinations after expansion. Length ≤ MAX_SWEEP_COMBINATIONS. */
  combinations: SweepPoint[];
  /** Theoretical (uncapped) combination count, for UI / audit. */
  totalCombinationCount: number;
  /** True if `combinations.length < totalCombinationCount`. */
  truncated: boolean;
  /** Strategy used when truncating (only meaningful if truncated=true). */
  truncationStrategy?: "head" | "stratified";
};
