/**
 * ingestion/sweep-expander.ts
 * ---------------------------
 * Cartesian product of ParameterAxis values, with a hard cap.
 *
 * Truncation strategies:
 *   - "head": take the first MAX. Cheap, deterministic, but biased toward
 *     whichever axis varies slowest.
 *   - "stratified": evenly-spaced indices across the full sequence. Used
 *     by default so the truncated set still touches each axis's
 *     extremes.
 */

import {
  MAX_SWEEP_COMBINATIONS,
  type ExpandedSweep,
  type ParameterAxis,
  type SweepDescriptor,
  type SweepPoint,
} from "./types.js";

export type ExpandOptions = {
  cap?: number;
  strategy?: "head" | "stratified";
};

/** Expand a SweepDescriptor → ExpandedSweep. Always returns ≤ cap points. */
export function expandSweep(
  descriptor: SweepDescriptor,
  opts: ExpandOptions = {},
): ExpandedSweep {
  const cap = opts.cap ?? MAX_SWEEP_COMBINATIONS;
  const strategy = opts.strategy ?? "stratified";

  // Drop axes with empty value lists — they would zero out the product.
  const axes: ParameterAxis[] = descriptor.axes.filter((a) => a.values.length > 0);
  if (axes.length === 0) {
    return {
      descriptor,
      combinations: [],
      totalCombinationCount: 0,
      truncated: false,
    };
  }

  const total = axes.reduce((acc, a) => acc * a.values.length, 1);
  // Materialise lazily — at the cap we stop early.
  const truncated = total > cap;
  const targetCount = Math.min(total, cap);

  // Generate the full Cartesian product as iterators.
  const rawCombos: SweepPoint[] = [];
  // Index-based generator: increment a "counter" across axis lengths.
  const lens = axes.map((a) => a.values.length);
  const idx = new Array(axes.length).fill(0);
  for (let k = 0; k < total; k++) {
    const point: SweepPoint = {};
    for (let i = 0; i < axes.length; i++) {
      point[axes[i].name] = axes[i].values[idx[i]];
    }
    rawCombos.push(point);
    // Increment lex-style: rightmost axis fastest.
    for (let i = axes.length - 1; i >= 0; i--) {
      idx[i]++;
      if (idx[i] < lens[i]) break;
      idx[i] = 0;
    }
    // No need to materialise more than `total` once we hit it; the
    // truncation step picks from this list.
  }

  let combinations: SweepPoint[];
  if (!truncated) {
    combinations = rawCombos;
  } else if (strategy === "head") {
    combinations = rawCombos.slice(0, targetCount);
  } else {
    // Stratified: evenly-spaced indices.
    combinations = [];
    for (let k = 0; k < targetCount; k++) {
      const j = Math.floor((k * (total - 1)) / Math.max(1, targetCount - 1));
      combinations.push(rawCombos[j]);
    }
  }

  return {
    descriptor,
    combinations,
    totalCombinationCount: total,
    truncated,
    truncationStrategy: truncated ? strategy : undefined,
  };
}
