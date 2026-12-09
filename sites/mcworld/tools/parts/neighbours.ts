// Nearest parts in normalised parameter space (DESIGN-PARTS 2.3) and the family cover choice.

import type { ParamSpec } from '../../src/parts/types.ts';

export const NEIGHBOURS = 6;

export type PointPart = { id: string; number: number; values: Record<string, number | string> };

export type Neighbour = { rank: number; neighbourId: string; distance: number };

type Scale = { name: string; range: boolean; span: number };

function scales(specs: readonly ParamSpec[]): Scale[] {
  return specs.map((s) => ({
    name: s.name,
    range: s.control === 'range',
    span: s.control === 'range' && s.max !== undefined && s.min !== undefined ? s.max - s.min : 0,
  }));
}

/** sqrt(sum over range params of ((a - b) / (max - min))^2 + number of differing choice values). */
export function partDistance(a: Record<string, number | string>, b: Record<string, number | string>, specs: readonly ParamSpec[]): number {
  return distanceWith(a, b, scales(specs));
}

function distanceWith(a: Record<string, number | string>, b: Record<string, number | string>, list: readonly Scale[]): number {
  let sum = 0;
  for (const s of list) {
    if (s.range) {
      if (s.span > 0) {
        const d = ((a[s.name] as number) - (b[s.name] as number)) / s.span;
        sum += d * d;
      }
    } else if (a[s.name] !== b[s.name]) {
      sum += 1;
    }
  }
  return Math.sqrt(sum);
}

/** Distances are stored rounded to 6 decimals. */
export function roundDistance(d: number): number {
  return Math.round(d * 1e6) / 1e6;
}

/** For each part, the 6 nearest other parts of the family; ties by lower part number. */
export function nearestNeighbours(parts: readonly PointPart[], specs: readonly ParamSpec[]): Map<string, Neighbour[]> {
  const list = scales(specs);
  const sorted = [...parts].sort((x, y) => x.number - y.number);
  const out = new Map<string, Neighbour[]>();
  for (const part of sorted) {
    const best: { d: number; number: number; id: string }[] = [];
    for (const other of sorted) {
      if (other === part) continue;
      const d = distanceWith(part.values, other.values, list);
      // Insert in (distance, number) order, keeping at most NEIGHBOURS.
      let at = best.length;
      while (at > 0 && (best[at - 1].d > d || (best[at - 1].d === d && best[at - 1].number > other.number))) at -= 1;
      if (at >= NEIGHBOURS) continue;
      best.splice(at, 0, { d, number: other.number, id: other.id });
      if (best.length > NEIGHBOURS) best.pop();
    }
    out.set(part.id, best.map((b, i) => ({ rank: i + 1, neighbourId: b.id, distance: roundDistance(b.d) })));
  }
  return out;
}

function median(values: number[]): number {
  const s = [...values].sort((a, b) => a - b);
  const mid = Math.floor(s.length / 2);
  return s.length % 2 === 1 ? s[mid] : (s[mid - 1] + s[mid]) / 2;
}

/**
 * The family cover: the part nearest the median parameter point (range parameters: the median value;
 * choice parameters: the most common value, ties by the first in the spec's order); ties by lower number.
 */
export function coverPart(parts: readonly PointPart[], specs: readonly ParamSpec[]): PointPart | null {
  if (parts.length === 0) return null;
  const centre: Record<string, number | string> = {};
  for (const s of specs) {
    if (s.control === 'range') {
      centre[s.name] = median(parts.map((p) => p.values[s.name] as number));
    } else {
      const counts = new Map<number | string, number>();
      for (const p of parts) counts.set(p.values[s.name], (counts.get(p.values[s.name]) ?? 0) + 1);
      let pick: number | string = (s.values ?? [])[0];
      let most = -1;
      for (const v of s.values ?? []) {
        const n = counts.get(v) ?? 0;
        if (n > most) {
          most = n;
          pick = v;
        }
      }
      centre[s.name] = pick;
    }
  }
  const list = scales(specs);
  let best: PointPart | null = null;
  let bestD = Infinity;
  for (const p of [...parts].sort((x, y) => x.number - y.number)) {
    const d = distanceWith(p.values, centre, list);
    if (d < bestD) {
      bestD = d;
      best = p;
    }
  }
  return best;
}
