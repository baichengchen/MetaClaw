// Levels, limits, points and the UTC day window of MCWorld (contract section 4).
// Pure: no I/O, no clock of its own.

export const POINTS = { download: 1, upload: 2 } as const;

export type LevelRule = {
  level: number;
  downloadsPerDay: number | null;
  uploadsPerDay: number | null;
  pointsToNext: number | null;
};

/** The owner's table; null means unlimited (limits) or top level (pointsToNext). */
export const LEVELS: readonly LevelRule[] = Object.freeze([
  Object.freeze({ level: 1, downloadsPerDay: 5, uploadsPerDay: 1, pointsToNext: 10 }),
  Object.freeze({ level: 2, downloadsPerDay: 10, uploadsPerDay: 3, pointsToNext: 20 }),
  Object.freeze({ level: 3, downloadsPerDay: 50, uploadsPerDay: 10, pointsToNext: 50 }),
  Object.freeze({ level: 4, downloadsPerDay: null, uploadsPerDay: 50, pointsToNext: 500 }),
  Object.freeze({ level: 5, downloadsPerDay: null, uploadsPerDay: null, pointsToNext: 5000 }),
  Object.freeze({ level: 6, downloadsPerDay: null, uploadsPerDay: null, pointsToNext: null }),
]);

/** Lifetime points at which each level starts: [0, 10, 30, 80, 580, 5580]. */
export function levelThresholds(): number[] {
  const out: number[] = [];
  let total = 0;
  for (const rule of LEVELS) {
    out.push(total);
    total += rule.pointsToNext ?? 0;
  }
  return out;
}

function cleanPoints(points: number): number {
  return Number.isFinite(points) && points > 0 ? Math.floor(points) : 0;
}

export function levelForPoints(points: number): number {
  const p = cleanPoints(points);
  const thresholds = levelThresholds();
  let level = 1;
  for (let i = 0; i < thresholds.length; i += 1) {
    if (p >= thresholds[i]) level = LEVELS[i].level;
  }
  return level;
}

export function accountStanding(points: number): {
  level: number;
  points: number;
  levelFloor: number;
  nextLevelAt: number | null;
  downloadsPerDay: number | null;
  uploadsPerDay: number | null;
} {
  const p = cleanPoints(points);
  const level = levelForPoints(p);
  const thresholds = levelThresholds();
  const rule = LEVELS[level - 1];
  return {
    level,
    points: p,
    levelFloor: thresholds[level - 1],
    nextLevelAt: level < LEVELS.length ? thresholds[level] : null,
    downloadsPerDay: rule.downloadsPerDay,
    uploadsPerDay: rule.uploadsPerDay,
  };
}

/** UTC calendar day 'YYYY-MM-DD' of an epoch-millisecond instant. */
export function utcDay(nowMs: number): string {
  return new Date(nowMs).toISOString().slice(0, 10);
}

/** The next 00:00 UTC after nowMs, ISO 8601 with milliseconds. */
export function nextResetIso(nowMs: number): string {
  const d = new Date(nowMs);
  return new Date(Date.UTC(d.getUTCFullYear(), d.getUTCMonth(), d.getUTCDate() + 1)).toISOString();
}
