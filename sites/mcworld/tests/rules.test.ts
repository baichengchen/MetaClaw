import assert from 'node:assert/strict';
import { test } from 'node:test';
import { LEVELS, POINTS, accountStanding, levelForPoints, levelThresholds, nextResetIso, utcDay } from '../src/rules.ts';

test('the level table is the owner table, row by row', () => {
  assert.deepEqual(
    LEVELS.map((r) => [r.level, r.downloadsPerDay, r.uploadsPerDay, r.pointsToNext]),
    [
      [1, 5, 1, 10],
      [2, 10, 3, 20],
      [3, 50, 10, 50],
      [4, null, 50, 500],
      [5, null, null, 5000],
      [6, null, null, null],
    ],
  );
  assert.deepEqual(POINTS, { download: 1, upload: 2 });
  assert.ok(Object.isFrozen(LEVELS) && Object.isFrozen(LEVELS[0]));
});

test('lifetime thresholds are [0, 10, 30, 80, 580, 5580]', () => {
  assert.deepEqual(levelThresholds(), [0, 10, 30, 80, 580, 5580]);
});

test('levelForPoints at and around every threshold', () => {
  const cases: Array<[number, number]> = [
    [0, 1], [9, 1], [10, 2], [29, 2], [30, 3], [79, 3], [80, 4], [579, 4], [580, 5], [5579, 5], [5580, 6], [1e9, 6],
    [-5, 1], [Number.NaN, 1], [Number.POSITIVE_INFINITY, 1], [9.99, 1],
  ];
  for (const [points, level] of cases) assert.equal(levelForPoints(points), level, `points ${points}`);
});

test('accountStanding carries floor, next level and limits for each level', () => {
  const expected = [
    { points: 0, level: 1, levelFloor: 0, nextLevelAt: 10, downloadsPerDay: 5, uploadsPerDay: 1 },
    { points: 14, level: 2, levelFloor: 10, nextLevelAt: 30, downloadsPerDay: 10, uploadsPerDay: 3 },
    { points: 30, level: 3, levelFloor: 30, nextLevelAt: 80, downloadsPerDay: 50, uploadsPerDay: 10 },
    { points: 100, level: 4, levelFloor: 80, nextLevelAt: 580, downloadsPerDay: null, uploadsPerDay: 50 },
    { points: 580, level: 5, levelFloor: 580, nextLevelAt: 5580, downloadsPerDay: null, uploadsPerDay: null },
    { points: 9999, level: 6, levelFloor: 5580, nextLevelAt: null, downloadsPerDay: null, uploadsPerDay: null },
  ];
  for (const row of expected) assert.deepEqual(accountStanding(row.points), row);
});

test('utcDay switches exactly at 00:00 UTC', () => {
  const midnight = Date.UTC(2026, 11, 3, 0, 0, 0, 0);
  assert.equal(utcDay(midnight - 1), '2026-12-02');
  assert.equal(utcDay(midnight), '2026-12-03');
  assert.equal(utcDay(Date.UTC(2026, 11, 31, 23, 59, 59, 999)), '2026-12-31');
  assert.equal(utcDay(Date.UTC(2027, 0, 1)), '2027-01-01');
  assert.equal(utcDay(Date.UTC(2028, 1, 29, 12)), '2028-02-29');
});

test('nextResetIso is the following 00:00 UTC', () => {
  assert.equal(nextResetIso(Date.UTC(2026, 11, 2, 5)), '2026-12-03T00:00:00.000Z');
  assert.equal(nextResetIso(Date.UTC(2026, 11, 2, 23, 59, 59, 999)), '2026-12-03T00:00:00.000Z');
  assert.equal(nextResetIso(Date.UTC(2026, 11, 3)), '2026-12-04T00:00:00.000Z');
  assert.equal(nextResetIso(Date.UTC(2026, 11, 31, 18)), '2027-01-01T00:00:00.000Z');
  assert.equal(nextResetIso(Date.UTC(2028, 1, 28, 18)), '2028-02-29T00:00:00.000Z');
});
