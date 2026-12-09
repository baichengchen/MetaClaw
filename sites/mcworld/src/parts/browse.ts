// Exact range/category filtering of the compact family snapshot built by migration 0008.
// Arbitrary combinations are evaluated here so D1 only reads the snapshot and the page IDs.
import { ApiError } from '../http.ts';
import { encodePartCursor } from './query.ts';
import type { PartListQuery } from './query.ts';
import type { PartCounts, PartSummary } from './types.ts';

type Value = string | number | null;
type Row = [id: string, number: number, category: string, ...values: Value[]];
type Tally = Record<string, number>;
type Snapshot = { rows: Row[]; category: Tally; choices: Record<string, [string | number, number][]> };
type BrowseEntry = { id: string; part: PartSummary };

const COLUMN = {
  sample: 1, category: 2, p1: 3, p2: 4, p3: 5, p4: 6, p5: 7, p6: 8,
  p7: 9, p8: 10, p9: 11, p10: 12, c1: 13, rl_min_db: 14, il_max_db: 15, ports: 16,
} as const;

function readSnapshot(content: string): Snapshot {
  try {
    const snapshot = JSON.parse(content) as Snapshot;
    if (Array.isArray(snapshot.rows) && snapshot.category && snapshot.choices) return snapshot;
  } catch {
    // D1 owns this JSON. A malformed snapshot must not silently change public results.
  }
  throw new ApiError('internal', 'Something went wrong; please try again.');
}

function increment(tally: Tally, key: Value): void {
  if (key !== null) tally[String(key)] = (tally[String(key)] ?? 0) + 1;
}

function compare(a: Value, b: Value): number {
  if (a === b) return 0;
  if (a === null) return -1;
  if (b === null) return 1;
  if (typeof a === 'string' && typeof b === 'string') {
    // Valid UTF-8 in SQLite's BINARY collation sorts by code point.
    let i = 0;
    while (i < a.length && i < b.length) {
      const x = a.codePointAt(i)!;
      const y = b.codePointAt(i)!;
      if (x !== y) return x - y;
      i += x > 0xffff ? 2 : 1;
    }
    return a.length - b.length;
  }
  return a < b ? -1 : 1;
}

function toEntry(row: Row, q: PartListQuery): BrowseEntry {
  const values: Record<string, number | string> = {};
  for (const spec of q.specs) {
    const value = row[COLUMN[spec.slot]];
    if (value != null) values[spec.name] = value;
  }
  return {
    id: row[0],
    part: {
      family: q.family, number: row[1], category: row[2], values,
      ports: Number(row[COLUMN.ports]), return_loss_worst_db: Number(row[COLUMN.rl_min_db]),
      insertion_loss_worst_db: Number(row[COLUMN.il_max_db]),
    },
  };
}

/** Uses precomputed unfiltered facets. A filter only omits its own dimension when tallying facets. */
export function selectPartPage(content: string, q: PartListQuery): { rows: BrowseEntry[]; next: string | null; total: number; counts?: PartCounts } {
  const snapshot = readSnapshot(content);
  const filters = q.filters.map(({ spec, min, max, values }) => ({ column: COLUMN[spec.slot], min, max, values }));
  const categoryColumn = COLUMN.category;
  const filtered = filters.length > 0 || q.categories.length > 0;
  const choiceSpecs = q.counts ? q.specs.filter((spec) => spec.control === 'choice') : [];
  const choiceTallies = choiceSpecs.map((spec) => ({ spec, tally: Object.create(null) as Tally, column: COLUMN[spec.slot] }));
  const category: Tally = Object.create(null);
  const sortColumn = COLUMN[q.sort.column];
  const byNumber = q.sort.key === 'number';
  const direction = q.sort.desc ? -1 : 1;
  const compareKeys = (left: Row, value: Value, id: string) =>
    direction * (compare(left[sortColumn], value) || (byNumber ? 0 : compare(left[0], id)));
  const after = q.cursor;
  let total = 0;
  const matches: Row[] = [];
  for (const row of snapshot.rows) {
    let missed: number = q.categories.length > 0 && !q.categories.includes(row[categoryColumn]) ? categoryColumn : -1;
    for (const filter of filters) {
      const value = row[filter.column];
      const passes = filter.values ? value !== null && filter.values.includes(value) :
        typeof value === 'number' && (filter.min === null || value >= filter.min) && (filter.max === null || value <= filter.max);
      if (passes) continue;
      if (missed !== -1) {
        missed = -2;
        break;
      }
      missed = filter.column;
    }
    if (missed === -1) {
      total += 1;
      if (!after || (row[sortColumn] !== null && compareKeys(row, after.value, after.id) > 0)) matches.push(row);
    }
    if (!q.counts || !filtered || missed === -2) continue;
    if (missed === -1 || missed === categoryColumn) increment(category, row[categoryColumn]);
    for (const choice of choiceTallies) {
      if (missed === -1 || missed === choice.column) increment(choice.tally, row[choice.column]);
    }
  }

  matches.sort((a, b) => compareKeys(a, b[sortColumn], b[0]));
  const last = matches[q.limit - 1];
  const boundary = last?.[sortColumn];
  const next = matches.length > q.limit && boundary != null ? encodePartCursor(q.sort, boundary, last[0]) : null;
  const page = { rows: matches.slice(0, q.limit).map((row) => toEntry(row, q)), next, total };
  if (!q.counts) return page;
  const choices = Object.fromEntries(choiceTallies.map(({ spec, tally }) =>
    [spec.name, filtered ? tally : Object.fromEntries(snapshot.choices[spec.name] ?? [])]));
  return { ...page, counts: { total, choices, category: filtered ? category : snapshot.category } };
}
