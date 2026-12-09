// Expected rows of a plan (`expected/`), the SELECT list of the remote row check, and row comparison.

import { existsSync, readFileSync } from 'node:fs';
import { join } from 'node:path';
import { FAMILIES } from './families.ts';
import { OFFICIAL_UID, sqlLiteral } from './sql.ts';
import type { ItemRowSql, NeighbourRowSql, PartFileRowSql, PartRowSql } from './sql.ts';

export type Row = Record<string, unknown>;

/** One line of `expected/<family>.jsonl`. */
export type ExpectedPart = {
  item_id: string;
  items: ItemRowSql;
  parts: PartRowSql;
  part_files: PartFileRowSql[];
  part_neighbours: NeighbourRowSql[];
};

export const PART_TABLES = ['items', 'parts', 'part_files', 'part_neighbours', 'part_families'] as const;
export type PartTable = (typeof PART_TABLES)[number];

export type VerifyTable = PartTable | 'users' | 'part_imports';

export const TABLE_KEYS: Readonly<Record<VerifyTable, readonly string[]>> = {
  users: ['uid'],
  part_imports: ['batch'],
  items: ['id'],
  parts: ['item_id'],
  part_files: ['item_id', 'slot'],
  part_neighbours: ['item_id', 'rank'],
  part_families: ['family'],
};

export function readExpected(planDir: string): { families: Row[]; parts: Map<string, ExpectedPart[]> } {
  const dir = join(planDir, 'expected');
  const families = readJsonl(join(dir, 'families.jsonl'));
  const parts = new Map<string, ExpectedPart[]>();
  for (const f of families) {
    const file = join(dir, `${String(f.family)}.jsonl`);
    parts.set(String(f.family), existsSync(file) ? (readJsonl(file) as unknown as ExpectedPart[]) : []);
  }
  return { families, parts };
}

export function readJsonl(path: string): Row[] {
  return readFileSync(path, 'utf8')
    .split('\n')
    .filter((l) => l.trim() !== '')
    .map((l) => JSON.parse(l) as Row);
}

/** The expected rows of one table and family. */
export function expectedRowsOf(table: PartTable, family: string, expected: { families: Row[]; parts: Map<string, ExpectedPart[]> }): Row[] {
  if (table === 'part_families') return expected.families.filter((f) => f.family === family);
  const parts = expected.parts.get(family) ?? [];
  if (table === 'items') return parts.map((p) => p.items as unknown as Row);
  if (table === 'parts') return parts.map((p) => p.parts as unknown as Row);
  if (table === 'part_files') return parts.flatMap((p) => p.part_files as unknown as Row[]);
  return parts.flatMap((p) => p.part_neighbours as unknown as Row[]);
}

function idRange(family: string): string {
  const def = FAMILIES.find((f) => f.family === family);
  const code = def ? def.idCode : '?';
  return `BETWEEN 'p${code}00000000' AND 'p${code}99999999'`;
}

/** The SELECT that reads one table of one family back, with the expected columns in order. */
export function selectSql(table: PartTable, family: string, columns: readonly string[]): string {
  const cols = columns.join(', ');
  const f = sqlLiteral(family);
  switch (table) {
    case 'items':
      return `SELECT ${cols} FROM items WHERE owner_uid = ${sqlLiteral(OFFICIAL_UID)} AND id ${idRange(family)} ORDER BY id`;
    case 'parts':
      return `SELECT ${cols} FROM parts WHERE family = ${f} ORDER BY item_id`;
    case 'part_files':
      return `SELECT ${cols} FROM part_files WHERE item_id ${idRange(family)} ORDER BY item_id, slot`;
    case 'part_neighbours':
      return `SELECT ${cols} FROM part_neighbours WHERE item_id ${idRange(family)} ORDER BY item_id, rank`;
    default:
      return `SELECT ${cols} FROM part_families WHERE family = ${f}`;
  }
}

export type Difference = { table: VerifyTable; key: string; problem: 'missing' | 'extra' | 'changed'; columns?: string[] };

function same(a: unknown, b: unknown): boolean {
  if (typeof a === 'number' && typeof b === 'number') return a === b || (Number.isNaN(a) && Number.isNaN(b));
  if ((typeof a === 'number' || typeof a === 'bigint') && (typeof b === 'number' || typeof b === 'bigint')) return Number(a) === Number(b);
  return a === b;
}

/** Compares the expected columns of every row by key. */
export function compareRows(table: VerifyTable, expected: readonly Row[], actual: readonly Row[]): Difference[] {
  const keyOf = (r: Row) => TABLE_KEYS[table].map((k) => String(r[k])).join('/');
  const read = new Map(actual.map((r) => [keyOf(r), r]));
  const out: Difference[] = [];
  const wanted = new Set<string>();
  for (const e of expected) {
    const key = keyOf(e);
    wanted.add(key);
    const a = read.get(key);
    if (!a) {
      out.push({ table, key, problem: 'missing' });
      continue;
    }
    const columns = Object.keys(e).filter((c) => !same(e[c], a[c]));
    if (columns.length > 0) out.push({ table, key, problem: 'changed', columns });
  }
  for (const a of actual) {
    const key = keyOf(a);
    if (!wanted.has(key)) out.push({ table, key, problem: 'extra' });
  }
  return out;
}

/** The rows of a `wrangler d1 execute --json` output: an array whose first element has `results`. */
export function wranglerRows(json: unknown): Row[] {
  const first = Array.isArray(json) ? json[0] : json;
  if (!first || typeof first !== 'object' || !Array.isArray((first as { results?: unknown }).results)) {
    throw new Error('The file is not the JSON output of wrangler d1 execute --json.');
  }
  return (first as { results: Row[] }).results;
}
