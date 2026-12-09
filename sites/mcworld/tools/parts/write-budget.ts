import { readFileSync } from 'node:fs';
import { createRequire } from 'node:module';
import { basename } from 'node:path';
import { migrationFiles, migrationStatements } from './migration-statements.ts';
import { UsageError } from './plan-paths.ts';
import { sqlLiteral } from './sql.ts';

const siteRequire = createRequire(new URL('../../../../demos/metaRayBan_antenna/site/package.json', import.meta.url));
const FREE_DAILY_WRITES = 100_000;
const DEFAULT_DAILY_WRITES = 90_000;
const BATCH_LIMIT = 100;
const POST_BYTES_LIMIT = 512 * 1024;

export type ImportReplacement = { line: number; id: string; tags: string[] };
export type WriteBatch = { file: string; lines: string[]; replacements?: ImportReplacement[] };
export type WriteDay = { day: number; rows_written: number; batches: { file: string; rows_written: number; fresh_rows_written: number }[] };
export type WriteBudget = { migration: string; daily_write_budget: number; rows_written: number; fresh_rows_written: number; days: WriteDay[] };

export function validateDailyWriteBudget(value = DEFAULT_DAILY_WRITES): number {
  if (!Number.isInteger(value) || value < 1 || value > FREE_DAILY_WRITES) {
    throw new UsageError('--daily-write-budget must be an integer from 1 to 100000.');
  }
  return value;
}

// Use the same local D1 runtime as verify-local. The temporary Worker only accepts SQL on
// its loopback socket. Running inside the Worker gives us the original D1Result metadata.
export async function withLocalSql<T>(work: (execute: (lines: string[]) => Promise<number[]>) => Promise<T>): Promise<T> {
  const { Miniflare, convertV4MiniflareOptions } = siteRequire('miniflare');
  const mf = new Miniflare(convertV4MiniflareOptions({
    modules: true,
    script: `export default { async fetch(request, env) {
      try {
        const sql = await request.json();
        const results = await env.DB.batch(sql.map((statement) => env.DB.prepare(statement)));
        return Response.json(results.map((result) => result.meta.rows_written));
      } catch (error) {
        return new Response(String(error), { status: 500 });
      }
    } };`,
    host: '127.0.0.1',
    compatibilityDate: '2026-09-01',
    d1Databases: ['DB'],
    cf: false,
    telemetry: { enabled: false },
  }));
  try {
    const url: URL = await mf.ready;
    async function execute(lines: string[]): Promise<number[]> {
      const counts: number[] = [];
      let start = 0;
      while (start < lines.length) {
        let end = start + 1;
        let bytes = Buffer.byteLength(lines[start]);
        while (end < lines.length && end - start < BATCH_LIMIT && bytes < POST_BYTES_LIMIT) {
          bytes += Buffer.byteLength(lines[end]);
          end += 1;
        }
        const response = await fetch(url, {
          method: 'POST', body: JSON.stringify(lines.slice(start, end)), redirect: 'error', signal: AbortSignal.timeout(60_000),
        });
        if (!response.ok) throw new Error(`Local D1 write measurement failed: ${await response.text()}`);
        const values: unknown = await response.json();
        if (!Array.isArray(values) || values.length !== end - start || values.some(n => !Number.isSafeInteger(n) || n < 0)) {
          throw new Error('Local D1 did not return write counts for all statements.');
        }
        for (const n of values) counts.push(n as number);
        start = end;
      }
      return counts;
    }
    for (const file of migrationFiles()) await execute(migrationStatements(readFileSync(file, 'utf8')));
    await execute(['UPDATE browse_control SET enabled = 1 WHERE id = 1']);
    return await work(execute);
  } finally {
    await mf.dispose();
  }
}

const sum = (counts: number[]) => counts.reduce((a, b) => a + b, 0);

function previousItem({ id, tags }: ImportReplacement): string {
  // A changed existing item may write more than a new item: old counters are decremented
  // as well as new counters incremented. Give it eight disjoint tags, with unique counters
  // that disappear on replacement. Permit a change to every mutable catalog dimension.
  const oldTags = Array.from({ length: 16 }, (_, n) => `previous-${id}-${n}`)
    .filter(tag => !tags.includes(tag)).slice(0, 8);
  return `UPDATE items SET tags = ${sqlLiteral(JSON.stringify(oldTags))}, license = ${sqlLiteral(`previous-${id}`)}, library = 0,
    featured_at = 1 WHERE id = ${sqlLiteral(id)};`;
}

export async function measureWriteBudget(
  batches: WriteBatch[], dailyWriteBudget: number, seed: string[] = [],
): Promise<WriteBudget> {
  const measured = await withLocalSql(async execute => {
    await execute(seed);
    const freshCosts: number[][] = [];
    for (const batch of batches) freshCosts.push(await execute(batch.lines));
    const costs = [];
    for (const [index, { file, lines, replacements = [] }] of batches.entries()) {
      const fresh = freshCosts[index];
      // Release-only seed writes and the artificial drift are excluded from the plan costs.
      // Take the per-item maximum so the budget also covers a file mixing inserts and updates.
      const changed = await execute(replacements.flatMap(item => [previousItem(item), lines[item.line]]));
      const freshRowsWritten = sum(fresh);
      for (const [replacement, { line }] of replacements.entries()) fresh[line] = Math.max(fresh[line], changed[2 * replacement + 1]);
      costs.push({ file, rows_written: sum(fresh), fresh_rows_written: freshRowsWritten });
    }
    return costs;
  });
  const days: WriteDay[] = [];
  for (const batch of measured) {
    if (batch.rows_written > dailyWriteBudget) {
      throw new UsageError(`${batch.file} needs ${batch.rows_written} D1 writes, exceeding the ${dailyWriteBudget} daily budget. Use smaller --batch-items for imports or raise the budget.`);
    }
    let day = days.at(-1);
    if (!day || day.rows_written + batch.rows_written > dailyWriteBudget) {
      day = { day: days.length + 1, rows_written: 0, batches: [] };
      days.push(day);
    }
    day.batches.push(batch);
    day.rows_written += batch.rows_written;
  }
  return {
    migration: basename(migrationFiles().at(-1)!),
    daily_write_budget: dailyWriteBudget,
    rows_written: sum(measured.map(batch => batch.rows_written)),
    fresh_rows_written: sum(measured.map(batch => batch.fresh_rows_written)),
    days,
  };
}

const fmt = (n: number) => n.toLocaleString('en-US');

export function writeBudgetHeader(budget: WriteBudget): string {
  return `D1 writes: ${fmt(budget.rows_written)} reserved across ${budget.days.length} UTC day(s) at ${fmt(budget.daily_write_budget)}/day (${fmt(budget.fresh_rows_written)} measured on initial application).`;
}

export function writeBudgetOrder(budget: WriteBudget): string[] {
  return [
    writeBudgetHeader(budget),
    `Measured with local D1 migrations through ${budget.migration}.`,
    'Use one group per UTC day. Check the database allowance before each group, including retries and other writers. Apply the files in the printed order.',
    ...budget.days.flatMap(day => [
      `Day ${day.day} (UTC): ${fmt(day.rows_written)} D1 writes reserved`,
      ...day.batches.flatMap(batch => [
        `  ${batch.file}: ${fmt(batch.rows_written)} D1 writes reserved, ${fmt(batch.fresh_rows_written)} measured on initial application`,
        `  wrangler d1 execute mcworld --remote --file sql/${batch.file} --yes`,
      ]),
    ]),
  ];
}

export function writeBudgetStatus(budget: WriteBudget, pending: Set<string>): string[] {
  return [
    writeBudgetHeader(budget),
    ...budget.days.flatMap(day => {
      const left = day.batches.filter(batch => pending.has(batch.file));
      const cost = sum(left.map(batch => batch.rows_written));
      return [
        `Day ${day.day} (UTC): ${fmt(cost)} D1 writes left of ${fmt(day.rows_written)} reserved, ${left.length} batch(es) left`,
        ...left.map(batch => `  sql/${batch.file}: ${fmt(batch.rows_written)} D1 writes reserved`),
      ];
    }),
  ];
}
