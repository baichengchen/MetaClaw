// Test-only Worker entry. Keep one trace per request, even when requests overlap.
import { createWorker } from '../../src/worker.ts';
import type { Env, WorkerContext } from '../../src/worker.ts';
import type { PublicJwk } from '../../src/auth.ts';
import type { Db, DbStatement } from '../../src/store.ts';

export type D1Trace = { sql: string; read: number; written: number };

type Result = { results: unknown[]; meta: { changes: number; rows_read: number; rows_written: number } };
type Statement = { bind(...values: unknown[]): Statement; all(): Promise<Result>; run(): Promise<Result> };
type Database = { prepare(sql: string): Statement; batch(statements: Statement[]): Promise<Result[]> };

function measure(db: Database, trace: D1Trace[]): Db {
  const originals = new WeakMap<DbStatement, { sql: string; statement: Statement }>();
  function record(sql: string, result: Result): Result {
    const { rows_read: read, rows_written: written } = result.meta;
    if (!Number.isInteger(read) || !Number.isInteger(written)) throw new Error(`D1 omitted row metadata: ${sql}`);
    trace.push({ sql: sql.replace(/\s+/g, ' ').trim(), read, written });
    return result;
  }
  function wrap(sql: string, statement: Statement): DbStatement {
    const wrapped: DbStatement = {
      bind: (...values) => wrap(sql, statement.bind(...values)),
      // D1's first() drops metadata. Its underlying query is the same as all().
      async first<T>() { return (record(sql, await statement.all()).results[0] ?? null) as T | null; },
      async all<T>() { return { results: record(sql, await statement.all()).results as T[] }; },
      async run() { return record(sql, await statement.run()); },
    };
    originals.set(wrapped, { sql, statement });
    return wrapped;
  }
  return {
    prepare: (sql) => wrap(sql, db.prepare(sql)),
    async batch(statements) {
      const batch = statements.map((statement) => {
        const original = originals.get(statement);
        if (!original) throw new Error('Untraced statement in D1 batch');
        return original;
      });
      const result = await db.batch(batch.map(({ statement }) => statement));
      return result.map((entry, i) => record(batch[i].sql, entry));
    },
  };
}

type TestEnv = Env & { TEST_JWKS: string };
let worker: ReturnType<typeof createWorker> | undefined;

export default {
  async fetch(request: Request, env: TestEnv, context: WorkerContext): Promise<Response> {
    worker ??= createWorker({
      fetchKeys: async () => ({ keys: (JSON.parse(env.TEST_JWKS) as { keys: PublicJwk[] }).keys, maxAgeSeconds: 3600 }),
    });
    const trace: D1Trace[] = [];
    const db = measure(env.DB as unknown as Database, trace) as unknown as Env['DB'];
    const measuredEnv = { ...env, DB: db };
    const scheduled = request.method === 'POST' && new URL(request.url).pathname === '/api/_test/scheduled';
    if (scheduled) await worker.scheduled({ scheduledTime: Date.now() }, measuredEnv);
    const pending: Promise<unknown>[] = [];
    const testContext: WorkerContext = {
      waitUntil(promise) {
        context.waitUntil(promise);
        pending.push(promise);
      },
    };
    const response = scheduled ? new Response(null, { status: 204 }) : await worker.fetch(request, measuredEnv, testContext);
    await Promise.all(pending);
    const wrapped = new Response(response.body, response);
    wrapped.headers.set('X-MCWorld-Test-D1', JSON.stringify(trace));
    return wrapped;
  },
};
