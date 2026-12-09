// A D1 subset over node:sqlite (in-memory), applying the real migrations.
// Approximation of workerd D1: same SQLite engine family, same statement API
// (prepare/bind/first/all/run with meta.changes, batch as one transaction, exec).
// Every call yields one macrotask before it executes, as real D1 I/O does, so requests
// started together really interleave at each statement. inFlight / maxInFlight record
// how many calls were waiting at once, so a test can assert that interleaving happened.

import { readFileSync } from 'node:fs';
import { DatabaseSync } from 'node:sqlite';
import type { SQLInputValue } from 'node:sqlite';
import { pathToFileURL } from 'node:url';
import { ACTIVATE_BROWSE_FIXTURE_SQL, migrationFiles } from '../../tools/parts/migration-statements.ts';

export const MIGRATION_URLS: URL[] = migrationFiles().map((file) => pathToFileURL(file));

type Executed = { results: Record<string, unknown>[]; changes: number };

function toSqlValue(value: unknown): SQLInputValue {
  if (value === undefined) throw new TypeError('D1_TYPE_ERROR: undefined cannot be bound');
  if (value === null || typeof value === 'number' || typeof value === 'string' || typeof value === 'bigint') return value;
  if (typeof value === 'boolean') return value ? 1 : 0;
  if (value instanceof Uint8Array) return value;
  throw new TypeError(`D1_TYPE_ERROR: unsupported bind value of type ${typeof value}`);
}

/** One macrotask, so other pending requests run before this statement does. */
export function macrotask(): Promise<void> {
  return new Promise<void>((resolve) => setImmediate(resolve));
}

export class SqliteD1Statement {
  #owner: SqliteD1;
  #sql: string;
  #params: SQLInputValue[];

  constructor(owner: SqliteD1, sql: string, params: SQLInputValue[] = []) {
    this.#owner = owner;
    this.#sql = sql;
    this.#params = params;
  }

  get sql(): string {
    return this.#sql;
  }

  bind(...values: unknown[]): SqliteD1Statement {
    return new SqliteD1Statement(this.#owner, this.#sql, values.map(toSqlValue));
  }

  executeSync(): Executed {
    const statement = this.#owner.raw.prepare(this.#sql);
    if (statement.columns().length > 0) {
      const rows = statement.all(...this.#params) as Record<string, unknown>[];
      return { results: rows.map((r) => ({ ...r })), changes: 0 };
    }
    const result = statement.run(...this.#params);
    return { results: [], changes: Number(result.changes) };
  }

  async first<T = Record<string, unknown>>(): Promise<T | null> {
    const row = (await this.#owner.track(() => this.executeSync())).results[0];
    return (row ?? null) as T | null;
  }

  async all<T = Record<string, unknown>>(): Promise<{ results: T[]; success: true; meta: { changes: number } }> {
    const executed = await this.#owner.track(() => this.executeSync());
    return { results: executed.results as T[], success: true, meta: { changes: executed.changes } };
  }

  async run(): Promise<{ results: unknown[]; success: true; meta: { changes: number } }> {
    const executed = await this.#owner.track(() => this.executeSync());
    return { results: executed.results, success: true, meta: { changes: executed.changes } };
  }
}

export class SqliteD1 {
  readonly raw: DatabaseSync;
  batches = 0;
  /** Calls started and not yet executed. */
  inFlight = 0;
  /** The highest inFlight seen; a test resets it to 0 before a concurrent burst. */
  maxInFlight = 0;
  /** The next this-many batches throw before executing (a transient D1 failure). */
  failBatches = 0;

  constructor() {
    this.raw = new DatabaseSync(':memory:');
    for (const url of MIGRATION_URLS) this.raw.exec(readFileSync(url, 'utf8'));
    this.raw.exec(ACTIVATE_BROWSE_FIXTURE_SQL);
  }

  /** Counts the call as in flight, yields a macrotask, then executes synchronously. */
  async track<T>(execute: () => T): Promise<T> {
    this.inFlight += 1;
    if (this.inFlight > this.maxInFlight) this.maxInFlight = this.inFlight;
    try {
      await macrotask();
      return execute();
    } finally {
      this.inFlight -= 1;
    }
  }

  prepare(sql: string): SqliteD1Statement {
    return new SqliteD1Statement(this, sql);
  }

  async batch(statements: SqliteD1Statement[]): Promise<Array<{ results: unknown[]; success: true; meta: { changes: number } }>> {
    // The yield is before BEGIN, never between BEGIN and COMMIT: the batch itself stays
    // synchronous on the one connection, so it is atomic as a D1 batch is.
    return this.track(() => {
      this.batches += 1;
      if (this.failBatches > 0) {
        this.failBatches -= 1;
        throw new Error('D1_ERROR: batch failed (test)');
      }
      this.raw.exec('BEGIN');
      try {
        const out = statements.map((s) => {
          const executed = s.executeSync();
          return { results: executed.results as unknown[], success: true as const, meta: { changes: executed.changes } };
        });
        this.raw.exec('COMMIT');
        return out;
      } catch (error) {
        this.raw.exec('ROLLBACK');
        throw error;
      }
    });
  }

  async exec(sql: string): Promise<{ count: number; duration: number }> {
    await macrotask();
    this.raw.exec(sql);
    return { count: 1, duration: 0 };
  }
}
