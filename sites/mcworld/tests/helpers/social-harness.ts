// The social test harness (DESIGN-SOCIAL 6.2), owned by package s1-core. It builds on
// createHarness(): before MOUNT.patch (router mode) a test-only router serves the social routes
// and every other path goes to the real Worker; after it (mounted mode, detected when the plain
// Worker answers GET /api/v1/social/rules with 200) every request goes to the real Worker.
// MCWORLD_SOCIAL_HARNESS=router|mounted forces a mode.

import assert from 'node:assert/strict';
import { existsSync, readFileSync } from 'node:fs';
import type { SQLInputValue } from 'node:sqlite';
import { createTokenVerifier } from '../../src/auth.ts';
import type { SocialRoute } from '../../src/social/types.ts';
import { createHarness, seenResponseTexts } from './harness.ts';
import type { CallOptions, CallResult, Harness } from './harness.ts';
import { composeSocialFetch } from './social-router.ts';
import { PROJECT_ID } from './tokens.ts';

export type SocialHarness = Harness & {
  mode: 'router' | 'mounted';
  publicId(uid: string): string;
  age(uid: string, ms: number): void;
  count(sql: string, ...binds: SQLInputValue[]): number;
};

const MIGRATION_0004 = new URL('../../migrations/0004_community.sql', import.meta.url);
const MIGRATION_0005 = new URL('../../migrations/0005_social.sql', import.meta.url);

/** The route modules of the social packages, by file and export name; those that exist are loaded. */
const ROUTE_MODULES: ReadonlyArray<{ file: string; exportName: string }> = [
  { file: 'meta-routes.ts', exportName: 'META_ROUTES' },
  { file: 'collections-routes.ts', exportName: 'COLLECTION_ROUTES' },
  { file: 'discussion-routes.ts', exportName: 'DISCUSSION_ROUTES' },
  { file: 'people-routes.ts', exportName: 'PEOPLE_ROUTES' },
  { file: 'viewer-routes.ts', exportName: 'VIEWER_ROUTES' },
];

async function loadRoutes(): Promise<SocialRoute[]> {
  const out: SocialRoute[] = [];
  for (const m of ROUTE_MODULES) {
    const fileUrl = new URL(`../../src/social/${m.file}`, import.meta.url);
    if (!existsSync(fileUrl)) continue;
    const mod = (await import(fileUrl.href)) as Record<string, unknown>;
    const routes = mod[m.exportName];
    assert.ok(Array.isArray(routes), `${m.file} does not export ${m.exportName}`);
    out.push(...(routes as SocialRoute[]));
  }
  return out;
}

type RawDb = Harness['db']['raw'];

function hasColumn(raw: RawDb, table: string, column: string): boolean {
  const rows = raw.prepare(`PRAGMA table_info(${table})`).all() as Array<{ name: string }>;
  return rows.some((row) => row.name === column);
}

function hasTable(raw: RawDb, table: string): boolean {
  return raw.prepare(`SELECT 1 AS x FROM sqlite_master WHERE type = 'table' AND name = ?`).get(table) !== undefined;
}

/** Applies 0004 (or its user columns as a shim) and 0005 when the harness database lacks them. */
export function applySocialMigrations(raw: RawDb): void {
  if (!hasColumn(raw, 'users', 'public_id')) {
    if (existsSync(MIGRATION_0004)) raw.exec(readFileSync(MIGRATION_0004, 'utf8'));
    else {
      raw.exec('ALTER TABLE users ADD COLUMN public_id TEXT; CREATE UNIQUE INDEX users_public_id ON users(public_id);');
    }
  }
  // 0004's other user column, read by the social item columns; absent only with the shim.
  if (!hasColumn(raw, 'users', 'official')) raw.exec('ALTER TABLE users ADD COLUMN official INTEGER NOT NULL DEFAULT 0;');
  if (!hasTable(raw, 'likes')) raw.exec(readFileSync(MIGRATION_0005, 'utf8'));
}

function backfillPublicIds(raw: RawDb): void {
  for (let attempt = 0; attempt < 3; attempt += 1) {
    try {
      raw.exec('UPDATE users SET public_id = lower(hex(randomblob(5))) WHERE public_id IS NULL');
      return;
    } catch {
      // A unique-index collision of two random ids: draw again.
    }
  }
}

export async function createSocialHarness(options: { adminUids?: string; routes?: readonly SocialRoute[] } = {}): Promise<SocialHarness> {
  const h = await createHarness({ adminUids: options.adminUids });
  const forced = process.env.MCWORLD_SOCIAL_HARNESS;
  let mode: 'router' | 'mounted';
  if (forced === 'router' || forced === 'mounted') mode = forced;
  else mode = (await h.call('GET', '/api/v1/social/rules')).status === 200 ? 'mounted' : 'router';
  applySocialMigrations(h.db.raw);

  const baseCall = h.call;
  let call: (method: string, path: string, opts?: CallOptions) => Promise<CallResult> = baseCall;
  if (mode === 'router') {
    const routes = options.routes ?? (await loadRoutes());
    const verifier = createTokenVerifier({ projectId: PROJECT_ID, fetchKeys: h.jwks.fetcher, now: () => h.clock.now });
    const adminUids = new Set(
      String(options.adminUids ?? 'admin-1')
        .split(',')
        .map((s) => s.trim())
        .filter((s) => s.length > 0),
    );
    const composed = composeSocialFetch({
      base: (request, env) => h.worker.fetch(request, env, { waitUntil: () => undefined }),
      routes,
      deps: { verifier: () => verifier, adminUids },
      now: () => h.clock.now,
    });
    call = async (method, path, opts = {}) => {
      const headers: Record<string, string> = { ...(opts.headers ?? {}) };
      const token = opts.token ?? (opts.as ? await h.tokenFor(opts.as) : undefined);
      if (token) headers.Authorization = `Bearer ${token}`;
      if (opts.origin) headers.Origin = opts.origin;
      let body: BodyInit | undefined = opts.rawBody;
      if (opts.body !== undefined) {
        body = JSON.stringify(opts.body);
        headers['Content-Type'] = 'application/json';
      }
      const request = new Request(`https://mcworld.metahz.ai${path}`, { method, headers, body });
      const response = await composed(request, h.env);
      const text = await response.text();
      seenResponseTexts.push(text);
      assert.ok(!/@example\.test/.test(text), `response to ${method} ${path} contains an email address`);
      let parsed: unknown = null;
      if ((response.headers.get('Content-Type') ?? '').startsWith('application/json') && text) parsed = JSON.parse(text);
      backfillPublicIds(h.db.raw);
      return { status: response.status, headers: response.headers, text, json: parsed };
    };
  }

  function publicId(uid: string): string {
    const read = () => (h.db.raw.prepare('SELECT public_id FROM users WHERE uid = ?').get(uid) as { public_id: string | null } | undefined);
    let row = read();
    assert.ok(row, `no account row for ${uid}`);
    if (row.public_id === null) {
      backfillPublicIds(h.db.raw);
      row = read();
    }
    assert.ok(row && row.public_id, `no public id for ${uid}`);
    return row.public_id;
  }

  function seedUser(uid: string, points = 0, name = `Seed ${uid}`): void {
    h.seedUser(uid, points, name);
    backfillPublicIds(h.db.raw);
  }

  async function seedItem(owner: string, fields: Parameters<Harness['seedItem']>[1] = {}): Promise<string> {
    const id = await h.seedItem(owner, fields);
    backfillPublicIds(h.db.raw);
    return id;
  }

  function age(uid: string, ms: number): void {
    h.db.raw.prepare('UPDATE users SET created_at = created_at - ? WHERE uid = ?').run(ms, uid);
  }

  function count(sql: string, ...binds: SQLInputValue[]): number {
    const row = h.db.raw.prepare(sql).get(...binds) as Record<string, unknown> | undefined;
    if (!row) return 0;
    const first = Object.values(row)[0];
    return Number(first ?? 0);
  }

  return { ...h, call, seedUser, seedItem, mode, publicId, age, count };
}
