// The real Worker in local workerd (Miniflare) with a real D1 and R2 binding and the real
// migrations. No network: cf data off, telemetry off, nothing remote. The node:sqlite fake
// cannot show D1-only behaviour (for example its 50-byte LIKE pattern limit), so these
// cases run here as well.
//
// The Worker is bundled with esbuild from a TEST entry (tests/helpers/workerd-entry.ts)
// that calls createWorker({ fetchKeys }) with a key set passed in the test-only binding
// TEST_JWKS; tokens are signed in this process as in tests/helpers/tokens.ts.

import assert from 'node:assert/strict';
import { mkdirSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from 'node:fs';
import { createRequire } from 'node:module';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { fileURLToPath } from 'node:url';
import { after, before, test } from 'node:test';
import { ACTIVATE_BROWSE_FIXTURE_SQL, migrationStatements as statementsOf } from '../tools/parts/migration-statements.ts';
import { MIGRATION_URLS } from './helpers/d1.ts';
import { UNIT_CELL_SCHEMA, unitCellPayload, uploadBody } from './helpers/harness.ts';
import { PROJECT_ID, createTestKey, firebaseClaims, signToken } from './helpers/tokens.ts';
import type { TestKey } from './helpers/tokens.ts';

const siteRequire = createRequire(new URL('../../../demos/metaRayBan_antenna/site/package.json', import.meta.url));
const esbuild = siteRequire('esbuild');
const { Miniflare, convertV4MiniflareOptions } = siteRequire('miniflare');

const ENTRY = new URL('./helpers/workerd-entry.ts', import.meta.url);

type D1Stmt = { bind(...values: unknown[]): D1Stmt; first<T>(): Promise<T | null>; run(): Promise<unknown> };
type D1Like = { prepare(sql: string): D1Stmt; batch(statements: D1Stmt[]): Promise<unknown[]> };

let mf: any;
let assetsDir = '';
let db: D1Like;
let key: TestKey;
let seq = 0;

/** The migrations as single statements (comments removed), applied in one batch. */
function migrationStatements(): string[] {
  return [...MIGRATION_URLS.flatMap((url) => statementsOf(readFileSync(url, 'utf8'))), ACTIVATE_BROWSE_FIXTURE_SQL];
}

/** run_worker_first and not_found_handling exactly as wrangler.jsonc sets them. */
function wranglerAssets(): { run_worker_first: string[]; not_found_handling: string } {
  const text = readFileSync(new URL('../wrangler.jsonc', import.meta.url), 'utf8');
  return JSON.parse(text.split('\n').filter((line) => !/^\s*\/\//.test(line)).join('\n')).assets;
}

/**
 * A small asset directory: a page, the entry script and style, one chunk, and the real
 * web/_headers plus one test-only rule on the chunk that the Worker never sets, so the test
 * can see whether _headers is applied to an answer the Worker fetched through ASSETS.
 */
function writeAssets(): string {
  const dir = mkdtempSync(join(tmpdir(), 'mcworld-assets-'));
  mkdirSync(join(dir, 'chunks'));
  writeFileSync(join(dir, 'index.html'), '<!doctype html><title>MCWorld</title>');
  writeFileSync(join(dir, 'main.js'), 'export const main = 1;');
  writeFileSync(join(dir, 'main.css'), 'body{margin:0}');
  writeFileSync(join(dir, 'chunks', 'app-ABCD1234.js'), 'export const chunk = 1;');
  const headers = readFileSync(new URL('../web/_headers', import.meta.url), 'utf8');
  writeFileSync(join(dir, '_headers'), `${headers}\n/chunks/app-ABCD1234.js\n  X-Test-Headers-File: applied\n`);
  return dir;
}

before(async () => {
  key = await createTestKey('workerd-key');
  assetsDir = writeAssets();
  const assets = wranglerAssets();
  const built = await esbuild.build({
    entryPoints: [fileURLToPath(ENTRY)],
    bundle: true,
    format: 'esm',
    platform: 'neutral',
    target: 'es2022',
    write: false,
    logLevel: 'silent',
  });
  const script: string = built.outputFiles[0].text;
  mf = new Miniflare(
    convertV4MiniflareOptions({
      modules: true,
      script,
      compatibilityDate: '2026-09-01',
      d1Databases: ['DB'],
      r2Buckets: ['ITEMS'],
      assets: {
        directory: assetsDir,
        binding: 'ASSETS',
        run_worker_first: assets.run_worker_first,
        routerConfig: { has_user_worker: true },
        assetConfig: { not_found_handling: assets.not_found_handling },
      },
      bindings: {
        FIREBASE_PROJECT_ID: PROJECT_ID,
        STUDIO_ORIGIN: 'https://metahz.ai',
        ADMIN_UIDS: 'workerd-admin',
        TEST_JWKS: JSON.stringify({ keys: [key.jwk] }),
      },
      cf: false,
      telemetry: { enabled: false },
    }),
  );
  db = (await mf.getD1Database('DB')) as D1Like;
  await db.batch(migrationStatements().map((sql) => db.prepare(sql)));
});

after(async () => {
  await mf?.dispose();
  if (assetsDir) rmSync(assetsDir, { recursive: true, force: true });
});

async function call(method: string, path: string, opts: { as?: string; body?: unknown } = {}): Promise<{ status: number; json: any; text: string }> {
  const headers: Record<string, string> = {};
  if (opts.as) headers.Authorization = `Bearer ${await signToken(key, firebaseClaims(opts.as, Date.now()))}`;
  let body: string | undefined;
  if (opts.body !== undefined) {
    body = JSON.stringify(opts.body);
    headers['Content-Type'] = 'application/json';
  }
  const response = await mf.dispatchFetch(`http://localhost${path}`, { method, headers, body });
  const text: string = await response.text();
  let json: unknown = null;
  try {
    json = JSON.parse(text);
  } catch {
    json = null;
  }
  return { status: response.status, json, text };
}

/** A published item written straight into D1 and R2, with a distinct 10-character id. */
async function seedItem(owner: string, description = ''): Promise<string> {
  seq += 1;
  const id = `w${String(seq).padStart(9, '0')}`;
  const now = Date.now();
  await db.batch([
    db.prepare(`INSERT OR IGNORE INTO users (uid, display_name, points, created_at) VALUES (?, ?, 0, ?)`).bind(owner, `Seed ${owner}`, now),
    db
      .prepare(
        `INSERT INTO items (id, owner_uid, kind, schema, title, description, tags, license, summary, payload_bytes,
           has_thumbnail, remix_of, status, downloads, created_at, updated_at)
         VALUES (?, ?, 'unit-cell', ?, ?, ?, '[]', 'CC0-1.0', '{}', 10, 0, NULL, 'published', 0, ?, ?)`,
      )
      .bind(id, owner, UNIT_CELL_SCHEMA, `Workerd item ${seq}`, description, now, now),
  ]);
  const bucket = await mf.getR2Bucket('ITEMS');
  await bucket.put(`items/${id}/payload.json`, unitCellPayload({ name: `workerd ${id}` }));
  return id;
}

async function pointsAndLedger(uid: string): Promise<[number, number]> {
  const user = await db.prepare('SELECT points FROM users WHERE uid = ?').bind(uid).first<{ points: number }>();
  const ledger = await db.prepare('SELECT COALESCE(SUM(delta), 0) AS s FROM points_ledger WHERE uid = ?').bind(uid).first<{ s: number }>();
  return [Number(user?.points ?? 0), Number(ledger?.s ?? 0)];
}

test('reports queue, dismiss and remove on workerd D1', async () => {
  const item = await seedItem('report-owner');
  const endpoint = '/api/v1/admin/reports';
  const admin = { as: 'workerd-admin' };
  for (const reporter of ['first-reporter', 'second-reporter']) {
    const result = await call('POST', `/api/v1/items/${item}/report`, { as: reporter, body: { reason: 'Check this design' } });
    assert.equal(result.status, 200, result.text);
  }

  const queue = await call('GET', endpoint, admin);
  assert.equal(queue.status, 200, queue.text);
  assert.equal(queue.json.reports.length, 2);
  const [first, second] = queue.json.reports;
  const dismissed = await call('POST', `${endpoint}/${first.id}/dismiss`, admin);
  assert.equal(dismissed.status, 200, dismissed.text);
  const removed = await call('POST', `/api/v1/admin/items/${item}/remove`, admin);
  assert.equal(removed.status, 200, removed.text);
  assert.deepEqual((await call('GET', endpoint, admin)).json, { reports: [], next_cursor: null });

  for (const [id, expected] of [[first.id, 'dismissed'], [second.id, 'removed']]) {
    const row = await db.prepare('SELECT resolution FROM reports WHERE id = ?').bind(id).first<{ resolution: string }>();
    assert.equal(row?.resolution, expected);
  }
});

test('workerd D1: searches of 100 ASCII, 100 CJK and 100 underscore characters answer 200 (C9)', async () => {
  const ascii = 'a'.repeat(100);
  const cjk = '中'.repeat(100);
  const under = '_'.repeat(100);
  const match = await seedItem('search-owner', `${ascii} ${cjk} ${under}`);
  await seedItem('search-owner', 'nothing to find');
  for (const q of [ascii, cjk, under, ascii.toUpperCase()]) {
    const r = await call('GET', `/api/v1/items?q=${encodeURIComponent(q)}`);
    assert.equal(r.status, 200, `${q.slice(0, 4)}x${[...q].length}: ${r.text}`);
    assert.deepEqual(r.json.items.map((it: { id: string }) => it.id), [match]);
  }
  const none = await call('GET', `/api/v1/items?q=${'b'.repeat(100)}`);
  assert.deepEqual([none.status, none.json.items.length], [200, 0]);
});

test('workerd D1: concurrent downloads of distinct items by a level-1 account admit exactly 5', async () => {
  const items: string[] = [];
  for (let i = 0; i < 9; i += 1) items.push(await seedItem('dl-owner'));
  const results = await Promise.all(items.map((id) => call('POST', `/api/v1/items/${id}/download`, { as: 'dl-reader' })));
  const statuses = results.map((r) => r.status);
  assert.equal(statuses.filter((s) => s === 200).length, 5, statuses.join(','));
  assert.equal(statuses.filter((s) => s === 429).length, 4, statuses.join(','));
  const events = await db.prepare(`SELECT COUNT(*) AS n FROM download_events WHERE uid = 'dl-reader'`).first<{ n: number }>();
  assert.equal(Number(events?.n), 5);
  const [points, ledger] = await pointsAndLedger('dl-reader');
  assert.deepEqual([points, ledger], [5, 5]);
});

test('workerd D1: concurrent uploads at level 1 admit exactly 1', async () => {
  const results = await Promise.all(
    Array.from({ length: 6 }, (_, i) => call('POST', '/api/v1/items', { as: 'up-maker', body: uploadBody({ title: `Workerd upload ${i}` }) })),
  );
  const statuses = results.map((r) => r.status);
  assert.equal(statuses.filter((s) => s === 201).length, 1, statuses.join(','));
  assert.equal(statuses.filter((s) => s === 429).length, 5, statuses.join(','));
  const items = await db.prepare(`SELECT COUNT(*) AS n FROM items WHERE owner_uid = 'up-maker'`).first<{ n: number }>();
  assert.equal(Number(items?.n), 1);
  const [points, ledger] = await pointsAndLedger('up-maker');
  assert.deepEqual([points, ledger], [2, 2]);
});

test('workerd D1: two simultaneous redemptions of one ticket, exactly one succeeds', async () => {
  const item = await seedItem('tk-owner');
  const ticket = await call('POST', `/api/v1/items/${item}/open-ticket`, { as: 'tk-reader' });
  assert.equal(ticket.status, 200, ticket.text);
  const path = `/api/v1/items/${item}/payload?ticket=${ticket.json.ticket}`;
  const [a, b] = await Promise.all([call('GET', path), call('GET', path)]);
  assert.deepEqual([a.status, b.status].sort(), [200, 403]);
  const ok = a.status === 200 ? a : b;
  assert.equal(JSON.parse(ok.text).schema, UNIT_CELL_SCHEMA);
});

test('workerd assets: missing chunks answer 404, other paths fall back, _headers reaches chunks fetched through ASSETS', async () => {
  const fetchRaw = async (method: string, path: string, headers: Record<string, string> = {}) => {
    const r = await mf.dispatchFetch(`http://localhost${path}`, { method, headers, redirect: 'manual' });
    return { status: r.status as number, headers: r.headers as Headers, text: (await r.text()) as string };
  };
  const SECURITY: Record<string, string> = {
    'X-Frame-Options': 'DENY',
    'Content-Security-Policy': "frame-ancestors 'none'",
    'X-Content-Type-Options': 'nosniff',
    'Referrer-Policy': 'strict-origin-when-cross-origin',
  };
  for (const method of ['GET', 'HEAD']) {
    const r = await fetchRaw(method, '/chunks/old-ABCDEF12.js');
    assert.equal(r.status, 404, method);
    assert.equal(r.headers.get('Content-Type'), 'text/plain; charset=utf-8');
    assert.equal(r.headers.get('Cache-Control'), 'no-store');
    assert.equal(r.headers.get('X-Content-Type-Options'), 'nosniff');
    assert.equal(r.text, method === 'GET' ? 'Not found.\n' : '');
  }
  // (a) A conditional GET for a missing chunk carrying the page's ETag still answers 404.
  const root = await fetchRaw('GET', '/');
  const rootTag = root.headers.get('ETag');
  assert.ok(rootTag, 'the page has an ETag');
  const stale = await fetchRaw('GET', '/chunks/old-ABCDEF12.js', { 'If-None-Match': rootTag });
  assert.equal(stale.status, 404);
  assert.equal(stale.headers.get('Cache-Control'), 'no-store');
  // Pages and missing files outside /chunks/ get the HTML page, with web/_headers applied.
  for (const path of ['/item/abcdefghjk', '/gone.js', '/gone.css']) {
    const r = await fetchRaw('GET', path);
    assert.equal(r.status, 200, path);
    assert.match(r.text, /MCWorld/, path);
    for (const [name, value] of Object.entries(SECURITY)) assert.equal(r.headers.get(name), value, `${path} ${name}`);
  }
  // (d) Entry files are asset-first and carry the four headers from web/_headers.
  for (const [path, body] of [['/main.js', 'export const main = 1;'], ['/main.css', 'body{margin:0}']]) {
    const r = await fetchRaw('GET', path);
    assert.equal(r.status, 200, path);
    assert.equal(r.text, body, path);
    for (const [name, value] of Object.entries(SECURITY)) assert.equal(r.headers.get(name), value, `${path} ${name}`);
    assert.doesNotMatch(r.headers.get('Cache-Control') ?? '', /immutable/, path);
  }
  // An existing chunk: _headers applied through ASSETS (the test-only rule), immutable cache.
  const chunk = await fetchRaw('GET', '/chunks/app-ABCD1234.js');
  assert.equal(chunk.status, 200);
  assert.equal(chunk.text, 'export const chunk = 1;');
  assert.equal(chunk.headers.get('X-Test-Headers-File'), 'applied');
  assert.equal(chunk.headers.get('Cache-Control'), 'public, max-age=31536000, immutable');
  for (const [name, value] of Object.entries(SECURITY)) assert.equal(chunk.headers.get(name), value, name);
  // (b) A conditional GET of an existing chunk answers 304 with the immutable cache.
  const chunkTag = chunk.headers.get('ETag');
  assert.ok(chunkTag, 'the chunk has an ETag');
  const notModified = await fetchRaw('GET', '/chunks/app-ABCD1234.js', { 'If-None-Match': chunkTag });
  assert.equal(notModified.status, 304);
  assert.equal(notModified.headers.get('Cache-Control'), 'public, max-age=31536000, immutable');
  // (c) Any other status on a chunk path is not cached as immutable.
  for (const [method, path] of [['POST', '/chunks/x.js'], ['GET', '/chunks//app-ABCD1234.js']]) {
    const r = await fetchRaw(method, path);
    assert.notEqual(r.status, 200, `${method} ${path}`);
    assert.notEqual(r.status, 304, `${method} ${path}`);
    assert.equal(r.headers.get('Cache-Control'), 'no-store', `${method} ${path} (${r.status})`);
  }
  const api = await fetchRaw('HEAD', '/api/v1/levels');
  assert.deepEqual([api.status, api.text, api.headers.get('Content-Type')], [200, '', 'application/json; charset=utf-8']);
});

test('facets and makers answer on local workerd', async () => {
  const item = await seedItem('facet-owner');
  await db.batch([
    db.prepare(`UPDATE items SET tags = '["ris","mmwave"]', featured_at = ? WHERE id = ?`).bind(Date.now(), item),
    db.prepare(`UPDATE users SET public_id = 'ffffffffff', official = 1 WHERE uid = 'facet-owner'`),
  ]);
  const facets = await call('GET', '/api/v1/facets?official=1');
  assert.equal(facets.status, 200, facets.text);
  assert.equal(facets.json.total, 1);
  assert.deepEqual(facets.json.tags, [{ tag: 'mmwave', count: 1 }, { tag: 'ris', count: 1 }]);
  const trending = await call('GET', '/api/v1/items?sort=trending&tag=ris');
  assert.deepEqual([trending.status, trending.json.items.map((it: { id: string }) => it.id)], [200, [item]]);
  const featured = await call('GET', '/api/v1/items?sort=featured&official=1');
  assert.deepEqual(featured.json.items.map((it: { id: string }) => it.id), [item]);
  const maker = await call('GET', '/api/v1/makers/ffffffffff');
  assert.equal(maker.status, 200, maker.text);
  assert.equal(maker.json.maker.designs, 1);
  const search = await call('GET', '/api/v1/makers?q=facet');
  assert.deepEqual(search.json.makers.map((m: { id: string }) => m.id), ['ffffffffff']);
});
