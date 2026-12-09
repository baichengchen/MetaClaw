// Drives the exported Worker fetch handler with fakes for D1, R2, assets, keys and clock.

import assert from 'node:assert/strict';
import { createWorker } from '../../src/worker.ts';
import type { Env } from '../../src/worker.ts';
import type { EdgeCache } from '../../src/edge-cache.ts';
import { SqliteD1 } from './d1.ts';
import { MemoryR2 } from './r2.ts';
import { FakeJwks, PROJECT_ID, createTestKey, firebaseClaims, signToken } from './tokens.ts';
import type { TestKey } from './tokens.ts';

export const START_MS = Date.UTC(2026, 11, 2, 10, 0, 0, 0);
export const DAY_MS = 86_400_000;
export const UNIT_CELL_SCHEMA = 'metahz.unit-cell-project/1';
/**
 * A complete minimal PNG declaring width x height: the signature, IHDR, one IDAT with an empty body and
 * IEND (CRC fields zero; the Worker never reads them), 57 bytes. It passes the structural checks of
 * src/thumbs/raster-check.ts (migration 0007), which a bare signature and IHDR no longer do.
 */
export function pngHeader(width: number, height: number): Uint8Array<ArrayBuffer> {
  const bytes = new Uint8Array(57);
  bytes.set([0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a, 0, 0, 0, 13, 73, 72, 68, 82]);
  const view = new DataView(bytes.buffer);
  view.setUint32(16, width);
  view.setUint32(20, height);
  bytes.set([8, 6, 0, 0, 0], 24);
  bytes.set([0, 0, 0, 0, 73, 68, 65, 84], 33); // IDAT, length 0
  bytes.set([0, 0, 0, 0, 73, 69, 78, 68], 45); // IEND, length 0
  return bytes;
}
export const PNG_BYTES = pngHeader(64, 48);

export function unitCellPayload(extra: Record<string, unknown> = {}): string {
  return JSON.stringify({ schema: UNIT_CELL_SCHEMA, name: 'Test cell', cell: { period_mm: 5, layers: [{ kind: 'copper' }] }, ...extra });
}

export function uploadBody(extra: Record<string, unknown> = {}): Record<string, unknown> {
  return {
    kind: 'unit-cell',
    title: 'Square ring cell',
    description: 'A square ring for 28 GHz.',
    tags: ['ring', 'ka-band'],
    license: 'CC-BY-4.0',
    summary: { band: '28 GHz', period_mm: 5 },
    payload: unitCellPayload(),
    thumbnail_png_base64: null,
    remix_of: null,
    ...extra,
  };
}

export const CHUNK_CACHE = 'public, max-age=31536000, immutable';

/** Files the fake asset store holds; every other path gets the single-page fallback. */
export const ASSET_FILES: Readonly<Record<string, { type: string; body: string; headers?: Record<string, string> }>> = {
  '/main.js': { type: 'text/javascript; charset=utf-8', body: 'export const main = 1;\n' },
  '/main.css': { type: 'text/css; charset=utf-8', body: 'body{margin:0}\n' },
  '/chunks/app-ABCD1234.js': { type: 'text/javascript; charset=utf-8', body: 'export const chunk = 1;\n' },
  // As served when web/_headers is applied by the asset store.
  '/chunks/framed-EFGH5678.js': {
    type: 'text/javascript; charset=utf-8',
    body: 'export const framed = 1;\n',
    headers: {
      'X-Frame-Options': 'DENY',
      'Content-Security-Policy': "frame-ancestors 'none'",
      'X-Content-Type-Options': 'nosniff',
      'Referrer-Policy': 'strict-origin-when-cross-origin',
      'Cache-Control': 'public, max-age=31536000, immutable',
    },
  },
};

export type CallOptions = {
  as?: string;
  token?: string;
  body?: unknown;
  rawBody?: BodyInit;
  origin?: string;
  headers?: Record<string, string>;
};

export type CallResult = { status: number; headers: Headers; text: string; json: any };

/** Every response text seen by a harness, so a test can assert no email ever leaves the Worker. */
export const seenResponseTexts: string[] = [];

export type Harness = Awaited<ReturnType<typeof createHarness>>;

let sharedKey: TestKey | null = null;

export async function createHarness(options: { adminUids?: string; edgeCache?: EdgeCache } = {}) {
  sharedKey ??= await createTestKey('key-1');
  const key = sharedKey;
  const jwks = new FakeJwks([key.jwk]);
  const clock = { now: START_MS };
  const db = new SqliteD1();
  const r2 = new MemoryR2();
  const assetRequests: string[] = [];
  const env = {
    DB: db,
    ITEMS: r2,
    ASSETS: {
      // Models `not_found_handling: "single-page-application"`: a stored file answers with its
      // type, any other path answers 200 with the HTML page (ETag "index"). A matching
      // If-None-Match answers 304 with the served resource's type and no body; a method other
      // than GET or HEAD answers 405. Like the asset worker applying the `/chunks/*` rule of
      // web/_headers, every answer for a /chunks/ path carries the immutable Cache-Control,
      // whatever its status.
      fetch: async (request: Request) => {
        const pathname = new URL(request.url).pathname;
        assetRequests.push(pathname);
        const chunkRule: Record<string, string> = pathname.startsWith('/chunks/') ? { 'Cache-Control': CHUNK_CACHE } : {};
        if (request.method !== 'GET' && request.method !== 'HEAD') {
          return new Response('Method Not Allowed', { status: 405, headers: { 'Content-Type': 'text/plain', ...chunkRule } });
        }
        const file = ASSET_FILES[pathname];
        const head = request.method === 'HEAD';
        const type = file ? file.type : 'text/html';
        const etag = file ? `"${pathname}"` : '"index"';
        const base = { 'Content-Type': type, ETag: etag, 'Cache-Control': 'public, max-age=0, must-revalidate', ...(file?.headers ?? {}), ...chunkRule };
        if (request.headers.get('If-None-Match') === etag) return new Response(null, { status: 304, headers: base });
        return new Response(head ? null : file ? file.body : '<!doctype html><title>MCWorld</title>', { headers: base });
      },
    },
    FIREBASE_PROJECT_ID: PROJECT_ID,
    STUDIO_ORIGIN: 'https://metahz.ai',
    ADMIN_UIDS: options.adminUids ?? 'admin-1',
  } as unknown as Env;
  let counter = 0;
  const worker = createWorker({
    fetchKeys: jwks.fetcher,
    edgeCache: options.edgeCache,
    now: () => clock.now,
    random: (bytes) => {
      // Deterministic but distinct: a counter spread over the bytes plus Math.random noise.
      counter += 1;
      crypto.getRandomValues(bytes);
      bytes[0] = counter & 0xff;
      bytes[1] = (counter >> 8) & 0xff;
      return bytes;
    },
  });

  async function tokenFor(uid: string, extra: Record<string, unknown> = {}): Promise<string> {
    return signToken(key, firebaseClaims(uid, clock.now, extra));
  }

  async function call(method: string, path: string, opts: CallOptions = {}): Promise<CallResult> {
    const headers: Record<string, string> = { ...(opts.headers ?? {}) };
    const token = opts.token ?? (opts.as ? await tokenFor(opts.as) : undefined);
    if (token) headers.Authorization = `Bearer ${token}`;
    if (opts.origin) headers.Origin = opts.origin;
    let body: BodyInit | undefined = opts.rawBody;
    if (opts.body !== undefined) {
      body = JSON.stringify(opts.body);
      headers['Content-Type'] = 'application/json';
    }
    const request = new Request(`https://mcworld.metahz.ai${path}`, { method, headers, body });
    const pending: Promise<unknown>[] = [];
    const response = await worker.fetch(request, env, { waitUntil: (task) => { pending.push(task); } });
    const text = await response.text();
    await Promise.all(pending);
    seenResponseTexts.push(text);
    assert.ok(!/@example\.test/.test(text), `response to ${method} ${path} contains an email address`);
    let parsed: unknown = null;
    if ((response.headers.get('Content-Type') ?? '').startsWith('application/json') && text) parsed = JSON.parse(text);
    return { status: response.status, headers: response.headers, text, json: parsed };
  }

  /** Inserts a user row directly with a ledger row making up its points. */
  function seedUser(uid: string, points = 0, name = `Seed ${uid}`): void {
    db.raw.prepare('INSERT OR IGNORE INTO users (uid, display_name, points, created_at) VALUES (?, ?, 0, ?)').run(uid, name, clock.now);
    if (points !== 0) {
      db.raw
        .prepare(`INSERT INTO points_ledger (uid, delta, reason, item_id, created_at) VALUES (?, ?, 'seed', NULL, ?)`)
        .run(uid, points, clock.now);
      db.raw.prepare('UPDATE users SET points = (SELECT SUM(delta) FROM points_ledger WHERE uid = ?) WHERE uid = ?').run(uid, uid);
    }
  }

  let seedCounter = 0;
  /** Inserts a published item directly (no quota, no points) and stores its payload. */
  async function seedItem(owner: string, fields: Partial<{ title: string; description: string; tags: string[]; status: string; createdAt: number; downloads: number; thumbnail: boolean }> = {}): Promise<string> {
    seedUser(owner);
    seedCounter += 1;
    const alphabet = '0123456789abcdefghjkmnpqrstvwxyz';
    let n = seedCounter;
    let id = '';
    for (let i = 0; i < 10; i += 1) {
      id = alphabet[n % 32] + id;
      n = Math.floor(n / 32);
    }
    id = 's' + id.slice(1);
    db.raw
      .prepare(
        `INSERT INTO items (id, owner_uid, kind, schema, title, description, tags, license, summary, payload_bytes,
           has_thumbnail, remix_of, status, downloads, created_at, updated_at)
         VALUES (?, ?, 'unit-cell', ?, ?, ?, ?, 'CC0-1.0', '{}', ?, ?, NULL, ?, ?, ?, ?)`,
      )
      .run(
        id,
        owner,
        UNIT_CELL_SCHEMA,
        fields.title ?? `Seeded item ${seedCounter}`,
        fields.description ?? '',
        JSON.stringify(fields.tags ?? []),
        unitCellPayload().length,
        fields.thumbnail ? 1 : 0,
        fields.status ?? 'published',
        fields.downloads ?? 0,
        fields.createdAt ?? clock.now + seedCounter,
        clock.now,
      );
    await r2.put(`items/${id}/payload.json`, unitCellPayload({ name: `seed ${id}` }));
    if (fields.thumbnail) await r2.put(`items/${id}/thumbnail.png`, PNG_BYTES);
    return id;
  }

  function points(uid: string): number {
    const row = db.raw.prepare('SELECT points FROM users WHERE uid = ?').get(uid) as { points: number } | undefined;
    return row ? Number(row.points) : 0;
  }

  return { worker, env, db, r2, clock, jwks, key, assetRequests, tokenFor, call, seedUser, seedItem, points };
}
