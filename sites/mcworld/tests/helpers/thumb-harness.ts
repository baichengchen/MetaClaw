// The thumbnail test harness (lane mcwthumb), on createHarness(). Before MOUNT-THUMBS.patch (router mode)
// a test-only router serves THUMB_ROUTES through mountThumbs with the Worker's sign-in rules and every
// other path goes to the real Worker; after it (mounted mode, detected when the plain Worker answers
// PUT /api/v1/items/<id>/cover with anything but 404 or 405) every request goes to the real Worker.
// MCWORLD_THUMB_HARNESS=router|mounted forces a mode. Migration 0007 is applied when the database lacks it.

import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import type { SQLInputValue } from 'node:sqlite';
import { KeyFetchError, TokenError, bearerToken, createTokenVerifier } from '../../src/auth.ts';
import { ApiError, errorResponse, preflight, withCors, withoutBody } from '../../src/http.ts';
import { THUMB_ROUTES, mountThumbs } from '../../src/thumbs/mount.ts';
import type { ThumbContext, ThumbHost } from '../../src/thumbs/mount.ts';
import type { Bucket, Db } from '../../src/store.ts';
import type { Env } from '../../src/worker.ts';
import { createHarness, seenResponseTexts } from './harness.ts';
import type { CallOptions, CallResult, Harness } from './harness.ts';
import { PROJECT_ID } from './tokens.ts';

export const MIGRATION_0007 = new URL('../../migrations/0007_thumbnails.sql', import.meta.url);

export type ThumbHarness = Harness & {
  mode: 'router' | 'mounted';
  count(sql: string, ...binds: SQLInputValue[]): number;
  row(sql: string, ...binds: SQLInputValue[]): Record<string, unknown> | undefined;
  /** Inserts a row of any kind directly (no image unless asked) and stores its design file. */
  seedKindItem(owner: string, fields: SeedKind): Promise<string>;
  /** A request through the same path as call(), with raw bytes. */
  send(method: string, path: string, opts: { as?: string; body?: BodyInit; headers?: Record<string, string> }): Promise<Response>;
};

export type SeedKind = {
  kind: string;
  format?: 'json' | 'toml' | 'binary';
  fileName?: string | null;
  file?: Uint8Array | string;
  summary?: Record<string, string | number>;
  status?: string;
  hasThumbnail?: 0 | 1;
  thumbnailType?: string | null;
  thumbnailSource?: string | null;
  thumbnailGenerator?: number | null;
  thumbnailRev?: number;
  storeImage?: { key: string; bytes: Uint8Array; contentType: string };
};

type RawDb = Harness['db']['raw'];

function hasColumn(raw: RawDb, table: string, column: string): boolean {
  return (raw.prepare(`PRAGMA table_info(${table})`).all() as Array<{ name: string }>).some((r) => r.name === column);
}

/** Applies 0007 unless the database already has its columns. */
export function applyThumbMigration(raw: RawDb): void {
  if (!hasColumn(raw, 'items', 'thumbnail_type')) raw.exec(readFileSync(MIGRATION_0007, 'utf8'));
}

function keysUnavailable(): ApiError {
  return new ApiError('unavailable', 'Sign-in could not be checked; try again shortly.', {}, { 'Retry-After': '15' });
}

/** The routes' host exactly as worker.ts decides sign-in (requireAuth) and administrators. */
function testHost(request: Request, verifier: ReturnType<typeof createTokenVerifier>, admins: ReadonlySet<string>): ThumbHost {
  return {
    async signedInUid() {
      const token = bearerToken(request);
      if (!token) throw new ApiError('unauthenticated', 'Sign in to continue.');
      try {
        return (await verifier.verify(token)).uid;
      } catch (error) {
        if (error instanceof TokenError) throw new ApiError('unauthenticated', 'Your sign-in has expired; sign in again.');
        if (error instanceof KeyFetchError) throw keysUnavailable();
        throw error;
      }
    },
    isAdmin: (uid) => admins.has(uid),
  };
}

function composeThumbFetch(args: {
  base: (request: Request, env: Env) => Promise<Response>;
  verifier: ReturnType<typeof createTokenVerifier>;
  admins: ReadonlySet<string>;
  now: () => number;
}): (request: Request, env: Env) => Promise<Response> {
  type C = ThumbContext;
  const routes = mountThumbs<C>(THUMB_ROUTES, (c) => testHost(c.request, args.verifier, args.admins));
  return async (request, env) => {
    const url = new URL(request.url);
    const found = routes.map((r) => ({ r, match: r.pattern.exec(url.pathname) })).find((x) => x.match !== null);
    if (!found || !found.match) return args.base(request, env);
    const origin = request.headers.get('Origin');
    const methods: string[] = [];
    for (const m of Object.keys(found.r.methods)) {
      methods.push(m);
      if (m === 'GET') methods.push('HEAD');
    }
    let response: Response;
    try {
      if (request.method === 'OPTIONS') response = preflight(origin, methods);
      else {
        const method = request.method === 'HEAD' ? 'GET' : request.method;
        const handler = Object.prototype.hasOwnProperty.call(found.r.methods, method) ? found.r.methods[method] : undefined;
        if (!handler) throw new ApiError('method_not_allowed', `Use ${methods.join(' or ')} for this address.`, {}, { Allow: [...methods, 'OPTIONS'].join(', ') });
        const params = found.match.slice(1).map((p) => {
          try {
            return decodeURIComponent(p);
          } catch {
            return '';
          }
        });
        response = withCors(await handler({ request, url, db: env.DB as unknown as Db, bucket: env.ITEMS as unknown as Bucket, params, now: args.now() }), origin);
      }
    } catch (error) {
      if (error instanceof ApiError) response = withCors(errorResponse(error), origin);
      else {
        console.error('mcworld: unexpected error', error instanceof Error ? error.message : String(error));
        response = withCors(errorResponse(new ApiError('internal', 'Something went wrong; please try again.')), origin);
      }
    }
    return request.method === 'HEAD' ? withoutBody(response) : response;
  };
}

let seedCounter = 0;

export async function createThumbHarness(options: { adminUids?: string } = {}): Promise<ThumbHarness> {
  const h = await createHarness({ adminUids: options.adminUids });
  applyThumbMigration(h.db.raw);
  const forced = process.env.MCWORLD_THUMB_HARNESS;
  let mode: 'router' | 'mounted';
  if (forced === 'router' || forced === 'mounted') mode = forced;
  else {
    const probe = await h.call('PUT', '/api/v1/items/0000000000/cover');
    mode = probe.status === 404 || probe.status === 405 ? 'router' : 'mounted';
  }
  const admins = new Set(String(options.adminUids ?? 'admin-1').split(',').map((s) => s.trim()).filter((s) => s.length > 0));
  const verifier = createTokenVerifier({ projectId: PROJECT_ID, fetchKeys: h.jwks.fetcher, now: () => h.clock.now });
  const base = (request: Request, env: Env) => h.worker.fetch(request, env, { waitUntil: () => undefined });
  const fetcher = mode === 'router' ? composeThumbFetch({ base, verifier, admins, now: () => h.clock.now }) : base;

  async function send(method: string, path: string, opts: { as?: string; body?: BodyInit; headers?: Record<string, string> } = {}): Promise<Response> {
    const headers: Record<string, string> = { ...(opts.headers ?? {}) };
    if (opts.as) headers.Authorization = `Bearer ${await h.tokenFor(opts.as)}`;
    return fetcher(new Request(`https://mcworld.metahz.ai${path}`, { method, headers, body: opts.body }), h.env);
  }

  async function call(method: string, path: string, opts: CallOptions = {}): Promise<CallResult> {
    const headers: Record<string, string> = { ...(opts.headers ?? {}) };
    const token = opts.token ?? (opts.as ? await h.tokenFor(opts.as) : undefined);
    if (token) headers.Authorization = `Bearer ${token}`;
    if (opts.origin) headers.Origin = opts.origin;
    let body: BodyInit | undefined = opts.rawBody;
    if (opts.body !== undefined) {
      body = JSON.stringify(opts.body);
      headers['Content-Type'] = 'application/json';
    }
    const response = await fetcher(new Request(`https://mcworld.metahz.ai${path}`, { method, headers, body }), h.env);
    const text = await response.text();
    seenResponseTexts.push(text);
    let parsed: unknown = null;
    if ((response.headers.get('Content-Type') ?? '').startsWith('application/json') && text) parsed = JSON.parse(text);
    return { status: response.status, headers: response.headers, text, json: parsed };
  }

  function row(sql: string, ...binds: SQLInputValue[]): Record<string, unknown> | undefined {
    const r = h.db.raw.prepare(sql).get(...binds) as Record<string, unknown> | undefined;
    return r ? { ...r } : undefined;
  }

  function count(sql: string, ...binds: SQLInputValue[]): number {
    const r = row(sql, ...binds);
    return r ? Number(Object.values(r)[0] ?? 0) : 0;
  }

  async function seedKindItem(owner: string, f: SeedKind): Promise<string> {
    h.seedUser(owner);
    seedCounter += 1;
    const alphabet = '0123456789abcdefghjkmnpqrstvwxyz';
    let n = seedCounter;
    let id = '';
    for (let i = 0; i < 9; i += 1) {
      id = alphabet[n % 32] + id;
      n = Math.floor(n / 32);
    }
    id = 't' + id;
    const format = f.format ?? (f.kind === 'unit-cell' || f.kind === 'metasurface-scene' || f.kind === 'filter-draft' ? 'json' : 'binary');
    const file = typeof f.file === 'string' ? new TextEncoder().encode(f.file) : (f.file ?? new Uint8Array(0));
    const fileName = format === 'json' ? null : (f.fileName ?? 'design.bin');
    h.db.raw
      .prepare(
        `INSERT INTO items (id, owner_uid, kind, schema, title, description, tags, license, summary, payload_bytes,
           has_thumbnail, remix_of, status, downloads, created_at, updated_at, format, file_name,
           thumbnail_type, thumbnail_source, thumbnail_generator, thumbnail_rev)
         VALUES (?, ?, ?, ?, ?, '', '[]', 'CC0-1.0', ?, ?, ?, NULL, ?, 0, ?, ?, ?, ?, ?, ?, ?, ?)`,
      )
      .run(
        id, owner, f.kind, `metahz.seed/${f.kind}`, `Seeded ${f.kind}`, JSON.stringify(f.summary ?? {}), file.byteLength,
        f.hasThumbnail ?? 0, f.status ?? 'published', h.clock.now + seedCounter, h.clock.now, format, fileName,
        f.thumbnailType ?? null, f.thumbnailSource ?? null, f.thumbnailGenerator ?? null, f.thumbnailRev ?? 0,
      );
    if (format === 'json') await h.r2.put(`items/${id}/payload.json`, file);
    else if (f.kind === 'aedt-project') await h.r2.put(`items/${id}/payload.aedt`, file, { customMetadata: { fileName: fileName ?? 'p.aedt' } });
    else await h.r2.put(`items/${id}/design.${(fileName ?? 'x.bin').split('.').pop()!.toLowerCase()}`, file, { customMetadata: { fileName: fileName ?? 'x.bin' } });
    if (f.storeImage) await h.r2.put(f.storeImage.key, f.storeImage.bytes, { httpMetadata: { contentType: f.storeImage.contentType } });
    return id;
  }

  assert.ok(mode === 'router' || mode === 'mounted');
  return { ...h, call, send, mode, count, row, seedKindItem };
}

/** Envelope of the file routes: 4-byte metadata length, metadata JSON, file bytes. */
export function fileEnvelope(metadata: Record<string, unknown>, file: Uint8Array): Blob {
  const meta = new TextEncoder().encode(JSON.stringify(metadata));
  const prefix = new Uint8Array(4);
  new DataView(prefix.buffer).setUint32(0, meta.byteLength);
  return new Blob([prefix, meta, file as Uint8Array<ArrayBuffer>], { type: 'application/octet-stream' });
}
