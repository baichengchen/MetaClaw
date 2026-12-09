// TEST-ONLY harness for the parts library (lane mcwparts). The real Worker with fakes for D1, R2,
// assets, keys and clock (as tests/helpers/harness.ts), migration 0006 applied, an R2 fake with
// head(). Before MOUNT-PARTS.patch ("router" mode) the parts paths go to a test router built from
// PARTS_ROUTES that repeats the Worker's router and its sign-in and counting rules; after the patch
// ("mounted" mode, detected when the plain Worker answers GET /api/v1/parts/families with 200)
// every request goes to the Worker. MCWORLD_PARTS_HARNESS=router|mounted forces a mode.

import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { migrationStatements } from '../../tools/parts/migration-statements.ts';
import { KeyFetchError, TokenError, bearerToken, createTokenVerifier } from '../../src/auth.ts';
import type { VerifiedToken } from '../../src/auth.ts';
import { ApiError, errorResponse, preflight, withCors, withoutBody } from '../../src/http.ts';
import { mountParts } from '../../src/parts/mount.ts';
import { PARTS_ROUTES } from '../../src/parts/routes.ts';
import type { PartsBase, PartsHost } from '../../src/parts/types.ts';
import { POINTS, accountStanding, nextResetIso, utcDay } from '../../src/rules.ts';
import { countDownload, ensureUser, getUser, usageOn } from '../../src/store.ts';
import type { Bucket, Db, ItemRow, UserRow } from '../../src/store.ts';
import { createWorker, defaultDisplayName } from '../../src/worker.ts';
import type { Env } from '../../src/worker.ts';
import { MIGRATION_URLS, SqliteD1 } from './d1.ts';
import { ASSET_FILES, START_MS } from './harness.ts';
import type { CallOptions, CallResult } from './harness.ts';
import { MemoryR2 } from './r2.ts';
import { FakeJwks, PROJECT_ID, createTestKey, firebaseClaims, signToken } from './tokens.ts';
import type { TestKey } from './tokens.ts';

export const MIGRATION_0006 = new URL('../../migrations/0006_parts.sql', import.meta.url);

/** The migrations of d1.ts plus 0006 when the list does not hold it yet (before MOUNT-PARTS.patch). */
export function partsMigrationUrls(): URL[] {
  const listed = MIGRATION_URLS.map((u) => u.href);
  return listed.includes(MIGRATION_0006.href) ? [...MIGRATION_URLS] : [...MIGRATION_URLS, MIGRATION_0006];
}

/** A migration file as single statements. */
export function statementsOf(url: URL): string[] {
  return migrationStatements(readFileSync(url, 'utf8'));
}

/** MemoryR2 with head(), as the R2 binding has it. */
export class PartsMemoryR2 extends MemoryR2 {
  heads = 0;
  async head(key: string): Promise<{ size: number } | null> {
    this.heads += 1;
    const stored = this.objects.get(key);
    return stored ? { size: stored.bytes.byteLength } : null;
  }
}

export type PartsMode = 'router' | 'mounted';

type Ctx = PartsBase & { env: Env };

/** signedInUser / administrators / download counting / account view as src/worker.ts does them. */
function testHost(c: Ctx, deps: { verifier: ReturnType<typeof createTokenVerifier>; adminUids: ReadonlySet<string> }): PartsHost {
  async function requireAuth(): Promise<VerifiedToken> {
    const token = bearerToken(c.request);
    if (!token) throw new ApiError('unauthenticated', 'Sign in to continue.');
    try {
      return await deps.verifier.verify(token);
    } catch (error) {
      if (error instanceof TokenError) throw new ApiError('unauthenticated', 'Your sign-in has expired; sign in again.');
      if (error instanceof KeyFetchError) {
        throw new ApiError('unavailable', 'Sign-in could not be checked; try again shortly.', {}, { 'Retry-After': '15' });
      }
      throw error;
    }
  }
  return {
    async signedInUser(access) {
      const token = await requireAuth();
      if (access === 'contribute') {
        const firebase = token.claims.firebase;
        const provider =
          firebase && typeof firebase === 'object' && 'sign_in_provider' in firebase
            ? (firebase as { sign_in_provider?: unknown }).sign_in_provider
            : undefined;
        const verifiedEmail =
          provider === 'password' && token.claims.email_verified === true && typeof token.claims.email === 'string' && token.claims.email.trim().length > 0;
        if (provider !== 'google.com' && !verifiedEmail) {
          throw new ApiError('forbidden', 'Verify your email address or sign in with Google to download, upload or report an MCItem.');
        }
      }
      return ensureUser(c.db, token.uid, defaultDisplayName(token), c.now);
    },
    isAdmin: (uid) => deps.adminUids.has(uid),
    async countDownload(user: UserRow, item: ItemRow) {
      if (item.owner_uid === user.uid) return { counted: false, pointsAwarded: 0 };
      const limit = accountStanding(Number(user.points)).downloadsPerDay;
      const outcome = await countDownload(c.db, {
        uid: user.uid,
        itemId: item.id,
        day: utcDay(c.now),
        now: c.now,
        limit,
        downloadPoints: Number(item.owner_official) === 1 ? 0 : POINTS.download,
      });
      if (!outcome.admitted) {
        const spent = limit === 1 ? "today's download" : `all ${limit} downloads for today`;
        throw new ApiError('quota_exceeded', `You have used ${spent}; the limit resets at 00:00 UTC.`, {
          limit,
          used: outcome.used,
          resets_at: nextResetIso(c.now),
        });
      }
      return { counted: outcome.counted, pointsAwarded: outcome.pointsAwarded };
    },
    async accountView(uid: string) {
      const user = await getUser(c.db, uid);
      if (!user) throw new ApiError('not_found', 'That account does not exist.');
      const standing = accountStanding(Number(user.points));
      const day = utcDay(c.now);
      const usage = await usageOn(c.db, uid, day);
      return {
        uid: user.uid,
        public_id: user.public_id ?? '',
        is_admin: deps.adminUids.has(uid),
        display_name: user.display_name,
        points: standing.points,
        level: standing.level,
        level_floor: standing.levelFloor,
        next_level_at: standing.nextLevelAt,
        limits: { downloads_per_day: standing.downloadsPerDay, uploads_per_day: standing.uploadsPerDay },
        usage: { day, downloads: usage.downloads, uploads: usage.uploads, resets_at: nextResetIso(c.now) },
      };
    },
  };
}

let sharedKey: TestKey | null = null;

export async function createPartsHarness(options: { adminUids?: string; mode?: PartsMode } = {}) {
  sharedKey ??= await createTestKey('parts-key-1');
  const key = sharedKey;
  const jwks = new FakeJwks([key.jwk]);
  const clock = { now: START_MS };
  const db = new SqliteD1();
  if (!MIGRATION_URLS.some((u) => u.href === MIGRATION_0006.href)) db.raw.exec(readFileSync(MIGRATION_0006, 'utf8'));
  const r2 = new PartsMemoryR2();
  const adminList = options.adminUids ?? 'admin-1';
  const env = {
    DB: db,
    ITEMS: r2,
    ASSETS: {
      fetch: async (request: Request) => {
        const pathname = new URL(request.url).pathname;
        const file = ASSET_FILES[pathname];
        return new Response(request.method === 'HEAD' ? null : file ? file.body : '<!doctype html><title>MCWorld</title>', {
          headers: { 'Content-Type': file ? file.type : 'text/html' },
        });
      },
    },
    FIREBASE_PROJECT_ID: PROJECT_ID,
    STUDIO_ORIGIN: 'https://metahz.ai',
    ADMIN_UIDS: adminList,
  } as unknown as Env;
  let counter = 0;
  const worker = createWorker({
    fetchKeys: jwks.fetcher,
    now: () => clock.now,
    random: (bytes) => {
      counter += 1;
      crypto.getRandomValues(bytes);
      bytes[0] = counter & 0xff;
      bytes[1] = (counter >> 8) & 0xff;
      return bytes;
    },
  });
  const verifier = createTokenVerifier({ projectId: PROJECT_ID, fetchKeys: jwks.fetcher, now: () => clock.now });
  const adminUids = new Set(adminList.split(',').map((s) => s.trim()).filter((s) => s.length > 0));
  const mounted = mountParts<Ctx>(PARTS_ROUTES, (c) => testHost(c, { verifier, adminUids }));

  function routeMethods(methods: Readonly<Record<string, unknown>>): string[] {
    const out: string[] = [];
    for (const m of Object.keys(methods)) {
      out.push(m);
      if (m === 'GET') out.push('HEAD');
    }
    return out;
  }

  /** The Worker's router (OPTIONS, HEAD as GET, 405 with Allow, CORS, error bodies) over the parts routes. */
  async function routerFetch(request: Request): Promise<Response | null> {
    const url = new URL(request.url);
    const found = mounted.map((r) => ({ r, match: r.pattern.exec(url.pathname) })).find((x) => x.match);
    if (!found || !found.match) return null;
    const origin = request.headers.get('Origin');
    const run = async (): Promise<Response> => {
      const methods = routeMethods(found.r.methods);
      if (request.method === 'OPTIONS') return preflight(origin, methods);
      const method = request.method === 'HEAD' && methods.includes('HEAD') ? 'GET' : request.method;
      const handler = method !== 'HEAD' && Object.prototype.hasOwnProperty.call(found.r.methods, method) ? found.r.methods[method] : undefined;
      if (!handler) {
        throw new ApiError('method_not_allowed', `Use ${methods.join(' or ')} for this address.`, {}, { Allow: [...methods, 'OPTIONS'].join(', ') });
      }
      return handler({
        request,
        url,
        env,
        db: db as unknown as Db,
        bucket: r2 as unknown as Bucket,
        params: (found.match as RegExpExecArray).slice(1).map((p) => {
          try {
            return decodeURIComponent(p);
          } catch {
            return '';
          }
        }),
        now: clock.now,
      });
    };
    let response: Response;
    try {
      response = withCors(await run(), origin);
    } catch (error) {
      if (error instanceof ApiError) response = withCors(errorResponse(error), origin);
      else {
        console.error('mcworld: unexpected error', error instanceof Error ? error.message : String(error));
        response = withCors(errorResponse(new ApiError('internal', 'Something went wrong; please try again.')), origin);
      }
    }
    return request.method === 'HEAD' ? withoutBody(response) : response;
  }

  const forced = process.env.MCWORLD_PARTS_HARNESS;
  let mode: PartsMode;
  if (options.mode) mode = options.mode;
  else if (forced === 'router' || forced === 'mounted') mode = forced;
  else {
    const probe = await worker.fetch(new Request('https://mcworld.metahz.ai/api/v1/parts/families'), env, { waitUntil: () => undefined });
    await probe.text();
    mode = probe.status === 200 ? 'mounted' : 'router';
  }

  async function tokenFor(uid: string, extra: Record<string, unknown> = {}): Promise<string> {
    return signToken(key, firebaseClaims(uid, clock.now, extra));
  }

  /** Every response text seen, so a test can scan them for uids and email addresses. */
  const seen: { method: string; path: string; status: number; contentType: string; text: string }[] = [];

  async function call(method: string, path: string, opts: CallOptions = {}): Promise<CallResult & { bytes: Uint8Array }> {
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
    const pathname = new URL(request.url).pathname;
    const partsPath = pathname.startsWith('/api/v1/parts') || pathname.startsWith('/api/v1/admin/parts');
    let response: Response | null = null;
    if (mode === 'router' && partsPath) response = await routerFetch(request);
    response ??= await worker.fetch(request, env, { waitUntil: () => undefined });
    const bytes = new Uint8Array(await response.arrayBuffer());
    const contentType = response.headers.get('Content-Type') ?? '';
    const text = contentType.startsWith('application/json') || contentType.startsWith('text/') ? new TextDecoder().decode(bytes) : '';
    seen.push({ method, path, status: response.status, contentType, text });
    let parsed: unknown = null;
    if (contentType.startsWith('application/json') && text) parsed = JSON.parse(text);
    assert.ok(!/@example\.test/.test(text), `response to ${method} ${path} contains an email address`);
    return { status: response.status, headers: response.headers, text, json: parsed, bytes };
  }

  /** A user row with a ledger row making up its points (as harness.ts seedUser). */
  function seedUser(uid: string, points = 0, name = `Seed ${uid}`): void {
    db.raw.prepare('INSERT OR IGNORE INTO users (uid, display_name, points, created_at) VALUES (?, ?, 0, ?)').run(uid, name, clock.now);
    if (points !== 0) {
      db.raw.prepare(`INSERT INTO points_ledger (uid, delta, reason, item_id, created_at) VALUES (?, ?, 'seed', NULL, ?)`).run(uid, points, clock.now);
      db.raw.prepare('UPDATE users SET points = (SELECT SUM(delta) FROM points_ledger WHERE uid = ?) WHERE uid = ?').run(uid, uid);
    }
  }

  function points(uid: string): number {
    const row = db.raw.prepare('SELECT points FROM users WHERE uid = ?').get(uid) as { points: number } | undefined;
    return row ? Number(row.points) : 0;
  }

  return { mode, worker, env, db, r2, clock, key, tokenFor, call, seen, seedUser, points };
}

export type PartsHarness = Awaited<ReturnType<typeof createPartsHarness>>;
