// MCWorld Worker: fetch handler and router of /api/v1 (contract sections 6, 9, 10).
// Everything that is not /api/* is served by the static assets binding.

import { aedtDownload, fileDownload, readFileUpload } from './binary-upload.ts';
import { KeyFetchError, TokenError, bearerToken, createTokenVerifier, googleKeyFetcher } from './auth.ts';
import type { KeyFetcher, TokenVerifier, VerifiedToken } from './auth.ts';
import { cachePublicAnswer, cacheRevisionImage, carriesCredentials, privateResponse, publicResponse } from './edge-cache.ts';
import type { EdgeCache, RevisionImage } from './edge-cache.ts';
import {
  ApiError,
  IMMUTABLE_CACHE,
  STATIC_HEADERS,
  errorResponse,
  json,
  jsonText,
  missingStaticFile,
  preflight,
  readJsonBody,
  withCors,
  withoutBody,
} from './http.ts';
import { deletePartObjects } from './parts/files.ts';
import { listScoped, parsePartsScope, scopedFacets } from './parts/mix.ts';
import { mountParts } from './parts/mount.ts';
import { PARTS_ROUTES } from './parts/routes.ts';
import type { PartsHost } from './parts/types.ts';
import { LEVELS, POINTS, accountStanding, nextResetIso, utcDay } from './rules.ts';
import { mountSocial } from './social/mount.ts';
import { refreshTrendingIfStale } from './social/feeds.ts';
import type { SocialHost } from './social/types.ts';
import { checkRemixParent, recordRemixPublished } from './social/remix.ts';
import { SOCIAL_ROUTES } from './social/routes.ts';
import {
  addReport,
  adminHide,
  adminRemove,
  closeReport,
  countDownload,
  createTicket,
  deleteItemObjects,
  deleteTicket,
  ensureUser,
  facets,
  findMakers,
  getItem,
  getMaker,
  getUser,
  insertItem,
  listItems,
  listOpenReports,
  listOwnItems,
  putItemObjects,
  readPayload,
  readStoredFile,
  redeemTicket,
  reserveUploadSlot,
  setDisplayName,
  setFeatured,
  setStatus,
  storedContentType,
  toItem,
  toMaker,
  usageOn,
} from './store.ts';
import { MAX_LIVE_TICKETS } from './store.ts';
import type { Bucket, Db, ItemRow, UserRow } from './store.ts';
import {
  MAX_REQUEST_BYTES,
  fileExtension,
  isItemId,
  isPublicId,
  isTicket,
  kindRule,
  newItemId,
  parseFacetQuery,
  parseListQuery,
  parseMakerQuery,
  safeFilename,
  validateDisplayName,
  validateReportReason,
  validateUpload,
} from './validate.ts';
import type { RandomFill, UploadInput } from './validate.ts';
import { THUMB_ROUTES, mountThumbs } from './thumbs/mount.ts';
import type { ThumbHost } from './thumbs/mount.ts';
import { resolveUploadThumbnail } from './thumbs/publish.ts';
import { thumbFields } from './thumbs/store.ts';

export type Env = {
  DB: D1Database;
  ITEMS: R2Bucket;
  ASSETS: Fetcher;
  FIREBASE_PROJECT_ID: string;
  STUDIO_ORIGIN: string;
  ADMIN_UIDS: string;
};

export type WorkerContext = { waitUntil(promise: Promise<unknown>): void };

export type WorkerDeps = {
  /** Key source for token verification; Google's JWKS by default. */
  fetchKeys?: KeyFetcher;
  /** Clock in epoch milliseconds. */
  now?: () => number;
  /** Random source for item ids and tickets. */
  random?: RandomFill;
  /** Edge cache override for local tests. */
  edgeCache?: EdgeCache;
};

export type Account = {
  uid: string;
  /** Public maker id (migration 0004): the address of the account's maker page. */
  public_id: string;
  is_admin: boolean;
  display_name: string;
  points: number;
  level: number;
  level_floor: number;
  next_level_at: number | null;
  limits: { downloads_per_day: number | null; uploads_per_day: number | null };
  usage: { day: string; downloads: number; uploads: number; resets_at: string };
};

type Context = {
  request: Request;
  url: URL;
  env: Env;
  db: Db;
  bucket: Bucket;
  params: string[];
  now: number;
  verifier: () => TokenVerifier;
  random: RandomFill | undefined;
  revisionImage?: RevisionImage;
};

type Handler = (c: Context) => Promise<Response>;
/**
 * A route answers HEAD like GET (same status and headers, no body) wherever it serves GET,
 * unless `head` is false: the ticket payload route, where a GET redeems the ticket.
 */
type Route = { pattern: RegExp; methods: Readonly<Record<string, Handler>>; head?: false };

/** The methods a route answers besides OPTIONS, HEAD placed after GET. */
function routeMethods(r: Route): string[] {
  const out: string[] = [];
  for (const method of Object.keys(r.methods)) {
    out.push(method);
    if (method === 'GET' && r.head !== false) out.push('HEAD');
  }
  return out;
}

const SMALL_BODY_BYTES = 8 * 1024;
const REPORT_ID_PATTERN = /^[1-9][0-9]{0,15}$/;

// ---------------------------------------------------------------- helpers

function itemIdParam(c: Context): string {
  const id = c.params[0];
  if (!isItemId(id)) throw new ApiError('not_found', 'That MCItem does not exist.');
  return id;
}

async function requireAuth(c: Context): Promise<VerifiedToken> {
  const token = bearerToken(c.request);
  if (!token) throw new ApiError('unauthenticated', 'Sign in to continue.');
  try {
    return await c.verifier().verify(token);
  } catch (error) {
    if (error instanceof TokenError) throw new ApiError('unauthenticated', 'Your sign-in has expired; sign in again.');
    if (error instanceof KeyFetchError) throw keysUnavailable();
    throw error;
  }
}

async function requireAdmin(c: Context): Promise<VerifiedToken> {
  const token = await requireAuth(c);
  if (!adminUids(c.env).has(token.uid)) throw new ApiError('forbidden', 'Only an administrator can do this.');
  return token;
}

/** The signing keys could not be fetched: not the visitor's fault, and not an expired sign-in. */
function keysUnavailable(): ApiError {
  return new ApiError('unavailable', 'Sign-in could not be checked; try again shortly.', {}, { 'Retry-After': '15' });
}

/** The signed-in uid when a valid token is present, otherwise null (public routes). */
async function optionalUid(c: Context): Promise<string | null> {
  const token = bearerToken(c.request);
  if (!token) return null;
  try {
    return (await c.verifier().verify(token)).uid;
  } catch (error) {
    if (error instanceof KeyFetchError) throw keysUnavailable();
    return null;
  }
}

const CROCKFORD = '0123456789abcdefghjkmnpqrstvwxyz';

/** 'Maker-' plus 6 characters derived from the uid (FNV-1a, not secret, not reversible to the uid). */
export function defaultMakerName(uid: string): string {
  let h = 0x811c9dc5;
  for (let i = 0; i < uid.length; i += 1) {
    h ^= uid.charCodeAt(i);
    h = Math.imul(h, 0x01000193) >>> 0;
  }
  let out = '';
  for (let i = 0; i < 6; i += 1) {
    out += CROCKFORD[h & 31];
    h >>>= 5;
    if (i === 3) h ^= Math.imul(uid.length + 1, 0x9e3779b1) >>> 0;
  }
  return `Maker-${out}`;
}

/**
 * The token's name claim, cleaned, cut to 40 characters and held to the same rule as
 * PUT /me; otherwise the Maker name. A name containing '@' is never used, because it may
 * be an email address and the Worker stores none (contract D10).
 */
export function defaultDisplayName(token: VerifiedToken): string {
  if (token.name && token.name.isWellFormed() && !token.name.includes('@')) {
    const cleaned = token.name
      .replace(/[\p{Cc}\u202A-\u202E\u2066-\u2069]/gu, ' ')
      .replace(/\s+/g, ' ')
      .trim();
    const chars = [...cleaned].slice(0, 40).join('').trim();
    try {
      return validateDisplayName(chars);
    } catch {
      // Falls through to the Maker name.
    }
  }
  return defaultMakerName(token.uid);
}

async function signedInUser(c: Context, access: 'account' | 'contribute' = 'account'): Promise<UserRow> {
  const token = await requireAuth(c);
  if (access === 'contribute') {
    const firebase = token.claims.firebase;
    const provider = firebase && typeof firebase === 'object' && 'sign_in_provider' in firebase
      ? firebase.sign_in_provider : undefined;
    const verifiedEmail = provider === 'password' && token.claims.email_verified === true &&
      typeof token.claims.email === 'string' && token.claims.email.trim().length > 0;
    if (provider !== 'google.com' && !verifiedEmail) {
      throw new ApiError('forbidden', 'Verify your email address or sign in with Google to download, upload or report an MCItem.');
    }
  }
  return ensureUser(c.db, token.uid, defaultDisplayName(token), c.now, () => newItemId(c.random));
}

async function accountView(c: Context, uid: string): Promise<Account> {
  const user = await getUser(c.db, uid);
  if (!user) throw new ApiError('not_found', 'That account does not exist.');
  const standing = accountStanding(Number(user.points));
  const day = utcDay(c.now);
  const usage = await usageOn(c.db, uid, day);
  return {
    uid: user.uid,
    public_id: user.public_id ?? '',
    is_admin: adminUids(c.env).has(uid),
    display_name: user.display_name,
    points: standing.points,
    level: standing.level,
    level_floor: standing.levelFloor,
    next_level_at: standing.nextLevelAt,
    limits: { downloads_per_day: standing.downloadsPerDay, uploads_per_day: standing.uploadsPerDay },
    usage: { day, downloads: usage.downloads, uploads: usage.uploads, resets_at: nextResetIso(c.now) },
  };
}

function quotaError(what: 'download' | 'upload', limit: number, used: number, now: number): ApiError {
  const resetsAt = nextResetIso(now);
  const spent = limit === 1 ? `today's ${what}` : `all ${limit} ${what}s for today`;
  return new ApiError('quota_exceeded', `You have used ${spent}; the limit resets at 00:00 UTC.`, {
    limit,
    used,
    resets_at: resetsAt,
  });
}

function isVisibleTo(item: ItemRow, uid: string | null): boolean {
  if (item.status === 'published') return true;
  return item.status === 'hidden' && uid !== null && uid === item.owner_uid;
}

function adminUids(env: Env): Set<string> {
  return new Set(
    String(env.ADMIN_UIDS ?? '')
      .split(',')
      .map((s) => s.trim())
      .filter((s) => s.length > 0),
  );
}

function studioOrigin(env: Env): string {
  const origin = String(env.STUDIO_ORIGIN || 'https://metahz.ai').replace(/\/+$/, '');
  if (!/^https?:\/\/[A-Za-z0-9.-]+(?::\d{1,5})?$/.test(origin)) throw new Error('STUDIO_ORIGIN is not an origin.');
  return origin;
}

// ---------------------------------------------------------------- download counting

async function countFor(c: Context, user: UserRow, item: ItemRow, open = false): Promise<{ counted: boolean; pointsAwarded: number }> {
  if (item.owner_uid === user.uid) return { counted: false, pointsAwarded: 0 };
  const limit = accountStanding(Number(user.points)).downloadsPerDay;
  const outcome = await countDownload(c.db, {
    uid: user.uid,
    itemId: item.id,
    day: utcDay(c.now),
    now: c.now,
    limit,
    // Official items (the parts library, MetaHz starters) earn no point (lane mcwparts section 1.8).
    downloadPoints: Number(item.owner_official) === 1 ? 0 : POINTS.download,
    open,
  });
  if (!outcome.admitted) throw quotaError('download', limit ?? 0, outcome.used, c.now);
  return { counted: outcome.counted, pointsAwarded: outcome.pointsAwarded };
}

async function visibleItemFor(c: Context, uid: string | null): Promise<ItemRow> {
  const item = await getItem(c.db, itemIdParam(c));
  if (!item || !isVisibleTo(item, uid)) throw new ApiError('not_found', 'That MCItem does not exist.');
  return item;
}

/** Strict UTF-8 text of a stored TOML file; null when the bytes are not UTF-8. */
function utf8Text(bytes: ArrayBuffer): string | null {
  try {
    return new TextDecoder('utf-8', { fatal: true, ignoreBOM: false }).decode(bytes);
  } catch {
    return null;
  }
}

// ---------------------------------------------------------------- handlers

const getLevels: Handler = async () => json({ levels: LEVELS, points: POINTS });

const getItems: Handler = async (c) => {
  // parts=cap (default) mixes at most one part into every eight positions (lane mcwparts section 3.4).
  const scope = parsePartsScope(c.url.searchParams, 'cap');
  if (scope === 'include') {
    const query = parseListQuery(c.url.searchParams);
    const { rows, nextCursor } = await listItems(c.db, query, c.now);
    return json({ items: rows.map((row) => toItem(row)), next_cursor: nextCursor });
  }
  const { rows, nextCursor } = await listScoped(c.db, c.url.searchParams, scope, c.now, listItems);
  return json({ items: rows.map((row) => toItem(row)), next_cursor: nextCursor });
};

// Facets count community designs unless the query names parts=include or parts=only (lane mcwparts section 3.4).
const getFacets: Handler = async (c) =>
  json(await scopedFacets(c.db, parseFacetQuery(c.url.searchParams), parsePartsScope(c.url.searchParams, 'exclude'), c.now, facets));

const getMakers: Handler = async (c) => {
  const q = parseMakerQuery(c.url.searchParams.get('q'));
  const rows = await findMakers(c.db, q);
  return json({ makers: rows.map(toMaker) });
};

const getOneMaker: Handler = async (c) => {
  const id = c.params[0];
  const row = isPublicId(id) ? await getMaker(c.db, id) : null;
  if (!row) throw new ApiError('not_found', 'That maker does not exist.');
  return json({ maker: toMaker(row) });
};

const getOneItem: Handler = async (c) => {
  const id = itemIdParam(c);
  const item = await getItem(c.db, id);
  if (!item || item.status === 'removed') throw new ApiError('not_found', 'That MCItem does not exist.');
  const uid = item.status === 'published' ? null : await optionalUid(c);
  if (!isVisibleTo(item, uid) && !(uid !== null && adminUids(c.env).has(uid))) {
    throw new ApiError('not_found', 'That MCItem does not exist.');
  }
  return json({ item: toItem(item, uid !== null) });
};

const getPayloadByTicket: Handler = async (c) => {
  // A malformed id gets the same 403 as a bad ticket, so this route never tells them apart.
  const refused = () => new ApiError('forbidden', 'This link has expired or was already used; open the MCItem again.');
  const id = c.params[0];
  if (!isItemId(id)) throw refused();
  const ticket = c.url.searchParams.get('ticket');
  if (!isTicket(ticket)) throw refused();
  const ticketUid = await redeemTicket(c.db, { token: ticket, itemId: id, now: c.now });
  if (!ticketUid) throw refused();
  const item = await getItem(c.db, id);
  if (!item || !isVisibleTo(item, ticketUid)) throw new ApiError('not_found', 'That MCItem does not exist.');
  if (item.format !== 'json') {
    const stored = await readStoredFile(c.bucket, item);
    if (!stored) throw new ApiError('not_found', 'That MCItem does not exist.');
    if (item.format === 'toml') {
      return new Response(stored.bytes, {
        headers: {
          'Content-Type': storedContentType('toml'),
          'X-Content-Type-Options': 'nosniff',
          'Referrer-Policy': 'no-referrer',
          'Cache-Control': 'no-store',
        },
      });
    }
    const name = stored.fileName ?? safeFilename(item.title, item.id, 'bin');
    return fileDownload(stored.bytes, name, storedContentType(item.format), { schema: item.schema, format: item.format }, `design.${fileExtension(name) || 'bin'}`);
  }
  const payload = await readPayload(c.bucket, id);
  if (payload === null) throw new ApiError('not_found', 'That MCItem does not exist.');
  return jsonText(payload);
};

const getMe: Handler = async (c) => {
  const user = await signedInUser(c);
  return json({ account: await accountView(c, user.uid) });
};

const putMe: Handler = async (c) => {
  const user = await signedInUser(c);
  const body = await readJsonBody(c.request, SMALL_BODY_BYTES);
  const name = validateDisplayName(body && typeof body === 'object' ? (body as Record<string, unknown>).display_name : undefined);
  await setDisplayName(c.db, user.uid, name);
  return json({ account: await accountView(c, user.uid) });
};

const getMyItems: Handler = async (c) => {
  const user = await signedInUser(c);
  const rows = await listOwnItems(c.db, user.uid);
  return json({ items: rows.map((row) => toItem(row, true)) });
};

function isOctetStream(request: Request): boolean {
  return request.headers.get('Content-Type')?.split(';', 1)[0].trim().toLowerCase() === 'application/octet-stream';
}

const postItem: Handler = async (c) => {
  const user = await signedInUser(c, 'contribute');
  // A file (TOML design, AEDT project or foreign format) travels in the binary envelope.
  if (isOctetStream(c.request)) return publishItem(c, user, await readFileUpload(c.request));
  const body = await readJsonBody(c.request, MAX_REQUEST_BYTES);
  return publishItem(c, user, validateUpload(body));
};

const postAedt: Handler = async (c) => {
  const user = await signedInUser(c, 'contribute');
  return publishItem(c, user, await readFileUpload(c.request, 'aedt-project'));
};

async function publishItem(c: Context, user: UserRow, input: UploadInput): Promise<Response> {
  // A remix names a published MCItem whose licence admits the remix's licence (section 13).
  if (input.remixOf) await checkRemixParent(c.db, { parentId: input.remixOf, license: input.license });
  // Official accounts have no daily upload limit and earn no upload points.
  const official = Number(user.official) === 1;
  const limit = official ? null : accountStanding(Number(user.points)).uploadsPerDay;
  const id = newItemId(c.random);
  const day = utcDay(c.now);
  const admitted = await reserveUploadSlot(c.db, { uid: user.uid, itemId: id, day, now: c.now, limit });
  if (!admitted) {
    const usage = await usageOn(c.db, user.uid, day);
    throw quotaError('upload', limit ?? 0, usage.uploads, c.now);
  }
  // From here on the slot is spent (contract: it is not refunded), so a failure says so.
  const notPublished = new ApiError('internal', "The design could not be published, and it still counts toward today's uploads.");
  const thumbnail = resolveUploadThumbnail({ id, input });
  try {
    await putItemObjects(c.bucket, id, input.kind, input.format, input.payload, thumbnail);
  } catch (error) {
    console.error('mcworld: storing an upload failed', error instanceof Error ? error.message : error);
    throw notPublished;
  }
  let pointsAwarded: number;
  try {
    pointsAwarded = await insertItem(c.db, { id, uid: user.uid, input, thumbnail, now: c.now, uploadPoints: official ? 0 : POINTS.upload });
  } catch (error) {
    console.error('mcworld: writing an upload failed', error instanceof Error ? error.message : error);
    // No row will ever point at these objects, so remove them now (best effort).
    await deleteItemObjects(c.bucket, id, typeof input.payload === 'string' ? null : input.payload.fileName).catch(() => undefined);
    throw notPublished;
  }
  if (input.remixOf) {
    // The remix link itself is items.remix_of, written above; this adds the parent owner's notification.
    await recordRemixPublished(c.db, { childId: id, parentId: input.remixOf, uid: user.uid, now: c.now }).catch((error) => {
      console.error('mcworld: recording a remix failed', error instanceof Error ? error.message : error);
    });
  }
  const row = await getItem(c.db, id);
  if (!row) throw new Error('The new item row is missing.');
  return json({
    item: toItem(row),
    account: await accountView(c, user.uid),
    points_awarded: pointsAwarded,
    thumbnail: thumbnail.notice,
  }, 201);
}

const deleteItem: Handler = async (c) => {
  const user = await signedInUser(c);
  const id = itemIdParam(c);
  const item = await getItem(c.db, id);
  if (!item || item.status === 'removed' || (item.status === 'hidden' && item.owner_uid !== user.uid)) {
    throw new ApiError('not_found', 'That MCItem does not exist.');
  }
  if (item.owner_uid !== user.uid) throw new ApiError('forbidden', 'Only the owner can delete this MCItem.');
  await setStatus(c.db, id, ['published', 'hidden'], 'removed', c.now);
  await deleteItemObjects(c.bucket, id, item.file_name);
  if (Number(item.library ?? 0) === 1) await deletePartObjects(c.db, c.bucket, id).catch(() => undefined);
  return json({ ok: true });
};

const postDownload: Handler = async (c) => {
  const user = await signedInUser(c, 'contribute');
  const item = await visibleItemFor(c, user.uid);
  if (item.kind === 'aedt-project') throw new ApiError('not_found', 'This MCItem uses an AEDT project download.');
  if (item.format === 'binary') throw new ApiError('not_found', 'This MCItem uses a file download.');
  let payload: string | null;
  let filename: string;
  if (item.format === 'toml') {
    const stored = await readStoredFile(c.bucket, item);
    payload = stored && stored.bytes.byteLength === Number(item.payload_bytes) ? utf8Text(stored.bytes) : null;
    filename = stored?.fileName ?? safeFilename(item.title, item.id, 'toml');
  } else {
    payload = await readPayload(c.bucket, item.id);
    filename = safeFilename(item.title, item.id, 'json');
  }
  if (payload === null) throw new ApiError('not_found', 'That MCItem does not exist.');
  const { counted, pointsAwarded } = await countFor(c, user, item);
  return json({
    payload,
    schema: item.schema,
    format: item.format,
    filename,
    counted,
    points_awarded: pointsAwarded,
    account: await accountView(c, user.uid),
  });
};

const postAedtDownload: Handler = async (c) => {
  const user = await signedInUser(c, 'contribute');
  const item = await visibleItemFor(c, user.uid);
  if (item.kind !== 'aedt-project') throw new ApiError('not_found', 'This MCItem has no AEDT project.');
  const stored = await readStoredFile(c.bucket, item);
  if (!stored?.fileName || stored.bytes.byteLength !== Number(item.payload_bytes)) {
    throw new ApiError('not_found', 'That AEDT project is unavailable.');
  }
  const { counted, pointsAwarded } = await countFor(c, user, item);
  return aedtDownload(stored.bytes, stored.fileName, {
    schema: item.schema,
    filename: stored.fileName,
    counted,
    points_awarded: pointsAwarded,
    account: await accountView(c, user.uid),
  });
};

/** The stored design of any format as an attachment with its original name (MCW-006). */
const postFileDownload: Handler = async (c) => {
  const user = await signedInUser(c, 'contribute');
  const item = await visibleItemFor(c, user.uid);
  let bytes: ArrayBuffer;
  let fileName: string;
  if (item.format === 'json') {
    const payload = await readPayload(c.bucket, item.id);
    if (payload === null) throw new ApiError('not_found', 'That MCItem does not exist.');
    bytes = new TextEncoder().encode(payload).buffer as ArrayBuffer;
    fileName = safeFilename(item.title, item.id, 'json');
  } else {
    const stored = await readStoredFile(c.bucket, item);
    if (!stored || stored.bytes.byteLength !== Number(item.payload_bytes)) {
      throw new ApiError('not_found', 'That MCItem file is unavailable.');
    }
    bytes = stored.bytes;
    fileName = stored.fileName ?? safeFilename(item.title, item.id, fileExtension(item.file_name ?? '') || 'bin');
  }
  const { counted, pointsAwarded } = await countFor(c, user, item);
  const fallback = item.kind === 'aedt-project' ? 'project.aedt' : `design.${fileExtension(fileName) || 'bin'}`;
  return fileDownload(bytes, fileName, storedContentType(item.format), {
    schema: item.schema,
    format: item.format,
    filename: fileName,
    counted,
    points_awarded: pointsAwarded,
    account: await accountView(c, user.uid),
  }, fallback);
};

const postOpenTicket: Handler = async (c) => {
  const user = await signedInUser(c, 'contribute');
  const item = await visibleItemFor(c, user.uid);
  const rule = kindRule(item.kind);
  if (!rule?.studioPath) throw new ApiError('not_found', 'That MCItem cannot be opened in a studio.');
  // The ticket is taken first and the download counted second, so a refused ticket never
  // spends a daily download. If counting then refuses or fails, the unused ticket is removed.
  const ticket = await createTicket(c.db, { uid: user.uid, itemId: item.id, now: c.now, fill: c.random });
  if (!ticket.created) {
    throw new ApiError('quota_exceeded', 'Too many Open in Studio links are waiting; try again in two minutes.', {
      limit: MAX_LIVE_TICKETS,
      used: ticket.used,
      resets_at: new Date(ticket.resetsAt).toISOString(),
    });
  }
  const { token, expiresAt } = ticket;
  let counted: boolean;
  let pointsAwarded: number;
  try {
    ({ counted, pointsAwarded } = await countFor(c, user, item, true));
  } catch (error) {
    await deleteTicket(c.db, token).catch(() => undefined);
    throw error;
  }
  const openUrl = `${studioOrigin(c.env)}/${rule.studioPath}?mcitem=${item.id}&ticket=${token}`;
  return json({
    ticket: token,
    expires_at: new Date(expiresAt).toISOString(),
    open_url: openUrl,
    counted,
    points_awarded: pointsAwarded,
    account: await accountView(c, user.uid),
  });
};

const postReport: Handler = async (c) => {
  const user = await signedInUser(c, 'contribute');
  const body = await readJsonBody(c.request, SMALL_BODY_BYTES);
  const reason = validateReportReason(body && typeof body === 'object' ? (body as Record<string, unknown>).reason : undefined);
  if (!await addReport(c.db, { itemId: itemIdParam(c), uid: user.uid, reason, now: c.now })) {
    throw new ApiError('not_found', 'That MCItem does not exist.');
  }
  return json({ ok: true });
};

const postAdmin: Handler = async (c) => {
  const token = await requireAdmin(c);
  const id = itemIdParam(c);
  const action = c.params[1];
  const item = await getItem(c.db, id);
  if (!item) throw new ApiError('not_found', 'That MCItem does not exist.');
  if (action === 'hide') {
    if (item.status === 'removed') throw new ApiError('not_found', 'That MCItem was removed.');
    await adminHide(c.db, { itemId: id, by: token.uid, now: c.now });
  } else if (action === 'restore') {
    if (item.status === 'removed') throw new ApiError('not_found', 'A removed MCItem cannot be restored.');
    await setStatus(c.db, id, ['hidden'], 'published', c.now);
  } else {
    await adminRemove(c.db, { item, now: c.now, uploadPoints: Number(item.owner_official) === 1 ? 0 : POINTS.upload, closedBy: token.uid });
    await deleteItemObjects(c.bucket, id, item.file_name);
    if (Number(item.library ?? 0) === 1) await deletePartObjects(c.db, c.bucket, id).catch(() => undefined);
  }
  const updated = await getItem(c.db, id);
  return json({ ok: true, status: updated ? updated.status : 'removed' });
};

const postFeature: Handler = async (c) => {
  await requireAdmin(c);
  const id = itemIdParam(c);
  const featured = c.params[1] === 'feature';
  if (!(await setFeatured(c.db, id, featured, c.now))) throw new ApiError('not_found', 'That MCItem does not exist.');
  return json({ ok: true, featured });
};

const getAdminReports: Handler = async (c) => {
  await requireAdmin(c);
  const limitRaw = c.url.searchParams.get('limit');
  const limit = limitRaw === null ? 50 : Number(limitRaw);
  if ((limitRaw !== null && !/^\d+$/.test(limitRaw)) || limit < 1 || limit > 100) {
    throw new ApiError('invalid', 'Use a limit from 1 to 100.');
  }
  const cursorRaw = c.url.searchParams.get('cursor');
  if (cursorRaw !== null && !REPORT_ID_PATTERN.test(cursorRaw)) {
    throw new ApiError('invalid', 'That page address is not valid.');
  }
  const { rows, nextCursor } = await listOpenReports(c.db, { cursor: cursorRaw === null ? null : Number(cursorRaw), limit });
  const reports = rows.map((row) => {
    const points = row.reporter_points ?? 0;
    return {
      id: row.id,
      reason: row.reason,
      created_at: new Date(row.created_at).toISOString(),
      reporter: {
        display_name: row.reporter_name ?? 'Unknown account',
        points,
        level: accountStanding(points).level,
        joined_at: row.reporter_joined_at === null ? null : new Date(row.reporter_joined_at).toISOString(),
        reports_filed: row.reports_filed,
        reports_dismissed: row.reports_dismissed,
      },
      item: {
        id: row.item_id,
        title: row.item_title,
        kind: row.item_kind,
        status: row.item_status,
        license: row.item_license,
        cover_url: thumbFields({ id: row.item_id, cover_type: row.cover_type, cover_rev: row.cover_rev }).cover_url,
        owner: { display_name: row.owner_name },
        open_reports: row.open_reports,
      },
    };
  });
  return json({ reports, next_cursor: nextCursor });
};

const postAdminReport: Handler = async (c) => {
  const token = await requireAdmin(c);
  const [reportId, action] = c.params;
  const resolution = action === 'resolve' ? 'resolved' : 'dismissed';
  if (!REPORT_ID_PATTERN.test(reportId) || !await closeReport(c.db, { id: Number(reportId), resolution, by: token.uid, now: c.now })) {
    throw new ApiError('not_found', 'That report is not open.');
  }
  return json({ ok: true, resolution });
};

/** What the social routes (src/social/) need of this file: sign-in, eligibility and administrators. */
function socialHost(c: Context): SocialHost {
  return {
    signedInUser: (access) => signedInUser(c, access),
    optionalUid: () => optionalUid(c),
    isAdmin: (uid) => adminUids(c.env).has(uid),
  };
}

function partsHost(c: Context): PartsHost {
  return {
    signedInUser: (access) => signedInUser(c, access),
    isAdmin: (uid) => adminUids(c.env).has(uid),
    countDownload: (user, item) => countFor(c, user, item),
    accountView: (uid) => accountView(c, uid),
  };
}

function thumbHost(c: Context): ThumbHost {
  return {
    signedInUid: async () => (await signedInUser(c)).uid,
    isAdmin: (uid) => adminUids(c.env).has(uid),
  };
}

const ROUTES: readonly Route[] = [
  { pattern: /^\/api\/v1\/levels$/, methods: { GET: getLevels } },
  { pattern: /^\/api\/v1\/items$/, methods: { GET: getItems, POST: postItem } },
  { pattern: /^\/api\/v1\/items\/aedt$/, methods: { POST: postAedt } },
  { pattern: /^\/api\/v1\/items\/([^/]+)$/, methods: { GET: getOneItem, DELETE: deleteItem } },
  ...mountThumbs<Context>(THUMB_ROUTES, thumbHost),
  { pattern: /^\/api\/v1\/items\/([^/]+)\/payload$/, methods: { GET: getPayloadByTicket }, head: false },
  { pattern: /^\/api\/v1\/items\/([^/]+)\/download$/, methods: { POST: postDownload } },
  { pattern: /^\/api\/v1\/items\/([^/]+)\/download-aedt$/, methods: { POST: postAedtDownload } },
  { pattern: /^\/api\/v1\/items\/([^/]+)\/download-file$/, methods: { POST: postFileDownload } },
  { pattern: /^\/api\/v1\/items\/([^/]+)\/open-ticket$/, methods: { POST: postOpenTicket } },
  { pattern: /^\/api\/v1\/items\/([^/]+)\/report$/, methods: { POST: postReport } },
  { pattern: /^\/api\/v1\/facets$/, methods: { GET: getFacets } },
  { pattern: /^\/api\/v1\/makers$/, methods: { GET: getMakers } },
  { pattern: /^\/api\/v1\/makers\/([^/]+)$/, methods: { GET: getOneMaker } },
  { pattern: /^\/api\/v1\/me$/, methods: { GET: getMe, PUT: putMe } },
  { pattern: /^\/api\/v1\/me\/items$/, methods: { GET: getMyItems } },
  { pattern: /^\/api\/v1\/admin\/items\/([^/]+)\/(hide|restore|remove)$/, methods: { POST: postAdmin } },
  { pattern: /^\/api\/v1\/admin\/items\/([^/]+)\/(feature|unfeature)$/, methods: { POST: postFeature } },
  { pattern: /^\/api\/v1\/admin\/reports$/, methods: { GET: getAdminReports } },
  { pattern: /^\/api\/v1\/admin\/reports\/([^/]+)\/(resolve|dismiss)$/, methods: { POST: postAdminReport } },
  // Social layer (section 13): no pattern above matches any of these paths.
  ...mountSocial<Context>(SOCIAL_ROUTES, socialHost),
  ...mountParts<Context>(PARTS_ROUTES, partsHost),
];

function publicTtl(url: URL): number | undefined {
  const path = url.pathname;
  if (/^\/api\/v1\/(items|parts|makes)\/[^/]+\/(thumbnail|cover|plot|image)$/.test(path)) return 60;
  // These public reads bypass caching when the owner can make their likes or collections private.
  if (/^\/api\/v1\/(items(?:\/[^/]+(?:\/(?:social|remixes|makes|comments))?)?|parts(?:\/[^/]+(?:\/[^/]+)?)?|facets|makers(?:\/[^/]+(?:\/(?:social|makes|followers|following))?)?|comments\/[^/]+\/replies|makes\/[^/]+|levels|social\/rules)$/.test(path)) {
    return 30;
  }
  if (path === '/api/v1/feed' && url.searchParams.get('tab') === 'trending') return 30;
  return undefined;
}

// ---------------------------------------------------------------- worker

export function createWorker(deps: WorkerDeps = {}): {
  fetch(request: Request, env: Env, ctx?: WorkerContext): Promise<Response>;
  scheduled(event: { scheduledTime: number }, env: Env): Promise<void>;
} {
  const clock = deps.now ?? (() => Date.now());
  const verifiers = new Map<string, TokenVerifier>();

  function verifierFor(env: Env): TokenVerifier {
    const projectId = String(env.FIREBASE_PROJECT_ID ?? '');
    let verifier = verifiers.get(projectId);
    if (!verifier) {
      verifier = createTokenVerifier({ projectId, fetchKeys: deps.fetchKeys ?? googleKeyFetcher(), now: clock });
      verifiers.set(projectId, verifier);
    }
    return verifier;
  }

  async function route(request: Request, url: URL, env: Env, revisionImage?: RevisionImage): Promise<Response> {
    for (const r of ROUTES) {
      const match = r.pattern.exec(url.pathname);
      if (!match) continue;
      const methods = routeMethods(r);
      if (request.method === 'OPTIONS') return preflight(request.headers.get('Origin'), methods);
      // HEAD runs the GET handler (the body is dropped in fetch); where HEAD is not listed it
      // stays 'HEAD', which no route has as a key, so it answers 405.
      const method = request.method === 'HEAD' && methods.includes('HEAD') ? 'GET' : request.method;
      const handler = method !== 'HEAD' && Object.prototype.hasOwnProperty.call(r.methods, method) ? r.methods[method] : undefined;
      if (!handler) {
        throw new ApiError('method_not_allowed', `Use ${methods.join(' or ')} for this address.`, {}, { Allow: [...methods, 'OPTIONS'].join(', ') });
      }
      return handler({
        request,
        url,
        env,
        db: env.DB,
        bucket: env.ITEMS,
        params: match.slice(1).map((p) => {
          try {
            return decodeURIComponent(p);
          } catch {
            return '';
          }
        }),
        now: clock(),
        verifier: () => verifierFor(env),
        random: deps.random,
        revisionImage,
      });
    }
    throw new ApiError('not_found', 'There is no such address in the MCWorld API.');
  }

  async function api(request: Request, url: URL, env: Env, ctx?: WorkerContext): Promise<Response> {
    const origin = request.headers.get('Origin');
    try {
      const ttl = publicTtl(url);
      const credentials = carriesCredentials(request);
      const get = request.method === 'GET' || request.method === 'HEAD';
      const cache = deps.edgeCache ?? (typeof caches !== 'undefined' ? caches.default : undefined);
      const safe = get && !credentials && !request.headers.has('Range');
      let response: Response;
      if (ttl && safe && cache && ctx) {
        const image = ttl === 60 && request.method === 'GET' && !/\bno-store\b/i.test(request.headers.get('Cache-Control') ?? '')
          ? cacheRevisionImage(cache, ctx, url) : undefined;
        response = await cachePublicAnswer(cache, ctx, request, url, ttl, () => route(request, url, env, image));
      } else {
        response = await route(request, url, env);
        if (get && credentials && response.headers.get('Cache-Control')?.startsWith('public')) response = privateResponse(response);
        else if (get && !credentials && ttl && response.status === 200) response = publicResponse(response, ttl);
      }
      const cors = withCors(response, origin);
      if (ttl && get) cors.headers.append('Vary', 'Authorization, Cookie, Proxy-Authorization');
      return cors;
    } catch (error) {
      if (error instanceof ApiError) return withCors(errorResponse(error), origin);
      console.error('mcworld: unexpected error', error instanceof Error ? error.message : String(error));
      return withCors(errorResponse(new ApiError('internal', 'Something went wrong; please try again.')), origin);
    }
  }

  async function fetch(request: Request, env: Env, ctx?: WorkerContext): Promise<Response> {
    const url = new URL(request.url);
    if (url.pathname !== '/api' && !url.pathname.startsWith('/api/')) return staticFile(request, url, env);
    const response = await api(request, url, env, ctx);
    return request.method === 'HEAD' ? withoutBody(response) : response;
  }

  async function scheduled(event: { scheduledTime: number }, env: Env): Promise<void> {
    await refreshTrendingIfStale(env.DB, event.scheduledTime);
    const cutoff = new Date(event.scheduledTime - 7 * 86_400_000).toISOString().slice(0, 10);
    await env.DB.prepare('DELETE FROM browse_download_days WHERE day < ?').bind(cutoff).run();
  }

  return { fetch, scheduled };
}

/**
 * Chunk paths: a missing chunk (for example one of an earlier build) must not fall back to
 * the HTML page. wrangler.jsonc `run_worker_first` sends exactly `/chunks/*` (besides the
 * API) to the Worker. The entry files `/main.js`, `/main.css` and `/metahz-theme.css` exist
 * in every build and stay asset-first, so a missing `.js` or `.css` outside `/chunks/` gets
 * the page as before.
 */
export function isChunkPath(pathname: string): boolean {
  return pathname.startsWith('/chunks/');
}

const NULL_BODY_STATUS = new Set([101, 204, 205, 304]);

/**
 * Non-API paths: the asset store answers. For a chunk path, an HTML answer is the
 * single-page fallback for a file that does not exist, so it becomes a 404. Any other
 * chunk answer passes through with missing STATIC_HEADERS added; 200 and 304 get the
 * immutable Cache-Control, every other status gets no-store (the `/chunks/*` rule of
 * web/_headers is attached by the asset worker to every status). Other paths pass through
 * untouched.
 */
async function staticFile(request: Request, url: URL, env: Env): Promise<Response> {
  const response = await env.ASSETS.fetch(request);
  if (!isChunkPath(url.pathname)) return response;
  const contentType = (response.headers.get('Content-Type') ?? '').toLowerCase();
  // No status check here: a conditional GET for a missing chunk whose If-None-Match equals
  // the page's ETag gets a 304 with Content-Type text/html, and must still become the 404.
  if ((request.method === 'GET' || request.method === 'HEAD') && contentType.startsWith('text/html')) {
    if (response.body) response.body.cancel().catch(() => undefined);
    return missingStaticFile(request.method === 'HEAD');
  }
  const headers = new Headers(response.headers);
  for (const name of Object.keys(STATIC_HEADERS)) {
    if (!headers.has(name)) headers.set(name, STATIC_HEADERS[name]);
  }
  if (response.status === 200 || response.status === 304) {
    if (!(headers.get('Cache-Control') ?? '').includes('immutable')) headers.set('Cache-Control', IMMUTABLE_CACHE);
  } else {
    headers.set('Cache-Control', 'no-store');
  }
  const body = NULL_BODY_STATUS.has(response.status) ? null : response.body;
  return new Response(body, { status: response.status, statusText: response.statusText, headers });
}

export default createWorker();
