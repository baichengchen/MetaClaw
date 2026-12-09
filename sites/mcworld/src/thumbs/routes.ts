// The image routes (DESIGN-THUMBS 1.6): the public thumbnail and cover, the owner's image changes, the
// administrator's cover removal and backfill. Errors are the Worker's JSON errors (ApiError); the router
// adds CORS, OPTIONS, HEAD (as GET without a body) and 405.

import { COVER_LIMITS, GENERATOR_VERSION, MAX_IMAGE_CHANGES, THUMB_LIMITS } from '../../../../demos/metaRayBan_antenna/site/lib/mcworld/thumbs/shared.ts';
import type { RasterType } from '../../../../demos/metaRayBan_antenna/site/lib/mcworld/thumbs/shared.ts';
import { ApiError, json, readJsonBody } from '../http.ts';
import { getItem, toItem } from '../store.ts';
import type { Bucket, Db } from '../store.ts';
import { isItemId } from '../validate.ts';
import { backfillThumbnails, generatedImageFor } from './backfill.ts';
import { generateThumbnail } from './generate.ts';
import type { ThumbContext, ThumbHost, ThumbRoute } from './mount.ts';
import { RASTER_SENTENCES, inspectRaster, rasterTypeOf } from './raster-check.ts';
import { CACHE_FALLBACK, imageCache, imageResponse } from './responses.ts';
import {
  clearCover,
  coverContentType,
  coverObjectKey,
  readImageState,
  setClientThumbnail,
  setCover,
  setGeneratedByOwner,
  storedThumbnailType,
  thumbFields,
  thumbnailContentType,
  thumbnailObjectKey,
} from './store.ts';
import type { ImageState } from './store.ts';

export const THUMB_SENTENCES = Object.freeze({
  notFound: 'That MCItem does not exist.',
  noCover: 'That MCItem has no cover.',
  owner: 'Only the owner can change the pictures of this MCItem.',
  admin: 'Only an administrator can do this.',
  tooManyChanges: "This design's picture has been changed too many times.",
});

const notFound = () => new ApiError('not_found', THUMB_SENTENCES.notFound);

function idParam(c: ThumbContext): string {
  const id = c.params[0];
  if (!isItemId(id)) throw notFound();
  return id;
}

function parseSummary(text: unknown): Record<string, string | number> {
  try {
    const value = JSON.parse(String(text ?? '{}'));
    return value && typeof value === 'object' && !Array.isArray(value) ? value : {};
  } catch {
    return {};
  }
}

/** Reads an image body: the declared length first, then at most `maxBytes`. */
async function readImageBody(request: Request, maxBytes: number, tooLarge: string): Promise<Uint8Array<ArrayBuffer>> {
  const declared = request.headers.get('Content-Length');
  if (declared !== null) {
    if (!/^\d{1,15}$/.test(declared)) throw new ApiError('invalid', 'The request has an unreadable length.');
    if (Number(declared) > maxBytes) throw new ApiError('too_large', tooLarge);
  }
  const chunks: Uint8Array[] = [];
  let total = 0;
  if (request.body) {
    const reader = request.body.getReader();
    for (;;) {
      const { done, value } = await reader.read();
      if (done) break;
      total += value.byteLength;
      if (total > maxBytes) {
        await reader.cancel().catch(() => undefined);
        throw new ApiError('too_large', tooLarge);
      }
      chunks.push(value);
    }
  }
  const out = new Uint8Array(new ArrayBuffer(total));
  let offset = 0;
  for (const chunk of chunks) {
    out.set(chunk, offset);
    offset += chunk.byteLength;
  }
  return out;
}

/** The item answer for its owner, with the image fields from the row (whatever toItem already adds). */
async function itemAnswer(db: Db, id: string): Promise<Response> {
  const row = await getItem(db, id);
  const state = await readImageState(db, id);
  if (!row || !state) throw notFound();
  return json({ item: { ...toItem(row, true), ...thumbFields(state) } });
}

/** The signed-in owner's item: removed (or someone else's hidden item) is 404, another account 403. */
async function ownedState(c: ThumbContext, host: ThumbHost): Promise<{ uid: string; id: string; state: ImageState }> {
  const uid = await host.signedInUid();
  const id = idParam(c);
  const state = await readImageState(c.db, id);
  if (!state || state.status === 'removed' || (state.status === 'hidden' && state.owner_uid !== uid)) throw notFound();
  if (state.owner_uid !== uid) throw new ApiError('forbidden', THUMB_SENTENCES.owner);
  return { uid, id, state };
}

async function requireAdmin(host: ThumbHost): Promise<string> {
  const uid = await host.signedInUid();
  if (!host.isAdmin(uid)) throw new ApiError('forbidden', THUMB_SENTENCES.admin);
  return uid;
}

/** Deletes every thumbnail key except the one the row names now (re-read, so a racing change keeps its object). */
async function dropOtherThumbnails(db: Db, bucket: Bucket, id: string): Promise<void> {
  const state = await readImageState(db, id);
  const keep = state ? storedThumbnailType(state) : null;
  const keys = (['png', 'webp', 'svg'] as const).filter((t) => t !== keep).map((t) => thumbnailObjectKey(id, t));
  await bucket.delete(keys).catch(() => undefined);
}

async function dropOtherCovers(db: Db, bucket: Bucket, id: string): Promise<void> {
  const state = await readImageState(db, id);
  const keep = state?.cover_type ?? null;
  const keys = (['png', 'webp'] as const).filter((t) => t !== keep).map((t) => coverObjectKey(id, t));
  await bucket.delete(keys).catch(() => undefined);
}

function refusedImage(message: string): ApiError {
  return new ApiError('invalid', message);
}

// ---------------------------------------------------------------- public

async function getThumbnail(c: ThumbContext): Promise<Response> {
  const id = idParam(c);
  const row = await c.db
    .prepare(`SELECT id, kind, summary, payload_bytes, status, has_thumbnail,
      thumbnail_type, thumbnail_rev, library, updated_at FROM items WHERE id = ?`)
    .bind(id)
    .first<{ id: string; kind: string; summary: string; payload_bytes: number; status: string; has_thumbnail: number;
      thumbnail_type: string | null; thumbnail_rev: number; library: number; updated_at: number }>();
  if (!row || row.status !== 'published') throw notFound();
  const type = storedThumbnailType(row);
  if (type) {
    const revision = Number(row.thumbnail_rev ?? 0);
    const load = async () => {
      const object = await c.bucket.get(thumbnailObjectKey(id, type));
      return object ? imageResponse(await object.arrayBuffer(), type, imageCache(c.url, revision)) : null;
    };
    // Imported part pictures are immutable. Mutable community pictures still
    // use the short response cache because their R2 keys are overwritten in place.
    const stored = c.revisionImage && row.library === 1 && c.url.searchParams.get('v') === String(revision)
      ? await c.revisionImage(`${revision}:${row.updated_at}:${type}`, load)
      : await load();
    if (stored) return stored;
  }
  // A published row without a stored image (before 0007, an older Worker, a lost object): the glyph, not stored.
  console.error('mcworld: serving a generated thumbnail for an item without a stored image', id);
  const bytes = generateThumbnail({ id, kind: row.kind, summary: parseSummary(row.summary), payloadBytes: Number(row.payload_bytes) || 0, file: null, fileName: null });
  return imageResponse(bytes, 'svg', CACHE_FALLBACK);
}

async function getCover(c: ThumbContext): Promise<Response> {
  const id = idParam(c);
  const state = await readImageState(c.db, id);
  if (!state || state.status !== 'published' || (state.cover_type !== 'png' && state.cover_type !== 'webp')) {
    throw new ApiError('not_found', state && state.status === 'published' ? THUMB_SENTENCES.noCover : THUMB_SENTENCES.notFound);
  }
  const object = await c.bucket.get(coverObjectKey(id, state.cover_type));
  if (!object) throw new ApiError('not_found', THUMB_SENTENCES.noCover);
  return imageResponse(await object.arrayBuffer(), state.cover_type, imageCache(c.url, Number(state.cover_rev ?? 0)), 'cover');
}

// ---------------------------------------------------------------- owner

async function putThumbnail(c: ThumbContext, host: ThumbHost): Promise<Response> {
  const { uid, id, state } = await ownedState(c, host);
  const declared = rasterTypeOf(c.request.headers.get('Content-Type'));
  if (!declared) throw refusedImage(RASTER_SENTENCES.type);
  const bytes = await readImageBody(c.request, THUMB_LIMITS.maxBytes, RASTER_SENTENCES.thumbnailBytes);
  const facts = inspectRaster(bytes, declared, 'thumbnail');
  if ('refused' in facts) throw refusedImage(facts.refused);
  if (Number(state.image_changes) >= MAX_IMAGE_CHANGES) throw refusedImage(THUMB_SENTENCES.tooManyChanges);
  const key = thumbnailObjectKey(id, facts.type);
  await c.bucket.put(key, facts.bytes, { httpMetadata: { contentType: thumbnailContentType(facts.type) } });
  if (!(await setClientThumbnail(c.db, { id, uid, type: facts.type, now: c.now }))) {
    const after = await readImageState(c.db, id);
    if (!after || storedThumbnailType(after) !== facts.type) await c.bucket.delete(key).catch(() => undefined);
    if (after && after.status !== 'removed' && Number(after.image_changes) >= MAX_IMAGE_CHANGES) throw refusedImage(THUMB_SENTENCES.tooManyChanges);
    throw notFound();
  }
  await dropOtherThumbnails(c.db, c.bucket, id);
  return itemAnswer(c.db, id);
}

async function deleteThumbnail(c: ThumbContext, host: ThumbHost): Promise<Response> {
  const { uid, id } = await ownedState(c, host);
  const row = await getItem(c.db, id);
  if (!row) throw notFound();
  const bytes = await generatedImageFor(c.bucket, row);
  const key = thumbnailObjectKey(id, 'svg');
  await c.bucket.put(key, bytes, { httpMetadata: { contentType: thumbnailContentType('svg') } });
  if (!(await setGeneratedByOwner(c.db, { id, uid, generator: GENERATOR_VERSION, now: c.now }))) {
    const after = await readImageState(c.db, id);
    if (!after || storedThumbnailType(after) !== 'svg') await c.bucket.delete(key).catch(() => undefined);
    throw notFound();
  }
  await dropOtherThumbnails(c.db, c.bucket, id);
  return itemAnswer(c.db, id);
}

async function putCover(c: ThumbContext, host: ThumbHost): Promise<Response> {
  const { uid, id, state } = await ownedState(c, host);
  const declared = rasterTypeOf(c.request.headers.get('Content-Type'));
  if (!declared) throw refusedImage(RASTER_SENTENCES.type);
  const bytes = await readImageBody(c.request, COVER_LIMITS.maxBytes, RASTER_SENTENCES.coverBytes);
  const facts = inspectRaster(bytes, declared, 'cover');
  if ('refused' in facts) throw refusedImage(facts.refused);
  if (Number(state.image_changes) >= MAX_IMAGE_CHANGES) throw refusedImage(THUMB_SENTENCES.tooManyChanges);
  const type: RasterType = facts.type;
  const key = coverObjectKey(id, type);
  await c.bucket.put(key, facts.bytes, { httpMetadata: { contentType: coverContentType(type) } });
  if (!(await setCover(c.db, { id, uid, type, now: c.now }))) {
    const after = await readImageState(c.db, id);
    if (!after || after.cover_type !== type) await c.bucket.delete(key).catch(() => undefined);
    if (after && after.status !== 'removed' && Number(after.image_changes) >= MAX_IMAGE_CHANGES) throw refusedImage(THUMB_SENTENCES.tooManyChanges);
    throw notFound();
  }
  await dropOtherCovers(c.db, c.bucket, id);
  return itemAnswer(c.db, id);
}

async function deleteCover(c: ThumbContext, host: ThumbHost): Promise<Response> {
  const { uid, id, state } = await ownedState(c, host);
  if (state.cover_type !== null) {
    await clearCover(c.db, { id, uid, now: c.now });
    await dropOtherCovers(c.db, c.bucket, id);
  }
  return itemAnswer(c.db, id);
}

// ---------------------------------------------------------------- administrator

async function postRemoveCover(c: ThumbContext, host: ThumbHost): Promise<Response> {
  await requireAdmin(host);
  const id = idParam(c);
  const state = await readImageState(c.db, id);
  if (!state) throw notFound();
  if (state.cover_type !== null) {
    await clearCover(c.db, { id, uid: null, now: c.now });
    await dropOtherCovers(c.db, c.bucket, id);
  }
  return json({ ok: true });
}

function backfillBody(body: unknown): { dryRun: boolean; limit: number; after: string | null; regenerateBelow: number | null; checkObjects: boolean } {
  if (!body || typeof body !== 'object' || Array.isArray(body)) throw new ApiError('invalid', 'The request must be a JSON object.');
  const b = body as Record<string, unknown>;
  if (typeof b.dry_run !== 'boolean') throw new ApiError('invalid', 'Say whether this is a dry run.');
  let limit = 50;
  if (b.limit !== undefined) {
    if (typeof b.limit !== 'number' || !Number.isInteger(b.limit) || b.limit < 1 || b.limit > 50) throw new ApiError('invalid', 'The limit must be 1 to 50.');
    limit = b.limit;
  }
  let after: string | null = null;
  if (b.after !== undefined && b.after !== null) {
    if (!isItemId(b.after)) throw new ApiError('invalid', 'The starting item id is not valid.');
    after = b.after;
  }
  let regenerateBelow: number | null = null;
  if (b.regenerate_below !== undefined && b.regenerate_below !== null) {
    if (typeof b.regenerate_below !== 'number' || !Number.isInteger(b.regenerate_below) || b.regenerate_below < 1 || b.regenerate_below > 1_000_000) {
      throw new ApiError('invalid', 'The generator version must be a positive whole number.');
    }
    regenerateBelow = b.regenerate_below;
  }
  if (b.check_objects !== undefined && typeof b.check_objects !== 'boolean') throw new ApiError('invalid', 'Say whether to look up the stored images.');
  return { dryRun: b.dry_run, limit, after, regenerateBelow, checkObjects: b.check_objects === true };
}

async function postBackfill(c: ThumbContext, host: ThumbHost): Promise<Response> {
  await requireAdmin(host);
  const options = backfillBody(await readJsonBody(c.request, 4096));
  const result = await backfillThumbnails(c.db, c.bucket, { ...options, now: c.now });
  return json({ candidates: result.candidates, written: result.written, next_after: result.nextAfter });
}

export const THUMB_ROUTES: readonly ThumbRoute[] = Object.freeze([
  { pattern: /^\/api\/v1\/items\/([^/]+)\/thumbnail$/, methods: Object.freeze({ GET: getThumbnail, PUT: putThumbnail, DELETE: deleteThumbnail }) },
  { pattern: /^\/api\/v1\/items\/([^/]+)\/cover$/, methods: Object.freeze({ GET: getCover, PUT: putCover, DELETE: deleteCover }) },
  { pattern: /^\/api\/v1\/admin\/items\/([^/]+)\/remove-cover$/, methods: Object.freeze({ POST: postRemoveCover }) },
  { pattern: /^\/api\/v1\/admin\/thumbnails\/backfill$/, methods: Object.freeze({ POST: postBackfill }) },
]);
