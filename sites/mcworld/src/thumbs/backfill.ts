// Images for items stored before migration 0007, by an older Worker, or by an import that bypassed
// publishItem (DESIGN-THUMBS 4). Every write is a conditional UPDATE that repeats the candidate
// condition, so a second run, or a run racing an owner's change, writes nothing new.

import { GENERATOR_VERSION } from '../../../../demos/metaRayBan_antenna/site/lib/mcworld/thumbs/shared.ts';
import type { ThumbType } from '../../../../demos/metaRayBan_antenna/site/lib/mcworld/thumbs/shared.ts';
import { readPayload, readStoredFile } from '../store.ts';
import type { Bucket, Db, ItemRow } from '../store.ts';
import { generateThumbnail } from './generate.ts';
import { G1_KINDS, MAX_G1_FILE_BYTES } from './plots.ts';
import { isThumbType, thumbnailContentType, thumbnailObjectKey } from './store.ts';

export type BackfillReason = 'missing' | 'untyped' | 'old-generator' | 'object-missing';
export type BackfillOptions = { dryRun: boolean; limit: number; after: string | null; regenerateBelow: number | null; checkObjects: boolean; now: number };
export type BackfillResult = { candidates: { id: string; kind: string; reason: BackfillReason }[]; written: number; nextAfter: string | null };

type DesignRow = Pick<ItemRow, 'id' | 'kind' | 'summary' | 'payload_bytes' | 'format' | 'file_name'>;
type Row = DesignRow & {
  has_thumbnail: number;
  thumbnail_type: string | null;
  thumbnail_source: string | null;
  thumbnail_generator: number | null;
};

const ROW_COLUMNS = `id, kind, summary, payload_bytes, format, file_name, has_thumbnail, thumbnail_type, thumbnail_source, thumbnail_generator`;

function reasonOf(row: Row, regenerateBelow: number | null): BackfillReason | null {
  if (Number(row.has_thumbnail) !== 1) return 'missing';
  if (row.thumbnail_type === null || row.thumbnail_type === undefined) return 'untyped';
  if (regenerateBelow !== null && row.thumbnail_source === 'generated' && Number(row.thumbnail_generator ?? 0) < regenerateBelow) return 'old-generator';
  return null;
}

function parseSummary(text: unknown): Record<string, string | number> {
  try {
    const value = JSON.parse(String(text ?? '{}'));
    return value && typeof value === 'object' && !Array.isArray(value) ? value : {};
  } catch {
    return {};
  }
}

/** The stored design file, when its kind has a G1 drawing and it is at most 2 MiB; else null. */
async function designFile(bucket: Bucket, row: DesignRow): Promise<Uint8Array | string | null> {
  if (!G1_KINDS.has(row.kind) || Number(row.payload_bytes) > MAX_G1_FILE_BYTES) return null;
  try {
    if ((row.format ?? 'json') === 'json') return await readPayload(bucket, row.id);
    const stored = await readStoredFile(bucket, row);
    return stored && stored.bytes.byteLength <= MAX_G1_FILE_BYTES ? new Uint8Array(stored.bytes) : null;
  } catch {
    return null;
  }
}

/** The generated image of a stored item (the G1 drawing reads the stored file when it is at most 2 MiB). */
export async function generatedImageFor(bucket: Bucket, row: DesignRow): Promise<Uint8Array<ArrayBuffer>> {
  return generateThumbnail({
    id: row.id,
    kind: row.kind,
    summary: parseSummary(row.summary),
    payloadBytes: Number(row.payload_bytes) || 0,
    file: await designFile(bucket, row),
    fileName: row.file_name ?? null,
    format: row.format ?? 'json',
  });
}

async function currentType(db: Db, id: string): Promise<string | null> {
  const row = await db.prepare('SELECT thumbnail_type FROM items WHERE id = ?').bind(id).first<{ thumbnail_type: string | null }>();
  return row?.thumbnail_type ?? null;
}

/** Puts the generated SVG and writes the row when `condition` still holds; removes the object otherwise. */
async function writeGenerated(db: Db, bucket: Bucket, row: Row, condition: string, binds: unknown[]): Promise<boolean> {
  const bytes = await generatedImageFor(bucket, row);
  const key = thumbnailObjectKey(row.id, 'svg');
  await bucket.put(key, bytes, { httpMetadata: { contentType: thumbnailContentType('svg') } });
  const result = await db
    .prepare(`UPDATE items SET has_thumbnail = 1, thumbnail_type = 'svg', thumbnail_source = 'generated', thumbnail_generator = ?,
        thumbnail_rev = thumbnail_rev + 1 WHERE id = ? AND status != 'removed' AND ${condition}`)
    .bind(GENERATOR_VERSION, row.id, ...binds)
    .run();
  if (result.meta.changes !== 1) {
    if ((await currentType(db, row.id)) !== 'svg') await bucket.delete(key).catch(() => undefined);
    return false;
  }
  // One thumbnail key per item: the raster keys of a replaced (missing or untyped) image go.
  const others = (['png', 'webp'] as ThumbType[]).map((t) => thumbnailObjectKey(row.id, t));
  if (row.thumbnail_type !== null && isThumbType(row.thumbnail_type) && row.thumbnail_type !== 'svg') await bucket.delete(others).catch(() => undefined);
  return true;
}

async function applyOne(db: Db, bucket: Bucket, row: Row, reason: BackfillReason, regenerateBelow: number | null): Promise<boolean> {
  switch (reason) {
    case 'missing':
      return writeGenerated(db, bucket, row, 'has_thumbnail = 0', []);
    case 'untyped': {
      // A pre-0007 row with its PNG present is only typed; without the PNG it gets the generated image.
      if (await bucket.get(thumbnailObjectKey(row.id, 'png'))) {
        const result = await db
          .prepare(`UPDATE items SET thumbnail_type = 'png', thumbnail_source = 'client', thumbnail_rev = thumbnail_rev + 1
            WHERE id = ? AND status != 'removed' AND has_thumbnail = 1 AND thumbnail_type IS NULL`)
          .bind(row.id)
          .run();
        return result.meta.changes === 1;
      }
      return writeGenerated(db, bucket, row, 'has_thumbnail = 1 AND thumbnail_type IS NULL', []);
    }
    case 'old-generator':
      return writeGenerated(db, bucket, row, `thumbnail_source = 'generated' AND COALESCE(thumbnail_generator, 0) < ?`, [regenerateBelow ?? 0]);
    case 'object-missing':
      return writeGenerated(db, bucket, row, 'thumbnail_type = ?', [row.thumbnail_type]);
    default:
      return false;
  }
}

function clampLimit(limit: number): number {
  return Number.isSafeInteger(limit) ? Math.min(500, Math.max(1, limit)) : 100;
}

/**
 * Rows ordered by id after `after`, at most `limit` of them: without `checkObjects` only rows matching
 * the candidate condition; with it every non-removed row, whose stored object is also looked up.
 * A dry run lists the candidates and writes nothing.
 */
export async function backfillThumbnails(db: Db, bucket: Bucket, options: BackfillOptions): Promise<BackfillResult> {
  const limit = clampLimit(options.limit);
  const below = options.regenerateBelow !== null && Number.isFinite(options.regenerateBelow) ? options.regenerateBelow : null;
  const after = typeof options.after === 'string' ? options.after : '';
  const condition = options.checkObjects
    ? ''
    : ` AND (has_thumbnail = 0 OR thumbnail_type IS NULL OR (? IS NOT NULL AND thumbnail_source = 'generated' AND COALESCE(thumbnail_generator, 0) < ?))`;
  const binds: unknown[] = [after];
  if (!options.checkObjects) binds.push(below, below);
  binds.push(limit);
  const { results } = await db
    .prepare(`SELECT ${ROW_COLUMNS} FROM items WHERE status != 'removed' AND id > ?${condition} ORDER BY id LIMIT ?`)
    .bind(...binds)
    .all<Row>();
  const candidates: BackfillResult['candidates'] = [];
  let written = 0;
  for (const row of results) {
    let reason = reasonOf(row, below);
    if (!reason && options.checkObjects && isThumbType(row.thumbnail_type)) {
      if (!(await bucket.get(thumbnailObjectKey(row.id, row.thumbnail_type)))) reason = 'object-missing';
    }
    if (!reason) continue;
    candidates.push({ id: row.id, kind: row.kind, reason });
    if (!options.dryRun && (await applyOne(db, bucket, row, reason, below))) written += 1;
  }
  const nextAfter = results.length === limit ? results[results.length - 1].id : null;
  return { candidates, written, nextAfter };
}

/** For imports that write rows without publishItem: stores the generated image when the row has none. */
export async function storeGeneratedThumbnail(
  db: Db,
  bucket: Bucket,
  row: Pick<ItemRow, 'id' | 'kind' | 'summary' | 'payload_bytes' | 'format' | 'file_name'>,
  now: number,
): Promise<boolean> {
  void now; // Image writes of the backfill do not change updated_at; kept for the import drivers' call shape.
  const full: Row = { ...row, has_thumbnail: 0, thumbnail_type: null, thumbnail_source: null, thumbnail_generator: null };
  return writeGenerated(db, bucket, full, '(has_thumbnail = 0 OR thumbnail_type IS NULL)', []);
}
