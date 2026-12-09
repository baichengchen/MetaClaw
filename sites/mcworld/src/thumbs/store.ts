// R2 keys, content types and the D1 statements of item images (DESIGN-THUMBS 1.2, 1.6).
// Every image change is one conditional statement read through meta.changes.

import { MAX_IMAGE_CHANGES } from '../../../../demos/metaRayBan_antenna/site/lib/mcworld/thumbs/shared.ts';
import type { RasterType, ThumbSource, ThumbType } from '../../../../demos/metaRayBan_antenna/site/lib/mcworld/thumbs/shared.ts';
import type { Db } from '../store.ts';

export { thumbFields } from './item-fields.ts';
export type { ThumbItemFields, ThumbRowFields } from './item-fields.ts';

export type ThumbNotice = { source: 'client' } | { source: 'generated'; set_aside?: string };
export type StoredThumbnail = { bytes: Uint8Array<ArrayBuffer>; type: ThumbType; source: ThumbSource; generator: number | null; notice: ThumbNotice };

const THUMB_TYPES: readonly ThumbType[] = ['png', 'webp', 'svg'];
const COVER_TYPES: readonly RasterType[] = ['png', 'webp'];

/** items/<id>/thumbnail.<png|webp|svg> (thumbnail.png is also the pre-0007 key). */
export function thumbnailObjectKey(id: string, type: ThumbType): string {
  return `items/${id}/thumbnail.${type}`;
}

/** items/<id>/cover.<png|webp> */
export function coverObjectKey(id: string, type: RasterType): string {
  return `items/${id}/cover.${type}`;
}

export function thumbnailContentType(type: ThumbType): string {
  if (type === 'svg') return 'image/svg+xml; charset=utf-8';
  return type === 'webp' ? 'image/webp' : 'image/png';
}

export function coverContentType(type: RasterType): string {
  return thumbnailContentType(type);
}

/** The five image keys of an item. */
export function allImageKeys(id: string): string[] {
  return [...THUMB_TYPES.map((t) => thumbnailObjectKey(id, t)), ...COVER_TYPES.map((t) => coverObjectKey(id, t))];
}

export function isThumbType(value: unknown): value is ThumbType {
  return value === 'png' || value === 'webp' || value === 'svg';
}

export function isRasterType(value: unknown): value is RasterType {
  return value === 'png' || value === 'webp';
}

/** The type whose key holds the row's image: thumbnail_type, or png for a pre-0007 row with has_thumbnail = 1. */
export function storedThumbnailType(row: { has_thumbnail?: unknown; thumbnail_type?: unknown }): ThumbType | null {
  if (isThumbType(row.thumbnail_type)) return row.thumbnail_type;
  return Number(row.has_thumbnail) === 1 ? 'png' : null;
}

export type ImageState = {
  id: string;
  owner_uid: string;
  status: string;
  has_thumbnail: number;
  thumbnail_type: ThumbType | null;
  thumbnail_source: ThumbSource | null;
  thumbnail_generator: number | null;
  thumbnail_rev: number;
  cover_type: RasterType | null;
  cover_rev: number;
  image_changes: number;
};

export async function readImageState(db: Db, id: string): Promise<ImageState | null> {
  return db
    .prepare(`SELECT id, owner_uid, status, has_thumbnail, thumbnail_type, thumbnail_source, thumbnail_generator,
        thumbnail_rev, cover_type, cover_rev, image_changes FROM items WHERE id = ?`)
    .bind(id)
    .first<ImageState>();
}

/** The owner's client image; refused (0 changes) for another account, a removed item or after 50 changes. */
export async function setClientThumbnail(db: Db, args: { id: string; uid: string; type: RasterType; now: number }): Promise<boolean> {
  const result = await db
    .prepare(`UPDATE items SET has_thumbnail = 1, thumbnail_type = ?, thumbnail_source = 'client', thumbnail_generator = NULL,
        thumbnail_rev = thumbnail_rev + 1, image_changes = image_changes + 1, updated_at = ?
      WHERE id = ? AND owner_uid = ? AND status != 'removed' AND image_changes < ${MAX_IMAGE_CHANGES}`)
    .bind(args.type, args.now, args.id, args.uid)
    .run();
  return result.meta.changes === 1;
}

/** The owner's reset to the generated image (not counted against the cap). */
export async function setGeneratedByOwner(db: Db, args: { id: string; uid: string; generator: number; now: number }): Promise<boolean> {
  const result = await db
    .prepare(`UPDATE items SET has_thumbnail = 1, thumbnail_type = 'svg', thumbnail_source = 'generated', thumbnail_generator = ?,
        thumbnail_rev = thumbnail_rev + 1, updated_at = ?
      WHERE id = ? AND owner_uid = ? AND status != 'removed'`)
    .bind(args.generator, args.now, args.id, args.uid)
    .run();
  return result.meta.changes === 1;
}

/** The owner's cover; refused like setClientThumbnail. */
export async function setCover(db: Db, args: { id: string; uid: string; type: RasterType; now: number }): Promise<boolean> {
  const result = await db
    .prepare(`UPDATE items SET cover_type = ?, cover_rev = cover_rev + 1, image_changes = image_changes + 1, updated_at = ?
      WHERE id = ? AND owner_uid = ? AND status != 'removed' AND image_changes < ${MAX_IMAGE_CHANGES}`)
    .bind(args.type, args.now, args.id, args.uid)
    .run();
  return result.meta.changes === 1;
}

/** Removes the cover: the owner's (uid set) or an administrator's (uid null). */
export async function clearCover(db: Db, args: { id: string; uid: string | null; now: number }): Promise<boolean> {
  const owner = args.uid === null ? '' : ' AND owner_uid = ?';
  const binds: unknown[] = [args.now, args.id];
  if (args.uid !== null) binds.push(args.uid);
  const result = await db
    .prepare(`UPDATE items SET cover_type = NULL, cover_rev = cover_rev + 1, updated_at = ?
      WHERE id = ?${owner} AND status != 'removed' AND cover_type IS NOT NULL`)
    .bind(...binds)
    .run();
  return result.meta.changes === 1;
}

/** The backfill's candidate condition (DESIGN-THUMBS 4), with one bind for regenerate_below (NULL = off). */
export const BACKFILL_CONDITION = `(has_thumbnail = 0 OR thumbnail_type IS NULL
  OR (? IS NOT NULL AND thumbnail_source = 'generated' AND COALESCE(thumbnail_generator, 0) < ?))`;
