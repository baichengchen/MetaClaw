// The image fields of an item answer (migration 0007). Pure, with only a type import, so store.ts can
// use it without an import cycle (as social/item-fields.ts does for the social counters).

import type { RasterType, ThumbSource, ThumbType } from '../../../../demos/metaRayBan_antenna/site/lib/mcworld/thumbs/shared.ts';

export type ThumbRowFields = {
  thumbnail_type: ThumbType | null;
  thumbnail_source: ThumbSource | null;
  thumbnail_rev: number;
  cover_type: RasterType | null;
  cover_rev: number;
};

export type ThumbItemFields = { thumbnail_url: string; cover_url: string | null };

function rev(value: unknown): number {
  const n = Number(value ?? 0);
  return Number.isSafeInteger(n) && n >= 0 ? n : 0;
}

/** `thumbnail_url` always (the stored image, or the generated one until the backfill); `cover_url` when a cover exists. */
export function thumbFields(row: { id: string } & Partial<ThumbRowFields>): ThumbItemFields {
  const id = encodeURIComponent(String(row.id));
  const cover = row.cover_type === 'png' || row.cover_type === 'webp';
  return {
    thumbnail_url: `/api/v1/items/${id}/thumbnail?v=${rev(row.thumbnail_rev)}`,
    cover_url: cover ? `/api/v1/items/${id}/cover?v=${rev(row.cover_rev)}` : null,
  };
}
