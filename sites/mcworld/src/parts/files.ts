// R2 keys and object access of the parts library (DESIGN-PARTS 2.5, 2.6, 3.6).

import { designKey, thumbnailKey } from '../store.ts';
import type { Bucket, Db } from '../store.ts';

/** The Worker reads an archive into memory, so it refuses one over this size. */
export const MAX_ARCHIVE_BYTES = 64 * 1024 * 1024;

export type PartObjectKind = 'touchstone' | 'thumbnail' | 'plot' | 'parameters' | 'geometry';

export const plotKey = (id: string): string => `items/${id}/plot.png`;

export function attachmentKey(id: string, slot: 'parameters' | 'geometry'): string {
  return slot === 'parameters' ? `items/${id}/parameters.toml` : `items/${id}/geometry.dxf`;
}

export function archiveKey(family: string, sourceTag: string): string {
  return `parts/archives/${family}/${sourceTag}.zip`;
}

/** The five objects of a part: Touchstone, cover, curve, parameters, geometry. */
export function PART_OBJECT_KEYS(id: string, touchstoneName: string): { kind: PartObjectKind; key: string }[] {
  return [
    { kind: 'touchstone', key: designKey(id, touchstoneName) },
    { kind: 'thumbnail', key: thumbnailKey(id) },
    { kind: 'plot', key: plotKey(id) },
    { kind: 'parameters', key: attachmentKey(id, 'parameters') },
    { kind: 'geometry', key: attachmentKey(id, 'geometry') },
  ];
}

export async function readPartFile(bucket: Bucket, key: string): Promise<ArrayBuffer | null> {
  const object = await bucket.get(key);
  return object ? object.arrayBuffer() : null;
}

type HeadBucket = Bucket & { head?(key: string): Promise<{ size: number } | null> };

/** The stored size of an object, or null when it is missing; head() when the binding has it, else get(). */
export async function headOrGet(bucket: Bucket, key: string): Promise<number | null> {
  const b = bucket as HeadBucket;
  if (typeof b.head === 'function') {
    const head = await b.head(key);
    return head ? Number(head.size) : null;
  }
  const object = await bucket.get(key);
  if (!object) return null;
  const size = (object as { size?: unknown }).size;
  return typeof size === 'number' ? size : (await object.arrayBuffer()).byteLength;
}

/**
 * Deletes a part's curve, parameters and geometry objects. The cover and the Touchstone are
 * deleted by the existing deleteItemObjects; the rows stay (the item row's status decides).
 */
export async function deletePartObjects(_db: Db, bucket: Bucket, id: string): Promise<void> {
  await bucket.delete([plotKey(id), attachmentKey(id, 'parameters'), attachmentKey(id, 'geometry')]);
}
