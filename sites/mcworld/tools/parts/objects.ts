// R2 keys of a part (DESIGN-PARTS 2.5) and the bulk files `objects/<type>.json`, the input format of
// `wrangler r2 bulk put --filename`. File paths in them are relative to the plan folder (run wrangler
// from there), so no output file carries a local folder name.

import { designKey, thumbnailKey } from '../../src/store.ts';
import { archiveKey, attachmentKey, plotKey } from '../../src/parts/files.ts';

export type ObjectType = 'touchstone' | 'png' | 'toml' | 'dxf' | 'zip';

export const OBJECT_TYPES: readonly ObjectType[] = ['touchstone', 'png', 'toml', 'dxf', 'zip'];

export const CONTENT_TYPES: Readonly<Record<ObjectType, string>> = {
  touchstone: 'application/octet-stream',
  png: 'image/png',
  toml: 'application/toml; charset=utf-8',
  dxf: 'application/dxf',
  zip: 'application/zip',
};

export type BulkEntry = { key: string; file: string };

export type PartObject = { type: ObjectType; key: string; localName: string; bytes: number };

/** The five objects of a part, in the order touchstone, cover, curve, parameters, geometry. */
export function partObjects(
  id: string,
  files: { touchstoneName: string; touchstoneBytes: number; thumbnailBytes: number; plotBytes: number; tomlName: string; tomlBytes: number; dxfName: string; dxfBytes: number },
): PartObject[] {
  return [
    { type: 'touchstone', key: designKey(id, files.touchstoneName), localName: files.touchstoneName, bytes: files.touchstoneBytes },
    { type: 'png', key: thumbnailKey(id), localName: 'thumbnail.png', bytes: files.thumbnailBytes },
    { type: 'png', key: plotKey(id), localName: 'sparams.png', bytes: files.plotBytes },
    { type: 'toml', key: attachmentKey(id, 'parameters'), localName: files.tomlName, bytes: files.tomlBytes },
    { type: 'dxf', key: attachmentKey(id, 'geometry'), localName: files.dxfName, bytes: files.dxfBytes },
  ];
}

/** `20261201T191030Z` from `2026-12-01T19:10:30.470Z`. */
export function sourceTag(sourceVersion: string): string {
  const m = /^(\d{4})-(\d{2})-(\d{2})T(\d{2}):(\d{2}):(\d{2})/.exec(sourceVersion);
  if (!m) throw new Error('The source version must be an ISO 8601 UTC time.');
  return `${m[1]}${m[2]}${m[3]}T${m[4]}${m[5]}${m[6]}Z`;
}

export function familyArchiveKey(family: string, sourceVersion: string): string {
  return archiveKey(family, sourceTag(sourceVersion));
}

export function archiveFileName(family: string, sourceVersion: string): string {
  return `${family}-${sourceTag(sourceVersion)}.zip`;
}
