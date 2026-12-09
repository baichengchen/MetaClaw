// Reads the exporter's output (lane mcwseed): one or more `items/` folders, each with `manifest.json` and
// one folder per part named `<family id>-<NNNN>` holding item.json, the Touchstone, TOML, DXF and PNGs.

import { existsSync, readFileSync, statSync } from 'node:fs';
import { join, resolve } from 'node:path';
import { parseToml } from '../../../../demos/metaRayBan_antenna/site/lib/toml-codec.ts';

export type ManifestEntry = { folder: string; family?: unknown; part_number?: unknown };

export type ExportPart = {
  /** The item folder name, e.g. `microstrip-bend-0713`. */
  folder: string;
  /** Absolute path of the item folder. */
  dir: string;
  /** Family id and number as the manifest lists them (checked against item.json later). */
  family: string;
  number: number;
};

export type ExportRefusal = { folder: string; family: string; number: number | null; reason: string };

export type ExportListing = { parts: ExportPart[]; refused: ExportRefusal[]; buildUtc: string | null };

const FOLDER = /^([a-z0-9-]+)-(\d{4})$/;

function readJson(path: string): unknown {
  return JSON.parse(readFileSync(path, 'utf8'));
}

/** Lists the parts of every export folder; a duplicate (family, number) is refused the second time. */
export function listExport(roots: readonly string[]): ExportListing {
  const parts: ExportPart[] = [];
  const refused: ExportRefusal[] = [];
  const seen = new Set<string>();
  let buildUtc: string | null = null;
  for (const root of roots) {
    const dir = resolve(root);
    const manifestPath = join(dir, 'manifest.json');
    if (!existsSync(manifestPath)) throw new Error('An export folder has no manifest.json.');
    const manifest = readJson(manifestPath) as { items?: unknown; source?: { build_utc?: unknown } };
    if (!Array.isArray(manifest.items)) throw new Error('An export manifest has no items list.');
    const build = manifest.source && typeof manifest.source.build_utc === 'string' ? manifest.source.build_utc : null;
    if (build !== null) {
      if (buildUtc !== null && buildUtc !== build) throw new Error('The export folders come from different data set builds.');
      buildUtc = build;
    }
    for (const raw of manifest.items as ManifestEntry[]) {
      const folder = raw && typeof raw.folder === 'string' ? raw.folder : '';
      const match = FOLDER.exec(folder);
      const family = typeof raw?.family === 'string' ? raw.family : match ? match[1] : '';
      const number = typeof raw?.part_number === 'number' ? raw.part_number : match ? Number(match[2]) : null;
      if (!match || match[1] !== family || Number(match[2]) !== number) {
        refused.push({ folder: match ? folder : '(invalid folder name)', family: match?.[1] ?? '', number, reason: 'folder name does not match the family and part number' });
        continue;
      }
      const itemDir = join(dir, folder);
      if (!existsSync(itemDir) || !statSync(itemDir).isDirectory()) {
        refused.push({ folder, family, number, reason: 'item folder missing' });
        continue;
      }
      const key = `${family}/${number}`;
      if (seen.has(key)) {
        refused.push({ folder, family, number, reason: 'duplicate part' });
        continue;
      }
      seen.add(key);
      parts.push({ folder, dir: itemDir, family, number: number as number });
    }
  }
  return { parts, refused, buildUtc };
}

export type ItemJson = {
  kind: unknown;
  file_name: unknown;
  title: unknown;
  description: unknown;
  tags: unknown;
  summary: unknown;
  family: unknown;
  part_number: unknown;
  category: unknown;
};

export type PartFiles = {
  item: ItemJson;
  touchstoneName: string;
  touchstone: Uint8Array;
  tomlName: string;
  tomlBytes: Uint8Array;
  toml: Record<string, unknown>;
  dxfName: string;
  dxf: Uint8Array;
  thumbnail: Uint8Array;
  plot: Uint8Array;
};

export const FILE_NAME = /^[a-z0-9-]+-\d{4}\.(s2p|s3p|toml|dxf)$/;

/** Reads one part's files; throws a short reason when one is missing or unreadable. */
export function readPartFiles(part: ExportPart): PartFiles {
  const at = (name: string) => join(part.dir, name);
  const read = (name: string, what: string): Uint8Array => {
    try {
      if (statSync(at(name)).isFile()) return readFileSync(at(name));
    } catch {
      // Keep local paths out of the refusal report.
    }
    throw new Error(`${what} missing or unreadable`);
  };
  let item: ItemJson;
  try {
    item = readJson(at('item.json')) as ItemJson;
  } catch {
    throw new Error('item.json missing or not JSON');
  }
  if (!item || typeof item !== 'object') throw new Error('item.json is not an object');
  if (typeof item.file_name !== 'string' || !FILE_NAME.test(item.file_name)) throw new Error('main file name not valid');
  const touchstoneName = item.file_name;
  const base = touchstoneName.replace(/\.[^.]+$/, '');
  if (base !== part.folder) throw new Error('main file name does not match the folder');
  const tomlName = `${base}.toml`;
  const dxfName = `${base}.dxf`;
  const tomlBytes = read(tomlName, 'TOML');
  let toml: Record<string, unknown>;
  try {
    toml = parseToml(tomlBytes) as Record<string, unknown>;
  } catch {
    throw new Error('TOML not readable');
  }
  return {
    item,
    touchstoneName,
    touchstone: read(touchstoneName, 'Touchstone'),
    tomlName,
    tomlBytes,
    toml,
    dxfName,
    dxf: read(dxfName, 'DXF'),
    thumbnail: read('thumbnail.png', 'thumbnail.png'),
    plot: read('sparams.png', 'sparams.png'),
  };
}
