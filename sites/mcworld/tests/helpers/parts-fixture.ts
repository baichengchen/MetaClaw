// TEST-ONLY parts library rows and objects through plain SQL (no dependency on the import tool):
// the official account, one part_families row, `count` part items with parts, part_files and
// part_neighbours rows and their five R2 objects each, optionally the family archive. The same
// statements run on the node:sqlite fake and on local workerd D1.

import { archiveKey, attachmentKey, plotKey } from '../../src/parts/files.ts';
import { partItemId } from '../../src/parts/specs.ts';
import type { ParamSpec } from '../../src/parts/types.ts';
import { designKey, thumbnailKey } from '../../src/store.ts';
import { pngHeader } from './harness.ts';

export const OFFICIAL_UID = 'metahz-official';
export const OFFICIAL_PUBLIC_ID = 'metahz0000';
export const SOURCE_TAG = '20261201T191030Z';
export const SOURCE_VERSION = '2026-12-01T19:10:30.470Z';

type Stmt = { bind(...values: unknown[]): Stmt; run(): Promise<unknown> };
export type SeedTarget = {
  db: { prepare(sql: string): Stmt; batch(statements: Stmt[]): Promise<unknown> };
  r2: { put(key: string, value: string | ArrayBuffer | Uint8Array, options?: { httpMetadata?: { contentType?: string } }): Promise<unknown> };
  clock?: { now: number };
};

/** One range, one numeric choice and one text choice, as a family's specs (DESIGN-PARTS 1.6). */
export const TEST_SPECS: ParamSpec[] = [
  { slot: 'p1', name: 'w_mm', label: 'Trace width', short: 'w', unit: 'mm', control: 'range', min: 0.1, max: 0.4, step: 0.05, main: true },
  { slot: 'p2', name: 'drill_mm', label: 'Drill diameter', short: 'Drill', unit: 'mm', control: 'choice', values: [0.2, 0.25, 0.3], main: true },
  {
    slot: 'c1',
    name: 'via_span',
    label: 'Via span',
    short: 'Via',
    unit: '',
    control: 'choice',
    values: ['blind', 'through'],
    value_labels: { blind: 'Blind via', through: 'Through via' },
    main: true,
  },
];
export const TEST_CATEGORIES = ['Narrow', 'Wide'];

export type SeedPartsOptions = {
  family?: string;
  idCode?: string;
  sourceKey?: string;
  position?: number;
  count: number;
  /** created_at of part 1; part n is created at base + n. */
  createdAt?: number;
  archive?: { bytes?: Uint8Array | null } | null;
  /** Numbers of parts written with status hidden or removed. */
  hidden?: number[];
  removed?: number[];
  /** Written part_count (defaults to count). */
  partCount?: number;
};

export type SeededPart = { id: string; number: number; w: number; drill: number; span: string; category: string; rl: number; il: number; fileName: string; touchstone: Uint8Array; plot: Uint8Array; toml: string; dxf: string };

/** The deterministic values of part n (ties on purpose, so keyset paging must use the item id). */
export function partValues(n: number): { w: number; drill: number; span: string; category: string; rl: number; il: number } {
  const w = [0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4][n % 7];
  const drill = [0.2, 0.25, 0.3][n % 3];
  const span = n % 2 === 1 ? 'blind' : 'through';
  const category = w >= 0.25 ? 'Wide' : 'Narrow';
  const rl = 10 + ((n * 37) % 23) + 0.5;
  const il = Number((0.1 + (n % 5) * 0.05).toFixed(2));
  return { w, drill, span, category, rl, il };
}

function touchstoneText(n: number): string {
  const lines = ['! test part', '# GHz S MA R 50'];
  for (let k = 1; k <= 4; k += 1) lines.push(`${k * 5} 0.1 ${n % 90} 0.9 -${k * 10} 0.9 -${k * 10} 0.1 ${n % 45}`);
  return `${lines.join('\n')}\n`;
}

const ITEM_SQL = `INSERT INTO items (id, owner_uid, kind, schema, title, description, tags, license, summary, payload_bytes,
  has_thumbnail, remix_of, status, downloads, created_at, updated_at, format, file_name, library)
  VALUES (?, ?, 'foreign-touchstone', 'metahz.foreign/touchstone/1', ?, ?, ?, 'CC-BY-4.0', ?, ?, 1, NULL, ?, 0, ?, ?, 'binary', ?, 1)`;

export async function seedOfficial(target: SeedTarget, now: number): Promise<void> {
  await target.db
    .prepare(`INSERT OR IGNORE INTO users (uid, display_name, points, created_at, public_id, official) VALUES (?, 'MetaHz', 0, ?, ?, 1)`)
    .bind(OFFICIAL_UID, now, OFFICIAL_PUBLIC_ID)
    .run();
}

export async function seedParts(target: SeedTarget, options: SeedPartsOptions): Promise<{ family: string; parts: SeededPart[]; ids: string[]; archiveKey: string | null; archiveBytes: Uint8Array | null }> {
  const family = options.family ?? 'signal-via';
  const idCode = options.idCode ?? 'v';
  const now = target.clock?.now ?? Date.UTC(2026, 11, 2, 10, 0, 0, 0);
  const base = options.createdAt ?? now - 1_000_000;
  const hidden = new Set(options.hidden ?? []);
  const removed = new Set(options.removed ?? []);
  await seedOfficial(target, now);
  const parts: SeededPart[] = [];
  const statements: Stmt[] = [];
  const slug = family;
  for (let n = 1; n <= options.count; n += 1) {
    const v = partValues(n);
    const id = partItemId(idCode, n);
    const fileName = `${slug}-${String(n).padStart(4, '0')}.s2p`;
    const touchstone = new TextEncoder().encode(touchstoneText(n));
    const plot = pngHeader(1200, 900);
    const toml = `schema = "metahz.interconnect-part/1"\n[parameters.w_mm]\nvalue = ${v.w}\nunit = "mm"\n`;
    const dxf = `0\nSECTION\n2\nENTITIES\n0\nENDSEC\n0\nEOF\n${n}\n`;
    parts.push({ id, number: n, ...v, fileName, touchstone, plot, toml, dxf });
    const status = removed.has(n) ? 'removed' : hidden.has(n) ? 'hidden' : 'published';
    const facts = {
      schema: 'metahz.part-facts/1',
      family,
      number: n,
      category: v.category,
      ports: 2,
      frequency: { start_hz: 500_000_000, stop_hz: 20_000_000_000, points: 40 },
      reference_ohm: 50,
      parameters: [
        { name: 'w_mm', label: 'Trace width', value: v.w, unit: 'mm' },
        { name: 'drill_mm', label: 'Drill diameter', value: v.drill, unit: 'mm' },
        { name: 'via_span', label: 'Via span', value: v.span, unit: '' },
      ],
      derived: { return_loss_worst_db: v.rl, insertion_loss_worst_db: v.il },
    };
    statements.push(
      target.db
        .prepare(ITEM_SQL)
        .bind(
          id,
          OFFICIAL_UID,
          `Test part ${n}`,
          `A test part number ${n}.`,
          JSON.stringify(['interconnect', family]),
          JSON.stringify({ Family: family, Number: n }),
          touchstone.byteLength,
          status,
          base + n,
          base + n,
          fileName,
        ),
      target.db
        .prepare(
          `INSERT INTO parts (item_id, family, sample, category, ports, p1, p2, c1, rl_min_db, il_max_db, facts, source_version)
           VALUES (?, ?, ?, ?, 2, ?, ?, ?, ?, ?, ?, ?)`,
        )
        .bind(id, family, n, v.category, v.w, v.drill, v.span, v.rl, v.il, JSON.stringify(facts), SOURCE_VERSION),
      target.db
        .prepare(`INSERT INTO part_files (item_id, slot, file_name, content_type, bytes) VALUES (?, 'parameters', ?, 'application/toml; charset=utf-8', ?)`)
        .bind(id, fileName.replace(/\.s2p$/, '.toml'), new TextEncoder().encode(toml).byteLength),
      target.db
        .prepare(`INSERT INTO part_files (item_id, slot, file_name, content_type, bytes) VALUES (?, 'geometry', ?, 'application/dxf', ?)`)
        .bind(id, fileName.replace(/\.s2p$/, '.dxf'), new TextEncoder().encode(dxf).byteLength),
      target.db
        .prepare(`INSERT INTO part_files (item_id, slot, file_name, content_type, bytes) VALUES (?, 'plot', 'sparams.png', 'image/png', ?)`)
        .bind(id, plot.byteLength),
    );
    for (let rank = 1; rank <= 6 && rank < options.count; rank += 1) {
      const other = ((n - 1 + rank) % options.count) + 1;
      statements.push(
        target.db
          .prepare('INSERT INTO part_neighbours (item_id, rank, neighbour_id, distance) VALUES (?, ?, ?, ?)')
          .bind(id, rank, partItemId(idCode, other), rank / 10),
      );
    }
  }
  let archiveObjectKey: string | null = null;
  let archiveBytes: Uint8Array | null = null;
  if (options.archive) {
    archiveObjectKey = archiveKey(family, SOURCE_TAG);
    archiveBytes = options.archive.bytes === undefined ? new TextEncoder().encode('PK\u0005\u0006' + '\0'.repeat(18)) : options.archive.bytes;
  }
  statements.push(
    target.db
      .prepare(
        `INSERT INTO part_families (family, source_key, id_code, position, label, plural, description, ports, f_start_hz, f_stop_hz, f_points,
           params, categories, part_count, cover_item_id, archive_key, archive_bytes, archive_parts, archive_built_at, archive_downloads, source_version, updated_at)
         VALUES (?, ?, ?, ?, ?, ?, ?, 2, 500000000, 20000000000, 40, ?, ?, ?, ?, ?, ?, ?, ?, 0, ?, ?)`,
      )
      .bind(
        family,
        options.sourceKey ?? family,
        idCode,
        options.position ?? 1,
        `Label ${family}`,
        `Plural ${family}`,
        `A test family ${family}.`,
        JSON.stringify(TEST_SPECS),
        JSON.stringify(TEST_CATEGORIES),
        options.partCount ?? options.count,
        options.count > 0 ? partItemId(idCode, 1) : null,
        archiveObjectKey,
        archiveBytes ? archiveBytes.byteLength : options.archive ? 70 * 1024 * 1024 : null,
        options.archive ? options.count : null,
        options.archive ? Date.UTC(2026, 11, 1, 19, 10, 30, 470) : null,
        SOURCE_VERSION,
        now,
      ),
  );
  for (let i = 0; i < statements.length; i += 50) await target.db.batch(statements.slice(i, i + 50));
  // Puts run a few parts at a time (local workerd R2 is slow one by one).
  for (let i = 0; i < parts.length; i += 10) {
    await Promise.all(
      parts.slice(i, i + 10).flatMap((p) => [
        target.r2.put(designKey(p.id, p.fileName), p.touchstone, { httpMetadata: { contentType: 'application/octet-stream' } }),
        target.r2.put(thumbnailKey(p.id), pngHeader(1024, 768), { httpMetadata: { contentType: 'image/png' } }),
        target.r2.put(plotKey(p.id), p.plot, { httpMetadata: { contentType: 'image/png' } }),
        target.r2.put(attachmentKey(p.id, 'parameters'), p.toml),
        target.r2.put(attachmentKey(p.id, 'geometry'), p.dxf),
      ]),
    );
  }
  if (archiveObjectKey && archiveBytes) await target.r2.put(archiveObjectKey, archiveBytes, { httpMetadata: { contentType: 'application/zip' } });
  return { family, parts, ids: parts.map((p) => p.id), archiveKey: archiveObjectKey, archiveBytes };
}

/** `n` published community items (unit cells by `maker-1`), created at base + 1 .. base + n. */
export async function seedCommunity(target: SeedTarget, n: number, options: { createdAt?: number; owner?: string; downloads?: (i: number) => number } = {}): Promise<string[]> {
  const now = target.clock?.now ?? Date.UTC(2026, 11, 2, 10, 0, 0, 0);
  const base = options.createdAt ?? now - 2_000_000;
  const owner = options.owner ?? 'maker-1';
  await target.db.prepare('INSERT OR IGNORE INTO users (uid, display_name, points, created_at) VALUES (?, ?, 0, ?)').bind(owner, 'Maker One', now).run();
  const ids: string[] = [];
  const statements: Stmt[] = [];
  for (let i = 1; i <= n; i += 1) {
    const id = `c${String(i).padStart(9, '0')}`;
    ids.push(id);
    statements.push(
      target.db
        .prepare(
          `INSERT INTO items (id, owner_uid, kind, schema, title, description, tags, license, summary, payload_bytes,
             has_thumbnail, remix_of, status, downloads, created_at, updated_at)
           VALUES (?, ?, 'unit-cell', 'metahz.unit-cell-project/1', ?, '', '["ring"]', 'CC0-1.0', '{}', 2, 0, NULL, 'published', ?, ?, ?)`,
        )
        .bind(id, owner, `Community item ${i}`, options.downloads ? options.downloads(i) : 0, base + i, base + i),
    );
  }
  for (let i = 0; i < statements.length; i += 50) await target.db.batch(statements.slice(i, i + 50));
  for (const id of ids) await target.r2.put(`items/${id}/payload.json`, '{}');
  return ids;
}
