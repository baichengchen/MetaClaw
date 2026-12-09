// Compact production-sized workerd fixture. Each INSERT ... SELECT populates one relation.
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { join } from 'node:path';
import { DatabaseSync } from 'node:sqlite';
import { sqlFiles } from '../../tools/parts/local-workerd.ts';
import type { LocalWorkerd } from '../../tools/parts/local-workerd.ts';
import { migrationFiles } from '../../tools/parts/migration-statements.ts';
import { plotKey } from '../../src/parts/files.ts';
import { payloadKey, thumbnailKey } from '../../src/store.ts';
import { makeImageKey } from '../../src/social/store-core.ts';
import { TEST_CATEGORIES, TEST_SPECS, SOURCE_VERSION } from './parts-fixture.ts';

export const ITEMS = Array.from({ length: 14 }, (_, i) => `a${String(i + 1).padStart(9, '0')}`);
export const ITEM = ITEMS[0];
export const PART = 'pv00000001';
export const VIEWER = 'd1-budget-viewer';
export const LEGACY_VIEWER = 'd1-budget-legacy-viewer';
export const AUTHOR = 'd1-budget-author';
export const AUTHOR_PUBLIC = 'a000000100';
export const MAKE = 'b000000001';
export const TICKET = 'a'.repeat(32);
export const FAMILY = 'signal-via';
const OFFICIAL = 'metahz-official';

const FAMILIES = [
  [FAMILY, 'via', 'v', 1200],
  ['microstrip-bend', 'bend', 'b', 1280],
  ['microstrip-step', 'step', 's', 740],
  ['microstrip-tee', 'tee', 't', 1039],
  ['microstrip-to-stripline', 'ms2sl', 'm', 1740],
  ['bga-ball-transition', 'bga', 'g', 920],
] as const;

export async function seedBudgetParts(local: LocalWorkerd, plan?: string): Promise<void> {
  const { db } = local;
  if (plan) {
    // Materialize the exact plan quickly in SQLite and transfer its rows to workerd D1 in
    // small tabular batches. All measured requests and migration statements execute on D1.
    const staged = new DatabaseSync(':memory:');
    try {
      for (const file of migrationFiles().slice(0, 7)) staged.exec(readFileSync(file, 'utf8'));
      for (const file of sqlFiles(plan)) staged.exec(readFileSync(join(plan, 'sql', file), 'utf8'));
      for (const table of ['users', 'items', 'part_families', 'parts', 'part_files', 'part_neighbours', 'part_imports']) {
        const columns = staged.prepare(`PRAGMA table_info(${table})`).all().map(({ name }) => String(name));
        const projection = columns.map((_, i) => `json_extract(value, '$[${i}]')`).join(', ');
        const insert = db.prepare(`INSERT INTO ${table} (${columns.join(', ')}) SELECT ${projection} FROM json_each(?)`);
        let chunk: unknown[][] = [];
        let bytes = 0;
        for (const row of staged.prepare(`SELECT * FROM ${table}`).iterate()) {
          const values = columns.map((column) => row[column]);
          chunk.push(values);
          bytes += Buffer.byteLength(JSON.stringify(values));
          if (bytes >= 75_000) {
            await insert.bind(JSON.stringify(chunk)).run();
            chunk = [];
            bytes = 0;
          }
        }
        if (chunk.length) await insert.bind(JSON.stringify(chunk)).run();
      }
    } finally {
      staged.close();
    }
    return;
  }

  const now = Date.now();
  await db.batch([
    db.prepare(`INSERT INTO users (uid, display_name, public_id, official, created_at) VALUES (?, 'MetaHz', 'metahz0000', 1, ?)`)
      .bind(OFFICIAL, now),
    ...FAMILIES.map(([family, sourceKey, code, size], i) => db.prepare(
      `INSERT INTO part_families (family, source_key, id_code, position, label, plural, description,
       ports, f_start_hz, f_stop_hz, f_points, params, categories, part_count, cover_item_id, source_version, updated_at)
       VALUES (?, ?, ?, ?, ?, ?, '', 2, 500000000, 20000000000, 40, ?, ?, ?, 'p' || ? || '00000001', ?, ?)`,
    ).bind(family, sourceKey, code, i, family, family, JSON.stringify(TEST_SPECS), JSON.stringify(TEST_CATEGORIES), size, code, SOURCE_VERSION, now)),
    db.prepare(`WITH RECURSIVE numbers(n) AS (SELECT 1 UNION ALL SELECT n + 1 FROM numbers WHERE n < 1740)
      INSERT INTO items (id, owner_uid, kind, schema, title, description, tags, license, summary, payload_bytes, has_thumbnail,
        format, file_name, library, created_at, updated_at)
      SELECT printf('p%s%08d', f.id_code, n), ?, 'foreign-touchstone', 'metahz.foreign/touchstone/1',
        f.family || ' part ' || n, 'Interconnect', json_array('interconnect', f.family), 'CC-BY-4.0', '{}', 128, 1,
        'binary', printf('part-%d.s2p', n), 1, ? + n, ? + n
      FROM part_families f CROSS JOIN numbers WHERE n <= f.part_count`).bind(OFFICIAL, now, now),
    db.prepare(`WITH RECURSIVE numbers(n) AS (SELECT 1 UNION ALL SELECT n + 1 FROM numbers WHERE n < 1740)
      INSERT INTO parts (item_id, family, sample, category, ports, p1, p2, c1, rl_min_db, il_max_db, facts, source_version)
      SELECT printf('p%s%08d', f.id_code, n), f.family, n, CASE WHEN n % 2 = 0 THEN 'Narrow' ELSE 'Wide' END, 2,
        round(0.1 + (n % 7) * 0.05, 2), round(0.2 + (n % 3) * 0.05, 2), CASE WHEN n % 2 = 0 THEN 'through' ELSE 'blind' END,
        10 + n % 23, 0.1 + (n % 5) * 0.05, '{"schema":"metahz.part-facts/1"}', f.source_version
      FROM part_families f CROSS JOIN numbers WHERE n <= f.part_count`),
    db.prepare(`INSERT INTO part_files (item_id, slot, file_name, content_type, bytes)
      SELECT item_id, 'parameters', 'parameters.toml', 'application/toml', 8 FROM parts
      UNION ALL SELECT item_id, 'geometry', 'geometry.dxf', 'application/dxf', 8 FROM parts
      UNION ALL SELECT item_id, 'plot', 'plot.png', 'image/png', 8 FROM parts`),
    db.prepare(`WITH ranks(r) AS (VALUES (1), (2), (3), (4), (5), (6))
      INSERT INTO part_neighbours (item_id, rank, neighbour_id, distance)
      SELECT p.item_id, r, printf('p%s%08d', f.id_code, ((p.sample - 1 + r) % f.part_count) + 1), r / 10.0
      FROM parts p JOIN part_families f ON f.family = p.family CROSS JOIN ranks`),
  ]);
}

export async function seedBudgetCommunity(local: LocalWorkerd, adminUid: string): Promise<void> {
  const { db, r2 } = local;
  const now = Date.now() - 10_000;
  const png = Uint8Array.of(137, 80, 78, 71, 13, 10, 26, 10);
  await db.batch([
    ...[[AUTHOR, 'Budget Maker', AUTHOR_PUBLIC], [VIEWER, 'Budget Viewer', 'a000000101'], [adminUid, 'Budget Admin', 'a000000102']]
      .map(([uid, name, publicId]) => db.prepare(
        'INSERT INTO users (uid, display_name, public_id, created_at) VALUES (?, ?, ?, ?)',
      ).bind(uid, name, publicId, now)),
    db.prepare("INSERT INTO users (uid, display_name, created_at) VALUES (?, 'Legacy Viewer', ?)").bind(LEGACY_VIEWER, now),
    ...ITEMS.map((id, i) => db.prepare(`INSERT INTO items (id, owner_uid, kind, schema, title, description, tags, license, summary,
      payload_bytes, created_at, updated_at, featured_at, downloads, remix_of, cover_type, cover_rev, has_thumbnail, thumbnail_type, thumbnail_rev)
      VALUES (?, ?, ?, 'test-schema', ?, 'Community design', ?, ?, '{}', 8, ?, ?, ?, ?, ?, 'png', 1, 1, 'png', 1)`)
      .bind(id, i % 2 ? VIEWER : AUTHOR, i % 3 ? 'unit-cell' : 'aedt-project', `Budget design ${i}`,
        JSON.stringify([i % 2 ? 'coils' : 'antenna', 'design']), i % 2 ? 'CC0-1.0' : 'CC-BY-4.0', now + i, now + i,
        i % 5 ? null : now + i, i + 1, i === 1 ? ITEM : null)),
    db.prepare(`INSERT INTO likes (uid, item_id, created_at) VALUES (?, ?, ?), (?, ?, ?)`).bind(VIEWER, ITEM, now, AUTHOR, ITEMS[1], now),
    db.prepare(`INSERT INTO follows (follower_uid, followee_uid, created_at) VALUES (?, ?, ?), (?, ?, ?), (?, ?, ?)`)
      .bind(VIEWER, AUTHOR, now, AUTHOR, VIEWER, now, AUTHOR, OFFICIAL, now),
    db.prepare(`INSERT INTO collections (id, owner_uid, name, is_public, created_at, updated_at) VALUES (1, ?, 'Examples', 1, ?, ?)`)
      .bind(AUTHOR, now, now),
    db.prepare(`INSERT INTO collection_items (collection_id, item_id, owner_uid, added_at) VALUES (1, ?, ?, ?)`).bind(ITEMS[1], AUTHOR, now),
    db.prepare(`INSERT INTO comments (id, item_id, author_uid, parent_id, body, created_at) VALUES (1, ?, ?, NULL, 'One', ?), (2, ?, ?, 1, 'Two', ?)`)
      .bind(ITEM, VIEWER, now, ITEM, AUTHOR, now),
    db.prepare(`INSERT INTO makes (id, item_id, author_uid, method, agreement, note, image_type, image_bytes, created_at)
      VALUES (?, ?, ?, 'measurement', 'matches', 'Example', 'png', 8, ?)`).bind(MAKE, ITEM, VIEWER, now),
    db.prepare(`INSERT INTO notifications (recipient_uid, kind, actor_uid, item_id, ref, created_at) VALUES (?, 'comment', ?, ?, '1', ?)`)
      .bind(VIEWER, AUTHOR, ITEM, now),
    db.prepare(`INSERT INTO tickets (token, uid, item_id, expires_at) VALUES (?, ?, ?, ?)`).bind(TICKET, VIEWER, ITEM, now + 3_600_000),
    db.prepare(`INSERT INTO reports (item_id, uid, reason, created_at) VALUES (?, ?, 'Example', ?)`).bind(ITEM, VIEWER, now),
    db.prepare(`INSERT INTO content_reports (target_type, target_id, item_id, uid, reason, created_at) VALUES ('comment', '1', ?, ?, 'Example', ?)`)
      .bind(ITEM, AUTHOR, now),
  ]);
  await Promise.all([
    r2.put(payloadKey(ITEM), '{}'), r2.put(payloadKey(ITEMS[2]), '{}'), r2.put(thumbnailKey(ITEM), png),
    r2.put(`items/${ITEM}/cover.png`, png), r2.put(plotKey(PART), png),
    r2.put(thumbnailKey(PART), png), r2.put(makeImageKey(MAKE, 'png'), png),
  ]);
}

export async function checkBudgetSeed({ db }: LocalWorkerd): Promise<void> {
  for (const [table, n] of Object.entries({ items: 6933, parts: 6919, part_families: 6, part_files: 20757, part_neighbours: 41514 })) {
    assert.equal(await db.prepare(`SELECT COUNT(*) AS n FROM ${table}`).first('n'), n, table);
  }
}
