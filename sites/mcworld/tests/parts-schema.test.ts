// Migration 0006 and the query plans of the parts library (lane mcwparts DESIGN-PARTS 1.4, 3.1, 3.4).

import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { DatabaseSync } from 'node:sqlite';
import { test } from 'node:test';
import { PART_ENTRIES_SQL } from '../src/parts/store.ts';
import { ITEM_COLUMNS, toItem } from '../src/store.ts';
import type { ItemRow } from '../src/store.ts';
import { MIGRATION_URLS } from './helpers/d1.ts';
import { MIGRATION_0006, statementsOf } from './helpers/parts-harness.ts';

function before0006(): DatabaseSync {
  const db = new DatabaseSync(':memory:');
  for (const url of MIGRATION_URLS.slice(0, 5)) db.exec(readFileSync(url, 'utf8'));
  return db;
}

function withParts(): DatabaseSync {
  const db = new DatabaseSync(':memory:');
  for (const url of MIGRATION_URLS) db.exec(readFileSync(url, 'utf8'));
  return db;
}

function plan(db: DatabaseSync, sql: string, binds: unknown[]): string[] {
  return (db.prepare(`EXPLAIN QUERY PLAN ${sql}`).all(...(binds as never[])) as { detail: string }[]).map((r) => r.detail);
}

test('migration 0006 applies after 0005 and keeps old item rows readable with library 0', () => {
  const db = before0006();
  db.prepare(`INSERT INTO users (uid, display_name, points, created_at, public_id) VALUES ('maker-1', 'Maker', 0, 1, 'mk00000001')`).run();
  db.prepare(
    `INSERT INTO items (id, owner_uid, kind, schema, title, description, tags, license, summary, payload_bytes, has_thumbnail, remix_of, status, downloads, created_at, updated_at)
     VALUES ('a000000001', 'maker-1', 'unit-cell', 'metahz.unit-cell-project/1', 'Old', '', '[]', 'CC0-1.0', '{}', 2, 0, NULL, 'published', 3, 10, 10)`,
  ).run();
  const oldColumns = `i.*, u.display_name AS owner_name, u.public_id AS owner_public_id,
    u.official AS owner_official, u.points AS owner_points`;
  const beforeRow = db.prepare(`SELECT ${oldColumns} FROM items i JOIN users u ON u.uid = i.owner_uid WHERE i.id = 'a000000001'`).get() as ItemRow;
  // As the workerd splitter applies it: comments removed, split on ';', every statement on its own.
  const statements = statementsOf(MIGRATION_0006);
  assert.equal(statements.length, 25);
  for (const sql of statements) db.exec(sql);
  for (const url of MIGRATION_URLS.slice(6)) db.exec(readFileSync(url, 'utf8'));
  const after = db.prepare(`SELECT ${ITEM_COLUMNS} FROM items i JOIN users u ON u.uid = i.owner_uid WHERE i.id = 'a000000001'`).get() as ItemRow & {
    library: number;
    part_ref: string | null;
  };
  assert.equal(after.library, 0);
  assert.equal(after.part_ref, null);
  assert.deepEqual(toItem(after), toItem(beforeRow));
  assert.ok(!('part' in toItem(after)));
  for (const table of ['part_families', 'parts', 'part_files', 'part_neighbours', 'part_archive_events', 'part_imports']) {
    assert.equal((db.prepare(`SELECT COUNT(*) AS n FROM ${table}`).get() as { n: number }).n, 0, table);
  }
  // Applying the file a second time fails (D1 migrations run once), so it is not silently re-entrant.
  assert.throws(() => db.exec(readFileSync(MIGRATION_0006, 'utf8')));
});

test('parts pages hydrate only the selected IDs using one point lookup per table', () => {
  const db = withParts();
  const details = plan(db, PART_ENTRIES_SQL, ['["pv00000001","pv00000002"]']);
  assert.match(details[0], /^SCAN page VIRTUAL TABLE INDEX/);
  assert.match(details[1], /^SEARCH i USING INDEX sqlite_autoindex_items_1 \(id=\?/);
  assert.match(details[2], /^SEARCH u USING INDEX sqlite_autoindex_users_1 \(uid=\?/);
});

test('community and parts listings use the library indexes', () => {
  const db = withParts();
  const from = `SELECT ${ITEM_COLUMNS} FROM items i JOIN users u ON u.uid = i.owner_uid WHERE i.status = 'published'`;
  const cases: [string, string, string, unknown[]][] = [
    ['new', 'items_lib_new', `AND (i.created_at < ? OR (i.created_at = ? AND i.id < ?)) ORDER BY i.created_at DESC, i.id DESC`, [5, 5, 'a000000001']],
    [
      'popular',
      'items_lib_popular',
      `AND (i.downloads < ? OR (i.downloads = ? AND (i.created_at < ? OR (i.created_at = ? AND i.id < ?)))) ORDER BY i.downloads DESC, i.created_at DESC, i.id DESC`,
      [3, 3, 5, 5, 'a000000001'],
    ],
    ['featured', 'items_lib_featured', `AND i.featured_at IS NOT NULL AND (i.featured_at < ? OR (i.featured_at = ? AND i.id < ?)) ORDER BY i.featured_at DESC, i.id DESC`, [5, 5, 'a000000001']],
  ];
  for (const library of [0, 1]) {
    for (const [name, index, rest, cursorBinds] of cases) {
      for (const withCursor of [false, true]) {
        const tail = withCursor ? rest : rest.replace(/AND \(i\.[\s\S]*?\)\)\)? ORDER/, 'ORDER');
        const sql = `${from} AND i.library = ? ${tail} LIMIT ?`;
        const binds = withCursor ? [library, ...cursorBinds, 25] : [library, 25];
        const details = plan(db, sql, binds);
        const text = details.join(' | ');
        assert.ok(!/TEMP B-TREE/.test(text), `${name} library=${library}: ${text}`);
        assert.match(details[0], new RegExp(`^SEARCH i USING INDEX ${index} \\(status=\\? AND library=\\?`), `${name} library=${library}: ${text}`);
      }
    }
  }
});
