// SQL text of the parts import (DESIGN-PARTS 2.4): literals only, one statement per line, idempotent
// upserts that change a row only when a value differs, and that never touch a row of another owner.

export const OFFICIAL_UID = 'metahz-official';
export const OFFICIAL_PUBLIC_ID = 'metahz0000';
export const OFFICIAL_NAME = 'MetaHz';

/** Each SQL line stays below this many bytes (D1 accepts statements up to 100 KB). */
export const MAX_LINE_BYTES = 90 * 1024;

export type SqlValue = string | number | null;

/** A literal: NULL, a number in JavaScript's shortest round-trip form, or a quoted string. */
export function sqlLiteral(value: SqlValue | boolean | undefined): string {
  if (value === null || value === undefined) return 'NULL';
  if (typeof value === 'boolean') return value ? '1' : '0';
  if (typeof value === 'number') {
    if (!Number.isFinite(value)) throw new Error('A SQL number must be finite.');
    return Object.is(value, -0) ? '0' : String(value);
  }
  if (!value.isWellFormed()) throw new Error('A SQL text must be well-formed Unicode.');
  // SQLite drivers end text at NUL, so a NUL could not be read back as written.
  if (value.includes('\u0000')) throw new Error('A SQL text must not contain NUL.');
  // Control characters (newline, carriage return, tab, ...) are written as char(n) so every
  // statement stays on one line.
  const pieces: string[] = [];
  let text = '';
  for (const ch of value) {
    const code = ch.codePointAt(0) as number;
    if (code < 0x20 || code === 0x7f || (ch === '-' && text.endsWith('-'))) {
      if (text !== '' || pieces.length === 0) pieces.push(`'${text}'`);
      text = '';
      pieces.push(`char(${code})`);
      continue;
    }
    text += ch === "'" ? "''" : ch;
  }
  if (text !== '' || pieces.length === 0) pieces.push(`'${text}'`);
  return pieces.join(' || ');
}

/** An ISO time as epoch milliseconds (the Worker's INTEGER times). */
export function epochMs(iso: string): number {
  const ms = Date.parse(iso);
  if (!/^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}(\.\d{1,3})?Z$/.test(iso) || !Number.isFinite(ms)) {
    throw new Error('A time must be ISO 8601 UTC, for example 2026-12-05T16:00:00.000Z.');
  }
  return ms;
}

/** The time a statement runs, in epoch milliseconds (the same text on every run). */
const NOW_MS = "CAST(strftime('%s','now') AS INTEGER) * 1000 + CAST(substr(strftime('%f','now'), 4, 3) AS INTEGER)";

function line(sql: string): string {
  if (sql.includes('\n') || sql.includes('\r')) throw new Error('A SQL statement must be one line.');
  if (new TextEncoder().encode(sql).byteLength > MAX_LINE_BYTES) throw new Error('A SQL statement is longer than 90 KB.');
  return sql;
}

function values(row: Record<string, SqlValue>): string {
  return Object.values(row).map(sqlLiteral).join(', ');
}

/** `a IS NOT excluded.a OR ...` over the given columns. */
function differs(table: string, columns: readonly string[]): string {
  return columns.map((c) => `${table}.${c} IS NOT excluded.${c}`).join(' OR ');
}

function setExcluded(columns: readonly string[]): string {
  return columns.map((c) => `${c} = excluded.${c}`).join(', ');
}

/** Batch 0000: the official account (upsert on uid; public id only when the row has none). */
export function accountSql(publishedAtMs: number): string {
  return line(
    `INSERT INTO users (uid, display_name, points, created_at, public_id, official) VALUES (${sqlLiteral(OFFICIAL_UID)}, ${sqlLiteral(OFFICIAL_NAME)}, 0, ${publishedAtMs}, ${sqlLiteral(OFFICIAL_PUBLIC_ID)}, 1) ON CONFLICT(uid) DO UPDATE SET official = 1, display_name = excluded.display_name, public_id = COALESCE(users.public_id, excluded.public_id) WHERE users.official IS NOT 1 OR users.display_name IS NOT excluded.display_name OR users.public_id IS NULL;`,
  );
}

export type FamilyRowSql = {
  family: string;
  source_key: string;
  id_code: string;
  position: number;
  label: string;
  plural: string;
  description: string;
  ports: number;
  f_start_hz: number;
  f_stop_hz: number;
  f_points: number;
  params: string;
  categories: string;
  source_version: string;
  updated_at: number;
};

const FAMILY_TEXT_COLUMNS = ['source_key', 'id_code', 'position', 'label', 'plural', 'description', 'ports', 'f_start_hz', 'f_stop_hz', 'f_points', 'params', 'categories', 'source_version'];

/** Batch 0001: one family's text, specs and categories (counts, cover and archive come in 9000). */
export function familySql(row: FamilyRowSql): string {
  const columns = Object.keys(row);
  return line(
    `INSERT INTO part_families (${columns.join(', ')}) VALUES (${values(row as unknown as Record<string, SqlValue>)}) ON CONFLICT(family) DO UPDATE SET ${setExcluded(FAMILY_TEXT_COLUMNS)}, updated_at = excluded.updated_at WHERE ${differs('part_families', FAMILY_TEXT_COLUMNS)};`,
  );
}

export type ItemRowSql = {
  id: string;
  owner_uid: string;
  kind: string;
  schema: string;
  title: string;
  description: string;
  tags: string;
  license: string;
  summary: string;
  payload_bytes: number;
  has_thumbnail: number;
  remix_of: null;
  status: string;
  downloads: number;
  created_at: number;
  updated_at: number;
  format: string;
  file_name: string;
  library: number;
};

/** The items upsert of DESIGN-PARTS 2.4, exactly. */
export function itemSql(row: ItemRowSql): string {
  const columns = Object.keys(row);
  return line(
    `INSERT INTO items (${columns.join(', ')}) VALUES (${values(row as unknown as Record<string, SqlValue>)}) ON CONFLICT(id) DO UPDATE SET title = excluded.title, description = excluded.description, tags = excluded.tags, license = excluded.license, summary = excluded.summary, payload_bytes = excluded.payload_bytes, has_thumbnail = 1, file_name = excluded.file_name, library = 1, updated_at = ${row.updated_at} WHERE items.owner_uid = excluded.owner_uid AND items.status != 'removed' AND (items.title IS NOT excluded.title OR items.description IS NOT excluded.description OR items.tags IS NOT excluded.tags OR items.license IS NOT excluded.license OR items.summary IS NOT excluded.summary OR items.payload_bytes IS NOT excluded.payload_bytes OR items.file_name IS NOT excluded.file_name OR items.library != 1);`,
  );
}

/** A starter's content can change, while its ownership, moderation and activity are retained. */
export function starterItemSql(row: Record<string, SqlValue>): string {
  const content = ['title', 'description', 'tags', 'license', 'summary', 'payload_bytes'];
  const image = ['has_thumbnail', 'thumbnail_type', 'thumbnail_source', 'thumbnail_generator'];
  const fields = [...content, ...image, 'file_name'];
  const imageChanged = differs('items', image);
  const featureChanged = '(items.featured_at IS NULL) != (excluded.featured_at IS NULL)';
  return line(
    `INSERT INTO items (${Object.keys(row).join(', ')}) VALUES (${values(row)}) ON CONFLICT(id) DO UPDATE SET ${setExcluded(fields)}, updated_at = excluded.updated_at, thumbnail_rev = items.thumbnail_rev + CASE WHEN ${imageChanged} OR ${differs('items', content)} THEN 1 ELSE 0 END, featured_at = CASE WHEN excluded.featured_at IS NULL THEN NULL ELSE COALESCE(items.featured_at, excluded.featured_at) END WHERE items.owner_uid = excluded.owner_uid AND items.status != 'removed' AND items.library = 0 AND items.kind = excluded.kind AND items.schema = excluded.schema AND items.format = excluded.format AND (${differs('items', fields)} OR ${featureChanged});`,
  );
}

/** Rows hanging off a part are written only while the item is the official account's and not removed. */
function officialGuard(itemId: string): string {
  return `EXISTS (SELECT 1 FROM items WHERE id = ${sqlLiteral(itemId)} AND owner_uid = ${sqlLiteral(OFFICIAL_UID)} AND status != 'removed')`;
}

/** INSERT ... SELECT ... WHERE <guard> ON CONFLICT(key) DO UPDATE SET <rest> WHERE <a value differs>. */
function guardedUpsert(table: string, row: Record<string, SqlValue>, key: readonly string[], itemId: string): string {
  const columns = Object.keys(row);
  const rest = columns.filter((c) => !key.includes(c));
  return line(
    `INSERT INTO ${table} (${columns.join(', ')}) SELECT ${values(row)} WHERE ${officialGuard(itemId)} ON CONFLICT(${key.join(', ')}) DO UPDATE SET ${setExcluded(rest)} WHERE ${differs(table, rest)};`,
  );
}

export type PartRowSql = {
  item_id: string;
  family: string;
  sample: number;
  category: string;
  ports: number;
  p1: number | null; p2: number | null; p3: number | null; p4: number | null; p5: number | null;
  p6: number | null; p7: number | null; p8: number | null; p9: number | null; p10: number | null;
  c1: string | null;
  rl_min_db: number;
  il_max_db: number;
  facts: string;
  source_version: string;
};

export function partSql(row: PartRowSql): string {
  return guardedUpsert('parts', row as unknown as Record<string, SqlValue>, ['item_id'], row.item_id);
}

export type PartFileRowSql = { item_id: string; slot: string; file_name: string; content_type: string; bytes: number };

export function partFileSql(row: PartFileRowSql): string {
  return guardedUpsert('part_files', row as unknown as Record<string, SqlValue>, ['item_id', 'slot'], row.item_id);
}

export type NeighbourRowSql = { item_id: string; rank: number; neighbour_id: string; distance: number };

export function neighbourSql(row: NeighbourRowSql): string {
  return guardedUpsert('part_neighbours', row as unknown as Record<string, SqlValue>, ['item_id', 'rank'], row.item_id);
}

/** The ledger row of a batch; `applied_at` is the time the statement runs. */
export function ledgerSql(batch: string, sourceVersion: string, items: number): string {
  return line(
    `INSERT INTO part_imports (batch, source_version, items, applied_at) VALUES (${sqlLiteral(batch)}, ${sqlLiteral(sourceVersion)}, ${items}, ${NOW_MS}) ON CONFLICT(batch) DO UPDATE SET source_version = excluded.source_version, items = excluded.items, applied_at = excluded.applied_at WHERE part_imports.source_version IS NOT excluded.source_version OR part_imports.items IS NOT excluded.items;`,
  );
}

export type FinishSql = {
  family: string;
  cover_item_id: string | null;
  archive_key: string | null;
  archive_bytes: number | null;
  archive_parts: number | null;
  archive_built_at: number | null;
  updated_at: number;
};

/** Batch 9000, one family: published part count, cover, archive fields; only when a value differs. */
export function finishSql(row: FinishSql): string {
  const f = sqlLiteral(row.family);
  const count = `(SELECT COUNT(*) FROM parts p JOIN items i ON i.id = p.item_id AND i.status = 'published' WHERE p.family = ${f})`;
  const fields: [string, string][] = [
    ['part_count', count],
    ['cover_item_id', sqlLiteral(row.cover_item_id)],
    ['archive_key', sqlLiteral(row.archive_key)],
    ['archive_bytes', sqlLiteral(row.archive_bytes)],
    ['archive_parts', sqlLiteral(row.archive_parts)],
    ['archive_built_at', sqlLiteral(row.archive_built_at)],
  ];
  const set = fields.map(([c, v]) => `${c} = ${v}`).join(', ');
  const diff = fields.map(([c, v]) => `part_families.${c} IS NOT ${v}`).join(' OR ');
  return line(`UPDATE part_families SET ${set}, updated_at = ${row.updated_at} WHERE family = ${f} AND (${diff});`);
}

/** Batch 9000: publish the family snapshot after all of its immutable part rows are loaded. */
export function finishBrowseSql(family: string): string {
  return line(`INSERT INTO part_family_browse (family, content) SELECT family, content FROM part_family_browse_source WHERE family = ${sqlLiteral(family)} ON CONFLICT(family) DO UPDATE SET content = excluded.content WHERE part_family_browse.content IS NOT excluded.content;`);
}
