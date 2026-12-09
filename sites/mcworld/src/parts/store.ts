// D1 access of the parts library (DESIGN-PARTS 1.4, 3.1). Every value is bound; every column name
// comes from a family's specs. Listings join the item so only published parts are read.

import { ApiError } from '../http.ts';
import { utcDay } from '../rules.ts';
import { itemColumns, toItem } from '../store.ts';
import type { Db, ItemRow } from '../store.ts';
import { selectPartPage } from './browse.ts';
import type { PartListQuery } from './query.ts';
import { parseParamSpecs, toPartFamily } from './specs.ts';
import type { ParamSpec, PartCounts, PartDetail, PartEntry, PartFacts, PartFamily, PartFamilyRow, PartFileSlot, PartSummary } from './types.ts';

/** The part columns needed in details and neighbour entries. */
const PART_COLUMNS = `p.item_id AS part_item_id, p.family AS part_family, p.sample AS part_sample, p.category AS part_category,
  p.ports AS part_ports, p.p1, p.p2, p.p3, p.p4, p.p5, p.p6, p.p7, p.p8, p.p9, p.p10, p.c1,
  p.rl_min_db, p.il_max_db`;

const PART_ITEM_COLUMNS = itemColumns(`CASE WHEN i.library = 1 THEN p.family || '/' || p.sample END`);

type PartRow = ItemRow & {
  library?: number;
  part_ref?: string | null;
  part_item_id: string;
  part_family: string;
  part_sample: number;
  part_category: string;
  part_ports: number;
  rl_min_db: number;
  il_max_db: number;
} & Record<string, unknown>;

const FAMILY_COLUMNS = `f.family, f.source_key, f.id_code, f.position, f.label, f.plural, f.description, f.ports,
  f.f_start_hz, f.f_stop_hz, f.f_points, f.params, f.categories, f.part_count,
  CASE WHEN ci.id IS NULL THEN NULL ELSE f.cover_item_id END AS cover_item_id, ci.has_thumbnail AS cover_thumbnail,
  ci.thumbnail_rev AS cover_thumbnail_rev,
  f.archive_key, f.archive_bytes, f.archive_parts, f.archive_built_at, f.archive_downloads, f.source_version, f.updated_at`;
const FAMILY_FROM = `FROM part_families f LEFT JOIN items ci ON ci.id = f.cover_item_id AND ci.status = 'published'`;

/** Families with published parts, in position order. */
export async function listFamilies(db: Db): Promise<PartFamily[]> {
  const { results } = await db
    .prepare(`SELECT ${FAMILY_COLUMNS} ${FAMILY_FROM} WHERE f.part_count > 0 ORDER BY f.position, f.family`)
    .all<PartFamilyRow>();
  return results.map(toPartFamily);
}

/** One family (also an empty one; the routes treat a count of 0 as absent). */
export async function getFamily(db: Db, id: string): Promise<PartFamily | null> {
  const row = await db.prepare(`SELECT ${FAMILY_COLUMNS} ${FAMILY_FROM} WHERE f.family = ?`).bind(id).first<PartFamilyRow>();
  return row ? toPartFamily(row) : null;
}

/** The archive fields of a family row (served by the archive route). */
export async function getFamilyArchive(
  db: Db,
  id: string,
): Promise<{ family: string; part_count: number; archive_key: string | null; archive_bytes: number | null; archive_parts: number | null; archive_built_at: number | null } | null> {
  return db
    .prepare('SELECT family, part_count, archive_key, archive_bytes, archive_parts, archive_built_at FROM part_families WHERE family = ?')
    .bind(id)
    .first();
}

function slotValue(row: Record<string, unknown>, spec: ParamSpec): number | string | null {
  const v = row[spec.slot];
  if (v === null || v === undefined) return null;
  return spec.slot === 'c1' ? String(v) : Number(v);
}

function toSummary(row: PartRow, specs: readonly ParamSpec[]): PartSummary {
  const values: Record<string, number | string> = {};
  for (const spec of specs) {
    const v = slotValue(row, spec);
    if (v !== null) values[spec.name] = v;
  }
  return {
    family: row.part_family,
    number: Number(row.part_sample),
    category: row.part_category,
    ports: Number(row.part_ports),
    values,
    return_loss_worst_db: Number(row.rl_min_db),
    insertion_loss_worst_db: Number(row.il_max_db),
  };
}

function toEntry(row: PartRow, specs: readonly ParamSpec[]): PartEntry {
  return { item: toItem(row), part: toSummary(row, specs) };
}

/** Hydrate item and owner fields for the page. Part fields come from the same snapshot as the sort and facets. */
export const PART_ENTRIES_SQL = `SELECT ${itemColumns('NULL')}
  FROM json_each(?) page CROSS JOIN items i ON i.id = page.value AND i.status = 'published' AND i.library = 1
  CROSS JOIN users u ON u.uid = i.owner_uid ORDER BY page.key`;

export async function listParts(db: Db, q: PartListQuery): Promise<{ entries: PartEntry[]; next: string | null; total: number; counts?: PartCounts }> {
  const snapshot = await db.prepare('SELECT content FROM part_family_browse WHERE family = ?').bind(q.family).first<{ content: string }>();
  if (!snapshot) throw new ApiError('unavailable', 'That parts family is being updated.');
  const { rows, next, total, counts } = selectPartPage(snapshot.content, q);
  if (rows.length === 0) return { entries: [], next, total, counts };
  const parts = new Map(rows.map(({ id, part }) => [id, part]));
  const { results } = await db.prepare(PART_ENTRIES_SQL).bind(JSON.stringify(rows.map(({ id }) => id))).all<ItemRow>();
  const entries = results.map((row) => {
    const part = parts.get(row.id)!;
    return { item: toItem({ ...row, part_ref: `${q.family}/${part.number}` }), part };
  });
  return { entries, next, total, counts };
}

const FILE_SLOTS: readonly PartFileSlot[] = ['parameters', 'geometry', 'plot'];

/** A published part with its facts block and files; null for anything else. */
export async function getPartDetail(db: Db, itemId: string): Promise<PartDetail | null> {
  const row = await db
    .prepare(
      `SELECT ${PART_COLUMNS}, p.facts, f.params AS family_params
       FROM parts p CROSS JOIN items i ON i.id = p.item_id AND i.status = 'published'
       JOIN part_families f ON f.family = p.family WHERE p.item_id = ?`,
    )
    .bind(itemId)
    .first<PartRow & { facts: string; family_params: string }>();
  if (!row) return null;
  let facts: PartFacts;
  try {
    const parsed = JSON.parse(row.facts) as unknown;
    if (!parsed || typeof parsed !== 'object' || Array.isArray(parsed) || (parsed as { schema?: unknown }).schema !== 'metahz.part-facts/1') {
      throw new Error('not a facts block');
    }
    facts = parsed as PartFacts;
  } catch {
    throw new ApiError('internal', 'Something went wrong; please try again.');
  }
  const { results } = await db
    .prepare('SELECT slot, file_name, bytes, content_type FROM part_files WHERE item_id = ?')
    .bind(itemId)
    .all<{ slot: string; file_name: string; bytes: number; content_type: string }>();
  const files = results
    .filter((f): f is typeof f & { slot: PartFileSlot } => (FILE_SLOTS as readonly string[]).includes(f.slot))
    .sort((a, b) => FILE_SLOTS.indexOf(a.slot) - FILE_SLOTS.indexOf(b.slot))
    .map((f) => ({ slot: f.slot, file_name: f.file_name, bytes: Number(f.bytes), content_type: f.content_type }));
  return { ...toSummary(row, parseParamSpecs(row.family_params)), item_id: itemId, facts, files };
}

/** The stored file row of a published part (attachment downloads). */
export async function getPartFile(
  db: Db,
  itemId: string,
  slot: PartFileSlot,
): Promise<{ file_name: string; content_type: string; bytes: number } | null> {
  return db
    .prepare(
      `SELECT pf.file_name, pf.content_type, pf.bytes FROM part_files pf
       JOIN parts p ON p.item_id = pf.item_id JOIN items i ON i.id = p.item_id AND i.status = 'published'
       WHERE pf.item_id = ? AND pf.slot = ?`,
    )
    .bind(itemId, slot)
    .first();
}

/** Whether the id is a published part. */
export async function isPublishedPart(db: Db, itemId: string): Promise<boolean> {
  const row = await db
    .prepare(`SELECT 1 AS ok FROM parts p JOIN items i ON i.id = p.item_id AND i.status = 'published' WHERE p.item_id = ?`)
    .bind(itemId)
    .first();
  return row !== null;
}

/** The neighbours of a part in parameter space, by rank, published only. */
export async function getNeighbours(db: Db, itemId: string): Promise<PartEntry[]> {
  const { results } = await db
    .prepare(
      `SELECT ${PART_ITEM_COLUMNS}, ${PART_COLUMNS}, f.params AS family_params
       FROM part_neighbours n JOIN parts p ON p.item_id = n.neighbour_id
       JOIN items i ON i.id = p.item_id AND i.status = 'published' JOIN users u ON u.uid = i.owner_uid
       JOIN part_families f ON f.family = p.family
       WHERE n.item_id = ? ORDER BY n.rank`,
    )
    .bind(itemId)
    .all<PartRow & { family_params: string }>();
  const specs = new Map<string, ParamSpec[]>();
  return results.map((row) => {
    let s = specs.get(row.part_family);
    if (!s) {
      s = parseParamSpecs(row.family_params);
      specs.set(row.part_family, s);
    }
    return toEntry(row, s);
  });
}

/**
 * One archive event per account, family and UTC day. Increment the family count only when the
 * insert added an event, in the same batch. Returns whether this call added the day's event.
 */
export async function recordArchiveDownload(db: Db, args: { uid: string; family: string; now: number }): Promise<boolean> {
  const { uid, family, now } = args;
  const results = await db.batch([
    db
      .prepare('INSERT OR IGNORE INTO part_archive_events (uid, family, day, created_at) VALUES (?, ?, ?, ?)')
      .bind(uid, family, utcDay(now), now),
    db
      .prepare('UPDATE part_families SET archive_downloads = archive_downloads + 1 WHERE family = ? AND changes() = 1')
      .bind(family),
  ]);
  return results[0].meta.changes === 1;
}

/** One page of a family's parts for the administrator check (every status but removed), by number. */
export async function partsForCheck(
  db: Db,
  args: { family: string; after: number | null; limit: number },
): Promise<{ rows: { item_id: string; file_name: string | null; payload_bytes: number }[]; next: string | null }> {
  const { results } = await db
    .prepare(
      `SELECT p.item_id, p.sample, i.file_name,
         CASE WHEN i.status != 'removed' THEN i.payload_bytes END AS payload_bytes
       FROM parts p LEFT JOIN items i ON i.id = p.item_id
       WHERE p.family = ? AND p.sample > ? ORDER BY p.sample LIMIT ?`,
    )
    .bind(args.family, args.after ?? -1, args.limit + 1)
    .all<{ item_id: string; sample: number; file_name: string | null; payload_bytes: number | null }>();
  const page = results.slice(0, args.limit);
  const rows = page.filter((row): row is typeof row & { payload_bytes: number } => row.payload_bytes !== null);
  const next = results.length > args.limit ? String(page[page.length - 1].sample) : null;
  return { rows, next };
}

/** The listed attachment and plot sizes of some parts. */
export async function partFileSizes(db: Db, itemIds: readonly string[]): Promise<Map<string, Map<PartFileSlot, number>>> {
  const out = new Map<string, Map<PartFileSlot, number>>();
  if (itemIds.length === 0) return out;
  const { results } = await db
    .prepare('SELECT item_id, slot, bytes FROM part_files WHERE item_id IN (SELECT value FROM json_each(?))')
    .bind(JSON.stringify(itemIds))
    .all<{ item_id: string; slot: string; bytes: number }>();
  for (const r of results) {
    if (!(FILE_SLOTS as readonly string[]).includes(r.slot)) continue;
    let m = out.get(r.item_id);
    if (!m) {
      m = new Map();
      out.set(r.item_id, m);
    }
    m.set(r.slot as PartFileSlot, Number(r.bytes));
  }
  return out;
}
