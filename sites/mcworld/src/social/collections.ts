// Collections of the social layer (DESIGN-SOCIAL 1.1, 2.3, 3.7, 3.9): store functions and
// serializers. item_count and cover_item_ids count published items only; private collections
// are read by their owner only; every list pages newest first.

import { ApiError } from '../http.ts';
import type { Db, ItemRow } from '../store.ts';
import { itemsByIds } from '../store.ts';
import { encodeTimeCursor } from './cursor.ts';
import { addEntry, collectionIdsHolding, publishedItemState, publishedSaveCount } from './likes.ts';
import { CAPS } from './limits.ts';
import { socialItemColumns, toSocialItem } from './items.ts';
import { makerRefs, recountSaves } from './store-core.ts';
import type { MakerRef, SocialItem, SocialUser } from './types.ts';

export type CollectionRow = {
  id: number;
  owner_uid: string;
  name: string;
  description: string;
  is_public: number;
  is_default: number;
  locked_private: number;
  created_at: number;
  updated_at: number;
};

export type CollectionCard = {
  id: number;
  name: string;
  is_public: boolean;
  is_default: boolean;
  item_count: number;
  cover_item_ids: string[];
  owner: MakerRef;
  updated_at: string;
};

export type Collection = CollectionCard & { description: string; created_at: string; locked_private: boolean };

const COVERS = 4;
const COLLECTION_COLUMNS = 'id, owner_uid, name, description, is_public, is_default, locked_private, created_at, updated_at';
const UNKNOWN_OWNER: MakerRef = { id: null, display_name: '', level: 1 };

function iso(ms: number): string {
  return new Date(Number(ms)).toISOString();
}

export function collectionNotFound(): ApiError {
  return new ApiError('not_found', 'That collection does not exist.');
}

function toCard(row: CollectionRow, extra: { itemCount: number; coverIds: string[]; owner: MakerRef }): CollectionCard {
  return {
    id: Number(row.id),
    name: row.name,
    is_public: Number(row.is_public) === 1,
    is_default: Number(row.is_default) === 1,
    item_count: extra.itemCount,
    cover_item_ids: extra.coverIds,
    owner: extra.owner,
    updated_at: iso(row.updated_at),
  };
}

export function toCollection(
  row: CollectionRow,
  extra: { itemCount: number; coverIds: string[]; owner: MakerRef; viewerIsOwner: boolean },
): Collection {
  return {
    ...toCard(row, extra),
    description: row.description,
    created_at: iso(row.created_at),
    locked_private: extra.viewerIsOwner ? Number(row.locked_private) === 1 : false,
  };
}

/** The published item count and the newest published covers of one collection. */
function collectionEntries(entries: string): Array<[string, number]> {
  return Object.entries(JSON.parse(entries) as Record<string, number>)
    .sort(([a, x], [b, y]) => y - x || (a < b ? 1 : a === b ? 0 : -1));
}

function contents(entries: string) {
  const page = collectionEntries(entries);
  return { itemCount: page.length, coverIds: page.slice(0, COVERS).map(([id]) => id) };
}

async function entriesOf(db: Db, id: number): Promise<string> {
  const row = await db.prepare('SELECT entries FROM browse_collections WHERE id = ?').bind(id).first<{ entries: string }>();
  return row?.entries ?? '{}';
}

async function cards(db: Db, rows: readonly CollectionRow[]): Promise<CollectionCard[]> {
  if (rows.length === 0) return [];
  const [owners, snapshots] = await Promise.all([
    makerRefs(db, rows.map((r) => r.owner_uid)),
    db.prepare(`SELECT b.id, b.entries FROM json_each(?) page CROSS JOIN browse_collections b ON b.id = page.value`)
      .bind(JSON.stringify(rows.map((row) => row.id))).all<{ id: number; entries: string }>(),
  ]);
  const byId = new Map(snapshots.results.map((row) => [Number(row.id), row.entries]));
  return rows.map((row) => toCard(row, { ...contents(byId.get(Number(row.id)) ?? '{}'), owner: owners.get(row.owner_uid) ?? UNKNOWN_OWNER }));
}

async function fullCollection(db: Db, row: CollectionRow, viewerIsOwner: boolean): Promise<Collection> {
  const owners = await makerRefs(db, [row.owner_uid]);
  return toCollection(row, { ...contents(await entriesOf(db, Number(row.id))), owner: owners.get(row.owner_uid) ?? UNKNOWN_OWNER, viewerIsOwner });
}

export async function collectionView(db: Db, row: CollectionRow, viewerUid: string | null): Promise<Collection> {
  return fullCollection(db, row, viewerUid !== null && viewerUid === row.owner_uid);
}

async function collectionById(db: Db, id: number): Promise<CollectionRow | null> {
  return db.prepare(`SELECT ${COLLECTION_COLUMNS} FROM collections WHERE id = ?`).bind(id).first<CollectionRow>();
}

/** All of the viewer's collections, newest change first; has_item when an item is given. */
export async function listMyCollections(db: Db, uid: string, itemId: string | null): Promise<Array<CollectionCard & { has_item?: boolean }>> {
  const { results } = await db
    .prepare(`SELECT ${COLLECTION_COLUMNS} FROM collections WHERE owner_uid = ? ORDER BY updated_at DESC, id DESC`)
    .bind(uid)
    .all<CollectionRow>();
  const list: Array<CollectionCard & { has_item?: boolean }> = await cards(db, results);
  if (itemId !== null) {
    const holding = new Set(await collectionIdsHolding(db, uid, itemId));
    for (const card of list) card.has_item = holding.has(card.id);
  }
  return list;
}

export async function createCollection(
  db: Db,
  a: { user: SocialUser; name: string; description: string; isPublic: boolean; now: number },
): Promise<Collection> {
  const row = await db
    .prepare(
      `INSERT INTO collections (owner_uid, name, description, is_public, is_default, locked_private, created_at, updated_at)
       SELECT ?, ?, ?, ?, 0, 0, ?, ?
       WHERE (SELECT COUNT(*) FROM collections WHERE owner_uid = ?) < ?
       RETURNING ${COLLECTION_COLUMNS}`,
    )
    .bind(a.user.uid, a.name, a.description, a.isPublic ? 1 : 0, a.now, a.now, a.user.uid, CAPS.collections)
    .first<CollectionRow>();
  if (!row) throw new ApiError('invalid', `You have the most collections allowed (${CAPS.collections}).`);
  return fullCollection(db, row, true);
}

/** The collection when this viewer may read it: public ones for everyone, private ones for the owner. */
export async function readCollection(db: Db, id: number, viewerUid: string | null): Promise<CollectionRow | null> {
  const row = await collectionById(db, id);
  if (!row) return null;
  if (viewerUid !== null && row.owner_uid === viewerUid) return row;
  if (Number(row.is_public) === 1 && Number(row.locked_private) === 0) return row;
  return null;
}

type ItemCursor = { ms: number; id: string } | null;

/** Items of a joined relation, newest first by its time column, published only. */
async function pagedItems(
  db: Db,
  a: { from: string; where: string; binds: unknown[]; time: string; key: string; cursor: ItemCursor; limit: number },
): Promise<{ items: SocialItem[]; nextCursor: string | null }> {
  const binds: unknown[] = [...a.binds];
  let after = '';
  if (a.cursor) {
    after = ` AND (${a.time}, ${a.key}) < (?, ?)`;
    binds.push(a.cursor.ms, a.cursor.id);
  }
  binds.push(a.limit + 1);
  const { results } = await db
    .prepare(
      `SELECT ${socialItemColumns()}, ${a.time} AS social_page_ms, ${a.key} AS social_page_id
       ${a.from} CROSS JOIN items i ON i.id = ${a.key} CROSS JOIN users u ON u.uid = i.owner_uid
       WHERE ${a.where} AND i.status = 'published'${after}
       ORDER BY ${a.time} DESC, ${a.key} DESC LIMIT ?`,
    )
    .bind(...binds)
    .all<ItemRow & { social_page_ms: number; social_page_id: string }>();
  const page = results.slice(0, a.limit);
  const last = page[page.length - 1];
  const nextCursor = results.length > a.limit && last ? encodeTimeCursor(Number(last.social_page_ms), last.social_page_id) : null;
  return { items: page.map((row) => toSocialItem(row)), nextCursor };
}

export async function listCollectionItems(
  db: Db,
  id: number,
  cursor: ItemCursor,
  limit: number,
): Promise<{ items: SocialItem[]; nextCursor: string | null }> {
  const entries = collectionEntries(await entriesOf(db, id));
  const page = entries.filter(([itemId, time]) => !cursor || time < cursor.ms || (time === cursor.ms && itemId < cursor.id))
    .slice(0, limit + 1);
  const rows = await itemsByIds(db, page.slice(0, limit).map(([itemId]) => itemId));
  const last = page[limit - 1];
  return { items: rows.map(toSocialItem), nextCursor: page.length > limit ? encodeTimeCursor(last[1], last[0]) : null };
}

export async function listLikedItems(
  db: Db,
  uid: string,
  cursor: ItemCursor,
  limit: number,
): Promise<{ items: SocialItem[]; nextCursor: string | null }> {
  return pagedItems(db, { from: 'FROM likes l', where: 'l.uid = ?', binds: [uid], time: 'l.created_at', key: 'l.item_id', cursor, limit });
}

export async function updateCollection(
  db: Db,
  a: { row: CollectionRow; name?: string; description?: string; isPublic?: boolean; now: number },
): Promise<Collection> {
  const { row } = a;
  if (a.isPublic === true && Number(row.locked_private) === 1) {
    throw new ApiError('forbidden', 'An administrator made this collection private.');
  }
  const isPublic = a.isPublic === undefined ? null : Number(a.isPublic);
  // Resolve omitted fields and the moderation lock against the row at write time.
  const updated = await db
    .prepare(
      `UPDATE collections SET name = COALESCE(?, name), description = COALESCE(?, description),
         is_public = CASE WHEN locked_private = 1 THEN 0 ELSE COALESCE(?, is_public) END, updated_at = ?
       WHERE id = ? AND owner_uid = ?
       RETURNING ${COLLECTION_COLUMNS}`,
    )
    .bind(a.name ?? null, a.description ?? null, isPublic, a.now, row.id, row.owner_uid)
    .first<CollectionRow>();
  if (!updated) throw collectionNotFound();
  return fullCollection(db, updated, true);
}

/**
 * Deletes the collection and its entries and recomputes save_count of its items, in one batch of
 * three statements whatever its size: the set-based recount (counting every other collection)
 * runs before the deletes.
 */
export async function deleteCollection(db: Db, row: CollectionRow): Promise<void> {
  if (Number(row.is_default) === 1) throw new ApiError('invalid', 'The Saved collection cannot be deleted.');
  await db.batch([
    db
      .prepare(
        `UPDATE items SET save_count = (
           SELECT COUNT(DISTINCT ci.owner_uid) FROM collection_items ci
           WHERE ci.item_id = items.id AND ci.collection_id != ?)
         WHERE id IN (SELECT item_id FROM collection_items WHERE collection_id = ?)`,
      )
      .bind(row.id, row.id),
    db.prepare('DELETE FROM collection_items WHERE collection_id = ?').bind(row.id),
    db.prepare('DELETE FROM collections WHERE id = ? AND is_default = 0').bind(row.id),
  ]);
}

export async function addToCollection(
  db: Db,
  a: { row: CollectionRow; user: SocialUser; itemId: string; now: number },
): Promise<{ saves: number }> {
  await publishedItemState(db, a.itemId);
  return addEntry(db, { collectionId: Number(a.row.id), user: a.user, itemId: a.itemId, now: a.now });
}

export async function removeFromCollection(
  db: Db,
  a: { row: CollectionRow; itemId: string; now: number },
): Promise<{ saves: number; stillSaved: boolean }> {
  // Any status: the owner can take an entry out after the design was hidden or removed.
  await db.batch([
    db.prepare('DELETE FROM collection_items WHERE collection_id = ? AND item_id = ?').bind(a.row.id, a.itemId),
    recountSaves(db, a.itemId),
  ]);
  const holding = await collectionIdsHolding(db, a.row.owner_uid, a.itemId);
  return { saves: await publishedSaveCount(db, a.itemId), stillSaved: holding.length > 0 };
}

/**
 * A maker's public collections, newest change first. The cursor `<updated_at>.<id>` carries the
 * position itself, so no collection is read to continue: a change to, or the deletion of, the last
 * collection of a page cannot move the next page, and no collection id can be probed through it.
 */
export async function listPublicCollections(
  db: Db,
  ownerUid: string,
  cursor: { ms: number; id: string } | null,
  limit: number,
): Promise<{ collections: CollectionCard[]; nextCursor: string | null }> {
  const binds: unknown[] = [ownerUid];
  let after = '';
  if (cursor !== null) {
    after = ' AND (updated_at, id) < (?, ?)';
    binds.push(cursor.ms, Number(cursor.id));
  }
  binds.push(limit + 1);
  const { results } = await db
    .prepare(
      `SELECT ${COLLECTION_COLUMNS} FROM collections
       WHERE owner_uid = ? AND is_public = 1 AND locked_private = 0${after}
       ORDER BY updated_at DESC, id DESC LIMIT ?`,
    )
    .bind(...binds)
    .all<CollectionRow>();
  const page = results.slice(0, limit);
  const last = page[page.length - 1];
  return {
    collections: await cards(db, page),
    nextCursor: results.length > limit && last ? encodeTimeCursor(Number(last.updated_at), Number(last.id)) : null,
  };
}
