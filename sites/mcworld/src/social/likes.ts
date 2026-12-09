// Likes and saves of the social layer (DESIGN-SOCIAL 2.2, 3.2, 3.8). A relation write and its
// counter go in one batch; the counter is recomputed from the relation table. A like or a save is
// one conditional insert guarded by the daily and burst limits; when it changed no row, a
// follow-up read tells "already done" from "refused".

import { ApiError } from '../http.ts';
import type { Db } from '../store.ts';
import { CAPS } from './limits.ts';
import { quotaGuard, recountLikes, recountSaves, refusal } from './store-core.ts';
import type { SocialUser } from './types.ts';

function notFound(): ApiError {
  return new ApiError('not_found', 'That MCItem does not exist.');
}

function collectionFull(): ApiError {
  return new ApiError('invalid', `A collection holds at most ${CAPS.collectionItems} designs.`);
}

type ItemState = { owner_uid: string; status: string; like_count: number; save_count: number };

async function itemState(db: Db, itemId: string): Promise<ItemState | null> {
  return db.prepare('SELECT owner_uid, status, like_count, save_count FROM items WHERE id = ?').bind(itemId).first<ItemState>();
}

/** The item, published; anything else is the item 404. */
export async function publishedItemState(db: Db, itemId: string): Promise<ItemState> {
  const row = await itemState(db, itemId);
  if (!row || row.status !== 'published') throw notFound();
  return row;
}

async function likeCount(db: Db, itemId: string): Promise<number> {
  const row = await itemState(db, itemId);
  return Number(row?.like_count ?? 0);
}

export async function saveCount(db: Db, itemId: string): Promise<number> {
  const row = await itemState(db, itemId);
  return Number(row?.save_count ?? 0);
}

/**
 * The counters a delete answers with: the stored counter of a published item, 0 for anything else,
 * so taking a like or a save back never tells a hidden or removed design from an unknown id.
 */
async function publishedCounts(db: Db, itemId: string): Promise<{ likes: number; saves: number }> {
  const row = await itemState(db, itemId);
  if (!row || row.status !== 'published') return { likes: 0, saves: 0 };
  return { likes: Number(row.like_count ?? 0), saves: Number(row.save_count ?? 0) };
}

export async function publishedSaveCount(db: Db, itemId: string): Promise<number> {
  return (await publishedCounts(db, itemId)).saves;
}

function collectionGone(): ApiError {
  return new ApiError('not_found', 'That collection does not exist.');
}

/** The viewer's collections that hold the item, by id. */
export async function collectionIdsHolding(db: Db, uid: string, itemId: string): Promise<number[]> {
  const { results } = await db
    .prepare('SELECT collection_id FROM collection_items WHERE owner_uid = ? AND item_id = ? ORDER BY collection_id')
    .bind(uid, itemId)
    .all<{ collection_id: number }>();
  return results.map((row) => Number(row.collection_id));
}

export async function setLike(
  db: Db,
  a: { user: SocialUser; itemId: string; now: number; liked: boolean },
): Promise<{ liked: boolean; likes: number }> {
  const { user, itemId, now } = a;
  if (!a.liked) {
    // Any status: one's own like can be taken back after the design was hidden or removed.
    await db.batch([db.prepare('DELETE FROM likes WHERE uid = ? AND item_id = ?').bind(user.uid, itemId), recountLikes(db, itemId)]);
    return { liked: false, likes: (await publishedCounts(db, itemId)).likes };
  }
  const item = await publishedItemState(db, itemId);
  if (item.owner_uid === user.uid) throw new ApiError('invalid', 'You cannot like your own design.');
  const guard = quotaGuard('like', user.uid, Number(user.points), now);
  const [insert] = await db.batch([
    db
      .prepare(
        `INSERT OR IGNORE INTO likes (uid, item_id, created_at) SELECT ?, ?, ?
         WHERE EXISTS (SELECT 1 FROM items WHERE id = ? AND status = 'published' AND owner_uid != ?) AND ${guard.sql}`,
      )
      .bind(user.uid, itemId, now, itemId, user.uid, ...guard.binds),
    recountLikes(db, itemId),
  ]);
  if (Number(insert?.meta.changes ?? 0) === 0) {
    const already = await db.prepare('SELECT 1 AS x FROM likes WHERE uid = ? AND item_id = ?').bind(user.uid, itemId).first();
    if (!already) {
      await publishedItemState(db, itemId);
      throw await refusal(db, 'like', user.uid, Number(user.points), now);
    }
  }
  return { liked: true, likes: await likeCount(db, itemId) };
}

/** The account's "Saved" collection, created on first use (one per account by the partial unique index). */
export async function ensureDefaultCollection(db: Db, uid: string, now: number): Promise<number> {
  await db
    .prepare(
      `INSERT OR IGNORE INTO collections (owner_uid, name, description, is_public, is_default, locked_private, created_at, updated_at)
       VALUES (?, 'Saved', '', 0, 1, 0, ?, ?)`,
    )
    .bind(uid, now, now)
    .run();
  const row = await db.prepare('SELECT id FROM collections WHERE owner_uid = ? AND is_default = 1').bind(uid).first<{ id: number }>();
  if (!row) throw new ApiError('internal', 'Something went wrong; please try again.');
  return Number(row.id);
}

/**
 * Adds the item to one collection of the user: a conditional insert under the published, quota
 * and size guards, the collection's updated_at when the row was added, and save_count, in one
 * batch. Answers the recomputed save count; an entry already there changes nothing.
 */
export async function addEntry(db: Db, a: { collectionId: number; user: SocialUser; itemId: string; now: number }): Promise<{ saves: number }> {
  const { collectionId, user, itemId, now } = a;
  const guard = quotaGuard('save', user.uid, Number(user.points), now);
  const [insert] = await db.batch([
    db
      .prepare(
        `INSERT OR IGNORE INTO collection_items (collection_id, item_id, owner_uid, added_at) SELECT ?, ?, ?, ?
         WHERE EXISTS (SELECT 1 FROM items WHERE id = ? AND status = 'published')
           AND EXISTS (SELECT 1 FROM collections WHERE id = ? AND owner_uid = ?) AND ${guard.sql}
           AND (SELECT COUNT(*) FROM collection_items WHERE collection_id = ?) < ?`,
      )
      .bind(collectionId, itemId, user.uid, now, itemId, collectionId, user.uid, ...guard.binds, collectionId, CAPS.collectionItems),
    db
      .prepare(
        `UPDATE collections SET updated_at = ? WHERE id = ?
           AND EXISTS (SELECT 1 FROM collection_items WHERE collection_id = ? AND item_id = ? AND added_at = ?)`,
      )
      .bind(now, collectionId, collectionId, itemId, now),
    recountSaves(db, itemId),
  ]);
  if (Number(insert?.meta.changes ?? 0) === 0) {
    const already = await db
      .prepare('SELECT 1 AS x FROM collection_items WHERE collection_id = ? AND item_id = ?')
      .bind(collectionId, itemId)
      .first();
    if (!already) {
      await publishedItemState(db, itemId);
      const mine = await db
        .prepare('SELECT 1 AS x FROM collections WHERE id = ? AND owner_uid = ?')
        .bind(collectionId, user.uid)
        .first();
      if (!mine) throw collectionGone();
      const size = await db
        .prepare('SELECT COUNT(*) AS n FROM collection_items WHERE collection_id = ?')
        .bind(collectionId)
        .first<{ n: number }>();
      if (Number(size?.n ?? 0) >= CAPS.collectionItems) throw collectionFull();
      throw await refusal(db, 'save', user.uid, Number(user.points), now);
    }
  }
  return { saves: await saveCount(db, itemId) };
}

export async function setSave(
  db: Db,
  a: { user: SocialUser; itemId: string; now: number; saved: boolean },
): Promise<{ saved: boolean; saves: number; collectionIds: number[] }> {
  const { user, itemId, now } = a;
  if (!a.saved) {
    // Any status, as for likes.
    await db.batch([
      db.prepare('DELETE FROM collection_items WHERE owner_uid = ? AND item_id = ?').bind(user.uid, itemId),
      recountSaves(db, itemId),
    ]);
    return { saved: false, saves: (await publishedCounts(db, itemId)).saves, collectionIds: [] };
  }
  await publishedItemState(db, itemId);
  const collectionId = await ensureDefaultCollection(db, user.uid, now);
  const { saves } = await addEntry(db, { collectionId, user, itemId, now });
  return { saved: true, saves, collectionIds: await collectionIdsHolding(db, user.uid, itemId) };
}
