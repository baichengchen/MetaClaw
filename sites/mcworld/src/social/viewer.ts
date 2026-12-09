// The social state of one item and the viewer's card states (DESIGN-SOCIAL 2.10).
// No uid leaves here: accounts appear as MakerRef.

import { ApiError } from '../http.ts';
import type { Db, ItemRow } from '../store.ts';
import { isItemId } from '../validate.ts';
import { socialStats } from './item-fields.ts';
import { makerRef } from './store-core.ts';
import type { MakerRef, SocialStats } from './types.ts';

export const MAX_ITEM_STATES = 48;
const BAD_ID_LIST = 'Use 1 to 48 MCItem ids.';

export type ItemSocial = {
  item_id: string;
  stats: SocialStats & { downloads: number };
  makes_summary: { matches: number; partial: number; differs: number };
  owner: MakerRef & { follower_count: number };
  remix_parent: { id: string; title: string; owner: MakerRef } | null;
  viewer: null | { is_owner: boolean; liked: boolean; saved: boolean; collection_ids: number[]; following_owner: boolean };
};

type UserRefRow = { public_id: string | null; display_name: string; points: number; follower_count: number };

async function userRef(db: Db, uid: string): Promise<UserRefRow | null> {
  return db
    .prepare('SELECT public_id, display_name, points, follower_count FROM users WHERE uid = ?')
    .bind(uid)
    .first<UserRefRow>();
}

/** The answer of GET /items/:id/social for an item the viewer may read. */
export async function itemSocial(db: Db, a: { item: ItemRow; viewerUid: string | null }): Promise<ItemSocial> {
  const item = a.item;
  const makes = await db
    .prepare(
      `SELECT COALESCE(SUM(CASE WHEN agreement = 'matches' THEN n END), 0) AS matches,
         COALESCE(SUM(CASE WHEN agreement = 'partial' THEN n END), 0) AS partial,
         COALESCE(SUM(CASE WHEN agreement = 'differs' THEN n END), 0) AS differs
       FROM browse_makes WHERE item_id = ?`,
    )
    .bind(item.id)
    .first<{ matches: number; partial: number; differs: number }>();

  const ownerRow = await userRef(db, item.owner_uid);
  const owner: MakerRef & { follower_count: number } = ownerRow
    ? { ...makerRef(ownerRow), follower_count: Number(ownerRow.follower_count ?? 0) }
    : { id: null, display_name: '', level: 1, follower_count: 0 };

  let remixParent: ItemSocial['remix_parent'] = null;
  if (item.remix_of) {
    const parent = await db
      .prepare(
        `SELECT i.id, i.title, u.public_id, u.display_name, u.points
         FROM items i JOIN users u ON u.uid = i.owner_uid WHERE i.id = ? AND i.status = 'published'`,
      )
      .bind(item.remix_of)
      .first<{ id: string; title: string; public_id: string | null; display_name: string; points: number }>();
    if (parent) remixParent = { id: parent.id, title: parent.title, owner: makerRef(parent) };
  }

  let viewer: ItemSocial['viewer'] = null;
  if (a.viewerUid !== null) {
    const uid = a.viewerUid;
    const [liked, following, collections] = await Promise.all([
      db.prepare('SELECT 1 AS x FROM likes WHERE uid = ? AND item_id = ?').bind(uid, item.id).first(),
      db.prepare('SELECT 1 AS x FROM follows WHERE follower_uid = ? AND followee_uid = ?').bind(uid, item.owner_uid).first(),
      db
        .prepare('SELECT collection_id FROM collection_items WHERE item_id = ? AND owner_uid = ? ORDER BY collection_id')
        .bind(item.id, uid)
        .all<{ collection_id: number }>(),
    ]);
    const ids = collections.results.map((row) => Number(row.collection_id));
    viewer = {
      is_owner: uid === item.owner_uid,
      liked: liked !== null,
      saved: ids.length > 0,
      collection_ids: ids,
      following_owner: uid !== item.owner_uid && following !== null,
    };
  }

  return {
    item_id: item.id,
    stats: { ...socialStats(item), downloads: Number(item.downloads) },
    makes_summary: { matches: Number(makes?.matches ?? 0), partial: Number(makes?.partial ?? 0), differs: Number(makes?.differs ?? 0) },
    owner,
    remix_parent: remixParent,
    viewer,
  };
}

/** `ids=a,b,c`: 1..48 distinct item ids (duplicates dropped), else 400. */
export function parseIdList(raw: string | null): string[] {
  if (raw === null || raw.length === 0 || raw.length > 2048) throw new ApiError('invalid', BAD_ID_LIST);
  const parts = raw.split(',');
  if (!parts.every((part) => isItemId(part))) throw new ApiError('invalid', BAD_ID_LIST);
  const ids = [...new Set(parts)];
  if (ids.length < 1 || ids.length > MAX_ITEM_STATES) throw new ApiError('invalid', BAD_ID_LIST);
  return ids;
}

/** Liked and saved for each published item among `ids`; other ids are left out. */
export async function itemStates(db: Db, a: { uid: string; ids: string[] }): Promise<Record<string, { liked: boolean; saved: boolean }>> {
  const out: Record<string, { liked: boolean; saved: boolean }> = {};
  if (a.ids.length === 0) return out;
  const { results } = await db
    .prepare(
      `SELECT i.id,
         EXISTS (SELECT 1 FROM likes l WHERE l.uid = ? AND l.item_id = i.id) AS liked,
         EXISTS (SELECT 1 FROM collection_items ci WHERE ci.owner_uid = ? AND ci.item_id = i.id) AS saved
       FROM json_each(?) page CROSS JOIN items i ON i.id = page.value
       WHERE i.status = 'published' ORDER BY i.id`,
    )
    .bind(a.uid, a.uid, JSON.stringify(a.ids))
    .all<{ id: string; liked: number; saved: number }>();
  for (const row of results) out[row.id] = { liked: Number(row.liked) === 1, saved: Number(row.saved) === 1 };
  return out;
}
