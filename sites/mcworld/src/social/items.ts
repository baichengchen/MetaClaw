// Items as the social routes read them: the item columns plus the social counters.

import { ApiError } from '../http.ts';
import * as store from '../store.ts';
import { toItem } from '../store.ts';
import type { Db, ItemRow } from '../store.ts';
import { isItemId } from '../validate.ts';
import { applySocialFields, socialStats } from './item-fields.ts';
import type { SocialRowFields } from './item-fields.ts';
import type { SocialItem } from './types.ts';

const SOCIAL_COLUMNS = `i.like_count, i.save_count, i.comment_count, i.make_count,
  (SELECT COUNT(*) FROM items r WHERE r.remix_of = i.id AND r.status = 'published') AS remix_count`;

/**
 * Used while store.ts does not export its column list: every items column (so columns another
 * lane adds are read too) and the owner columns toItem reads (migration 0004).
 */
const LOCAL_ITEM_COLUMNS = `i.*, u.display_name AS owner_name, u.public_id AS owner_public_id,
  u.official AS owner_official, u.points AS owner_points`;

/** The item column list of store.ts (when exported) with the social counters. */
export function socialItemColumns(): string {
  const exported = (store as unknown as Record<string, unknown>).ITEM_COLUMNS;
  if (typeof exported === 'string') {
    return exported.includes('like_count') ? exported : `${exported},\n  ${SOCIAL_COLUMNS}`;
  }
  return `${LOCAL_ITEM_COLUMNS},\n  ${SOCIAL_COLUMNS}`;
}

export const SOCIAL_ITEM_FROM = 'FROM items i JOIN users u ON u.uid = i.owner_uid';

/** toItem plus `stats`, always set. */
export function toSocialItem(row: ItemRow): SocialItem {
  const fields = row as ItemRow & SocialRowFields;
  const item = applySocialFields(toItem(row), fields) as SocialItem;
  if (!item.stats) item.stats = socialStats(fields);
  return item;
}

export async function getSocialItemRow(db: Db, id: string): Promise<ItemRow | null> {
  return db.prepare(`SELECT ${socialItemColumns()} ${SOCIAL_ITEM_FROM} WHERE i.id = ?`).bind(id).first<ItemRow>();
}

/** A published item; a hidden one only for its owner or an administrator; a removed one never. */
export async function readableItem(db: Db, id: string, viewer: { uid: string | null; admin: boolean }): Promise<ItemRow | null> {
  if (!isItemId(id)) return null;
  const row = await getSocialItemRow(db, id);
  if (!row) return null;
  if (row.status === 'published') return row;
  if (row.status === 'hidden' && (viewer.admin || (viewer.uid !== null && viewer.uid === row.owner_uid))) return row;
  return null;
}

export async function requirePublishedItem(db: Db, id: string): Promise<ItemRow> {
  const row = isItemId(id) ? await getSocialItemRow(db, id) : null;
  if (!row || row.status !== 'published') throw new ApiError('not_found', 'That MCItem does not exist.');
  return row;
}
