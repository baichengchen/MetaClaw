// Store primitives of the social layer (DESIGN sections 1, 3): counters recomputed from their
// relation tables, quota guards for conditional inserts, notifications, maker references and the
// account purge. Every value is bound; only fixed SQL fragments are built here.

import { ApiError } from '../http.ts';
import { accountStanding } from '../rules.ts';
import type { Bucket, Db, DbStatement } from '../store.ts';
import { isItemId } from '../validate.ts';
import {
  BURST_WINDOW_MS,
  NEW_ACCOUNT_WAIT_MS,
  NOTIFICATIONS_KEPT,
  NOTIFICATION_MAX_AGE_MS,
  SOCIAL_BURST,
  burstError,
  dailyLimit,
  socialQuotaError,
} from './limits.ts';
import type { MakerRef, NotificationKind, SocialAction, SocialUser, SocialUserRow } from './types.ts';

/** The same statement as store.ts: points from the ledger (binds: uid, uid). */
export const RECOMPUTE_POINTS = `UPDATE users SET points = (SELECT COALESCE(SUM(delta), 0) FROM points_ledger WHERE uid = ?) WHERE uid = ?`;

const DAY_MS = 86_400_000;

/** 00:00 UTC of the day of `now`, in epoch milliseconds. */
export function dayStart(now: number): number {
  return Math.floor(now / DAY_MS) * DAY_MS;
}

// ---------------------------------------------------------------- counters

export function recountLikes(db: Db, itemId: string): DbStatement {
  return db
    .prepare('UPDATE items SET like_count = (SELECT COUNT(*) FROM likes WHERE item_id = ?) WHERE id = ?')
    .bind(itemId, itemId);
}

/** Accounts that have the item in any of their collections. */
export function recountSaves(db: Db, itemId: string): DbStatement {
  return db
    .prepare('UPDATE items SET save_count = (SELECT COUNT(DISTINCT owner_uid) FROM collection_items WHERE item_id = ?) WHERE id = ?')
    .bind(itemId, itemId);
}

/** Visible comments and replies. */
export function recountComments(db: Db, itemId: string): DbStatement {
  return db
    .prepare(`UPDATE items SET comment_count = (SELECT COUNT(*) FROM comments WHERE item_id = ? AND status = 'visible') WHERE id = ?`)
    .bind(itemId, itemId);
}

export function recountMakes(db: Db, itemId: string): DbStatement {
  return db
    .prepare(`UPDATE items SET make_count = (SELECT COUNT(*) FROM makes WHERE item_id = ? AND status = 'visible') WHERE id = ?`)
    .bind(itemId, itemId);
}

/** [follower_count of uid, following_count of uid]. */
export function recountFollows(db: Db, uid: string): DbStatement[] {
  return [
    db.prepare('UPDATE users SET follower_count = (SELECT COUNT(*) FROM follows WHERE followee_uid = ?) WHERE uid = ?').bind(uid, uid),
    db.prepare('UPDATE users SET following_count = (SELECT COUNT(*) FROM follows WHERE follower_uid = ?) WHERE uid = ?').bind(uid, uid),
  ];
}

// ---------------------------------------------------------------- quotas

/** The relation table, its account column and its time column, per action. Fixed text only. */
const QUOTA_TABLES: Readonly<Record<SocialAction, { table: string; uid: string; time: string }>> = {
  like: { table: 'likes', uid: 'uid', time: 'created_at' },
  save: { table: 'collection_items', uid: 'owner_uid', time: 'added_at' },
  comment: { table: 'comments', uid: 'author_uid', time: 'created_at' },
  make: { table: 'makes', uid: 'author_uid', time: 'created_at' },
  follow: { table: 'follows', uid: 'follower_uid', time: 'created_at' },
};

/**
 * A WHERE fragment that is true while the account is under its daily limit (since 00:00 UTC) and
 * under its burst limit (the last 60 seconds), for a conditional `INSERT ... SELECT ... WHERE`.
 */
export function quotaGuard(action: SocialAction, uid: string, points: number, now: number): { sql: string; binds: unknown[] } {
  const t = QUOTA_TABLES[action];
  const sql =
    `(SELECT COUNT(*) FROM ${t.table} WHERE ${t.uid} = ? AND ${t.time} >= ?) < ? ` +
    `AND (SELECT COUNT(*) FROM ${t.table} WHERE ${t.uid} = ? AND ${t.time} > ?) < ?`;
  return {
    sql,
    binds: [uid, dayStart(now), dailyLimit(action, points), uid, now - BURST_WINDOW_MS, SOCIAL_BURST[action]],
  };
}

/** The 429 for an insert the guard refused: the burst sentence when the minute is full, else the daily one. */
export async function refusal(db: Db, action: SocialAction, uid: string, points: number, now: number): Promise<ApiError> {
  const t = QUOTA_TABLES[action];
  const counts = await db
    .prepare(
      `SELECT (SELECT COUNT(*) FROM ${t.table} WHERE ${t.uid} = ? AND ${t.time} >= ?) AS day_used,
              (SELECT COUNT(*) FROM ${t.table} WHERE ${t.uid} = ? AND ${t.time} > ?) AS burst_used`,
    )
    .bind(uid, dayStart(now), uid, now - BURST_WINDOW_MS)
    .first<{ day_used: number; burst_used: number }>();
  const dayUsed = Number(counts?.day_used ?? 0);
  const burstUsed = Number(counts?.burst_used ?? 0);
  const burstLimit = SOCIAL_BURST[action];
  if (burstUsed >= burstLimit) return burstError(burstLimit, burstUsed, now);
  return socialQuotaError(action, dailyLimit(action, points), dayUsed, now);
}

// ---------------------------------------------------------------- notifications

/**
 * The notification insert (unique per recipient, kind, actor and ref) and the pruning of the
 * recipient's list (older than 90 days, or beyond the newest 200). Nothing for one's own action.
 */
export function notifyStatements(
  db: Db,
  n: { recipientUid: string; kind: NotificationKind; actorUid: string; itemId: string | null; ref: string; now: number },
  guard?: { sql: string; binds: readonly unknown[] },
): DbStatement[] {
  if (n.recipientUid === n.actorUid) return [];
  const insertGuard = guard ? ` WHERE ${guard.sql}` : '';
  const pruneGuard = guard ? ` AND ${guard.sql}` : '';
  const binds = guard?.binds ?? [];
  return [
    db
      .prepare(
        `INSERT OR IGNORE INTO notifications (recipient_uid, kind, actor_uid, item_id, ref, created_at)
         SELECT ?, ?, ?, ?, ?, ?${insertGuard}`,
      )
      .bind(n.recipientUid, n.kind, n.actorUid, n.itemId, n.ref, n.now, ...binds),
    db
      .prepare(
        `DELETE FROM notifications WHERE recipient_uid = ? AND (created_at < ? OR id NOT IN
           (SELECT id FROM notifications WHERE recipient_uid = ? ORDER BY id DESC LIMIT ?))${pruneGuard}`,
      )
      .bind(n.recipientUid, n.now - NOTIFICATION_MAX_AGE_MS, n.recipientUid, NOTIFICATIONS_KEPT, ...binds),
  ];
}

// ---------------------------------------------------------------- accounts

export function makerRef(row: { public_id: string | null; display_name: string; points: number }): MakerRef {
  return { id: row.public_id ?? null, display_name: row.display_name, level: accountStanding(Number(row.points)).level };
}

const IN_CHUNK = 50;

/** MakerRef per uid, for the uids that have an account row. */
export async function makerRefs(db: Db, uids: readonly string[]): Promise<Map<string, MakerRef>> {
  const out = new Map<string, MakerRef>();
  const unique = [...new Set(uids)];
  for (let i = 0; i < unique.length; i += IN_CHUNK) {
    const chunk = unique.slice(i, i + IN_CHUNK);
    const { results } = await db
      .prepare(`SELECT uid, public_id, display_name, points FROM users WHERE uid IN (${chunk.map(() => '?').join(', ')})`)
      .bind(...chunk)
      .all<{ uid: string; public_id: string | null; display_name: string; points: number }>();
    for (const row of results) out.set(row.uid, makerRef(row));
  }
  return out;
}

/** The account with that public id; a malformed id is null without a query. */
export async function userByPublicId(db: Db, publicId: string): Promise<SocialUserRow | null> {
  if (!isItemId(publicId)) return null;
  return db
    .prepare(
      `SELECT uid, public_id, display_name, points, created_at, follower_count, following_count, likes_public
       FROM users WHERE public_id = ?`,
    )
    .bind(publicId)
    .first<SocialUserRow>();
}

/** Comments and makes need an account at least an hour old, or level 2 or more. */
export function requireNewAccountWait(user: SocialUser, now: number, what: 'comment' | 'make'): void {
  if (user.level < 2 && now - Number(user.created_at) < NEW_ACCOUNT_WAIT_MS) {
    throw new ApiError(
      'forbidden',
      what === 'comment' ? 'New accounts can comment an hour after joining.' : 'New accounts can post a make an hour after joining.',
    );
  }
}

const IMAGE_EXTENSION: Readonly<Record<'png' | 'jpeg' | 'webp', string>> = { png: 'png', jpeg: 'jpg', webp: 'webp' };

export function makeImageKey(id: string, type: 'png' | 'jpeg' | 'webp'): string {
  return `makes/${id}/image.${IMAGE_EXTENSION[type]}`;
}

function isImageType(value: unknown): value is 'png' | 'jpeg' | 'webp' {
  return value === 'png' || value === 'jpeg' || value === 'webp';
}

const PURGE_ITEM_CHUNK = 20;

/**
 * Removes an account's social rows (DESIGN 3.7, last row): likes, collections and their entries,
 * follows both ways and notifications to and from the account are deleted; its comments become
 * 'deleted' with the body cleared (deleted_by 'account'); its makes become 'deleted'. Each batch
 * holds the relation writes for a group of items with the recount of those items, so the counters
 * are right after every batch and a repeated purge finishes what a failed one left. Make images
 * are deleted after the batches, best effort. No route calls this yet (owner question Q9).
 */
export async function purgeAccountSocial(db: Db, bucket: Bucket, uid: string, now: number): Promise<void> {
  const { results: itemRows } = await db
    .prepare(
      `SELECT item_id FROM likes WHERE uid = ?
       UNION SELECT item_id FROM collection_items WHERE owner_uid = ?
       UNION SELECT item_id FROM comments WHERE author_uid = ?
       UNION SELECT item_id FROM makes WHERE author_uid = ?`,
    )
    .bind(uid, uid, uid, uid)
    .all<{ item_id: string }>();
  const { results: images } = await db
    .prepare(`SELECT id, image_type FROM makes WHERE author_uid = ? AND image_type IS NOT NULL AND status != 'removed'`)
    .bind(uid)
    .all<{ id: string; image_type: string }>();
  const itemIds = itemRows.map((row) => row.item_id);

  for (let i = 0; i < itemIds.length; i += PURGE_ITEM_CHUNK) {
    const chunk = itemIds.slice(i, i + PURGE_ITEM_CHUNK);
    const marks = chunk.map(() => '?').join(', ');
    const statements: DbStatement[] = [
      db.prepare(`DELETE FROM likes WHERE uid = ? AND item_id IN (${marks})`).bind(uid, ...chunk),
      db.prepare(`DELETE FROM collection_items WHERE owner_uid = ? AND item_id IN (${marks})`).bind(uid, ...chunk),
      db
        .prepare(
          `UPDATE comments SET body = '',
             status = CASE WHEN status = 'removed' THEN 'removed' ELSE 'deleted' END,
             deleted_at = COALESCE(deleted_at, ?),
             deleted_by = CASE WHEN status IN ('visible', 'hidden') THEN 'account' ELSE deleted_by END
           WHERE author_uid = ? AND item_id IN (${marks})`,
        )
        .bind(now, uid, ...chunk),
      db
        .prepare(
          `UPDATE makes SET status = CASE WHEN status = 'removed' THEN 'removed' ELSE 'deleted' END,
             deleted_at = COALESCE(deleted_at, ?)
           WHERE author_uid = ? AND item_id IN (${marks})`,
        )
        .bind(now, uid, ...chunk),
    ];
    for (const itemId of chunk) {
      statements.push(recountLikes(db, itemId), recountSaves(db, itemId), recountComments(db, itemId), recountMakes(db, itemId));
    }
    await db.batch(statements);
  }

  const { results: related } = await db
    .prepare('SELECT followee_uid AS uid FROM follows WHERE follower_uid = ? UNION SELECT follower_uid AS uid FROM follows WHERE followee_uid = ?')
    .bind(uid, uid)
    .all<{ uid: string }>();
  const accounts = [...new Set([uid, ...related.map((row) => row.uid)])];
  const statements: DbStatement[] = [
    db.prepare('DELETE FROM collection_items WHERE owner_uid = ?').bind(uid),
    db.prepare('DELETE FROM collections WHERE owner_uid = ?').bind(uid),
    db.prepare('DELETE FROM follows WHERE follower_uid = ? OR followee_uid = ?').bind(uid, uid),
    db.prepare('DELETE FROM notifications WHERE recipient_uid = ? OR actor_uid = ?').bind(uid, uid),
  ];
  for (const account of accounts) statements.push(...recountFollows(db, account));
  await db.batch(statements);

  const keys = images.filter((row) => isImageType(row.image_type)).map((row) => makeImageKey(row.id, row.image_type as 'png' | 'jpeg' | 'webp'));
  for (let i = 0; i < keys.length; i += 1000) {
    await bucket.delete(keys.slice(i, i + 1000)).catch(() => undefined);
  }
}
