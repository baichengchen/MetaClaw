// Follows between accounts (DESIGN-SOCIAL 2.7, 3.2, 3.8): the follow toggle with its counters and
// notification in one batch, and the public followers and following lists.

import { ApiError } from '../http.ts';
import type { Db, DbStatement } from '../store.ts';
import { encodeTimeCursor } from './cursor.ts';
import { CAPS, NOTIFICATIONS_KEPT, NOTIFICATION_MAX_AGE_MS } from './limits.ts';
import { makerRef, quotaGuard, recountFollows, refusal } from './store-core.ts';
import type { MakerRef, SocialUser, SocialUserRow } from './types.ts';

export const SELF_FOLLOW_MESSAGE = 'You cannot follow yourself.';
export const FOLLOW_CAP_MESSAGE = 'You follow the most accounts allowed (2,000).';

/**
 * The follow notification, inserted only while the follow exists (so a refused follow never
 * notifies), unique per recipient, kind, actor and ref (so following again never adds a second
 * one), and the recipient's list pruned as S1's notifyStatements prunes it.
 */
function followNotification(db: Db, recipientUid: string, actorUid: string, now: number): DbStatement[] {
  return [
    db
      .prepare(
        `INSERT OR IGNORE INTO notifications (recipient_uid, kind, actor_uid, item_id, ref, created_at)
         SELECT ?, 'follow', ?, NULL, '', ?
         WHERE EXISTS (SELECT 1 FROM follows WHERE follower_uid = ? AND followee_uid = ?)`,
      )
      .bind(recipientUid, actorUid, now, actorUid, recipientUid),
    db
      .prepare(
        `DELETE FROM notifications WHERE recipient_uid = ? AND (created_at < ? OR id NOT IN
           (SELECT id FROM notifications WHERE recipient_uid = ? ORDER BY id DESC LIMIT ?))`,
      )
      .bind(recipientUid, now - NOTIFICATION_MAX_AGE_MS, recipientUid, NOTIFICATIONS_KEPT),
  ];
}

async function followerCount(db: Db, uid: string): Promise<number> {
  const row = await db.prepare('SELECT follower_count FROM users WHERE uid = ?').bind(uid).first<{ follower_count: number }>();
  return Number(row?.follower_count ?? 0);
}

/** PUT (following true) or DELETE (following false) of a follow; idempotent both ways. */
export async function setFollow(
  db: Db,
  a: { user: SocialUser; target: SocialUserRow; following: boolean; now: number },
): Promise<{ following: boolean; followerCount: number }> {
  const { user, target, now } = a;
  if (user.uid === target.uid) throw new ApiError('invalid', SELF_FOLLOW_MESSAGE);

  if (!a.following) {
    await db.batch([
      db.prepare('DELETE FROM follows WHERE follower_uid = ? AND followee_uid = ?').bind(user.uid, target.uid),
      ...recountFollows(db, target.uid),
      ...recountFollows(db, user.uid),
    ]);
    return { following: false, followerCount: await followerCount(db, target.uid) };
  }

  const guard = quotaGuard('follow', user.uid, Number(user.points), now);
  const results = await db.batch([
    db
      .prepare(
        `INSERT OR IGNORE INTO follows (follower_uid, followee_uid, created_at)
         SELECT ?, ?, ?
         WHERE ? != ? AND ${guard.sql}
           AND (SELECT COUNT(*) FROM follows WHERE follower_uid = ?) < ? RETURNING followee_uid`,
      )
      .bind(user.uid, target.uid, now, user.uid, target.uid, ...guard.binds, user.uid, CAPS.following),
    ...recountFollows(db, target.uid),
    ...recountFollows(db, user.uid),
    ...followNotification(db, target.uid, user.uid, now),
  ]);

  if (!(results[0].results?.length)) {
    const state = await db
      .prepare(
        `SELECT EXISTS (SELECT 1 FROM follows WHERE follower_uid = ? AND followee_uid = ?) AS already,
                (SELECT COUNT(*) FROM follows WHERE follower_uid = ?) AS following_total`,
      )
      .bind(user.uid, target.uid, user.uid)
      .first<{ already: number; following_total: number }>();
    if (Number(state?.already ?? 0) !== 1) {
      if (Number(state?.following_total ?? 0) >= CAPS.following) throw new ApiError('invalid', FOLLOW_CAP_MESSAGE);
      throw await refusal(db, 'follow', user.uid, Number(user.points), now);
    }
  }
  return { following: true, followerCount: await followerCount(db, target.uid) };
}

type FollowListRow = {
  followed_at: number;
  other_uid: string;
  public_id: string;
  display_name: string;
  points: number;
  follower_count: number;
};

export type FollowList = { makers: Array<MakerRef & { follower_count: number }>; nextCursor: string | null };

/**
 * One page of a follow list, newest follow first. Ties on the follow time are broken by the other
 * account's uid, ascending as in the follows_followee and follows_follower indexes, so the index
 * serves the whole order (the uid is never shown); the cursor names the last account by its public
 * id. Accounts without a public id are left out.
 */
async function listFollows(
  db: Db,
  side: 'followers' | 'following',
  a: { uid: string; cursor: { ms: number; id: string } | null; limit: number },
): Promise<FollowList> {
  // Fixed text only: which column is the listed account and which is the given one.
  const own = side === 'followers' ? 'f.followee_uid' : 'f.follower_uid';
  const other = side === 'followers' ? 'f.follower_uid' : 'f.followee_uid';
  const binds: unknown[] = [a.uid];
  let after = '';
  if (a.cursor) {
    after = `AND (f.created_at < ? OR (f.created_at = ? AND ${other} > (SELECT uid FROM users WHERE public_id = ?)))`;
    binds.push(a.cursor.ms, a.cursor.ms, a.cursor.id);
  }
  binds.push(a.limit + 1);
  const { results } = await db
    .prepare(
      `SELECT f.created_at AS followed_at, ${other} AS other_uid, u.public_id, u.display_name, u.points, u.follower_count
       FROM follows f JOIN users u ON u.uid = ${other}
       WHERE ${own} = ? AND u.public_id IS NOT NULL ${after}
       ORDER BY f.created_at DESC, ${other} ASC
       LIMIT ?`,
    )
    .bind(...binds)
    .all<FollowListRow>();
  const page = results.slice(0, a.limit);
  const last = page[page.length - 1];
  const nextCursor = results.length > a.limit && last ? encodeTimeCursor(Number(last.followed_at), last.public_id) : null;
  return {
    makers: page.map((row) => ({ ...makerRef(row), follower_count: Number(row.follower_count) })),
    nextCursor,
  };
}

export function listFollowers(db: Db, a: { uid: string; cursor: { ms: number; id: string } | null; limit: number }): Promise<FollowList> {
  return listFollows(db, 'followers', a);
}

export function listFollowing(db: Db, a: { uid: string; cursor: { ms: number; id: string } | null; limit: number }): Promise<FollowList> {
  return listFollows(db, 'following', a);
}
