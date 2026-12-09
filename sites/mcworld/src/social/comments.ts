// Comments with one reply level (DESIGN-SOCIAL 2.4, 3.3, 3.7). A comment that is not visible
// appears only as a placeholder, and only while it has visible replies.

import { ApiError } from '../http.ts';
import type { Db, DbStatement, ItemRow } from '../store.ts';
import { blockText } from '../validate.ts';
import { CAPS, TEXT_LIMITS } from './limits.ts';
import { makerRefs, notifyStatements, quotaGuard, recountComments, refusal } from './store-core.ts';
import type { MakerRef, SocialUser } from './types.ts';

export type Comment = {
  id: number;
  body: string;
  created_at: string;
  author: MakerRef | null;
  by_owner: boolean;
  status: 'visible' | 'deleted' | 'removed';
  reply_count: number;
  replies?: Comment[];
  can_delete?: boolean;
};

export type CommentRow = {
  id: number;
  item_id: string;
  author_uid: string;
  parent_id: number | null;
  body: string;
  status: string;
  created_at: number;
  deleted_at: number | null;
  deleted_by: string | null;
};

type Viewer = { uid: string | null; admin: boolean };

const NO_COMMENT = 'That comment does not exist.';
const REPLIES_SHOWN = 3;

export function validateCommentBody(value: unknown): string {
  const body = blockText(value, 'comment', 1, TEXT_LIMITS.comment);
  const links = body.match(/https?:\/\//gi)?.length ?? 0;
  if (links > TEXT_LIMITS.commentLinks) throw new ApiError('invalid', `A comment may contain at most ${TEXT_LIMITS.commentLinks} links.`);
  return body;
}

export async function getComment(db: Db, id: number): Promise<CommentRow | null> {
  return db.prepare('SELECT * FROM comments WHERE id = ?').bind(id).first<CommentRow>();
}

async function commentCount(db: Db, itemId: string): Promise<number> {
  const row = await db.prepare('SELECT comment_count FROM items WHERE id = ?').bind(itemId).first<{ comment_count: number }>();
  return Number(row?.comment_count ?? 0);
}

function toComment(
  row: CommentRow & { reply_count?: number },
  ownerUid: string,
  authors: Map<string, MakerRef>,
  viewer: Viewer,
): Comment {
  const visible = row.status === 'visible';
  const comment: Comment = {
    id: Number(row.id),
    body: visible ? row.body : '',
    created_at: new Date(Number(row.created_at)).toISOString(),
    author: visible ? (authors.get(row.author_uid) ?? null) : null,
    by_owner: visible && row.author_uid === ownerUid,
    status: visible ? 'visible' : row.status === 'deleted' ? 'deleted' : 'removed',
    reply_count: Number(row.reply_count ?? 0),
  };
  if (viewer.uid !== null) {
    comment.can_delete = visible && (viewer.admin || viewer.uid === row.author_uid || viewer.uid === ownerUid);
  }
  return comment;
}

/** Top-level comments, newest first; a hidden or deleted one only as a placeholder with visible replies. */
export async function listComments(
  db: Db,
  a: { item: ItemRow; viewer: Viewer; cursor: number | null; limit: number },
): Promise<{ comments: Comment[]; nextCursor: string | null }> {
  const { results } = await db
    .prepare(
      `SELECT c.*, COALESCE(n.n, 0) AS reply_count,
         (SELECT json_group_array(id) FROM (
            SELECT r.id FROM comments r INDEXED BY comments_visible_replies
            WHERE r.parent_id = p.id AND r.status = 'visible' ORDER BY r.id LIMIT ${REPLIES_SHOWN}
          )) AS preview_ids
       FROM browse_comment_roots p CROSS JOIN comments c ON c.id = p.id LEFT JOIN browse_replies n ON n.id = p.id
       WHERE p.item_id = ? ${a.cursor === null ? '' : 'AND p.id < ?'}
       ORDER BY p.id DESC LIMIT ?`,
    )
    .bind(a.item.id, ...(a.cursor === null ? [] : [a.cursor]), a.limit + 1)
    .all<CommentRow & { reply_count: number; preview_ids: string }>();
  const rows = results.slice(0, a.limit);
  const nextCursor = results.length > a.limit ? String(rows[rows.length - 1].id) : null;
  const previewIds = rows.flatMap((row) => JSON.parse(row.preview_ids) as number[]);
  const replyRows = previewIds.length === 0 ? [] : (await db
    .prepare(`SELECT r.* FROM json_each(?) page CROSS JOIN comments r ON r.id = page.value
      WHERE r.status = 'visible' ORDER BY page.key`)
    .bind(JSON.stringify(previewIds)).all<CommentRow>()).results;
  const authors = await makerRefs(db, [...rows.map((r) => r.author_uid), ...replyRows.map((r) => r.author_uid)]);
  const comments = rows.map((row) => {
    const comment = toComment(row, a.item.owner_uid, authors, a.viewer);
    comment.replies = replyRows
      .filter((r) => Number(r.parent_id) === Number(row.id))
      .map((r) => toComment(r, a.item.owner_uid, authors, a.viewer));
    return comment;
  });
  return { comments, nextCursor };
}

/** Visible replies of a top-level comment, oldest first. */
export async function listReplies(
  db: Db,
  a: { parentId: number; ownerUid: string; viewer: Viewer; cursor: number | null; limit: number },
): Promise<{ replies: Comment[]; nextCursor: string | null }> {
  const { results } = await db
    .prepare(
      `SELECT * FROM comments WHERE parent_id = ? AND status = 'visible' ${a.cursor === null ? '' : 'AND id > ?'}
       ORDER BY id LIMIT ?`,
    )
    .bind(a.parentId, ...(a.cursor === null ? [] : [a.cursor]), a.limit + 1)
    .all<CommentRow>();
  const rows = results.slice(0, a.limit);
  const nextCursor = results.length > a.limit ? String(rows[rows.length - 1].id) : null;
  const authors = await makerRefs(db, rows.map((r) => r.author_uid));
  return { replies: rows.map((row) => toComment(row, a.ownerUid, authors, a.viewer)), nextCursor };
}

/**
 * One conditional insert (item published, parent rule, quota and burst guard) with the
 * comment_count recount in the same batch; then the notifications, whose ref is the new id.
 */
export async function addComment(
  db: Db,
  a: { item: ItemRow; user: SocialUser; body: string; parentId: number | null; now: number },
): Promise<{ comment: Comment; commentCount: number }> {
  const { item, user, body, parentId, now } = a;
  let parent: CommentRow | null = null;
  if (parentId !== null) {
    parent = await getComment(db, parentId);
    if (!parent || parent.item_id !== item.id || parent.status !== 'visible') throw new ApiError('not_found', NO_COMMENT);
    if (parent.parent_id !== null) throw new ApiError('invalid', 'Reply to the first comment of a thread.');
    const replies = await db.prepare('SELECT COUNT(*) AS n FROM comments WHERE parent_id = ?').bind(parentId).first<{ n: number }>();
    if (Number(replies?.n ?? 0) >= CAPS.repliesPerThread) {
      throw new ApiError('invalid', `This thread has the most replies allowed (${CAPS.repliesPerThread}).`);
    }
  }
  const guard = quotaGuard('comment', user.uid, Number(user.points), now);
  const parentRule =
    parentId === null
      ? { sql: '1', binds: [] as unknown[] }
      : {
          sql: `EXISTS (SELECT 1 FROM comments p WHERE p.id = ? AND p.item_id = ? AND p.parent_id IS NULL AND p.status = 'visible')
                AND (SELECT COUNT(*) FROM comments t WHERE t.parent_id = ?) < ?`,
          binds: [parentId, item.id, parentId, CAPS.repliesPerThread] as unknown[],
        };
  const results = await db.batch([
    db
      .prepare(
        `INSERT INTO comments (item_id, author_uid, parent_id, body, status, created_at)
         SELECT ?, ?, ?, ?, 'visible', ?
         WHERE EXISTS (SELECT 1 FROM items WHERE id = ? AND status = 'published') AND ${parentRule.sql} AND ${guard.sql}
         RETURNING id`,
      )
      .bind(item.id, user.uid, parentId, body, now, item.id, ...parentRule.binds, ...guard.binds),
    recountComments(db, item.id),
  ]);
  const inserted = (results[0] as unknown as { results?: Array<{ id: number }> }).results ?? [];
  if (inserted.length === 0) {
    const live = await db.prepare(`SELECT status FROM items WHERE id = ?`).bind(item.id).first<{ status: string }>();
    if (!live || live.status !== 'published') throw new ApiError('not_found', 'That MCItem does not exist.');
    if (parentId !== null) {
      const again = await getComment(db, parentId);
      if (!again || again.status !== 'visible') throw new ApiError('not_found', NO_COMMENT);
      const replies = await db.prepare('SELECT COUNT(*) AS n FROM comments WHERE parent_id = ?').bind(parentId).first<{ n: number }>();
      if (Number(replies?.n ?? 0) >= CAPS.repliesPerThread) {
        throw new ApiError('invalid', `This thread has the most replies allowed (${CAPS.repliesPerThread}).`);
      }
    }
    throw await refusal(db, 'comment', user.uid, Number(user.points), now);
  }
  const id = Number(inserted[0].id);
  const notes: DbStatement[] = [];
  const ref = String(id);
  if (parent === null) {
    notes.push(...notifyStatements(db, { recipientUid: item.owner_uid, kind: 'comment', actorUid: user.uid, itemId: item.id, ref, now }));
  } else {
    notes.push(...notifyStatements(db, { recipientUid: parent.author_uid, kind: 'reply', actorUid: user.uid, itemId: item.id, ref, now }));
    if (parent.author_uid !== item.owner_uid) {
      notes.push(...notifyStatements(db, { recipientUid: item.owner_uid, kind: 'comment', actorUid: user.uid, itemId: item.id, ref, now }));
    }
  }
  if (notes.length > 0) await db.batch(notes);
  const authors = await makerRefs(db, [user.uid]);
  const row: CommentRow = {
    id,
    item_id: item.id,
    author_uid: user.uid,
    parent_id: parentId,
    body,
    status: 'visible',
    created_at: now,
    deleted_at: null,
    deleted_by: null,
  };
  const comment = toComment(row, item.owner_uid, authors, { uid: user.uid, admin: false });
  comment.can_delete = true;
  if (parentId === null) comment.replies = [];
  return { comment, commentCount: await commentCount(db, item.id) };
}

/**
 * The author, the design's owner or an administrator deletes a comment. The author's delete clears
 * the body; the owner's and an administrator's keep it for review. Repeating answers the same state.
 */
export async function deleteComment(
  db: Db,
  a: { id: number; user: SocialUser; admin: boolean; now: number },
): Promise<{ commentCount: number }> {
  const row = await getComment(db, a.id);
  if (!row || (row.status !== 'visible' && row.status !== 'deleted')) throw new ApiError('not_found', NO_COMMENT);
  const item = await db.prepare('SELECT owner_uid, status FROM items WHERE id = ?').bind(row.item_id).first<{ owner_uid: string; status: string }>();
  if (!item || item.status === 'removed') throw new ApiError('not_found', NO_COMMENT);
  const isAuthor = row.author_uid === a.user.uid;
  const isOwner = item.owner_uid === a.user.uid;
  if (!isAuthor && !isOwner && !a.admin) {
    throw new ApiError('forbidden', 'Only the author or the design\'s owner can delete this comment.');
  }
  if (row.status === 'deleted' && !isAuthor) {
    // Already deleted: nothing changes.
    return { commentCount: await commentCount(db, row.item_id) };
  }
  const by = isAuthor ? 'author' : isOwner ? 'item_owner' : 'admin';
  await db.batch([
    db
      .prepare(
        `UPDATE comments SET status = 'deleted', body = CASE WHEN ? = 1 THEN '' ELSE body END,
           deleted_at = COALESCE(deleted_at, ?), deleted_by = COALESCE(deleted_by, ?)
         WHERE id = ? AND status IN ('visible', 'deleted')`,
      )
      .bind(isAuthor ? 1 : 0, a.now, by, a.id),
    recountComments(db, row.item_id),
  ]);
  return { commentCount: await commentCount(db, row.item_id) };
}
