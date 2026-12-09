// Reports of comments, makes and public collections, and their administrator review
// (DESIGN-SOCIAL 2.11, 3.5, 3.7, 4). No uid ever leaves this module in an answer.

import { ApiError } from '../http.ts';
import { accountStanding } from '../rules.ts';
import { returnedRow } from '../store.ts';
import type { Bucket, Db, DbStatement } from '../store.ts';
import { RECOMPUTE_POINTS, makeImageKey, recountComments, recountMakes } from './store-core.ts';

export type ContentTarget = 'comment' | 'make' | 'collection';

export type ContentReport = {
  id: number;
  reason: string;
  created_at: string;
  reporter: {
    display_name: string;
    points: number;
    level: number;
    joined_at: string | null;
    reports_filed: number;
    reports_dismissed: number;
  };
  target: {
    type: ContentTarget;
    id: string;
    status: string;
    text: string;
    image_url: string | null;
    author: { display_name: string };
    open_reports: number;
    item: { id: string; title: string; status: string } | null;
  };
};

type ReportRow = {
  id: number;
  reason: string;
  created_at: number;
  target_type: ContentTarget;
  target_id: string;
  reporter_name: string | null;
  reporter_points: number | null;
  reporter_joined_at: number | null;
  reports_filed: number;
  reports_dismissed: number;
  open_reports: number;
  c_status: string | null;
  c_body: string | null;
  m_status: string | null;
  m_note: string | null;
  m_image: string | null;
  k_public: number | null;
  k_locked: number | null;
  k_name: string | null;
  k_description: string | null;
  author_name: string | null;
  item_id: string | null;
  item_title: string | null;
  item_status: string | null;
};

const REPORTABLE_CONTENT: Record<ContentTarget, string> = {
  comment: `SELECT c.item_id FROM comments c JOIN items i ON i.id = c.item_id
            WHERE c.id = ? AND c.status = 'visible' AND i.status = 'published'`,
  make: `SELECT m.item_id FROM makes m JOIN items i ON i.id = m.item_id
         WHERE m.id = ? AND m.status = 'visible' AND i.status = 'published'`,
  collection: 'SELECT NULL AS item_id FROM collections WHERE id = ? AND is_public = 1 AND locked_private = 0',
};

/** True for a reportable target, including an existing open report. */
export async function addContentReport(
  db: Db,
  { type, targetId, uid, reason, now }: { type: ContentTarget; targetId: string; uid: string; reason: string; now: number },
): Promise<boolean> {
  const reportable = REPORTABLE_CONTENT[type];
  const [, visible] = await db.batch([
    db.prepare(
      `INSERT INTO content_reports (target_type, target_id, item_id, uid, reason, created_at)
       SELECT ?, ?, item_id, ?, ?, ? FROM (${reportable}) WHERE 1
       ON CONFLICT(target_type, target_id, uid) DO UPDATE SET reason = excluded.reason, created_at = excluded.created_at,
         item_id = excluded.item_id, resolved_at = NULL, resolution = NULL, resolved_by = NULL
       WHERE content_reports.resolved_at IS NOT NULL`,
    ).bind(type, targetId, uid, reason, now, targetId),
    db.prepare(reportable).bind(targetId),
  ]);
  return returnedRow(visible);
}

function collectionStatus(isPublic: number | null, locked: number | null): string {
  if (Number(locked) === 1) return 'hidden';
  return Number(isPublic) === 1 ? 'public' : 'private';
}

function toReport(row: ReportRow): ContentReport {
  const points = Number(row.reporter_points ?? 0);
  let status = 'missing';
  let text = '';
  let imageUrl: string | null = null;
  if (row.target_type === 'comment' && row.c_status !== null) {
    status = row.c_status;
    text = row.c_body ?? '';
  } else if (row.target_type === 'make' && row.m_status !== null) {
    status = row.m_status;
    text = row.m_note ?? '';
    if (row.m_image !== null && row.m_status !== 'removed' && row.m_status !== 'deleted') imageUrl = `/api/v1/makes/${row.target_id}/image`;
  } else if (row.target_type === 'collection' && row.k_name !== null) {
    status = collectionStatus(row.k_public, row.k_locked);
    text = row.k_description ? `${row.k_name}\n\n${row.k_description}` : row.k_name;
  }
  return {
    id: Number(row.id),
    reason: row.reason,
    created_at: new Date(Number(row.created_at)).toISOString(),
    reporter: {
      display_name: row.reporter_name ?? 'Unknown account',
      points,
      level: accountStanding(points).level,
      joined_at: row.reporter_joined_at === null ? null : new Date(Number(row.reporter_joined_at)).toISOString(),
      reports_filed: Number(row.reports_filed),
      reports_dismissed: Number(row.reports_dismissed),
    },
    target: {
      type: row.target_type,
      id: row.target_id,
      status,
      text,
      image_url: imageUrl,
      author: { display_name: row.author_name ?? 'Unknown account' },
      open_reports: Number(row.open_reports),
      item: row.item_id === null || row.item_title === null ? null : { id: row.item_id, title: row.item_title, status: row.item_status ?? '' },
    },
  };
}

/** Open reports, newest first; the cursor is the last report id of the previous page. */
export async function listOpenContentReports(
  db: Db,
  a: { cursor: number | null; limit: number },
): Promise<{ reports: ContentReport[]; nextCursor: string | null }> {
  const { results } = await db
    .prepare(
      `SELECT r.id, r.reason, r.created_at, r.target_type, r.target_id,
         reporter.display_name AS reporter_name, reporter.points AS reporter_points, reporter.created_at AS reporter_joined_at,
         (SELECT COUNT(*) FROM reports f WHERE f.uid = r.uid) + (SELECT COUNT(*) FROM content_reports f WHERE f.uid = r.uid) AS reports_filed,
         (SELECT COUNT(*) FROM reports d WHERE d.uid = r.uid AND d.resolution = 'dismissed')
           + (SELECT COUNT(*) FROM content_reports d WHERE d.uid = r.uid AND d.resolution = 'dismissed') AS reports_dismissed,
         (SELECT COUNT(*) FROM content_reports o WHERE o.target_type = r.target_type AND o.target_id = r.target_id
            AND o.resolved_at IS NULL) AS open_reports,
         cm.status AS c_status, cm.body AS c_body,
         mk.status AS m_status, mk.note AS m_note, mk.image_type AS m_image,
         co.is_public AS k_public, co.locked_private AS k_locked, co.name AS k_name, co.description AS k_description,
         author.display_name AS author_name,
         i.id AS item_id, i.title AS item_title, i.status AS item_status
       FROM content_reports r
       LEFT JOIN comments cm ON r.target_type = 'comment' AND cm.id = CAST(r.target_id AS INTEGER)
       LEFT JOIN makes mk ON r.target_type = 'make' AND mk.id = r.target_id
       LEFT JOIN collections co ON r.target_type = 'collection' AND co.id = CAST(r.target_id AS INTEGER)
       LEFT JOIN users author ON author.uid = COALESCE(cm.author_uid, mk.author_uid, co.owner_uid)
       LEFT JOIN users reporter ON reporter.uid = r.uid
       LEFT JOIN items i ON i.id = r.item_id
       WHERE r.resolved_at IS NULL${a.cursor === null ? '' : ' AND r.id < ?'}
       ORDER BY r.id DESC LIMIT ?`,
    )
    .bind(...(a.cursor === null ? [] : [a.cursor]), a.limit + 1)
    .all<ReportRow>();
  const rows = results.slice(0, a.limit);
  const nextCursor = results.length > a.limit ? String(rows[rows.length - 1].id) : null;
  return { reports: rows.map(toReport), nextCursor };
}

export async function closeContentReport(
  db: Db,
  a: { id: number; resolution: 'resolved' | 'dismissed'; by: string; now: number },
): Promise<boolean> {
  const result = await db
    .prepare('UPDATE content_reports SET resolved_at = ?, resolution = ?, resolved_by = ? WHERE id = ? AND resolved_at IS NULL')
    .bind(a.now, a.resolution, a.by, a.id)
    .run();
  return result.meta.changes === 1;
}

function closeTargetReports(db: Db, type: ContentTarget, targetId: string, resolution: 'hidden' | 'removed', by: string, now: number): DbStatement {
  return db
    .prepare(
      `UPDATE content_reports SET resolved_at = ?, resolution = ?, resolved_by = ?
       WHERE target_type = ? AND target_id = ? AND resolved_at IS NULL`,
    )
    .bind(now, resolution, by, type, targetId);
}

type Action = 'hide' | 'restore' | 'remove';

/** hide: visible to hidden; restore: hidden to visible; remove: final, body cleared. Returns the status after. */
export async function moderateComment(db: Db, a: { id: number; action: Action; by: string; now: number }): Promise<string> {
  const row = await db.prepare('SELECT id, item_id, status FROM comments WHERE id = ?').bind(a.id).first<{ id: number; item_id: string; status: string }>();
  if (!row) throw new ApiError('not_found', 'That comment does not exist.');
  if (row.status === 'removed' && a.action !== 'remove') throw new ApiError('not_found', 'That comment was removed.');
  const ref = String(row.id);
  const statements: DbStatement[] = [];
  if (a.action === 'hide') {
    statements.push(
      db.prepare(`UPDATE comments SET status = 'hidden' WHERE id = ? AND status = 'visible'`).bind(a.id),
      closeTargetReports(db, 'comment', ref, 'hidden', a.by, a.now),
    );
  } else if (a.action === 'restore') {
    statements.push(db.prepare(`UPDATE comments SET status = 'visible' WHERE id = ? AND status = 'hidden'`).bind(a.id));
  } else {
    statements.push(
      db
        .prepare(
          `UPDATE comments SET status = 'removed', body = '', deleted_at = COALESCE(deleted_at, ?), deleted_by = 'admin' WHERE id = ?`,
        )
        .bind(a.now, a.id),
      closeTargetReports(db, 'comment', ref, 'removed', a.by, a.now),
    );
  }
  statements.push(recountComments(db, row.item_id));
  await db.batch(statements);
  const after = await db.prepare('SELECT status FROM comments WHERE id = ?').bind(a.id).first<{ status: string }>();
  return after?.status ?? row.status;
}

/**
 * As comments; remove also deletes the image and, when the author has no other visible make on
 * that item, takes the make point back once (make_removal), all in one batch.
 */
export async function moderateMake(db: Db, bucket: Bucket, a: { id: string; action: Action; by: string; now: number }): Promise<string> {
  const row = await db
    .prepare('SELECT id, item_id, author_uid, status, image_type FROM makes WHERE id = ?')
    .bind(a.id)
    .first<{ id: string; item_id: string; author_uid: string; status: string; image_type: string | null }>();
  if (!row) throw new ApiError('not_found', 'That make does not exist.');
  if (row.status === 'removed' && a.action !== 'remove') throw new ApiError('not_found', 'That make was removed.');
  const statements: DbStatement[] = [];
  if (a.action === 'hide') {
    statements.push(
      db.prepare(`UPDATE makes SET status = 'hidden' WHERE id = ? AND status = 'visible'`).bind(a.id),
      closeTargetReports(db, 'make', row.id, 'hidden', a.by, a.now),
      recountMakes(db, row.item_id),
    );
  } else if (a.action === 'restore') {
    statements.push(db.prepare(`UPDATE makes SET status = 'visible' WHERE id = ? AND status = 'hidden'`).bind(a.id), recountMakes(db, row.item_id));
  } else {
    statements.push(
      db.prepare(`UPDATE makes SET status = 'removed', deleted_at = COALESCE(deleted_at, ?) WHERE id = ?`).bind(a.now, a.id),
      closeTargetReports(db, 'make', row.id, 'removed', a.by, a.now),
      recountMakes(db, row.item_id),
      db
        .prepare(
          `INSERT OR IGNORE INTO points_ledger (uid, delta, reason, item_id, created_at)
           SELECT ?, -1, 'make_removal', ?, ?
           WHERE EXISTS (SELECT 1 FROM points_ledger WHERE uid = ? AND reason = 'make' AND item_id = ?)
             AND NOT EXISTS (SELECT 1 FROM makes WHERE author_uid = ? AND item_id = ? AND status = 'visible')`,
        )
        .bind(row.author_uid, row.item_id, a.now, row.author_uid, row.item_id, row.author_uid, row.item_id),
      db.prepare(RECOMPUTE_POINTS).bind(row.author_uid, row.author_uid),
    );
  }
  await db.batch(statements);
  if (a.action === 'remove' && (row.image_type === 'png' || row.image_type === 'jpeg' || row.image_type === 'webp')) {
    await bucket.delete(makeImageKey(row.id, row.image_type)).catch(() => undefined);
  }
  const after = await db.prepare('SELECT status FROM makes WHERE id = ?').bind(a.id).first<{ status: string }>();
  return after?.status ?? row.status;
}

/** hide: private and locked; restore: unlocked (it stays private until its owner switches it). */
export async function moderateCollection(db: Db, a: { id: number; action: 'hide' | 'restore'; by: string; now: number }): Promise<string> {
  const row = await db.prepare('SELECT id FROM collections WHERE id = ?').bind(a.id).first<{ id: number }>();
  if (!row) throw new ApiError('not_found', 'That collection does not exist.');
  if (a.action === 'hide') {
    await db.batch([
      db.prepare('UPDATE collections SET is_public = 0, locked_private = 1, updated_at = ? WHERE id = ?').bind(a.now, a.id),
      closeTargetReports(db, 'collection', String(a.id), 'hidden', a.by, a.now),
    ]);
  } else {
    await db.prepare('UPDATE collections SET locked_private = 0, updated_at = ? WHERE id = ?').bind(a.now, a.id).run();
  }
  const after = await db.prepare('SELECT is_public, locked_private FROM collections WHERE id = ?').bind(a.id).first<{ is_public: number; locked_private: number }>();
  return collectionStatus(after?.is_public ?? 0, after?.locked_private ?? 0);
}
