// An account's notifications (DESIGN-SOCIAL 2.10): newest first by id, only entries whose item,
// comment, make or remix child is still visible; the unread count covers the same set.

import type { Db } from '../store.ts';
import { makerRefs } from './store-core.ts';
import type { MakerRef, NotificationKind } from './types.ts';

export type Notification = {
  id: number;
  kind: NotificationKind;
  created_at: string;
  read: boolean;
  actor: MakerRef | null;
  item: { id: string; title: string } | null;
  comment_id?: number;
  make_id?: string;
  remix?: { id: string; title: string };
};

/** Fixed SQL: the notification `n` is still visible. */
const VISIBLE = `(n.item_id IS NULL OR EXISTS (SELECT 1 FROM items vi WHERE vi.id = n.item_id AND vi.status = 'published'))
  AND (n.kind NOT IN ('comment', 'reply') OR EXISTS (SELECT 1 FROM comments vc WHERE vc.id = CAST(n.ref AS INTEGER) AND vc.status = 'visible'))
  AND (n.kind <> 'make' OR EXISTS (SELECT 1 FROM makes vm WHERE vm.id = n.ref AND vm.status = 'visible'))
  AND (n.kind <> 'remix' OR EXISTS (SELECT 1 FROM items vr WHERE vr.id = n.ref AND vr.status = 'published'))`;

type Row = {
  id: number;
  kind: NotificationKind;
  actor_uid: string;
  item_id: string | null;
  ref: string;
  created_at: number;
  read_at: number | null;
  item_title: string | null;
  remix_title: string | null;
};

export async function unreadCount(db: Db, uid: string): Promise<number> {
  const row = await db
    .prepare(`SELECT COUNT(*) AS n FROM notifications n WHERE n.recipient_uid = ? AND n.read_at IS NULL AND ${VISIBLE}`)
    .bind(uid)
    .first<{ n: number }>();
  return Number(row?.n ?? 0);
}

export async function listNotifications(
  db: Db,
  a: { uid: string; cursor: number | null; limit: number },
): Promise<{ notifications: Notification[]; unread: number; nextCursor: string | null }> {
  const binds: unknown[] = [a.uid];
  let before = '';
  if (a.cursor !== null) {
    before = ' AND n.id < ?';
    binds.push(a.cursor);
  }
  const { results } = await db
    .prepare(
      `SELECT n.id, n.kind, n.actor_uid, n.item_id, n.ref, n.created_at, n.read_at,
         (SELECT ti.title FROM items ti WHERE ti.id = n.item_id) AS item_title,
         CASE WHEN n.kind = 'remix' THEN (SELECT tr.title FROM items tr WHERE tr.id = n.ref) END AS remix_title
       FROM notifications n
       WHERE n.recipient_uid = ?${before} AND ${VISIBLE}
       ORDER BY n.id DESC LIMIT ?`,
    )
    .bind(...binds, a.limit + 1)
    .all<Row>();
  const rows = results.slice(0, a.limit);
  const actors = await makerRefs(
    db,
    rows.map((row) => row.actor_uid),
  );
  const notifications = rows.map((row): Notification => {
    const out: Notification = {
      id: Number(row.id),
      kind: row.kind,
      created_at: new Date(Number(row.created_at)).toISOString(),
      read: row.read_at !== null,
      actor: actors.get(row.actor_uid) ?? null,
      item: row.item_id !== null && row.item_title !== null ? { id: row.item_id, title: row.item_title } : null,
    };
    if (row.kind === 'comment' || row.kind === 'reply') out.comment_id = Number(row.ref);
    else if (row.kind === 'make') out.make_id = row.ref;
    else if (row.kind === 'remix' && row.remix_title !== null) out.remix = { id: row.ref, title: row.remix_title };
    return out;
  });
  const last = rows[rows.length - 1];
  const nextCursor = results.length > a.limit && last ? String(last.id) : null;
  return { notifications, unread: await unreadCount(db, a.uid), nextCursor };
}

/** Marks the caller's notifications with id <= upTo read; returns the unread count after. */
export async function markRead(db: Db, a: { uid: string; upTo: number; now: number }): Promise<number> {
  await db
    .prepare('UPDATE notifications SET read_at = ? WHERE recipient_uid = ? AND id <= ? AND read_at IS NULL')
    .bind(a.now, a.uid, a.upTo)
    .run();
  return unreadCount(db, a.uid);
}
