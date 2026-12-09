// Remixes (DESIGN-SOCIAL 2.6): the licence rule and the parent check called at publish
// (MOUNT.patch), the parent owner's notification, and the Remixes tab of an item.

import { ApiError } from '../http.ts';
import type { Db } from '../store.ts';
import { encodeTimeCursor } from './cursor.ts';
import { SOCIAL_ITEM_FROM, socialItemColumns, toSocialItem } from './items.ts';
import { notifyStatements } from './store-core.ts';
import type { ItemRow } from '../store.ts';
import type { SocialItem } from './types.ts';

/** Parent licence -> the licence a remix must use; null admits any licence (owner question Q3). */
export const REMIX_LICENCE_RULE: Readonly<Record<string, string | null>> = Object.freeze({
  'CC-BY-SA-4.0': 'CC-BY-SA-4.0',
  'CC-BY-NC-4.0': 'CC-BY-NC-4.0',
  'MetaHz-Community': 'MetaHz-Community',
  'CC-BY-4.0': null,
  'CC0-1.0': null,
});

/** The licence a remix of a design under `parentLicense` must use; null when any is admitted. */
export function requiredRemixLicence(parentLicense: string): string | null {
  return Object.prototype.hasOwnProperty.call(REMIX_LICENCE_RULE, parentLicense) ? REMIX_LICENCE_RULE[parentLicense] : null;
}

/** The parent must be published and its licence must admit the remix's licence. */
export async function checkRemixParent(db: Db, a: { parentId: string; license: string }): Promise<void> {
  const parent = await db
    .prepare('SELECT license, status FROM items WHERE id = ?')
    .bind(a.parentId)
    .first<{ license: string; status: string }>();
  if (!parent || parent.status !== 'published') throw new ApiError('invalid', 'The remixed MCItem does not exist.');
  const required = requiredRemixLicence(parent.license);
  if (required !== null && a.license !== required) {
    throw new ApiError('invalid', `A remix of a ${parent.license} design must use the ${required} licence.`);
  }
}

/** The parent owner's `remix` notification (none for a remix of one's own design). */
export async function recordRemixPublished(db: Db, a: { childId: string; parentId: string; uid: string; now: number }): Promise<void> {
  const parent = await db.prepare('SELECT owner_uid FROM items WHERE id = ?').bind(a.parentId).first<{ owner_uid: string }>();
  if (!parent) return;
  const statements = notifyStatements(db, {
    recipientUid: parent.owner_uid,
    kind: 'remix',
    actorUid: a.uid,
    itemId: a.parentId,
    ref: a.childId,
    now: a.now,
  });
  if (statements.length === 0) return;
  await db.batch(statements);
}

/** Published children of an item, newest first, cursor `<ms>.<id>`. */
export async function listRemixes(
  db: Db,
  a: { parentId: string; cursor: { ms: number; id: string } | null; limit: number },
): Promise<{ items: SocialItem[]; nextCursor: string | null }> {
  const binds: unknown[] = [a.parentId];
  let after = '';
  if (a.cursor) {
    after = ' AND (i.created_at, i.id) < (?, ?)';
    binds.push(a.cursor.ms, a.cursor.id);
  }
  const { results } = await db
    .prepare(
      `SELECT ${socialItemColumns()} ${SOCIAL_ITEM_FROM}
       WHERE i.remix_of = ? AND i.status = 'published'${after}
       ORDER BY i.created_at DESC, i.id DESC LIMIT ?`,
    )
    .bind(...binds, a.limit + 1)
    .all<ItemRow>();
  const rows = results.slice(0, a.limit);
  const last = rows[rows.length - 1];
  const nextCursor = results.length > a.limit && last ? encodeTimeCursor(Number(last.created_at), last.id) : null;
  return { items: rows.map(toSocialItem), nextCursor };
}
