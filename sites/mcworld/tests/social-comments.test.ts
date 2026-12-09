// Package s3-discussion: comments with one reply level (DESIGN-SOCIAL 2.4, 3.1, 3.2, 3.3, 3.7).

import assert from 'node:assert/strict';
import { test } from 'node:test';
import { createSocialHarness } from './helpers/social-harness.ts';
import type { SocialHarness } from './helpers/social-harness.ts';

const HOUR = 3_600_000;
const STEP = 21_000;

/** Seeded accounts old enough to comment. */
function members(h: SocialHarness, ...uids: string[]): void {
  for (const uid of uids) {
    h.seedUser(uid);
    h.age(uid, 2 * HOUR);
  }
}

async function post(h: SocialHarness, as: string, itemId: string, body: unknown, step = STEP) {
  h.clock.now += step;
  return h.call('POST', `/api/v1/items/${itemId}/comments`, { as, body });
}

async function comment(h: SocialHarness, as: string, itemId: string, text: string, parentId?: number): Promise<number> {
  const r = await post(h, as, itemId, parentId === undefined ? { body: text } : { body: text, parent_id: parentId });
  assert.equal(r.status, 201, r.text);
  return r.json.comment.id as number;
}

function commentCount(h: SocialHarness, itemId: string): number {
  return h.count('SELECT comment_count FROM items WHERE id = ?', itemId);
}

test('a comment and a reply appear with their authors\' public ids, newest threads first, replies oldest first', async () => {
  const h = await createSocialHarness();
  const item = await h.seedItem('cm-owner');
  members(h, 'cm-owner', 'cm-a', 'cm-b');
  const first = await post(h, 'cm-a', item, { body: 'First thread' });
  assert.equal(first.status, 201, first.text);
  assert.equal(first.json.comment_count, 1);
  assert.deepEqual(first.json.comment.author, { id: h.publicId('cm-a'), display_name: 'Seed cm-a', level: 1 });
  assert.equal(first.json.comment.by_owner, false);
  assert.equal(first.json.comment.can_delete, true);
  const second = await comment(h, 'cm-owner', item, 'Second thread');
  const r1 = await comment(h, 'cm-b', item, 'reply one', first.json.comment.id);
  const r2 = await comment(h, 'cm-owner', item, 'reply two', first.json.comment.id);
  await comment(h, 'cm-a', item, 'reply three', first.json.comment.id);
  const r4 = await comment(h, 'cm-b', item, 'reply four', first.json.comment.id);

  const list = await h.call('GET', `/api/v1/items/${item}/comments`);
  assert.equal(list.status, 200, list.text);
  assert.equal(list.json.total, 6);
  assert.deepEqual(list.json.comments.map((c: { id: number }) => c.id), [second, first.json.comment.id]);
  const [top2, top1] = list.json.comments;
  assert.equal(top2.by_owner, true);
  assert.equal(top2.author.id, h.publicId('cm-owner'));
  assert.equal(top1.reply_count, 4);
  assert.deepEqual(top1.replies.map((c: { id: number }) => c.id), [r1, r2, r1 + 2]);
  assert.equal(top1.replies[0].author.id, h.publicId('cm-b'));
  assert.equal(top1.replies[1].by_owner, true);
  assert.equal('can_delete' in top1, false, 'can_delete only with a token');
  for (const uid of ['cm-owner', 'cm-a', 'cm-b']) assert.ok(!new RegExp(`"${uid}"`).test(list.text), `uid ${uid} leaked`);

  const replies = await h.call('GET', `/api/v1/comments/${first.json.comment.id}/replies?limit=2`);
  assert.equal(replies.status, 200, replies.text);
  assert.deepEqual(replies.json.replies.map((c: { id: number }) => c.id), [r1, r2]);
  const more = await h.call('GET', `/api/v1/comments/${first.json.comment.id}/replies?cursor=${replies.json.next_cursor}`);
  assert.deepEqual(more.json.replies.map((c: { id: number }) => c.id), [r1 + 2, r4]);
  assert.equal(more.json.next_cursor, null);
  // Paging the threads.
  const page1 = await h.call('GET', `/api/v1/items/${item}/comments?limit=1`);
  assert.deepEqual(page1.json.comments.map((c: { id: number }) => c.id), [second]);
  const page2 = await h.call('GET', `/api/v1/items/${item}/comments?limit=1&cursor=${page1.json.next_cursor}`);
  assert.deepEqual(page2.json.comments.map((c: { id: number }) => c.id), [first.json.comment.id]);
  // can_delete for a signed-in viewer.
  const asB = await h.call('GET', `/api/v1/items/${item}/comments`, { as: 'cm-b' });
  assert.equal(asB.json.comments[1].can_delete, false);
  assert.equal(asB.json.comments[1].replies[0].can_delete, true);
  const asOwner = await h.call('GET', `/api/v1/items/${item}/comments`, { as: 'cm-owner' });
  assert.equal(asOwner.json.comments[1].can_delete, true);
});

test('a reply to a reply and a reply to a deleted comment are refused', async () => {
  const h = await createSocialHarness();
  const item = await h.seedItem('rr-owner');
  const other = await h.seedItem('rr-owner');
  members(h, 'rr-owner', 'rr-a');
  const top = await comment(h, 'rr-a', item, 'top');
  const reply = await comment(h, 'rr-owner', item, 'reply', top);
  const deep = await post(h, 'rr-a', item, { body: 'deeper', parent_id: reply });
  assert.equal(deep.status, 400);
  assert.equal(deep.json.error.message, 'Reply to the first comment of a thread.');
  const missing = await post(h, 'rr-a', item, { body: 'x', parent_id: 999999 });
  assert.deepEqual([missing.status, missing.json.error.message], [404, 'That comment does not exist.']);
  const elsewhere = await post(h, 'rr-a', other, { body: 'x', parent_id: top });
  assert.equal(elsewhere.status, 404, 'a parent of another item');
  const bad = await post(h, 'rr-a', item, { body: 'x', parent_id: 'abc' });
  assert.equal(bad.status, 400);
  const gone = await comment(h, 'rr-a', item, 'soon deleted');
  assert.equal((await h.call('DELETE', `/api/v1/comments/${gone}`, { as: 'rr-a' })).status, 200);
  const toDeleted = await post(h, 'rr-owner', item, { body: 'late reply', parent_id: gone });
  assert.deepEqual([toDeleted.status, toDeleted.json.error.message], [404, 'That comment does not exist.']);
  // A full thread (200 replies) refuses the next one.
  const raw = h.db.raw;
  for (let i = 0; i < 199; i += 1) {
    raw.prepare(`INSERT INTO comments (item_id, author_uid, parent_id, body, created_at) VALUES (?, 'rr-owner', ?, 'filler', 1)`).run(item, top);
  }
  const full = await post(h, 'rr-a', item, { body: 'one more', parent_id: top });
  assert.deepEqual([full.status, full.json.error.message], [400, 'This thread has the most replies allowed (200).']);
});

test('comment text rules: length, control characters, more than 3 links', async () => {
  const h = await createSocialHarness();
  const item = await h.seedItem('tx-owner');
  members(h, 'tx-a');
  assert.equal((await post(h, 'tx-a', item, { body: '' })).status, 400);
  assert.equal((await post(h, 'tx-a', item, { body: '   ' })).status, 400);
  assert.equal((await post(h, 'tx-a', item, { body: 'x'.repeat(2001) })).status, 400);
  assert.equal((await post(h, 'tx-a', item, { body: 42 })).status, 400);
  assert.equal((await post(h, 'tx-a', item, { body: 'bell \u0007 here' })).status, 400);
  assert.equal((await post(h, 'tx-a', item, { body: 'bidi ‮ text' })).status, 400);
  const links = await post(h, 'tx-a', item, { body: 'https://a.example http://b.example https://c.example https://d.example' });
  assert.deepEqual([links.status, links.json.error.message], [400, 'A comment may contain at most 3 links.']);
  const ok = await post(h, 'tx-a', item, { body: `line one\n\ttabbed https://a.example https://b.example https://c.example ${'y'.repeat(1900)}` });
  assert.equal(ok.status, 201, ok.text);
  assert.ok(ok.json.comment.body.startsWith('line one\n\ttabbed'));
  const max = await post(h, 'tx-a', item, { body: 'z'.repeat(2000) });
  assert.equal(max.status, 201, max.text);
  assert.equal(commentCount(h, item), 2);
});

test('the author\'s delete clears the body and keeps a placeholder only while replies remain', async () => {
  const h = await createSocialHarness();
  const item = await h.seedItem('dl-owner');
  members(h, 'dl-owner', 'dl-a', 'dl-b');
  const withReply = await comment(h, 'dl-a', item, 'has a reply');
  const reply = await comment(h, 'dl-b', item, 'the reply', withReply);
  const alone = await comment(h, 'dl-a', item, 'alone');
  const del1 = await h.call('DELETE', `/api/v1/comments/${withReply}`, { as: 'dl-a' });
  assert.deepEqual([del1.status, del1.json], [200, { ok: true, comment_count: 2 }]);
  const del2 = await h.call('DELETE', `/api/v1/comments/${alone}`, { as: 'dl-a' });
  assert.deepEqual(del2.json, { ok: true, comment_count: 1 });
  // Repeating answers the same state.
  const again = await h.call('DELETE', `/api/v1/comments/${alone}`, { as: 'dl-a' });
  assert.deepEqual([again.status, again.json], [200, { ok: true, comment_count: 1 }]);
  const row = h.db.raw.prepare('SELECT body, status, deleted_by FROM comments WHERE id = ?').get(withReply) as Record<string, unknown>;
  assert.deepEqual({ ...row }, { body: '', status: 'deleted', deleted_by: 'author' });
  const list = await h.call('GET', `/api/v1/items/${item}/comments`);
  assert.equal(list.json.comments.length, 1);
  const placeholder = list.json.comments[0];
  assert.deepEqual(
    { id: placeholder.id, body: placeholder.body, author: placeholder.author, status: placeholder.status, reply_count: placeholder.reply_count },
    { id: withReply, body: '', author: null, status: 'deleted', reply_count: 1 },
  );
  assert.equal(placeholder.replies[0].id, reply);
  // When the last reply goes, the placeholder goes too.
  assert.equal((await h.call('DELETE', `/api/v1/comments/${reply}`, { as: 'dl-b' })).status, 200);
  const empty = await h.call('GET', `/api/v1/items/${item}/comments`);
  assert.deepEqual([empty.json.comments, empty.json.total], [[], 0]);
});

test('the design owner and an administrator may delete a comment; others get 403', async () => {
  const h = await createSocialHarness();
  const item = await h.seedItem('do-owner');
  members(h, 'do-owner', 'do-a', 'do-b', 'admin-1');
  const c1 = await comment(h, 'do-a', item, 'kept for review');
  const c2 = await comment(h, 'do-a', item, 'admin deletes');
  const other = await h.call('DELETE', `/api/v1/comments/${c1}`, { as: 'do-b' });
  assert.deepEqual([other.status, other.json.error.message], [403, 'Only the author or the design\'s owner can delete this comment.']);
  const anonymous = await h.call('DELETE', `/api/v1/comments/${c1}`);
  assert.equal(anonymous.status, 401);
  const unverified = await h.call('DELETE', `/api/v1/comments/${c1}`, { token: await h.tokenFor('do-b', { email_verified: false }) });
  assert.equal(unverified.status, 403);
  const owner = await h.call('DELETE', `/api/v1/comments/${c1}`, { as: 'do-owner' });
  assert.deepEqual([owner.status, owner.json.comment_count], [200, 1]);
  const kept = h.db.raw.prepare('SELECT body, status, deleted_by FROM comments WHERE id = ?').get(c1) as Record<string, unknown>;
  assert.deepEqual({ ...kept }, { body: 'kept for review', status: 'deleted', deleted_by: 'item_owner' });
  const admin = await h.call('DELETE', `/api/v1/comments/${c2}`, { as: 'admin-1' });
  assert.deepEqual([admin.status, admin.json.comment_count], [200, 0]);
  assert.equal((await h.call('DELETE', '/api/v1/comments/999999', { as: 'do-a' })).status, 404);
  assert.equal((await h.call('DELETE', '/api/v1/comments/abc', { as: 'do-a' })).status, 404);
});

test('comment_count counts visible comments and replies only', async () => {
  const h = await createSocialHarness();
  const item = await h.seedItem('cc-owner');
  members(h, 'cc-owner', 'cc-a', 'admin-1');
  const top = await comment(h, 'cc-a', item, 'top');
  const reply = await comment(h, 'cc-owner', item, 'reply', top);
  await comment(h, 'cc-a', item, 'another');
  assert.equal(commentCount(h, item), 3);
  assert.equal((await h.call('DELETE', `/api/v1/comments/${reply}`, { as: 'cc-owner' })).json.comment_count, 2);
  const hidden = await h.call('POST', `/api/v1/admin/comments/${top}/hide`, { as: 'admin-1' });
  assert.deepEqual(hidden.json, { ok: true, status: 'hidden' });
  assert.equal(commentCount(h, item), 1);
  const listed = await h.call('GET', `/api/v1/items/${item}/comments`);
  assert.equal(listed.json.total, 1);
  assert.equal(listed.json.comments.length, 1, 'a hidden comment without visible replies is left out');
  assert.equal((await h.call('POST', `/api/v1/admin/comments/${top}/restore`, { as: 'admin-1' })).json.status, 'visible');
  assert.equal(commentCount(h, item), 2);
  // The item's own counter matches a recount from the table.
  assert.equal(commentCount(h, item), h.count(`SELECT COUNT(*) FROM comments WHERE item_id = ? AND status = 'visible'`, item));
});

test('new accounts wait an hour at level 1; level 2 does not wait', async () => {
  const h = await createSocialHarness();
  const item = await h.seedItem('nw-owner');
  const fresh = await post(h, 'nw-new', item, { body: 'hello' });
  assert.deepEqual([fresh.status, fresh.json.error.message], [403, 'New accounts can comment an hour after joining.']);
  h.clock.now += HOUR;
  const later = await post(h, 'nw-new', item, { body: 'hello again' });
  assert.equal(later.status, 201, later.text);
  h.seedUser('nw-level2', 10);
  const level2 = await post(h, 'nw-level2', item, { body: 'no wait' });
  assert.equal(level2.status, 201, level2.text);
  // Signed out 401; not eligible (unverified email) 403 with the participation sentence.
  assert.equal((await h.call('POST', `/api/v1/items/${item}/comments`, { body: { body: 'x' } })).status, 401);
  const unverified = await h.call('POST', `/api/v1/items/${item}/comments`, {
    token: await h.tokenFor('nw-level2', { email_verified: false }),
    body: { body: 'x' },
  });
  assert.deepEqual([unverified.status, unverified.json.error.message], [403, 'Verify your email address or sign in with Google to take part.']);
});

test('the daily comment limit and the burst limit answer 429', async () => {
  const h = await createSocialHarness();
  const item = await h.seedItem('qt-owner');
  members(h, 'qt-a', 'qt-b');
  // Burst: 3 in a minute.
  for (let i = 0; i < 3; i += 1) assert.equal((await post(h, 'qt-b', item, { body: `burst ${i}` }, 1000)).status, 201);
  const burst = await post(h, 'qt-b', item, { body: 'burst 3' }, 1000);
  assert.equal(burst.status, 429);
  assert.equal(burst.json.error.message, 'Too many in a minute; wait a moment and try again.');
  assert.deepEqual([burst.json.error.limit, burst.json.error.used], [3, 3]);
  // Daily: 10 at level 1.
  for (let i = 0; i < 10; i += 1) assert.equal((await post(h, 'qt-a', item, { body: `day ${i}` })).status, 201);
  const day = await post(h, 'qt-a', item, { body: 'day 10' });
  assert.equal(day.status, 429);
  assert.equal(day.json.error.code, 'quota_exceeded');
  assert.equal(day.json.error.message, 'You have used all 10 comments for today; the limit resets at 00:00 UTC.');
  assert.deepEqual([day.json.error.limit, day.json.error.used], [10, 10]);
  // Deleting does not refund.
  const own = h.count(`SELECT MAX(id) FROM comments WHERE author_uid = 'qt-a'`);
  assert.equal((await h.call('DELETE', `/api/v1/comments/${own}`, { as: 'qt-a' })).status, 200);
  assert.equal((await post(h, 'qt-a', item, { body: 'after delete' })).status, 429);
  assert.equal(h.count(`SELECT COUNT(*) FROM comments WHERE author_uid = 'qt-a'`), 10);
});

test('a comment notifies the design owner and a reply notifies the parent author, never oneself', async () => {
  const h = await createSocialHarness();
  const item = await h.seedItem('nt-owner');
  members(h, 'nt-owner', 'nt-a', 'nt-b');
  const notes = () =>
    (h.db.raw.prepare('SELECT recipient_uid, kind, actor_uid, ref FROM notifications ORDER BY id').all() as Array<Record<string, unknown>>).map((r) => ({ ...r }));
  const top = await comment(h, 'nt-a', item, 'top');
  assert.deepEqual(notes(), [{ recipient_uid: 'nt-owner', kind: 'comment', actor_uid: 'nt-a', ref: String(top) }]);
  const reply = await comment(h, 'nt-b', item, 'reply', top);
  assert.deepEqual(notes().slice(1), [
    { recipient_uid: 'nt-a', kind: 'reply', actor_uid: 'nt-b', ref: String(reply) },
    { recipient_uid: 'nt-owner', kind: 'comment', actor_uid: 'nt-b', ref: String(reply) },
  ]);
  const before = notes().length;
  await comment(h, 'nt-owner', item, 'own design');
  await comment(h, 'nt-a', item, 'own thread', top);
  // The owner's own comment notifies nobody; nt-a replying in their own thread notifies only the owner.
  assert.deepEqual(notes().slice(before).map((n) => [n.recipient_uid, n.kind]), [['nt-owner', 'comment']]);
  const ownerThread = await comment(h, 'nt-owner', item, 'owner thread');
  const before2 = notes().length;
  await comment(h, 'nt-a', item, 'reply to owner', ownerThread);
  assert.deepEqual(notes().slice(before2).map((n) => [n.recipient_uid, n.kind]), [['nt-owner', 'reply']]);
});

test('comments of a hidden or removed design answer 404', async () => {
  const h = await createSocialHarness();
  const hidden = await h.seedItem('hd-owner', { status: 'hidden' });
  const removed = await h.seedItem('hd-owner', { status: 'removed' });
  members(h, 'hd-a');
  for (const id of [hidden, removed, 'nonexistent']) {
    const list = await h.call('GET', `/api/v1/items/${id}/comments`);
    assert.deepEqual([list.status, list.json.error.message], [404, 'That MCItem does not exist.']);
    const add = await post(h, 'hd-a', id, { body: 'hi' });
    assert.equal(add.status, 404);
  }
  // A comment on a design that is hidden afterwards is no longer listed or reported.
  const item = await h.seedItem('hd-owner');
  const c = await comment(h, 'hd-a', item, 'before hiding');
  h.db.raw.prepare(`UPDATE items SET status = 'hidden' WHERE id = ?`).run(item);
  assert.equal((await h.call('GET', `/api/v1/items/${item}/comments`)).status, 404);
  assert.equal((await h.call('GET', `/api/v1/comments/${c}/replies`)).status, 404);
  assert.equal((await h.call('POST', `/api/v1/comments/${c}/report`, { as: 'hd-a', body: { reason: 'spam' } })).status, 404);
  assert.equal(h.count('SELECT COUNT(*) FROM comments'), 1);
});
