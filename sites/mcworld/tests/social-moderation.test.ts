// Package s3-discussion: content reports and their administrator review (DESIGN-SOCIAL 2.11, 3.5, 3.7, 4).

import assert from 'node:assert/strict';
import { test } from 'node:test';
import { createSocialHarness } from './helpers/social-harness.ts';
import type { SocialHarness } from './helpers/social-harness.ts';

const HOUR = 3_600_000;
const STEP = 61_000;

function cat(...parts: Uint8Array[]): Uint8Array {
  const out = new Uint8Array(parts.reduce((n, p) => n + p.length, 0));
  let at = 0;
  for (const p of parts) {
    out.set(p, at);
    at += p.length;
  }
  return out;
}

function be32(n: number): Uint8Array {
  return new Uint8Array([(n >>> 24) & 255, (n >>> 16) & 255, (n >>> 8) & 255, n & 255]);
}

function chunk(type: string, data: Uint8Array): Uint8Array {
  return cat(be32(data.length), new TextEncoder().encode(type), data, new Uint8Array(4));
}

const PNG = cat(
  new Uint8Array([0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a]),
  chunk('IHDR', cat(be32(32), be32(32), new Uint8Array([8, 2, 0, 0, 0]))),
  chunk('IDAT', new Uint8Array([1])),
  chunk('IEND', new Uint8Array(0)),
);

function members(h: SocialHarness, ...uids: string[]): void {
  for (const uid of uids) {
    h.seedUser(uid);
    h.age(uid, 2 * HOUR);
  }
}

async function addComment(h: SocialHarness, as: string, itemId: string, text: string): Promise<number> {
  h.clock.now += STEP;
  const r = await h.call('POST', `/api/v1/items/${itemId}/comments`, { as, body: { body: text } });
  assert.equal(r.status, 201, r.text);
  return r.json.comment.id as number;
}

async function addMake(h: SocialHarness, as: string, itemId: string, image = false): Promise<string> {
  h.clock.now += STEP;
  const body: Record<string, unknown> = { method: 'fabrication', note: 'Printed it.' };
  if (image) body.image_base64 = Buffer.from(PNG).toString('base64');
  const r = await h.call('POST', `/api/v1/items/${itemId}/makes`, { as, body });
  assert.equal(r.status, 201, r.text);
  return r.json.make.id as string;
}

function seedCollection(h: SocialHarness, owner: string, isPublic: boolean, name = 'Best patches'): number {
  h.seedUser(owner);
  const row = h.db.raw
    .prepare(
      `INSERT INTO collections (owner_uid, name, description, is_public, created_at, updated_at) VALUES (?, ?, 'My picks', ?, ?, ?) RETURNING id`,
    )
    .get(owner, name, isPublic ? 1 : 0, h.clock.now, h.clock.now) as { id: number };
  return Number(row.id);
}

function report(h: SocialHarness, as: string, path: string, reason = 'Spam') {
  h.clock.now += 1000;
  return h.call('POST', path, { as, body: { reason } });
}

test('comments, makes and public collections can be reported once per account; refiling reopens a closed report', async () => {
  const h = await createSocialHarness();
  const item = await h.seedItem('rp-owner');
  members(h, 'rp-owner', 'rp-a', 'rp-b', 'admin-1');
  const comment = await addComment(h, 'rp-a', item, 'buy cheap things');
  const make = await addMake(h, 'rp-a', item);
  const shared = seedCollection(h, 'rp-a', true);
  const hidden = seedCollection(h, 'rp-a', false);
  for (const path of [`/api/v1/comments/${comment}/report`, `/api/v1/makes/${make}/report`, `/api/v1/collections/${shared}/report`]) {
    const first = await report(h, 'rp-b', path);
    assert.deepEqual([first.status, first.json], [200, { ok: true }], `${path}: ${first.text}`);
    const again = await report(h, 'rp-b', path, 'Changed my mind');
    assert.deepEqual([again.status, again.json], [200, { ok: true }]);
  }
  assert.equal(h.count('SELECT COUNT(*) FROM content_reports'), 3);
  assert.equal(h.count(`SELECT COUNT(*) FROM content_reports WHERE reason = 'Spam'`), 3, 'refiling an open report changes nothing');
  // A private collection and unknown targets answer 404.
  const priv = await report(h, 'rp-b', `/api/v1/collections/${hidden}/report`);
  assert.deepEqual([priv.status, priv.json.error.message], [404, 'That collection does not exist.']);
  assert.equal((await report(h, 'rp-b', '/api/v1/comments/999999/report')).status, 404);
  assert.equal((await report(h, 'rp-b', '/api/v1/makes/0000000000/report')).status, 404);
  // Reporting needs participation and a reason.
  assert.equal((await h.call('POST', `/api/v1/comments/${comment}/report`, { body: { reason: 'x' } })).status, 401);
  const unverified = await h.call('POST', `/api/v1/comments/${comment}/report`, {
    token: await h.tokenFor('rp-b', { email_verified: false }),
    body: { reason: 'x' },
  });
  assert.equal(unverified.status, 403);
  assert.equal((await report(h, 'rp-b', `/api/v1/comments/${comment}/report`, '')).status, 400);
  // Close one, refile: reopened.
  const id = h.count(`SELECT id FROM content_reports WHERE target_type = 'comment'`);
  assert.equal((await h.call('POST', `/api/v1/admin/content-reports/${id}/dismiss`, { as: 'admin-1' })).status, 200);
  assert.equal(h.count('SELECT COUNT(*) FROM content_reports WHERE resolved_at IS NULL'), 2);
  const reopened = await report(h, 'rp-b', `/api/v1/comments/${comment}/report`, 'Still spam');
  assert.equal(reopened.status, 200);
  const row = h.db.raw.prepare('SELECT reason, resolved_at, resolution FROM content_reports WHERE id = ?').get(id) as Record<string, unknown>;
  assert.deepEqual({ ...row }, { reason: 'Still spam', resolved_at: null, resolution: null });
  assert.equal(h.count('SELECT COUNT(*) FROM content_reports'), 3);
});

test('content reports use current target and parent visibility at the time of the write', async (t) => {
  const h = await createSocialHarness();
  const item = await h.seedItem('item-owner');
  members(h, 'contributor', 'reporter');
  const comment = await addComment(h, 'contributor', item, 'Test comment');
  const make = await addMake(h, 'contributor', item);
  const collection = seedCollection(h, 'contributor', true);
  const prepare = h.db.prepare.bind(h.db);
  const targets = [
    { path: `/api/v1/comments/${comment}/report`, sql: "UPDATE comments SET status = 'hidden' WHERE id = ?", id: comment },
    { path: `/api/v1/makes/${make}/report`, sql: "UPDATE items SET status = 'hidden' WHERE id = ?", id: item },
    { path: `/api/v1/collections/${collection}/report`, sql: 'UPDATE collections SET is_public = 0 WHERE id = ?', id: collection },
  ];
  for (const target of targets) {
    const mock = t.mock.method(h.db, 'prepare', (sql: string) => {
      if (sql.startsWith('INSERT INTO content_reports')) h.db.raw.prepare(target.sql).run(target.id);
      return prepare(sql);
    });
    const response = await report(h, 'reporter', target.path);
    mock.mock.restore();
    assert.equal(response.status, 404, response.text);
  }
  assert.equal(h.count('SELECT COUNT(*) FROM content_reports'), 0);
});

test('the content report queue is for administrators only and lists open reports newest first without any uid', async () => {
  const h = await createSocialHarness();
  const item = await h.seedItem('q-owner', { title: 'Horn' });
  members(h, 'q-owner', 'q-a', 'q-b', 'admin-1');
  const comment = await addComment(h, 'q-a', item, 'rude words');
  const make = await addMake(h, 'q-a', item, true);
  const coll = seedCollection(h, 'q-a', true, 'Junk list');
  await report(h, 'q-b', `/api/v1/comments/${comment}/report`, 'Rude');
  await report(h, 'q-b', `/api/v1/makes/${make}/report`, 'Fake result');
  await report(h, 'q-owner', `/api/v1/collections/${coll}/report`, 'Spam list');
  // An item report counts in the reporter's history too.
  assert.equal((await report(h, 'q-b', `/api/v1/items/${item}/report`, 'old')).status, 200);
  assert.equal((await h.call('GET', '/api/v1/admin/content-reports')).status, 401);
  const forbidden = await h.call('GET', '/api/v1/admin/content-reports', { as: 'q-b' });
  assert.deepEqual([forbidden.status, forbidden.json.error.message], [403, 'Only an administrator can do this.']);
  const q = await h.call('GET', '/api/v1/admin/content-reports', { as: 'admin-1' });
  assert.equal(q.status, 200, q.text);
  assert.deepEqual(q.json.reports.map((r: { target: { type: string } }) => r.target.type), ['collection', 'make', 'comment']);
  const [c, m, k] = q.json.reports;
  assert.deepEqual(c.target, {
    type: 'collection',
    id: String(coll),
    status: 'public',
    text: 'Junk list\n\nMy picks',
    image_url: null,
    author: { display_name: 'Seed q-a' },
    open_reports: 1,
    item: null,
  });
  assert.equal(m.target.image_url, `/api/v1/makes/${make}/image`);
  assert.equal(m.target.text, 'Printed it.');
  assert.deepEqual(m.target.item, { id: item, title: 'Horn', status: 'published' });
  assert.equal(k.target.text, 'rude words');
  assert.equal(k.target.status, 'visible');
  assert.deepEqual(
    { name: k.reporter.display_name, filed: k.reporter.reports_filed, dismissed: k.reporter.reports_dismissed, level: k.reporter.level },
    { name: 'Seed q-b', filed: 3, dismissed: 0, level: 1 },
  );
  for (const uid of ['q-owner', 'q-a', 'q-b', 'admin-1']) assert.ok(!q.text.includes(`"${uid}"`), `uid ${uid} leaked`);
  const page = await h.call('GET', '/api/v1/admin/content-reports?limit=2', { as: 'admin-1' });
  assert.equal(page.json.reports.length, 2);
  const rest = await h.call('GET', `/api/v1/admin/content-reports?limit=2&cursor=${page.json.next_cursor}`, { as: 'admin-1' });
  assert.deepEqual([rest.json.reports.length, rest.json.next_cursor], [1, null]);
  assert.equal((await h.call('GET', '/api/v1/admin/content-reports?limit=0', { as: 'admin-1' })).json.error.message, 'Use a limit from 1 to 100.');
  assert.equal((await h.call('GET', '/api/v1/admin/content-reports?cursor=x', { as: 'admin-1' })).status, 400);
});

test('hide and restore change a comment\'s visibility and counts and close its reports as hidden', async () => {
  const h = await createSocialHarness();
  const item = await h.seedItem('hc-owner');
  members(h, 'hc-a', 'hc-b', 'admin-1');
  const comment = await addComment(h, 'hc-a', item, 'off topic');
  await addComment(h, 'hc-b', item, 'fine');
  await report(h, 'hc-b', `/api/v1/comments/${comment}/report`);
  assert.equal((await h.call('POST', `/api/v1/admin/comments/${comment}/hide`, { as: 'hc-b' })).status, 403);
  assert.equal((await h.call('POST', `/api/v1/admin/comments/${comment}/hide`)).status, 401);
  const hide = await h.call('POST', `/api/v1/admin/comments/${comment}/hide`, { as: 'admin-1' });
  assert.deepEqual([hide.status, hide.json], [200, { ok: true, status: 'hidden' }]);
  assert.equal(h.count('SELECT comment_count FROM items WHERE id = ?', item), 1);
  assert.equal(h.count(`SELECT COUNT(*) FROM content_reports WHERE resolution = 'hidden' AND resolved_by = 'admin-1'`), 1);
  const listed = await h.call('GET', `/api/v1/items/${item}/comments`);
  assert.deepEqual(listed.json.comments.map((x: { body: string }) => x.body), ['fine']);
  // Hiding again is the same state.
  assert.deepEqual((await h.call('POST', `/api/v1/admin/comments/${comment}/hide`, { as: 'admin-1' })).json, { ok: true, status: 'hidden' });
  const restore = await h.call('POST', `/api/v1/admin/comments/${comment}/restore`, { as: 'admin-1' });
  assert.deepEqual(restore.json, { ok: true, status: 'visible' });
  assert.equal(h.count('SELECT comment_count FROM items WHERE id = ?', item), 2);
  // Remove is final and clears the body.
  const remove = await h.call('POST', `/api/v1/admin/comments/${comment}/remove`, { as: 'admin-1' });
  assert.deepEqual(remove.json, { ok: true, status: 'removed' });
  assert.equal(h.count(`SELECT COUNT(*) FROM comments WHERE id = ? AND body = '' AND deleted_by = 'admin'`, comment), 1);
  assert.equal((await h.call('POST', `/api/v1/admin/comments/${comment}/restore`, { as: 'admin-1' })).status, 404);
  assert.equal((await h.call('POST', '/api/v1/admin/comments/999999/hide', { as: 'admin-1' })).status, 404);
});

test('removing a make deletes its image, takes the make point back once and closes its reports', async () => {
  const h = await createSocialHarness();
  const item = await h.seedItem('rm-owner');
  h.seedUser('rm-a', 10); // level 2: more than two makes a day
  members(h, 'rm-a', 'rm-b', 'admin-1');
  const base = h.points('rm-a');
  const first = await addMake(h, 'rm-a', item, true);
  const second = await addMake(h, 'rm-a', item, true);
  assert.equal(h.points('rm-a'), base + 1);
  await report(h, 'rm-b', `/api/v1/makes/${first}/report`);
  assert.equal((await h.call('POST', `/api/v1/admin/makes/${first}/remove`, { as: 'rm-b' })).status, 403);
  const r1 = await h.call('POST', `/api/v1/admin/makes/${first}/remove`, { as: 'admin-1' });
  assert.deepEqual([r1.status, r1.json], [200, { ok: true, status: 'removed' }]);
  assert.ok(!h.r2.objects.has(`makes/${first}/image.png`));
  assert.ok(h.r2.objects.has(`makes/${second}/image.png`));
  assert.equal(h.points('rm-a'), base + 1, 'another visible make on the item keeps the point');
  assert.equal(h.count(`SELECT COUNT(*) FROM content_reports WHERE resolution = 'removed'`), 1);
  assert.equal(h.count('SELECT make_count FROM items WHERE id = ?', item), 1);
  const r2 = await h.call('POST', `/api/v1/admin/makes/${second}/remove`, { as: 'admin-1' });
  assert.equal(r2.json.status, 'removed');
  assert.equal(h.points('rm-a'), base, 'the last make removed takes the point back');
  // Once: repeating, and a later make on the item, never move it again.
  await h.call('POST', `/api/v1/admin/makes/${second}/remove`, { as: 'admin-1' });
  const third = await addMake(h, 'rm-a', item);
  await h.call('POST', `/api/v1/admin/makes/${third}/remove`, { as: 'admin-1' });
  assert.equal(h.points('rm-a'), base);
  assert.equal(h.count(`SELECT COUNT(*) FROM points_ledger WHERE uid = 'rm-a' AND reason = 'make_removal'`), 1);
  assert.equal((await h.call('POST', `/api/v1/admin/makes/${second}/restore`, { as: 'admin-1' })).status, 404);
  // Hide and restore keep the point and the image.
  const fourth = await addMake(h, 'rm-b', item, true);
  assert.equal((await h.call('POST', `/api/v1/admin/makes/${fourth}/hide`, { as: 'admin-1' })).json.status, 'hidden');
  assert.equal(h.count('SELECT make_count FROM items WHERE id = ?', item), 0);
  assert.equal((await h.call('GET', `/api/v1/makes/${fourth}/image`)).status, 404);
  assert.equal((await h.call('POST', `/api/v1/admin/makes/${fourth}/restore`, { as: 'admin-1' })).json.status, 'visible');
  assert.equal(h.count('SELECT make_count FROM items WHERE id = ?', item), 1);
  assert.equal(h.points('rm-b'), 1);
  assert.equal((await h.call('GET', `/api/v1/makes/${fourth}/image`)).status, 200);
});

test('hiding a collection makes it private and locks it; restore unlocks it', async () => {
  const h = await createSocialHarness();
  members(h, 'hk-b', 'admin-1');
  const coll = seedCollection(h, 'hk-a', true);
  await report(h, 'hk-b', `/api/v1/collections/${coll}/report`);
  assert.equal((await h.call('POST', `/api/v1/admin/collections/${coll}/hide`, { as: 'hk-b' })).status, 403);
  const hide = await h.call('POST', `/api/v1/admin/collections/${coll}/hide`, { as: 'admin-1' });
  assert.deepEqual([hide.status, hide.json], [200, { ok: true, status: 'hidden' }]);
  const row = () => ({ ...(h.db.raw.prepare('SELECT is_public, locked_private FROM collections WHERE id = ?').get(coll) as Record<string, unknown>) });
  assert.deepEqual(row(), { is_public: 0, locked_private: 1 });
  assert.equal(h.count(`SELECT COUNT(*) FROM content_reports WHERE resolution = 'hidden'`), 1);
  assert.equal((await report(h, 'hk-b', `/api/v1/collections/${coll}/report`)).status, 404, 'no longer public');
  const restore = await h.call('POST', `/api/v1/admin/collections/${coll}/restore`, { as: 'admin-1' });
  assert.deepEqual(restore.json, { ok: true, status: 'private' });
  assert.deepEqual(row(), { is_public: 0, locked_private: 0 });
  assert.equal((await h.call('POST', '/api/v1/admin/collections/999999/hide', { as: 'admin-1' })).status, 404);
  assert.equal((await h.call('POST', '/api/v1/admin/collections/abc/hide', { as: 'admin-1' })).status, 404);
});

test('resolve and dismiss close one report; a closed or unknown id answers 404', async () => {
  const h = await createSocialHarness();
  const item = await h.seedItem('rd-owner');
  members(h, 'rd-a', 'rd-b', 'rd-c', 'admin-1');
  const comment = await addComment(h, 'rd-a', item, 'hm');
  await report(h, 'rd-b', `/api/v1/comments/${comment}/report`);
  await report(h, 'rd-c', `/api/v1/comments/${comment}/report`);
  const [r1, r2] = (h.db.raw.prepare('SELECT id FROM content_reports ORDER BY id').all() as Array<{ id: number }>).map((r) => r.id);
  assert.equal((await h.call('POST', `/api/v1/admin/content-reports/${r1}/resolve`)).status, 401);
  assert.equal((await h.call('POST', `/api/v1/admin/content-reports/${r1}/resolve`, { as: 'rd-b' })).status, 403);
  const res = await h.call('POST', `/api/v1/admin/content-reports/${r1}/resolve`, { as: 'admin-1' });
  assert.deepEqual([res.status, res.json], [200, { ok: true, resolution: 'resolved' }]);
  const dis = await h.call('POST', `/api/v1/admin/content-reports/${r2}/dismiss`, { as: 'admin-1' });
  assert.deepEqual(dis.json, { ok: true, resolution: 'dismissed' });
  const again = await h.call('POST', `/api/v1/admin/content-reports/${r1}/dismiss`, { as: 'admin-1' });
  assert.deepEqual([again.status, again.json.error.message], [404, 'That report is not open.']);
  assert.equal((await h.call('POST', '/api/v1/admin/content-reports/999999/resolve', { as: 'admin-1' })).status, 404);
  assert.equal((await h.call('POST', '/api/v1/admin/content-reports/x/resolve', { as: 'admin-1' })).status, 404);
  assert.equal(h.count(`SELECT COUNT(*) FROM comments WHERE id = ? AND status = 'visible'`, comment), 1, 'closing a report leaves the comment');
  const queue = await h.call('GET', '/api/v1/admin/content-reports', { as: 'admin-1' });
  assert.deepEqual(queue.json.reports, []);
  // The reporter's dismissed count includes content reports.
  await report(h, 'rd-c', `/api/v1/comments/${comment}/report`, 'again');
  const q2 = await h.call('GET', '/api/v1/admin/content-reports', { as: 'admin-1' });
  assert.deepEqual([q2.json.reports[0].reporter.reports_filed, q2.json.reports[0].reporter.reports_dismissed], [1, 0]);
});
