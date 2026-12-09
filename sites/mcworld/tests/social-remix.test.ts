// Package s5-viewer: remixes (DESIGN-SOCIAL 2.6): the parent check and licence rule called at
// publish, the parent owner's notification and the Remixes tab.

import assert from 'node:assert/strict';
import { test } from 'node:test';
import { ApiError } from '../src/http.ts';
import { REMIX_LICENCE_RULE, checkRemixParent, recordRemixPublished, requiredRemixLicence } from '../src/social/remix.ts';
import type { Db } from '../src/store.ts';
import { uploadBody } from './helpers/harness.ts';
import { createSocialHarness } from './helpers/social-harness.ts';
import type { SocialHarness } from './helpers/social-harness.ts';

const MIN = 60_000;

async function publish(h: SocialHarness, owner: string, extra: Record<string, unknown> = {}): Promise<string> {
  const r = await h.call('POST', '/api/v1/items', { as: owner, body: uploadBody(extra) });
  assert.equal(r.status, 201, r.text);
  return r.json.item.id as string;
}

function db(h: SocialHarness): Db {
  return h.db as unknown as Db;
}

async function refusedWith(promise: Promise<unknown>, message: string): Promise<void> {
  await assert.rejects(promise, (error: unknown) => {
    assert.ok(error instanceof ApiError);
    assert.equal(error.code, 'invalid');
    assert.equal(error.message, message);
    return true;
  });
}

test('checkRemixParent refuses a missing or unpublished parent with the existing sentence', async () => {
  const h = await createSocialHarness();
  const parent = await publish(h, 'remix-parent-owner');
  await checkRemixParent(db(h), { parentId: parent, license: 'CC-BY-4.0' });
  await refusedWith(checkRemixParent(db(h), { parentId: 'zzzzzzzzzz', license: 'CC-BY-4.0' }), 'The remixed MCItem does not exist.');
  for (const status of ['hidden', 'removed', 'deleted']) {
    h.db.raw.prepare('UPDATE items SET status = ? WHERE id = ?').run(status, parent);
    await refusedWith(checkRemixParent(db(h), { parentId: parent, license: 'CC-BY-4.0' }), 'The remixed MCItem does not exist.');
  }
});

test('the licence rule: ShareAlike, NonCommercial and Community parents require their own licence; CC BY and CC0 admit any', async () => {
  const h = await createSocialHarness();
  const all = ['CC-BY-4.0', 'CC-BY-SA-4.0', 'CC-BY-NC-4.0', 'CC0-1.0', 'MetaHz-Community'];
  assert.deepEqual(REMIX_LICENCE_RULE, {
    'CC-BY-SA-4.0': 'CC-BY-SA-4.0',
    'CC-BY-NC-4.0': 'CC-BY-NC-4.0',
    'MetaHz-Community': 'MetaHz-Community',
    'CC-BY-4.0': null,
    'CC0-1.0': null,
  });
  for (const [index, parentLicence] of all.entries()) {
    const parent = await publish(h, `licence-owner-${index}`, { license: parentLicence });
    const required = requiredRemixLicence(parentLicence);
    for (const childLicence of all) {
      const check = checkRemixParent(db(h), { parentId: parent, license: childLicence });
      if (required === null || childLicence === required) await check;
      else await refusedWith(check, `A remix of a ${parentLicence} design must use the ${required} licence.`);
    }
  }
});

test('recordRemixPublished notifies the parent owner once and never the remixer of their own design', async () => {
  const h = await createSocialHarness();
  const parent = await publish(h, 'notify-parent-owner');
  const child = await publish(h, 'notify-remixer', { remix_of: parent });
  await recordRemixPublished(db(h), { childId: child, parentId: parent, uid: 'notify-remixer', now: h.clock.now });
  await recordRemixPublished(db(h), { childId: child, parentId: parent, uid: 'notify-remixer', now: h.clock.now + MIN });
  const rows = h.db.raw.prepare(`SELECT recipient_uid, kind, actor_uid, item_id, ref FROM notifications`).all();
  assert.deepEqual(
    rows.map((row) => ({ ...row })),
    [{ recipient_uid: 'notify-parent-owner', kind: 'remix', actor_uid: 'notify-remixer', item_id: parent, ref: child }],
  );
  // A remix of one's own design, and a parent that no longer exists, notify nobody.
  h.clock.now += 86_400_000;
  const own = await publish(h, 'notify-parent-owner', { remix_of: parent });
  await recordRemixPublished(db(h), { childId: own, parentId: parent, uid: 'notify-parent-owner', now: h.clock.now });
  await recordRemixPublished(db(h), { childId: own, parentId: 'zzzzzzzzzz', uid: 'notify-remixer', now: h.clock.now });
  assert.equal(h.count('SELECT COUNT(*) FROM notifications'), 1);
});

test('the remixes tab lists published children newest first and drops a hidden child', async () => {
  const h = await createSocialHarness();
  const parent = await publish(h, 'tab-parent-owner');
  const children: string[] = [];
  for (let i = 0; i < 4; i += 1) {
    h.clock.now += MIN;
    children.push(await publish(h, `tab-remixer-${i}`, { remix_of: parent, title: `Remix ${i}` }));
  }
  // Another design's remix stays off this tab.
  const other = await publish(h, 'tab-other-owner');
  await publish(h, 'tab-other-remixer', { remix_of: other });
  h.db.raw.prepare(`UPDATE items SET status = 'hidden' WHERE id = ?`).run(children[1]);

  const all = await h.call('GET', `/api/v1/items/${parent}/remixes`);
  assert.equal(all.status, 200, all.text);
  assert.deepEqual(
    all.json.items.map((it: { id: string }) => it.id),
    [children[3], children[2], children[0]],
  );
  assert.equal(all.json.next_cursor, null);
  assert.deepEqual(all.json.items[0].stats, { likes: 0, saves: 0, comments: 0, makes: 0, remixes: 0 });
  assert.equal(all.json.items[0].remix_of, parent);

  // Paging by <ms>.<id>.
  const seen: string[] = [];
  let cursor: string | null = null;
  do {
    const query: string = cursor ? `?limit=1&cursor=${encodeURIComponent(cursor)}` : '?limit=1';
    const page = await h.call('GET', `/api/v1/items/${parent}/remixes${query}`);
    assert.equal(page.status, 200, page.text);
    seen.push(...page.json.items.map((it: { id: string }) => it.id));
    cursor = page.json.next_cursor;
  } while (cursor !== null);
  assert.deepEqual(seen, [children[3], children[2], children[0]]);

  // The parent's remix count is the published children.
  const social = await h.call('GET', `/api/v1/items/${parent}/social`);
  assert.equal(social.json.stats.remixes, 3);

  // Limits, cursors and unknown or hidden parents.
  assert.equal((await h.call('GET', `/api/v1/items/${parent}/remixes?limit=49`)).json.error.message, 'The limit must be 1 to 48.');
  assert.equal((await h.call('GET', `/api/v1/items/${parent}/remixes?limit=0`)).status, 400);
  const bad = await h.call('GET', `/api/v1/items/${parent}/remixes?cursor=nope`);
  assert.deepEqual([bad.status, bad.json.error.message], [400, 'The page cursor is not valid.']);
  assert.equal((await h.call('GET', '/api/v1/items/zzzzzzzzzz/remixes')).status, 404);
  assert.equal((await h.call('GET', '/api/v1/items/not-an-id/remixes')).status, 404);
  h.db.raw.prepare(`UPDATE items SET status = 'removed' WHERE id = ?`).run(parent);
  const gone = await h.call('GET', `/api/v1/items/${parent}/remixes`);
  assert.deepEqual([gone.status, gone.json.error.message], [404, 'That MCItem does not exist.']);
});

test('a published remix is refused by the Worker when its licence is not admitted', async (t) => {
  const h = await createSocialHarness();
  if (h.mode !== 'mounted') {
    t.skip('runs after MOUNT.patch');
    return;
  }
  const parent = await publish(h, 'worker-nc-owner', { license: 'CC-BY-NC-4.0' });
  const refused = await h.call('POST', '/api/v1/items', { as: 'worker-remixer', body: uploadBody({ remix_of: parent, license: 'CC-BY-4.0' }) });
  assert.equal(refused.status, 400, refused.text);
  assert.equal(refused.json.error.message, 'A remix of a CC-BY-NC-4.0 design must use the CC-BY-NC-4.0 licence.');
  assert.equal(h.count(`SELECT COUNT(*) FROM items WHERE owner_uid = 'worker-remixer'`), 0);
  h.db.raw.prepare(`UPDATE items SET status = 'hidden' WHERE id = ?`).run(parent);
  const hidden = await h.call('POST', '/api/v1/items', { as: 'worker-remixer', body: uploadBody({ remix_of: parent, license: 'CC-BY-NC-4.0' }) });
  assert.deepEqual([hidden.status, hidden.json.error.message], [400, 'The remixed MCItem does not exist.']);
  h.db.raw.prepare(`UPDATE items SET status = 'published' WHERE id = ?`).run(parent);
  await publish(h, 'worker-remixer', { remix_of: parent, license: 'CC-BY-NC-4.0' });
});

test('publishing a remix through the Worker notifies the parent owner', async (t) => {
  const h = await createSocialHarness();
  if (h.mode !== 'mounted') {
    t.skip('runs after MOUNT.patch');
    return;
  }
  const parent = await publish(h, 'worker-parent-owner');
  const child = await publish(h, 'worker-child-remixer', { remix_of: parent });
  const list = await h.call('GET', '/api/v1/me/notifications', { as: 'worker-parent-owner' });
  assert.equal(list.status, 200, list.text);
  assert.equal(list.json.notifications.length, 1);
  assert.equal(list.json.notifications[0].kind, 'remix');
  assert.deepEqual(list.json.notifications[0].item.id, parent);
  assert.deepEqual(list.json.notifications[0].remix.id, child);
  assert.equal(list.json.unread, 1);
});
