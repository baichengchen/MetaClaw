// The social routes reach the real Worker through MOUNT.patch (section 13): the plain harness,
// with no test router, serves them, and items carry the social counters.

import assert from 'node:assert/strict';
import { test } from 'node:test';
import { createHarness, uploadBody } from './helpers/harness.ts';
import { createSocialHarness } from './helpers/social-harness.ts';

test('the mounted Worker serves GET /api/v1/social/rules', async () => {
  const h = await createHarness();
  const r = await h.call('GET', '/api/v1/social/rules');
  assert.equal(r.status, 200, r.text);
  assert.ok(r.json.daily && r.json.points);
});

test('the social harness detects the mounted Worker', async () => {
  const s = await createSocialHarness();
  assert.equal(s.mode, 'mounted');
});

test('a published item carries the social counters', async () => {
  const h = await createHarness();
  const r = await h.call('POST', '/api/v1/items', { as: 'mount-owner', body: uploadBody() });
  assert.equal(r.status, 201, r.text);
  assert.deepEqual(r.json.item.stats, { likes: 0, saves: 0, comments: 0, makes: 0, remixes: 0 });
});

test('a remix of a CC-BY-SA-4.0 design under CC-BY-4.0 is refused before a slot is spent', async () => {
  const h = await createHarness();
  const parent = await h.call('POST', '/api/v1/items', { as: 'sa-owner', body: uploadBody({ license: 'CC-BY-SA-4.0' }) });
  assert.equal(parent.status, 201, parent.text);
  const child = await h.call('POST', '/api/v1/items', { as: 'remixer', body: uploadBody({ remix_of: parent.json.item.id, license: 'CC-BY-4.0' }) });
  assert.equal(child.status, 400);
  assert.equal(child.json.error.message, 'A remix of a CC-BY-SA-4.0 design must use the CC-BY-SA-4.0 licence.');
  const slots = h.db.raw.prepare(`SELECT COUNT(*) AS n FROM upload_events WHERE uid = 'remixer'`).get() as { n: number };
  assert.equal(slots.n, 0);
});

test('publishing a remix notifies the parent owner once', async () => {
  const h = await createHarness();
  const parent = await h.call('POST', '/api/v1/items', { as: 'parent-owner', body: uploadBody() });
  const child = await h.call('POST', '/api/v1/items', { as: 'remixer', body: uploadBody({ remix_of: parent.json.item.id }) });
  assert.equal(child.status, 201, child.text);
  const rows = h.db.raw.prepare(`SELECT kind, item_id, ref FROM notifications WHERE recipient_uid = 'parent-owner'`).all();
  assert.deepEqual(rows.map((row) => ({ ...row })), [{ kind: 'remix', item_id: parent.json.item.id, ref: child.json.item.id }]);
});
