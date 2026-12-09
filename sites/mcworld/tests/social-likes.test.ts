// Package s2-collections: likes and saves (DESIGN-SOCIAL 2.2, 3.2, 3.8).

import assert from 'node:assert/strict';
import { test } from 'node:test';
import { PARTICIPATE_MESSAGE } from '../src/social/mount.ts';
import { createSocialHarness } from './helpers/social-harness.ts';
import type { SocialHarness } from './helpers/social-harness.ts';

function likeCount(h: SocialHarness, id: string): number {
  return h.count('SELECT like_count FROM items WHERE id = ?', id);
}

function saveCount(h: SocialHarness, id: string): number {
  return h.count('SELECT save_count FROM items WHERE id = ?', id);
}

test('liking a published design answers liked and the recomputed count, and liking again changes nothing', async () => {
  const h = await createSocialHarness();
  const id = await h.seedItem('like-owner');
  const first = await h.call('PUT', `/api/v1/items/${id}/like`, { as: 'like-a' });
  assert.equal(first.status, 200, first.text);
  assert.deepEqual(first.json, { liked: true, likes: 1 });
  const second = await h.call('PUT', `/api/v1/items/${id}/like`, { as: 'like-b' });
  assert.deepEqual(second.json, { liked: true, likes: 2 });
  const again = await h.call('PUT', `/api/v1/items/${id}/like`, { as: 'like-a' });
  assert.equal(again.status, 200, again.text);
  assert.deepEqual(again.json, { liked: true, likes: 2 });
  assert.equal(h.count('SELECT COUNT(*) FROM likes WHERE item_id = ?', id), 2);
  assert.equal(likeCount(h, id), 2);
  // A drifted counter is repaired by the next write.
  h.db.raw.prepare('UPDATE items SET like_count = 99 WHERE id = ?').run(id);
  const repaired = await h.call('PUT', `/api/v1/items/${id}/like`, { as: 'like-a' });
  assert.deepEqual(repaired.json, { liked: true, likes: 2 });
  assert.equal(likeCount(h, id), 2);
});

test('unlike is idempotent and recomputes the count', async () => {
  const h = await createSocialHarness();
  const id = await h.seedItem('unlike-owner');
  await h.call('PUT', `/api/v1/items/${id}/like`, { as: 'unlike-a' });
  await h.call('PUT', `/api/v1/items/${id}/like`, { as: 'unlike-b' });
  const off = await h.call('DELETE', `/api/v1/items/${id}/like`, { as: 'unlike-a' });
  assert.equal(off.status, 200, off.text);
  assert.deepEqual(off.json, { liked: false, likes: 1 });
  const offAgain = await h.call('DELETE', `/api/v1/items/${id}/like`, { as: 'unlike-a' });
  assert.deepEqual([offAgain.status, offAgain.json], [200, { liked: false, likes: 1 }]);
  const never = await h.call('DELETE', `/api/v1/items/${id}/like`, { as: 'unlike-never' });
  assert.deepEqual([never.status, never.json], [200, { liked: false, likes: 1 }]);
  assert.equal(likeCount(h, id), 1);
  assert.equal(h.count('SELECT COUNT(*) FROM likes WHERE uid = ?', 'unlike-a'), 0);
});

test('likes are refused on one\'s own design, on hidden or removed designs and signed out', async () => {
  const h = await createSocialHarness();
  const own = await h.seedItem('self-liker');
  const mine = await h.call('PUT', `/api/v1/items/${own}/like`, { as: 'self-liker' });
  assert.deepEqual([mine.status, mine.json.error.message], [400, 'You cannot like your own design.']);
  const hidden = await h.seedItem('refuse-owner', { status: 'hidden' });
  const removed = await h.seedItem('refuse-owner', { status: 'removed' });
  for (const id of [hidden, removed, 'zzzzzzzzzz', 'NOT-AN-ID']) {
    const r = await h.call('PUT', `/api/v1/items/${id}/like`, { as: 'refuse-liker' });
    assert.deepEqual([r.status, r.json.error.message], [404, 'That MCItem does not exist.'], id);
  }
  // Not even the owner of a hidden design or an administrator can like it.
  const hiddenOwn = await h.call('PUT', `/api/v1/items/${hidden}/like`, { as: 'admin-1' });
  assert.equal(hiddenOwn.status, 404);
  const published = await h.seedItem('refuse-owner');
  const signedOut = await h.call('PUT', `/api/v1/items/${published}/like`);
  assert.deepEqual([signedOut.status, signedOut.json.error.message], [401, 'Sign in to continue.']);
  const signedOutUnlike = await h.call('DELETE', `/api/v1/items/${published}/like`);
  assert.equal(signedOutUnlike.status, 401);
  assert.equal(h.count('SELECT COUNT(*) FROM likes'), 0);
  assert.equal(likeCount(h, own) + likeCount(h, hidden) + likeCount(h, published), 0);
});

test('an unverified email account cannot like, with the take-part sentence', async () => {
  const h = await createSocialHarness();
  const id = await h.seedItem('unverified-owner');
  const token = await h.tokenFor('unverified-liker', { email_verified: false });
  for (const [method, path] of [
    ['PUT', `/api/v1/items/${id}/like`],
    ['DELETE', `/api/v1/items/${id}/like`],
    ['PUT', `/api/v1/items/${id}/save`],
  ] as const) {
    const r = await h.call(method, path, { token });
    assert.deepEqual([r.status, r.json.error.code, r.json.error.message], [403, 'forbidden', PARTICIPATE_MESSAGE], `${method} ${path}`);
  }
  const google = await h.tokenFor('google-liker', { email_verified: false, firebase: { sign_in_provider: 'google.com' } });
  const ok = await h.call('PUT', `/api/v1/items/${id}/like`, { token: google });
  assert.deepEqual([ok.status, ok.json], [200, { liked: true, likes: 1 }]);
});

test('the daily like limit of level 1 answers 429 with limit, used and resets_at', async () => {
  const h = await createSocialHarness();
  const ids: string[] = [];
  for (let i = 0; i < 52; i += 1) ids.push(await h.seedItem('quota-owner'));
  // Three seconds apart: at most 20 a minute, under the burst limit of 30.
  for (let i = 0; i < 50; i += 1) {
    h.clock.now += 3_000;
    const r = await h.call('PUT', `/api/v1/items/${ids[i]}/like`, { as: 'quota-liker' });
    assert.equal(r.status, 200, `like ${i}: ${r.text}`);
  }
  h.clock.now += 3_000;
  const over = await h.call('PUT', `/api/v1/items/${ids[50]}/like`, { as: 'quota-liker' });
  assert.equal(over.status, 429, over.text);
  assert.equal(over.json.error.code, 'quota_exceeded');
  assert.equal(over.json.error.message, 'You have used all 50 likes for today; the limit resets at 00:00 UTC.');
  assert.equal(over.json.error.limit, 50);
  assert.equal(over.json.error.used, 50);
  assert.equal(over.json.error.resets_at, '2026-12-03T00:00:00.000Z');
  assert.equal(likeCount(h, ids[50]), 0);
  // Liking one already liked still answers 200, and unliking is never limited.
  const repeat = await h.call('PUT', `/api/v1/items/${ids[0]}/like`, { as: 'quota-liker' });
  assert.equal(repeat.status, 200);
  const unlike = await h.call('DELETE', `/api/v1/items/${ids[1]}/like`, { as: 'quota-liker' });
  assert.equal(unlike.status, 200);
  // A level 2 account (10 points) has 100.
  h.seedUser('quota-level2', 10);
  h.clock.now += 3_000;
  const level2 = await h.call('PUT', `/api/v1/items/${ids[51]}/like`, { as: 'quota-level2' });
  assert.equal(level2.status, 200, level2.text);
  // The burst limit: 30 in a minute.
  const burstIds: string[] = [];
  for (let i = 0; i < 31; i += 1) burstIds.push(await h.seedItem('burst-owner'));
  for (let i = 0; i < 30; i += 1) {
    const r = await h.call('PUT', `/api/v1/items/${burstIds[i]}/like`, { as: 'burst-liker' });
    assert.equal(r.status, 200, r.text);
  }
  const burst = await h.call('PUT', `/api/v1/items/${burstIds[30]}/like`, { as: 'burst-liker' });
  assert.equal(burst.status, 429);
  assert.equal(burst.json.error.message, 'Too many in a minute; wait a moment and try again.');
  assert.equal(burst.json.error.limit, 30);
  h.clock.now += 61_000;
  const later = await h.call('PUT', `/api/v1/items/${burstIds[30]}/like`, { as: 'burst-liker' });
  assert.equal(later.status, 200, later.text);
});

test('concurrent likes of the same design by many accounts give an exact count', async () => {
  const h = await createSocialHarness();
  const id = await h.seedItem('crowd-owner');
  const uids = Array.from({ length: 20 }, (_, i) => `crowd-${i}`);
  const tokens = await Promise.all(uids.map((uid) => h.tokenFor(uid)));
  h.db.maxInFlight = 0;
  const results = await Promise.all(tokens.map((token) => h.call('PUT', `/api/v1/items/${id}/like`, { token })));
  assert.ok(h.db.maxInFlight > 1, `requests did not interleave (maxInFlight ${h.db.maxInFlight})`);
  for (const r of results) assert.equal(r.status, 200, r.text);
  assert.equal(likeCount(h, id), 20);
  assert.equal(h.count('SELECT COUNT(*) FROM likes WHERE item_id = ?', id), 20);
  // The same account twice at once still holds one like.
  h.db.maxInFlight = 0;
  const twice = await Promise.all([0, 1, 2].map(() => h.call('PUT', `/api/v1/items/${id}/like`, { token: tokens[0] })));
  for (const r of twice) assert.deepEqual([r.status, r.json.likes], [200, 20]);
  const unlikes = await Promise.all(tokens.slice(0, 10).map((token) => h.call('DELETE', `/api/v1/items/${id}/like`, { token })));
  for (const r of unlikes) assert.equal(r.status, 200);
  assert.equal(likeCount(h, id), 10);
});

test('save creates the Saved collection once, and unsave removes the design from every collection', async () => {
  const h = await createSocialHarness();
  const a = await h.seedItem('save-owner');
  const b = await h.seedItem('save-owner');
  const first = await h.call('PUT', `/api/v1/items/${a}/save`, { as: 'saver' });
  assert.equal(first.status, 200, first.text);
  assert.equal(first.json.saved, true);
  assert.equal(first.json.saves, 1);
  assert.equal(first.json.collection_ids.length, 1);
  const savedId = first.json.collection_ids[0];
  const again = await h.call('PUT', `/api/v1/items/${a}/save`, { as: 'saver' });
  assert.deepEqual(again.json, { saved: true, saves: 1, collection_ids: [savedId] });
  const second = await h.call('PUT', `/api/v1/items/${b}/save`, { as: 'saver' });
  assert.deepEqual(second.json.collection_ids, [savedId]);
  assert.equal(h.count(`SELECT COUNT(*) FROM collections WHERE owner_uid = 'saver'`), 1);
  const saved = h.db.raw.prepare(`SELECT name, is_public, is_default FROM collections WHERE owner_uid = 'saver'`).get();
  assert.deepEqual({ ...saved }, { name: 'Saved', is_public: 0, is_default: 1 });
  // One's own design may be saved.
  const ownItem = await h.seedItem('saver');
  const own = await h.call('PUT', `/api/v1/items/${ownItem}/save`, { as: 'saver' });
  assert.deepEqual([own.status, own.json.saves], [200, 1]);
  // Put a into a second collection as well, then unsave: gone from both.
  const made = await h.call('POST', '/api/v1/me/collections', { as: 'saver', body: { name: 'Antennas' } });
  assert.equal(made.status, 201, made.text);
  const other = made.json.collection.id;
  const put = await h.call('PUT', `/api/v1/collections/${other}/items/${a}`, { as: 'saver' });
  assert.equal(put.status, 200, put.text);
  const view = await h.call('PUT', `/api/v1/items/${a}/save`, { as: 'saver' });
  assert.deepEqual(view.json.collection_ids, [savedId, other].sort((x, y) => x - y));
  const off = await h.call('DELETE', `/api/v1/items/${a}/save`, { as: 'saver' });
  assert.deepEqual([off.status, off.json], [200, { saved: false, saves: 0, collection_ids: [] }]);
  assert.equal(h.count(`SELECT COUNT(*) FROM collection_items WHERE owner_uid = 'saver' AND item_id = ?`, a), 0);
  const offAgain = await h.call('DELETE', `/api/v1/items/${a}/save`, { as: 'saver' });
  assert.deepEqual([offAgain.status, offAgain.json], [200, { saved: false, saves: 0, collection_ids: [] }]);
  assert.equal(saveCount(h, b), 1);
  // Re-saving uses the same Saved collection.
  const back = await h.call('PUT', `/api/v1/items/${a}/save`, { as: 'saver' });
  assert.deepEqual(back.json.collection_ids, [savedId]);
  assert.equal(h.count(`SELECT COUNT(*) FROM collections WHERE owner_uid = 'saver' AND is_default = 1`), 1);
  const hidden = await h.seedItem('save-owner', { status: 'hidden' });
  const refused = await h.call('PUT', `/api/v1/items/${hidden}/save`, { as: 'saver' });
  assert.deepEqual([refused.status, refused.json.error.message], [404, 'That MCItem does not exist.']);
  const signedOut = await h.call('PUT', `/api/v1/items/${b}/save`);
  assert.equal(signedOut.status, 401);
});

test('save_count counts accounts, not entries', async () => {
  const h = await createSocialHarness();
  const id = await h.seedItem('count-owner');
  await h.call('PUT', `/api/v1/items/${id}/save`, { as: 'count-a' });
  for (const name of ['One', 'Two']) {
    const made = await h.call('POST', '/api/v1/me/collections', { as: 'count-a', body: { name } });
    const r = await h.call('PUT', `/api/v1/collections/${made.json.collection.id}/items/${id}`, { as: 'count-a' });
    assert.deepEqual([r.status, r.json.saves], [200, 1]);
  }
  assert.equal(h.count('SELECT COUNT(*) FROM collection_items WHERE item_id = ?', id), 3);
  assert.equal(saveCount(h, id), 1);
  const b = await h.call('PUT', `/api/v1/items/${id}/save`, { as: 'count-b' });
  assert.equal(b.json.saves, 2);
  assert.equal(saveCount(h, id), 2);
  // Removing a from one of three collections keeps the account counted.
  const mine = await h.call('GET', `/api/v1/me/collections?item=${id}`, { as: 'count-a' });
  const one = mine.json.collections.find((c: any) => c.name === 'One');
  const removed = await h.call('DELETE', `/api/v1/collections/${one.id}/items/${id}`, { as: 'count-a' });
  assert.deepEqual(removed.json, { collection_id: one.id, item_id: id, saved: true, saves: 2 });
  const gone = await h.call('DELETE', `/api/v1/items/${id}/save`, { as: 'count-a' });
  assert.equal(gone.json.saves, 1);
  assert.equal(saveCount(h, id), 1);
});

test('listing cards carry stats.likes and stats.saves', async (t) => {
  const h = await createSocialHarness();
  const id = await h.seedItem('stats-owner');
  await h.call('PUT', `/api/v1/items/${id}/like`, { as: 'stats-a' });
  await h.call('PUT', `/api/v1/items/${id}/like`, { as: 'stats-b' });
  const saved = await h.call('PUT', `/api/v1/items/${id}/save`, { as: 'stats-a' });
  await h.call('PUT', `/api/v1/items/${id}/save`, { as: 'stats-c' });
  await h.call('PATCH', `/api/v1/collections/${saved.json.collection_ids[0]}`, { as: 'stats-a', body: { is_public: true } });
  const page = await h.call('GET', `/api/v1/collections/${saved.json.collection_ids[0]}`);
  assert.equal(page.status, 200, page.text);
  assert.equal(page.json.items.length, 1);
  assert.deepEqual(page.json.items[0].stats, { likes: 2, saves: 2, comments: 0, makes: 0, remixes: 0 });
  const liked = await h.call('GET', `/api/v1/makers/${h.publicId('stats-b')}/likes`);
  assert.equal(liked.json.items[0].stats.likes, 2);
  await t.test('the plain listing and item carry stats after mounting', { skip: h.mode !== 'mounted' }, async () => {
    const item = await h.call('GET', `/api/v1/items/${id}`);
    assert.equal(item.json.item?.stats?.likes ?? item.json.stats?.likes, 2);
    const list = await h.call('GET', '/api/v1/items');
    const card = list.json.items.find((i: any) => i.id === id);
    assert.equal(card.stats.likes, 2);
    assert.equal(card.stats.saves, 2);
  });
});

// ---------------------------------------------------------------- abuse review (lane mcwsocial, 2026-12-03)

test('likes and saves are taken back after the design is hidden or removed, and the answer matches an unknown id', async () => {
  const h = await createSocialHarness();
  for (const status of ['hidden', 'removed']) {
    const id = await h.seedItem('back-owner');
    const made = await h.call('POST', '/api/v1/me/collections', { as: 'back-fan', body: { name: `Box ${status}` } });
    const cid = made.json.collection.id;
    assert.equal((await h.call('PUT', `/api/v1/items/${id}/like`, { as: 'back-fan' })).status, 200);
    assert.equal((await h.call('PUT', `/api/v1/items/${id}/save`, { as: 'back-fan' })).status, 200);
    assert.equal((await h.call('PUT', `/api/v1/collections/${cid}/items/${id}`, { as: 'back-fan' })).status, 200);
    assert.equal((await h.call('PUT', `/api/v1/items/${id}/like`, { as: 'back-other' })).status, 200);
    h.db.raw.prepare('UPDATE items SET status = ? WHERE id = ?').run(status, id);
    const out = await h.call('DELETE', `/api/v1/collections/${cid}/items/${id}`, { as: 'back-fan' });
    assert.deepEqual([out.status, out.json], [200, { collection_id: cid, item_id: id, saved: true, saves: 0 }]);
    const unsave = await h.call('DELETE', `/api/v1/items/${id}/save`, { as: 'back-fan' });
    assert.deepEqual([unsave.status, unsave.json], [200, { saved: false, saves: 0, collection_ids: [] }]);
    const unlike = await h.call('DELETE', `/api/v1/items/${id}/like`, { as: 'back-fan' });
    assert.deepEqual([unlike.status, unlike.json], [200, { liked: false, likes: 0 }]);
    // The rows are gone and the stored counters follow them (the other account's like stays).
    assert.equal(h.count(`SELECT COUNT(*) FROM likes WHERE uid = 'back-fan'`), 0);
    assert.equal(h.count(`SELECT COUNT(*) FROM collection_items WHERE owner_uid = 'back-fan'`), 0);
    assert.equal(likeCount(h, id), 1);
    assert.equal(saveCount(h, id), 0);
    // An id that never existed answers the same.
    const ghost = await h.call('DELETE', `/api/v1/items/zzzzzzzzzz/like`, { as: 'back-fan' });
    assert.deepEqual([ghost.status, ghost.json], [200, { liked: false, likes: 0 }]);
    const ghostSave = await h.call('DELETE', `/api/v1/items/zzzzzzzzzz/save`, { as: 'back-fan' });
    assert.deepEqual([ghostSave.status, ghostSave.json], [200, { saved: false, saves: 0, collection_ids: [] }]);
    // Adding stays refused.
    assert.equal((await h.call('PUT', `/api/v1/items/${id}/like`, { as: 'back-fan' })).status, 404);
    assert.equal((await h.call('PUT', `/api/v1/collections/${cid}/items/${id}`, { as: 'back-fan' })).status, 404);
  }
});

test('addEntry adds nothing to a collection that is gone or not the caller\'s', async () => {
  const { addEntry } = await import('../src/social/likes.ts');
  const h = await createSocialHarness();
  const id = await h.seedItem('entry-owner');
  const theirs = await h.call('POST', '/api/v1/me/collections', { as: 'entry-b', body: { name: 'Theirs' } });
  h.seedUser('entry-a');
  const user = { ...(h.db.raw.prepare(`SELECT * FROM users WHERE uid = 'entry-a'`).get() as Record<string, unknown>), level: 1 };
  for (const collectionId of [theirs.json.collection.id, 987654]) {
    await assert.rejects(
      addEntry(h.db as any, { collectionId, user: user as any, itemId: id, now: h.clock.now }),
      (error: any) => error.code === 'not_found' && error.message === 'That collection does not exist.',
    );
  }
  assert.equal(h.count('SELECT COUNT(*) FROM collection_items'), 0);
  assert.equal(saveCount(h, id), 0);
});
