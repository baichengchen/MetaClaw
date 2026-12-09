// Package s4-people of the social layer: the trending and following feeds (DESIGN-SOCIAL 2.8, 2.9).

import assert from 'node:assert/strict';
import { test } from 'node:test';
import { refreshTrendingIfStale } from '../src/social/feeds.ts';
import { KINDS } from '../src/validate.ts';
import { createSocialHarness } from './helpers/social-harness.ts';
import type { SocialHarness } from './helpers/social-harness.ts';

const DAY = 86_400_000;
const MIN = 60_000;

function like(h: SocialHarness, uid: string, itemId: string, at: number): void {
  h.db.raw.prepare('INSERT INTO likes (uid, item_id, created_at) VALUES (?, ?, ?)').run(uid, itemId, at);
}

function save(h: SocialHarness, uid: string, collectionId: number, itemId: string, at: number): void {
  h.db.raw
    .prepare('INSERT INTO collection_items (collection_id, item_id, owner_uid, added_at) VALUES (?, ?, ?, ?)')
    .run(collectionId, itemId, uid, at);
}

function download(h: SocialHarness, uid: string, itemId: string, at: number): void {
  h.db.raw
    .prepare('INSERT INTO download_events (uid, item_id, day, created_at) VALUES (?, ?, ?, ?)')
    .run(uid, itemId, new Date(at).toISOString().slice(0, 10), at);
}

let makeCounter = 0;
function make(h: SocialHarness, uid: string, itemId: string, at: number, status = 'visible'): void {
  makeCounter += 1;
  h.db.raw
    .prepare(`INSERT INTO makes (id, item_id, author_uid, method, note, status, created_at) VALUES (?, ?, ?, 'measurement', 'built it', ?, ?)`)
    .run(`mt${String(makeCounter).padStart(8, '0')}`, itemId, uid, status, at);
}

function ids(r: { json: { items: Array<{ id: string }> } }): string[] {
  return r.json.items.map((item) => item.id);
}

function score(h: SocialHarness, itemId: string): number {
  const row = h.db.raw.prepare(`SELECT json_extract(r.value, '$[2]') AS score FROM browse_trending b, json_each(b.ranks) r
    WHERE json_extract(r.value, '$[0]') = ?`).get(itemId) as { score: number } | undefined;
  return row ? Number(row.score) : 0;
}

test('trending ranks by decayed likes, saves, downloads and makes of the last 14 days', async () => {
  const h = await createSocialHarness();
  const now = h.clock.now;
  const a = await h.seedItem('t1-owner-a');
  const b = await h.seedItem('t1-owner-b');
  const c = await h.seedItem('t1-owner-c');
  const old = await h.seedItem('t1-owner-d');
  make(h, 't1-fan-1', a, now - MIN); // 4
  save(h, 't1-fan-1', 1, b, now - MIN); // 2
  save(h, 't1-fan-1', 2, b, now - MIN + 1); // the same account again: not counted
  save(h, 't1-fan-2', 3, b, now - MIN); // 2
  download(h, 't1-fan-3', b, now - MIN); // 1
  for (const fan of ['t1-fan-1', 't1-fan-2', 't1-fan-3']) like(h, fan, c, now - MIN); // 3
  like(h, 't1-fan-1', old, now - 14 * DAY - 1); // outside the window
  download(h, 't1-fan-2', old, now - 15 * DAY);

  await h.worker.scheduled({ scheduledTime: now }, h.env);
  const r = await h.call('GET', '/api/v1/feed?tab=trending');
  assert.equal(r.status, 200, r.text);
  assert.deepEqual(ids(r), [b, a, c]);
  assert.equal(r.json.next_cursor, null);
  assert.equal(r.json.computed_at, new Date(now).toISOString());
  assert.deepEqual([score(h, b), score(h, a), score(h, c)], [5, 4, 3]);
  assert.equal(score(h, old), 0);
  const first = r.json.items[0];
  assert.deepEqual(Object.keys(first.stats).sort(), ['comments', 'likes', 'makes', 'remixes', 'saves']);
  assert.equal(first.title.length > 0, true);
  assert.ok(!r.text.includes('"t1-owner') && !r.text.includes('owner_uid'), 'an owner uid in the answer');
  const limited = await h.call('GET', '/api/v1/feed?tab=trending&limit=2');
  assert.deepEqual(ids(limited), [b, a]);
  const badLimit = await h.call('GET', '/api/v1/feed?tab=trending&limit=49');
  assert.equal(badLimit.status, 400, badLimit.text);
  assert.equal(badLimit.json.error.message, 'The limit must be 1 to 48.');
});

test('a like today outweighs the same like five days ago', async () => {
  const h = await createSocialHarness();
  const earlier = await h.seedItem('t2-owner-1');
  const later = await h.seedItem('t2-owner-2');
  like(h, 't2-fan', earlier, h.clock.now);
  h.clock.now += 5 * DAY;
  like(h, 't2-fan', later, h.clock.now);
  await h.worker.scheduled({ scheduledTime: h.clock.now }, h.env);
  const r = await h.call('GET', '/api/v1/feed?tab=trending');
  assert.equal(r.status, 200, r.text);
  assert.deepEqual(ids(r), [later, earlier]);
  assert.equal(score(h, later), 1);
  assert.ok(Math.abs(score(h, earlier) - 0.5 ** (5 / 3)) < 1e-9, `decayed score ${score(h, earlier)}`);
});

test("the owner's own saves and makes do not count, and hidden or removed designs are not listed", async () => {
  const h = await createSocialHarness();
  const now = h.clock.now;
  const own = await h.seedItem('t3-owner');
  const hidden = await h.seedItem('t3-owner-h', { status: 'hidden' });
  const removed = await h.seedItem('t3-owner-r', { status: 'removed' });
  const later = await h.seedItem('t3-owner-l');
  const plain = await h.seedItem('t3-owner-p');
  save(h, 't3-owner', 1, own, now - MIN);
  make(h, 't3-owner', own, now - MIN);
  make(h, 't3-fan', own, now - MIN, 'deleted');
  make(h, 't3-fan', own, now - MIN, 'hidden');
  for (const item of [hidden, removed, later]) like(h, 't3-fan', item, now - MIN);
  like(h, 't3-fan', plain, now - MIN);
  // Hidden after the like: the cached score must not bring it back.
  h.db.raw.prepare(`UPDATE items SET status = 'hidden' WHERE id = ?`).run(later);
  await h.worker.scheduled({ scheduledTime: now }, h.env);
  const r = await h.call('GET', '/api/v1/feed?tab=trending');
  assert.equal(r.status, 200, r.text);
  assert.deepEqual(ids(r), [plain]);
  assert.equal(score(h, own), 0);
  // Hidden once the cache is computed: still left out of the answer.
  h.db.raw.prepare(`UPDATE items SET status = 'hidden' WHERE id = ?`).run(plain);
  const after = await h.call('GET', '/api/v1/feed?tab=trending');
  assert.deepEqual(ids(after), []);
});

test('trending is recomputed at most every 15 minutes and reads the cache in between', async () => {
  const h = await createSocialHarness();
  const t0 = h.clock.now;
  const first = await h.seedItem('t4-owner-1');
  like(h, 't4-fan', first, t0);
  assert.deepEqual(ids(await h.call('GET', '/api/v1/feed?tab=trending')), []);
  await h.worker.scheduled({ scheduledTime: t0 }, h.env);
  const r0 = await h.call('GET', '/api/v1/feed?tab=trending');
  assert.deepEqual(ids(r0), [first]);
  assert.equal(h.count('SELECT computed_at FROM browse_trending'), t0);

  const second = await h.seedItem('t4-owner-2');
  like(h, 't4-fan', second, t0 + MIN);
  like(h, 't4-other', second, t0 + MIN);
  h.clock.now = t0 + 15 * MIN - 1;
  await h.worker.scheduled({ scheduledTime: h.clock.now }, h.env);
  const r1 = await h.call('GET', '/api/v1/feed?tab=trending');
  assert.deepEqual(ids(r1), [first]);
  assert.equal(r1.json.computed_at, new Date(t0).toISOString());
  assert.equal(h.count('SELECT computed_at FROM browse_trending'), t0);

  h.clock.now = t0 + 15 * MIN;
  await h.worker.scheduled({ scheduledTime: h.clock.now }, h.env);
  const r2 = await h.call('GET', '/api/v1/feed?tab=trending');
  assert.deepEqual(ids(r2), [second, first]);
  assert.equal(r2.json.computed_at, new Date(t0 + 15 * MIN).toISOString());
  assert.equal(h.count('SELECT COUNT(*) FROM browse_trending'), 1);
  assert.equal(h.count('SELECT computed_at FROM browse_trending'), t0 + 15 * MIN);

  // Overlapping refreshes publish once. Concurrent reads are independent.
  like(h, 't4-third', first, t0 + 16 * MIN);
  like(h, 't4-fourth', first, t0 + 16 * MIN);
  h.clock.now = t0 + 31 * MIN;
  const updates = await Promise.all(Array.from({ length: 4 }, () => refreshTrendingIfStale(h.db, h.clock.now)));
  assert.equal(updates.filter(Boolean).length, 1);
  const many = await Promise.all(Array.from({ length: 4 }, () => h.call('GET', '/api/v1/feed?tab=trending')));
  for (const r of many) assert.equal(r.status, 200, r.text);
  assert.equal(h.count('SELECT computed_at FROM browse_trending'), t0 + 31 * MIN);
  assert.deepEqual(ids(await h.call('GET', '/api/v1/feed?tab=trending')), [first, second]);
});

test('trending filters by a comma list of kinds and refuses a cursor', async () => {
  const h = await createSocialHarness();
  const now = h.clock.now;
  const cell = await h.seedItem('t5-owner-1');
  const scene = await h.seedItem('t5-owner-2');
  const lens = await h.seedItem('t5-owner-3');
  h.db.raw.prepare(`UPDATE items SET kind = 'metasurface-scene' WHERE id = ?`).run(scene);
  h.db.raw.prepare(`UPDATE items SET kind = 'lens-form' WHERE id = ?`).run(lens);
  like(h, 't5-fan', cell, now - MIN);
  like(h, 't5-fan', scene, now - MIN);
  like(h, 't5-other', scene, now - MIN);
  like(h, 't5-fan', lens, now - MIN);
  await h.worker.scheduled({ scheduledTime: now }, h.env);
  const one = await h.call('GET', '/api/v1/feed?tab=trending&kind=metasurface-scene');
  assert.equal(one.status, 200, one.text);
  assert.deepEqual(ids(one), [scene]);
  const two = await h.call('GET', '/api/v1/feed?tab=trending&kind=unit-cell,metasurface-scene,unit-cell');
  assert.equal(two.status, 200, two.text);
  assert.deepEqual(ids(two), [scene, cell]);
  const unknown = await h.call('GET', '/api/v1/feed?tab=trending&kind=unit-cell,spaceship');
  assert.equal(unknown.status, 400, unknown.text);
  assert.equal(unknown.json.error.message, 'The kind of design is not supported.');
  const kinds = Object.keys(KINDS);
  if (kinds.length > 20) {
    const tooMany = await h.call('GET', `/api/v1/feed?tab=trending&kind=${kinds.slice(0, 21).join(',')}`);
    assert.equal(tooMany.status, 400, tooMany.text);
    assert.equal(tooMany.json.error.message, 'Choose at most 20 kinds.');
  }
  // Twenty-one names that merge into one kind are one kind.
  const merged = await h.call('GET', `/api/v1/feed?tab=trending&kind=${Array(21).fill('unit-cell').join(',')}`);
  assert.equal(merged.status, 200, merged.text);
  assert.deepEqual(ids(merged), [cell]);
  const cursor = await h.call('GET', `/api/v1/feed?tab=trending&cursor=n.${now}.${cell}`);
  assert.equal(cursor.status, 400, cursor.text);
  assert.equal(cursor.json.error.message, 'The page cursor is not valid.');
});

test("the following feed lists followed makers' designs newest first with a working cursor", async () => {
  const h = await createSocialHarness();
  const base = h.clock.now;
  h.seedUser('t6-reader');
  const a1 = await h.seedItem('t6-maker-a', { createdAt: base + 1 });
  const b1 = await h.seedItem('t6-maker-b', { createdAt: base + 2 });
  const a2 = await h.seedItem('t6-maker-a', { createdAt: base + 3 });
  const tieX = await h.seedItem('t6-maker-b', { createdAt: base + 4 });
  const tieY = await h.seedItem('t6-maker-a', { createdAt: base + 4 });
  await h.seedItem('t6-maker-a', { createdAt: base + 5, status: 'hidden' });
  await h.seedItem('t6-maker-c', { createdAt: base + 6 });
  const scene = await h.seedItem('t6-maker-b', { createdAt: base + 7 });
  h.db.raw.prepare(`UPDATE items SET kind = 'metasurface-scene' WHERE id = ?`).run(scene);
  for (const maker of ['t6-maker-a', 't6-maker-b']) {
    const r = await h.call('PUT', `/api/v1/makers/${h.publicId(maker)}/follow`, { as: 't6-reader' });
    assert.equal(r.status, 200, r.text);
  }
  const tie = [tieX, tieY].sort().reverse();
  const expected = [scene, ...tie, a2, b1, a1];

  const all = await h.call('GET', '/api/v1/feed?tab=following', { as: 't6-reader' });
  assert.equal(all.status, 200, all.text);
  assert.deepEqual(ids(all), expected);
  assert.equal(all.json.next_cursor, null);
  assert.ok(!all.text.includes('"t6-maker') && !all.text.includes('owner_uid'), 'an owner uid in the answer');

  const paged: string[] = [];
  let cursor: string | null = null;
  for (let page = 0; page < 4; page += 1) {
    const q: string = cursor ? `&cursor=${encodeURIComponent(cursor)}` : '';
    const r = await h.call('GET', `/api/v1/feed?tab=following&limit=2${q}`, { as: 't6-reader' });
    assert.equal(r.status, 200, r.text);
    paged.push(...ids(r));
    cursor = r.json.next_cursor;
    if (cursor === null) break;
    assert.match(cursor, /^n\.\d+\.[0-9a-hjkmnp-tv-z]{10}$/);
  }
  assert.deepEqual(paged, expected);

  const kinds = await h.call('GET', '/api/v1/feed?tab=following&kind=unit-cell', { as: 't6-reader' });
  assert.deepEqual(ids(kinds), [...tie, a2, b1, a1]);
  const bad = await h.call('GET', '/api/v1/feed?tab=following&cursor=p.1.2.0000000000', { as: 't6-reader' });
  assert.equal(bad.status, 400, bad.text);
  assert.equal(bad.json.error.message, 'The page cursor is not valid.');
  const none = await h.call('GET', '/api/v1/feed?tab=following', { as: 't6-maker-c' });
  assert.equal(none.status, 200, none.text);
  assert.deepEqual(none.json, { items: [], next_cursor: null });
});

test('Following skips the browse catalogue when a viewer follows nobody', async (t) => {
  const h = await createSocialHarness();
  const maker = await h.seedItem('former-followee');
  h.seedUser('new-reader');
  h.seedUser('unfollowed-reader');
  const follow = `/api/v1/makers/${h.publicId('former-followee')}/follow`;
  const formerFollower = { as: 'unfollowed-reader' };
  assert.equal((await h.call('PUT', follow, formerFollower)).status, 200);
  assert.deepEqual(ids(await h.call('GET', '/api/v1/feed?tab=following', formerFollower)), [maker]);
  assert.equal((await h.call('DELETE', follow, formerFollower)).status, 200);
  const statement = h.db.raw.prepare('SELECT following FROM browse_follows WHERE uid = ?');
  assert.equal(statement.get('new-reader'), undefined);
  assert.equal(statement.get('unfollowed-reader')?.following, '{}');

  const prepare = t.mock.method(h.db, 'prepare');
  for (const as of ['new-reader', 'unfollowed-reader']) {
    const result = await h.call('GET', '/api/v1/feed?tab=following', { as });
    assert.equal(result.status, 200, result.text);
    assert.deepEqual(ids(result), []);
    assert.equal(result.json.next_cursor, null);
  }
  assert.ok(prepare.mock.calls.some(({ arguments: [sql] }) => sql.includes('browse_follows')));
  assert.ok(!prepare.mock.calls.some(({ arguments: [sql] }) => sql.includes('browse_catalog')));
});

test('the following feed needs a sign-in', async () => {
  const h = await createSocialHarness();
  const r = await h.call('GET', '/api/v1/feed?tab=following');
  assert.equal(r.status, 401, r.text);
  assert.equal(r.json.error.message, 'Sign in to continue.');
  // The trending feed does not.
  assert.equal((await h.call('GET', '/api/v1/feed?tab=trending')).status, 200);
});

test('a missing or unknown tab answers 400', async () => {
  const h = await createSocialHarness();
  for (const q of ['', '?tab=', '?tab=popular', '?tab=Trending', '?kind=unit-cell']) {
    const r = await h.call('GET', `/api/v1/feed${q}`, { as: 't8-reader' });
    assert.equal(r.status, 400, `${q}: ${r.text}`);
    assert.equal(r.json.error.message, 'The feed must be trending or following.');
  }
});

// ---------------------------------------------------------------- integration review (lane mcwsocial, 2026-12-03)

test('the trending feed reads the cache in rank order and never walks every published item', async () => {
  const h = await createSocialHarness();
  h.seedUser('ix-reader');
  for (let i = 0; i < 4; i += 1) {
    const item = await h.seedItem(`ix-owner-${i}`);
    like(h, 'ix-reader', item, h.clock.now - MIN);
  }
  await h.worker.scheduled({ scheduledTime: h.clock.now }, h.env);
  const raw = h.db.raw as unknown as { prepare(sql: string): any };
  const original = raw.prepare.bind(raw);
  const seen: string[] = [];
  raw.prepare = (sql: string) => {
    seen.push(sql);
    return original(sql);
  };
  try {
    for (const path of ['/api/v1/feed?tab=trending', '/api/v1/feed?tab=trending&kind=unit-cell&limit=2']) {
      const r = await h.call('GET', path);
      assert.equal(r.status, 200, r.text);
    }
  } finally {
    raw.prepare = original;
  }
  assert.equal(seen.length, 4);
  assert.equal(seen.filter((sql) => sql.includes('FROM browse_trending WHERE key = 1')).length, 2);
  assert.equal(seen.filter((sql) => sql.includes('FROM json_each(?) page CROSS JOIN items')).length, 2);
});
