// Package s2-collections: collections, the maker Collections and Likes tabs (DESIGN-SOCIAL 2.3,
// 3.7, 3.9).

import assert from 'node:assert/strict';
import { test } from 'node:test';
import { createSocialHarness } from './helpers/social-harness.ts';
import type { SocialHarness } from './helpers/social-harness.ts';

async function makeCollection(h: SocialHarness, as: string, body: Record<string, unknown>): Promise<any> {
  const r = await h.call('POST', '/api/v1/me/collections', { as, body });
  assert.equal(r.status, 201, r.text);
  return r.json.collection;
}

async function add(h: SocialHarness, as: string, cid: number, itemId: string): Promise<any> {
  const r = await h.call('PUT', `/api/v1/collections/${cid}/items/${itemId}`, { as });
  assert.equal(r.status, 200, r.text);
  return r.json;
}

test('a new collection is private, and another account and a signed-out visitor get 404', async () => {
  const h = await createSocialHarness();
  const c = await makeCollection(h, 'priv-owner', { name: '  Patch antennas  ', description: 'Line one\nLine two' });
  assert.equal(typeof c.id, 'number');
  assert.equal(c.name, 'Patch antennas');
  assert.equal(c.description, 'Line one\nLine two');
  assert.equal(c.is_public, false);
  assert.equal(c.is_default, false);
  assert.equal(c.locked_private, false);
  assert.equal(c.item_count, 0);
  assert.deepEqual(c.cover_item_ids, []);
  assert.deepEqual(c.owner, { id: h.publicId('priv-owner'), display_name: c.owner.display_name, level: 1 });
  assert.equal(c.created_at, new Date(h.clock.now).toISOString());
  const own = await h.call('GET', `/api/v1/collections/${c.id}`, { as: 'priv-owner' });
  assert.equal(own.status, 200, own.text);
  assert.deepEqual(own.json.items, []);
  assert.equal(own.json.next_cursor, null);
  for (const as of ['priv-other', undefined]) {
    const r = await h.call('GET', `/api/v1/collections/${c.id}`, as ? { as } : {});
    assert.deepEqual([r.status, r.json.error.message], [404, 'That collection does not exist.']);
  }
  for (const bad of ['0', 'abc', '99999', '1e3', '-1', '12345678901234567']) {
    const r = await h.call('GET', `/api/v1/collections/${bad}`);
    assert.deepEqual([r.status, r.json.error.message], [404, 'That collection does not exist.'], bad);
  }
  // A private collection of another account is unknown for changes too.
  const patch = await h.call('PATCH', `/api/v1/collections/${c.id}`, { as: 'priv-other', body: { name: 'Mine' } });
  assert.equal(patch.status, 404);
  const del = await h.call('DELETE', `/api/v1/collections/${c.id}`, { as: 'priv-other' });
  assert.equal(del.status, 404);
  const signedOut = await h.call('POST', '/api/v1/me/collections', { body: { name: 'X' } });
  assert.equal(signedOut.status, 401);
  const signedOutList = await h.call('GET', '/api/v1/me/collections');
  assert.equal(signedOutList.status, 401);
  // Listing one's own: an unverified account may read, not create.
  const token = await h.tokenFor('priv-unverified', { email_verified: false });
  assert.equal((await h.call('GET', '/api/v1/me/collections', { token })).status, 200);
  assert.equal((await h.call('POST', '/api/v1/me/collections', { token, body: { name: 'X' } })).status, 403);
});

test('a public collection lists its published designs newest first with a working cursor', async () => {
  const h = await createSocialHarness();
  const c = await makeCollection(h, 'pub-owner', { name: 'Public list', is_public: true });
  assert.equal(c.is_public, true);
  const ids: string[] = [];
  for (let i = 0; i < 5; i += 1) {
    const id = await h.seedItem('pub-maker');
    h.clock.now += 1_000;
    await add(h, 'pub-owner', c.id, id);
    ids.push(id);
  }
  // Two added in the same millisecond: ties broken by item id, descending.
  const tieA = await h.seedItem('pub-maker');
  const tieB = await h.seedItem('pub-maker');
  h.clock.now += 1_000;
  await add(h, 'pub-owner', c.id, tieA);
  await add(h, 'pub-owner', c.id, tieB);
  const expected = [...[tieA, tieB].sort().reverse(), ...[...ids].reverse()];
  const seen: string[] = [];
  let cursor: string | null = null;
  let pages = 0;
  do {
    const r = await h.call('GET', `/api/v1/collections/${c.id}?limit=3${cursor ? `&cursor=${encodeURIComponent(cursor)}` : ''}`);
    assert.equal(r.status, 200, r.text);
    assert.ok(r.json.items.length <= 3);
    seen.push(...r.json.items.map((i: any) => i.id));
    cursor = r.json.next_cursor;
    pages += 1;
  } while (cursor !== null && pages < 10);
  assert.deepEqual(seen, expected);
  assert.equal(pages, 3);
  const first = await h.call('GET', `/api/v1/collections/${c.id}`);
  assert.equal(first.json.collection.item_count, 7);
  assert.deepEqual(first.json.collection.cover_item_ids, expected.slice(0, 4));
  assert.equal(first.json.collection.locked_private, false);
  assert.ok(first.json.items[0].stats);
  const badCursor = await h.call('GET', `/api/v1/collections/${c.id}?cursor=nope`);
  assert.deepEqual([badCursor.status, badCursor.json.error.message], [400, 'The page cursor is not valid.']);
  const badLimit = await h.call('GET', `/api/v1/collections/${c.id}?limit=49`);
  assert.deepEqual([badLimit.status, badLimit.json.error.message], [400, 'The limit must be 1 to 48.']);
  const head = await h.call('HEAD', `/api/v1/collections/${c.id}`);
  assert.deepEqual([head.status, head.text], [200, '']);
});

test('PATCH renames and switches public, and only the owner may change it', async () => {
  const h = await createSocialHarness();
  const c = await makeCollection(h, 'patch-owner', { name: 'Draft' });
  h.clock.now += 5_000;
  const renamed = await h.call('PATCH', `/api/v1/collections/${c.id}`, { as: 'patch-owner', body: { name: 'Horns', description: 'Gain horns', is_public: true, extra: 1 } });
  assert.equal(renamed.status, 200, renamed.text);
  assert.equal(renamed.json.collection.name, 'Horns');
  assert.equal(renamed.json.collection.description, 'Gain horns');
  assert.equal(renamed.json.collection.is_public, true);
  assert.equal(renamed.json.collection.updated_at, new Date(h.clock.now).toISOString());
  const publicView = await h.call('GET', `/api/v1/collections/${c.id}`, { as: 'patch-other' });
  assert.equal(publicView.status, 200);
  for (const [method, path, body] of [
    ['PATCH', `/api/v1/collections/${c.id}`, { name: 'Taken' }],
    ['DELETE', `/api/v1/collections/${c.id}`, undefined],
    ['PUT', `/api/v1/collections/${c.id}/items/${await h.seedItem('patch-maker')}`, undefined],
    ['DELETE', `/api/v1/collections/${c.id}/items/${await h.seedItem('patch-maker')}`, undefined],
  ] as const) {
    const r = await h.call(method, path, { as: 'patch-other', body });
    assert.deepEqual([r.status, r.json.error.message], [403, 'Only the owner can change this collection.'], `${method} ${path}`);
  }
  const back = await h.call('PATCH', `/api/v1/collections/${c.id}`, { as: 'patch-owner', body: { is_public: false } });
  assert.deepEqual([back.json.collection.is_public, back.json.collection.name], [false, 'Horns']);
  const hiddenAgain = await h.call('GET', `/api/v1/collections/${c.id}`, { as: 'patch-other' });
  assert.equal(hiddenAgain.status, 404);
  const empty = await h.call('PATCH', `/api/v1/collections/${c.id}`, { as: 'patch-owner', body: { other: 1 } });
  assert.deepEqual([empty.status, empty.json.error.message], [400, 'Send a name, a description or is_public.']);
  const notBool = await h.call('PATCH', `/api/v1/collections/${c.id}`, { as: 'patch-owner', body: { is_public: 'yes' } });
  assert.deepEqual([notBool.status, notBool.json.error.message], [400, 'Use true or false for is_public.']);
  for (const key of ['__proto__', 'constructor', 'prototype']) {
    const r = await h.call('PATCH', `/api/v1/collections/${c.id}`, {
      as: 'patch-owner',
      rawBody: `{"${key}": {"x": 1}, "name": "Evil"}`,
      headers: { 'Content-Type': 'application/json' },
    });
    assert.deepEqual([r.status, r.json.error.message], [400, `The key "${key}" is not allowed.`], key);
  }
  const notObject = await h.call('PATCH', `/api/v1/collections/${c.id}`, { as: 'patch-owner', body: ['name'] });
  assert.equal(notObject.status, 400);
  assert.equal(h.db.raw.prepare('SELECT name FROM collections WHERE id = ?').get(c.id)?.name, 'Horns');
  // The default collection can be renamed and made public.
  const saved = await h.call('PUT', `/api/v1/items/${await h.seedItem('patch-maker')}/save`, { as: 'patch-owner' });
  const sid = saved.json.collection_ids[0];
  const savedPatch = await h.call('PATCH', `/api/v1/collections/${sid}`, { as: 'patch-owner', body: { name: 'Favourites', is_public: true } });
  assert.equal(savedPatch.status, 200, savedPatch.text);
  assert.deepEqual([savedPatch.json.collection.name, savedPatch.json.collection.is_public, savedPatch.json.collection.is_default], ['Favourites', true, true]);
});

test('an administrator-locked collection cannot be made public', async () => {
  const h = await createSocialHarness();
  const c = await makeCollection(h, 'lock-owner', { name: 'Locked', is_public: true });
  h.db.raw.prepare('UPDATE collections SET is_public = 0, locked_private = 1 WHERE id = ?').run(c.id);
  const r = await h.call('PATCH', `/api/v1/collections/${c.id}`, { as: 'lock-owner', body: { is_public: true } });
  assert.deepEqual([r.status, r.json.error.message], [403, 'An administrator made this collection private.']);
  const view = await h.call('GET', `/api/v1/collections/${c.id}`, { as: 'lock-owner' });
  assert.equal(view.json.collection.locked_private, true);
  assert.equal(view.json.collection.is_public, false);
  const rename = await h.call('PATCH', `/api/v1/collections/${c.id}`, { as: 'lock-owner', body: { name: 'Renamed' } });
  assert.equal(rename.status, 200, rename.text);
  assert.equal(rename.json.collection.is_public, false);
  assert.equal(h.count('SELECT is_public FROM collections WHERE id = ?', c.id), 0);
  const other = await h.call('GET', `/api/v1/collections/${c.id}`, { as: 'lock-other' });
  assert.equal(other.status, 404);
  // A collection that is public and somehow locked still reads as private to others.
  h.db.raw.prepare('UPDATE collections SET is_public = 1 WHERE id = ?').run(c.id);
  assert.equal((await h.call('GET', `/api/v1/collections/${c.id}`)).status, 404);
  assert.deepEqual((await h.call('GET', `/api/v1/makers/${h.publicId('lock-owner')}/collections`)).json.collections, []);
});

test('deleting a collection recomputes save_count of its designs in the same batch', async () => {
  const h = await createSocialHarness();
  const a = await h.seedItem('del-maker');
  const b = await h.seedItem('del-maker');
  const c = await makeCollection(h, 'del-owner', { name: 'To delete' });
  await add(h, 'del-owner', c.id, a);
  await add(h, 'del-owner', c.id, b);
  await h.call('PUT', `/api/v1/items/${b}/save`, { as: 'del-owner' });
  await h.call('PUT', `/api/v1/items/${a}/save`, { as: 'del-other' });
  assert.deepEqual([h.count('SELECT save_count FROM items WHERE id = ?', a), h.count('SELECT save_count FROM items WHERE id = ?', b)], [2, 1]);
  const batchesBefore = h.db.batches;
  const r = await h.call('DELETE', `/api/v1/collections/${c.id}`, { as: 'del-owner' });
  assert.deepEqual([r.status, r.json], [200, { ok: true }]);
  assert.equal(h.db.batches - batchesBefore, 1);
  assert.equal(h.count('SELECT save_count FROM items WHERE id = ?', a), 1);
  assert.equal(h.count('SELECT save_count FROM items WHERE id = ?', b), 1);
  assert.equal(h.count('SELECT COUNT(*) FROM collection_items WHERE collection_id = ?', c.id), 0);
  assert.equal(h.count('SELECT COUNT(*) FROM collections WHERE id = ?', c.id), 0);
  const again = await h.call('DELETE', `/api/v1/collections/${c.id}`, { as: 'del-owner' });
  assert.deepEqual([again.status, again.json.error.message], [404, 'That collection does not exist.']);
  // A failed batch leaves everything as it was.
  const d = await makeCollection(h, 'del-owner', { name: 'Kept' });
  await add(h, 'del-owner', d.id, a);
  h.db.failBatches = 1;
  const failed = await h.call('DELETE', `/api/v1/collections/${d.id}`, { as: 'del-owner' });
  assert.equal(failed.status, 500);
  assert.equal(h.count('SELECT COUNT(*) FROM collection_items WHERE collection_id = ?', d.id), 1);
  assert.equal(h.count('SELECT save_count FROM items WHERE id = ?', a), 2);
});

test('the Saved collection cannot be deleted', async () => {
  const h = await createSocialHarness();
  const id = await h.seedItem('def-maker');
  const saved = await h.call('PUT', `/api/v1/items/${id}/save`, { as: 'def-owner' });
  const sid = saved.json.collection_ids[0];
  const r = await h.call('DELETE', `/api/v1/collections/${sid}`, { as: 'def-owner' });
  assert.deepEqual([r.status, r.json.error.message], [400, 'The Saved collection cannot be deleted.']);
  assert.equal(h.count('SELECT COUNT(*) FROM collections WHERE id = ?', sid), 1);
  assert.equal(h.count('SELECT save_count FROM items WHERE id = ?', id), 1);
  // Its entries can still be removed one by one.
  const out = await h.call('DELETE', `/api/v1/collections/${sid}/items/${id}`, { as: 'def-owner' });
  assert.deepEqual(out.json, { collection_id: sid, item_id: id, saved: false, saves: 0 });
  const outAgain = await h.call('DELETE', `/api/v1/collections/${sid}/items/${id}`, { as: 'def-owner' });
  assert.deepEqual([outAgain.status, outAgain.json], [200, { collection_id: sid, item_id: id, saved: false, saves: 0 }]);
  const signedOut = await h.call('DELETE', `/api/v1/collections/${sid}`);
  assert.equal(signedOut.status, 401);
});

test('collection, name, description and item caps answer their sentences', async () => {
  const h = await createSocialHarness();
  for (const [body, message] of [
    [{}, 'The name must be text.'],
    [{ name: '' }, 'The name must be 1 to 60 characters long.'],
    [{ name: 'x'.repeat(61) }, 'The name must be 1 to 60 characters long.'],
    [{ name: 'ok', description: 'd'.repeat(501) }, 'The description must be 0 to 500 characters long.'],
    [{ name: 'ok', is_public: 1 }, 'Use true or false for is_public.'],
  ] as const) {
    const r = await h.call('POST', '/api/v1/me/collections', { as: 'cap-owner', body });
    assert.deepEqual([r.status, r.json.error.message], [400, message], JSON.stringify(body));
  }
  const max = await makeCollection(h, 'cap-owner', { name: 'n'.repeat(60), description: 'd'.repeat(500) });
  assert.equal(max.name.length, 60);
  // 100 collections per account.
  const insert = h.db.raw.prepare(
    `INSERT INTO collections (owner_uid, name, description, is_public, is_default, locked_private, created_at, updated_at)
     VALUES ('cap-owner', ?, '', 0, 0, 0, ?, ?)`,
  );
  for (let i = 0; i < 99; i += 1) insert.run(`Filler ${i}`, h.clock.now, h.clock.now);
  const over = await h.call('POST', '/api/v1/me/collections', { as: 'cap-owner', body: { name: 'One too many' } });
  assert.deepEqual([over.status, over.json.error.message], [400, 'You have the most collections allowed (100).']);
  assert.equal(h.count(`SELECT COUNT(*) FROM collections WHERE owner_uid = 'cap-owner'`), 100);
  // 500 designs per collection (entries added yesterday, so the daily limit does not apply).
  const fill = h.db.raw.prepare(`INSERT INTO collection_items (collection_id, item_id, owner_uid, added_at) VALUES (?, ?, 'cap-owner', ?)`);
  for (let i = 0; i < 500; i += 1) fill.run(max.id, `f${String(i).padStart(9, '0')}`, h.clock.now - 86_400_000);
  const item = await h.seedItem('cap-maker');
  const full = await h.call('PUT', `/api/v1/collections/${max.id}/items/${item}`, { as: 'cap-owner' });
  assert.deepEqual([full.status, full.json.error.message], [400, 'A collection holds at most 500 designs.']);
  assert.equal(h.count('SELECT save_count FROM items WHERE id = ?', item), 0);
  // The daily save limit applies to collection entries too.
  const day = await makeCollection(h, 'cap-saver', { name: 'Daily' });
  const ids: string[] = [];
  for (let i = 0; i < 51; i += 1) ids.push(await h.seedItem('cap-maker'));
  for (let i = 0; i < 50; i += 1) {
    h.clock.now += 3_000;
    await add(h, 'cap-saver', day.id, ids[i]);
  }
  h.clock.now += 3_000;
  const limited = await h.call('PUT', `/api/v1/collections/${day.id}/items/${ids[50]}`, { as: 'cap-saver' });
  assert.equal(limited.status, 429, limited.text);
  assert.equal(limited.json.error.message, 'You have used all 50 saves for today; the limit resets at 00:00 UTC.');
  assert.deepEqual([limited.json.error.limit, limited.json.error.used], [50, 50]);
  const viaSave = await h.call('PUT', `/api/v1/items/${ids[50]}/save`, { as: 'cap-saver' });
  assert.equal(viaSave.status, 429);
  // Adding one already there answers the same, without counting.
  const repeat = await h.call('PUT', `/api/v1/collections/${day.id}/items/${ids[0]}`, { as: 'cap-saver' });
  assert.deepEqual([repeat.status, repeat.json.saved], [200, true]);
  const tooBig = await h.call('POST', '/api/v1/me/collections', { as: 'cap-owner', rawBody: JSON.stringify({ name: 'x', description: 'd'.repeat(9000) }), headers: { 'Content-Type': 'application/json' } });
  assert.equal(tooBig.status, 413);
});

test('GET /me/collections?item= marks the collections holding that design', async () => {
  const h = await createSocialHarness();
  const id = await h.seedItem('pick-maker');
  const other = await h.seedItem('pick-maker');
  const a = await makeCollection(h, 'picker', { name: 'A' });
  h.clock.now += 1_000;
  const b = await makeCollection(h, 'picker', { name: 'B', is_public: true });
  h.clock.now += 1_000;
  await add(h, 'picker', b.id, id);
  const plain = await h.call('GET', '/api/v1/me/collections', { as: 'picker' });
  assert.equal(plain.status, 200, plain.text);
  assert.deepEqual(plain.json.collections.map((c: any) => c.name), ['B', 'A']);
  assert.ok(plain.json.collections.every((c: any) => !('has_item' in c)));
  const marked = await h.call('GET', `/api/v1/me/collections?item=${id}`, { as: 'picker' });
  assert.deepEqual(marked.json.collections.map((c: any) => [c.id, c.has_item]), [[b.id, true], [a.id, false]]);
  assert.deepEqual(marked.json.collections[0].cover_item_ids, [id]);
  assert.equal(marked.json.collections[0].item_count, 1);
  const none = await h.call('GET', `/api/v1/me/collections?item=${other}`, { as: 'picker' });
  assert.ok(none.json.collections.every((c: any) => c.has_item === false));
  const bad = await h.call('GET', '/api/v1/me/collections?item=NOT-AN-ID', { as: 'picker' });
  assert.equal(bad.status, 404);
  const fresh = await h.call('GET', '/api/v1/me/collections', { as: 'picker-new' });
  assert.deepEqual(fresh.json, { collections: [] });
});

test('a maker\'s collections tab lists public collections only', async () => {
  const h = await createSocialHarness();
  const priv = await makeCollection(h, 'tab-owner', { name: 'Private' });
  const made: number[] = [];
  for (let i = 0; i < 4; i += 1) {
    h.clock.now += 1_000;
    made.push((await makeCollection(h, 'tab-owner', { name: `Public ${i}`, is_public: true })).id);
  }
  // Two with the same updated_at: ties broken by id.
  h.db.raw.prepare('UPDATE collections SET updated_at = ? WHERE id IN (?, ?)').run(h.clock.now, made[2], made[3]);
  const pid = h.publicId('tab-owner');
  const seen: number[] = [];
  let cursor: string | null = null;
  let pages = 0;
  do {
    const r = await h.call('GET', `/api/v1/makers/${pid}/collections?limit=3${cursor ? `&cursor=${cursor}` : ''}`);
    assert.equal(r.status, 200, r.text);
    for (const c of r.json.collections) {
      assert.equal(c.is_public, true);
      assert.ok(!('description' in c));
      assert.equal(c.owner.id, pid);
    }
    seen.push(...r.json.collections.map((c: any) => c.id));
    cursor = r.json.next_cursor;
    pages += 1;
  } while (cursor !== null && pages < 5);
  assert.deepEqual(seen, [made[3], made[2], made[1], made[0]]);
  assert.ok(!seen.includes(priv.id));
  const own = await h.call('GET', `/api/v1/makers/${pid}/collections`, { as: 'tab-owner' });
  assert.equal(own.json.collections.length, 4);
  for (const bad of ['zzzzzzzzzz', 'NOT-AN-ID']) {
    const r = await h.call('GET', `/api/v1/makers/${bad}/collections`);
    assert.deepEqual([r.status, r.json.error.message], [404, 'That maker does not exist.']);
  }
  const badCursor = await h.call('GET', `/api/v1/makers/${pid}/collections?cursor=x`);
  assert.equal(badCursor.status, 400);
  const badLimit = await h.call('GET', `/api/v1/makers/${pid}/collections?limit=51`);
  assert.deepEqual([badLimit.status, badLimit.json.error.message], [400, 'The limit must be 1 to 50.']);
});

test('renaming a collection preserves changes made to its privacy and description since it was read', async (t) => {
  const h = await createSocialHarness();
  const as = 'editing-owner';
  const made = await makeCollection(h, as, { name: 'Visible collection', description: 'Original', is_public: true });
  const prepare = h.db.prepare.bind(h.db);
  t.mock.method(h.db, 'prepare', (sql: string) => {
    if (sql.startsWith('UPDATE collections SET name')) {
      h.db.raw.prepare("UPDATE collections SET description = 'Updated', is_public = 0 WHERE id = ?").run(made.id);
    }
    return prepare(sql);
  });
  const path = `/api/v1/collections/${made.id}`;
  const updated = await h.call('PATCH', path, { as, body: { name: 'Renamed collection' } });
  assert.equal(updated.status, 200, updated.text);
  const { name, description, is_public } = updated.json.collection;
  assert.deepEqual({ name, description, is_public }, { name: 'Renamed collection', description: 'Updated', is_public: false });
  assert.equal((await h.call('GET', path)).status, 404);
});

test('a maker\'s likes tab is public by default and 403 when likes_public is 0', async () => {
  const h = await createSocialHarness();
  const ids: string[] = [];
  for (let i = 0; i < 3; i += 1) {
    ids.push(await h.seedItem('likes-maker'));
    h.clock.now += 1_000;
    const r = await h.call('PUT', `/api/v1/items/${ids[i]}/like`, { as: 'likes-fan' });
    assert.equal(r.status, 200, r.text);
  }
  const pid = h.publicId('likes-fan');
  const page1 = await h.call('GET', `/api/v1/makers/${pid}/likes?limit=2`);
  assert.equal(page1.status, 200, page1.text);
  assert.deepEqual(page1.json.items.map((i: any) => i.id), [ids[2], ids[1]]);
  const page2 = await h.call('GET', `/api/v1/makers/${pid}/likes?limit=2&cursor=${encodeURIComponent(page1.json.next_cursor)}`);
  assert.deepEqual(page2.json.items.map((i: any) => i.id), [ids[0]]);
  assert.equal(page2.json.next_cursor, null);
  h.db.raw.prepare(`UPDATE users SET likes_public = 0 WHERE uid = 'likes-fan'`).run();
  for (const as of [undefined, 'likes-other']) {
    const r = await h.call('GET', `/api/v1/makers/${pid}/likes`, as ? { as } : {});
    assert.deepEqual([r.status, r.json.error.message], [403, 'This maker keeps their likes private.']);
  }
  const self = await h.call('GET', `/api/v1/makers/${pid}/likes`, { as: 'likes-fan' });
  assert.deepEqual([self.status, self.json.items.length], [200, 3]);
  const unknown = await h.call('GET', '/api/v1/makers/zzzzzzzzzz/likes');
  assert.deepEqual([unknown.status, unknown.json.error.message], [404, 'That maker does not exist.']);
});

test('hidden or removed designs drop out of collections and likes tabs and come back when restored', async () => {
  const h = await createSocialHarness();
  const keep = await h.seedItem('vanish-maker');
  const gone = await h.seedItem('vanish-maker');
  const c = await makeCollection(h, 'vanish-fan', { name: 'Shown', is_public: true });
  await add(h, 'vanish-fan', c.id, keep);
  h.clock.now += 1_000;
  await add(h, 'vanish-fan', c.id, gone);
  await h.call('PUT', `/api/v1/items/${keep}/like`, { as: 'vanish-fan' });
  await h.call('PUT', `/api/v1/items/${gone}/like`, { as: 'vanish-fan' });
  const pid = h.publicId('vanish-fan');
  const ids = async () => ({
    collection: (await h.call('GET', `/api/v1/collections/${c.id}`)).json,
    likes: (await h.call('GET', `/api/v1/makers/${pid}/likes`)).json.items.map((i: any) => i.id),
    tab: (await h.call('GET', `/api/v1/makers/${pid}/collections`)).json.collections[0],
    mine: (await h.call('GET', '/api/v1/me/collections', { as: 'vanish-fan' })).json.collections[0],
  });
  const before = await ids();
  assert.deepEqual(before.collection.items.map((i: any) => i.id), [gone, keep]);
  assert.deepEqual(before.likes.sort(), [gone, keep].sort());
  for (const status of ['hidden', 'removed']) {
    h.db.raw.prepare('UPDATE items SET status = ? WHERE id = ?').run(status, gone);
    const now = await ids();
    assert.deepEqual(now.collection.items.map((i: any) => i.id), [keep], status);
    assert.equal(now.collection.collection.item_count, 1);
    assert.deepEqual(now.collection.collection.cover_item_ids, [keep]);
    assert.deepEqual(now.likes, [keep]);
    assert.deepEqual([now.tab.item_count, now.mine.item_count], [1, 1]);
    // The relation rows stay, and the counters are frozen.
    assert.equal(h.count('SELECT COUNT(*) FROM likes WHERE item_id = ?', gone), 1);
    assert.equal(h.count('SELECT like_count FROM items WHERE id = ?', gone), 1);
    assert.equal(h.count('SELECT save_count FROM items WHERE id = ?', gone), 1);
  }
  h.db.raw.prepare(`UPDATE items SET status = 'published' WHERE id = ?`).run(gone);
  const after = await ids();
  assert.deepEqual(after.collection.items.map((i: any) => i.id), [gone, keep]);
  assert.equal(after.collection.collection.item_count, 2);
  assert.deepEqual(after.likes.sort(), [gone, keep].sort());
});

test('no answer contains a uid', async () => {
  const h = await createSocialHarness();
  const owner = 'uid-secret-owner-7c1';
  const fan = 'uid-secret-fan-9d2';
  h.seedUser(owner, 0, 'Design Owner');
  h.seedUser(fan, 0, 'Design Fan');
  const id = await h.seedItem(owner);
  const texts: string[] = [];
  const call = async (method: string, path: string, opts: Parameters<SocialHarness['call']>[2] = {}) => {
    const r = await h.call(method, path, opts);
    texts.push(r.text);
    return r;
  };
  await call('PUT', `/api/v1/items/${id}/like`, { as: fan });
  const saved = await call('PUT', `/api/v1/items/${id}/save`, { as: fan });
  const cid = saved.json.collection_ids[0];
  const made = await call('POST', '/api/v1/me/collections', { as: fan, body: { name: 'Shared', is_public: true } });
  await call('PUT', `/api/v1/collections/${made.json.collection.id}/items/${id}`, { as: fan });
  await call('PATCH', `/api/v1/collections/${cid}`, { as: fan, body: { is_public: true } });
  await call('GET', `/api/v1/collections/${cid}`);
  await call('GET', `/api/v1/collections/${cid}`, { as: fan });
  await call('GET', `/api/v1/me/collections?item=${id}`, { as: fan });
  await call('GET', `/api/v1/makers/${h.publicId(fan)}/collections`);
  await call('GET', `/api/v1/makers/${h.publicId(fan)}/likes`);
  await call('PATCH', `/api/v1/collections/${cid}`, { as: owner, body: { name: 'x' } });
  await call('DELETE', `/api/v1/collections/${made.json.collection.id}/items/${id}`, { as: fan });
  await call('DELETE', `/api/v1/collections/${made.json.collection.id}`, { as: fan });
  await call('DELETE', `/api/v1/items/${id}/save`, { as: fan });
  await call('DELETE', `/api/v1/items/${id}/like`, { as: fan });
  await call('PUT', `/api/v1/items/${id}/like`, { as: owner });
  assert.equal(texts.length, 16);
  for (const text of texts) {
    for (const uid of [owner, fan]) assert.ok(!text.includes(uid), `an answer contains ${uid}: ${text.slice(0, 200)}`);
    assert.ok(!text.includes('owner_uid'), text.slice(0, 200));
  }
});

// ---------------------------------------------------------------- abuse review (lane mcwsocial, 2026-12-03)

test('a private collection id used as the maker collections cursor answers like a missing one', async () => {
  const h = await createSocialHarness();
  await makeCollection(h, 'cur-owner', { name: 'Public old', is_public: true });
  h.clock.now += 1_000;
  const secret = await makeCollection(h, 'cur-owner', { name: 'Secret', is_public: false });
  const pid = h.publicId('cur-owner');
  for (const as of ['cur-spy', undefined]) {
    const probe = await h.call('GET', `/api/v1/makers/${pid}/collections?cursor=${secret.id}`, as ? { as } : {});
    const missing = await h.call('GET', `/api/v1/makers/${pid}/collections?cursor=999999`, as ? { as } : {});
    assert.deepEqual([probe.status, probe.json], [missing.status, missing.json]);
    assert.equal(probe.status, 400);
  }
});

test('deleting a 120-design collection recounts every design in one three-statement batch', async () => {
  const { deleteCollection } = await import('../src/social/collections.ts');
  const h = await createSocialHarness();
  const big = await makeCollection(h, 'big-fan', { name: 'Big' });
  const other = await makeCollection(h, 'big-fan', { name: 'Other' });
  const ids: string[] = [];
  for (let i = 0; i < 120; i += 1) ids.push(await h.seedItem('big-owner'));
  const put = h.db.raw.prepare('INSERT INTO collection_items (collection_id, item_id, owner_uid, added_at) VALUES (?, ?, ?, ?)');
  for (const id of ids) put.run(big.id, id, 'big-fan', h.clock.now);
  // The first design is also in a second collection of the same account and in one of another account.
  put.run(other.id, ids[0], 'big-fan', h.clock.now);
  const third = await makeCollection(h, 'big-other', { name: 'Theirs' });
  put.run(third.id, ids[1], 'big-other', h.clock.now);
  h.db.raw.prepare('UPDATE items SET save_count = 7 WHERE id IN (SELECT item_id FROM collection_items)').run();
  const row = h.db.raw.prepare('SELECT * FROM collections WHERE id = ?').get(big.id) as any;
  const db = h.db as any;
  let largest = 0;
  const counting = {
    prepare: (sql: string) => db.prepare(sql),
    batch: (statements: unknown[]) => {
      largest = Math.max(largest, statements.length);
      return db.batch(statements);
    },
  };
  await deleteCollection(counting as any, row);
  assert.equal(largest, 3);
  assert.equal(h.count('SELECT COUNT(*) FROM collections WHERE id = ?', big.id), 0);
  assert.equal(h.count('SELECT COUNT(*) FROM collection_items WHERE collection_id = ?', big.id), 0);
  assert.equal(h.count('SELECT save_count FROM items WHERE id = ?', ids[0]), 1);
  assert.equal(h.count('SELECT save_count FROM items WHERE id = ?', ids[1]), 1);
  assert.equal(h.count('SELECT COUNT(*) FROM items WHERE id NOT IN (?, ?) AND save_count != 0', ids[0], ids[1]), 0);
});

// ---------------------------------------------------------------- integration review (lane mcwsocial, 2026-12-03)

test('the maker collections cursor survives a change to the last collection of a page', async () => {
  const h = await createSocialHarness();
  const made: number[] = [];
  for (let i = 0; i < 5; i += 1) {
    h.clock.now += 1_000;
    made.push((await makeCollection(h, 'cur2-owner', { name: `Public ${i}`, is_public: true })).id);
  }
  const pid = h.publicId('cur2-owner');
  const first = await h.call('GET', `/api/v1/makers/${pid}/collections?limit=2`);
  assert.equal(first.status, 200, first.text);
  assert.deepEqual(first.json.collections.map((c: any) => c.id), [made[4], made[3]]);
  assert.match(first.json.next_cursor, /^\d+\.\d+$/);
  // Between two page loads the owner changes the last collection of the page and deletes the other one.
  h.db.raw.prepare('UPDATE collections SET updated_at = ? WHERE id = ?').run(h.clock.now + 60_000, made[3]);
  h.db.raw.prepare('DELETE FROM collections WHERE id = ?').run(made[4]);
  const seen: number[] = [];
  let cursor: string | null = first.json.next_cursor;
  for (let page = 0; cursor !== null && page < 5; page += 1) {
    const r = await h.call('GET', `/api/v1/makers/${pid}/collections?limit=2&cursor=${encodeURIComponent(cursor)}`);
    assert.equal(r.status, 200, r.text);
    seen.push(...r.json.collections.map((c: any) => c.id));
    cursor = r.json.next_cursor;
  }
  assert.deepEqual(seen, [made[2], made[1], made[0]]);
});
