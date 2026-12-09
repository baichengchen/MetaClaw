// Package s2-collections in local workerd (Miniflare): real D1 and R2 bindings, every migration,
// no network.

import assert from 'node:assert/strict';
import { test } from 'node:test';
import { startSocialWorkerd } from './helpers/social-workerd.ts';

test('like, save and a collection page work on local workerd', async () => {
  const w = await startSocialWorkerd([{ file: new URL('../src/social/collections-routes.ts', import.meta.url), exportName: 'COLLECTION_ROUTES' }]);
  try {
    // Two accounts sign in; a design of the first is seeded directly.
    for (const uid of ['wd-owner', 'wd-fan']) assert.equal((await w.call('GET', '/api/v1/me', { as: uid })).status, 200);
    const now = Date.now();
    await w.db
      .prepare(
        `INSERT INTO items (id, owner_uid, kind, schema, title, description, tags, license, summary, payload_bytes,
           has_thumbnail, remix_of, status, downloads, created_at, updated_at)
         VALUES ('wd00000001', 'wd-owner', 'unit-cell', 'metahz.unit-cell-project/1', 'Workerd design', '', '[]', 'CC-BY-4.0', '{}', 10,
           0, NULL, 'published', 0, ?, ?)`,
      )
      .bind(now, now)
      .run();
    const own = await w.call('PUT', '/api/v1/items/wd00000001/like', { as: 'wd-owner' });
    assert.equal(own.status, 400, own.text);
    const like = await w.call('PUT', '/api/v1/items/wd00000001/like', { as: 'wd-fan' });
    assert.deepEqual([like.status, like.json], [200, { liked: true, likes: 1 }]);
    const again = await w.call('PUT', '/api/v1/items/wd00000001/like', { as: 'wd-fan' });
    assert.deepEqual(again.json, { liked: true, likes: 1 });
    const save = await w.call('PUT', '/api/v1/items/wd00000001/save', { as: 'wd-fan' });
    assert.equal(save.status, 200, save.text);
    assert.equal(save.json.saves, 1);
    const cid = save.json.collection_ids[0];
    const made = await w.call('POST', '/api/v1/me/collections', { as: 'wd-fan', body: { name: 'Bench', is_public: true } });
    assert.equal(made.status, 201, made.text);
    const put = await w.call('PUT', `/api/v1/collections/${made.json.collection.id}/items/wd00000001`, { as: 'wd-fan' });
    assert.deepEqual([put.status, put.json.saves], [200, 1]);
    const page = await w.call('GET', `/api/v1/collections/${made.json.collection.id}`);
    assert.equal(page.status, 200, page.text);
    assert.equal(page.json.collection.item_count, 1);
    assert.deepEqual(page.json.items.map((i: any) => i.id), ['wd00000001']);
    assert.deepEqual([page.json.items[0].stats.likes, page.json.items[0].stats.saves], [1, 1]);
    const privateSaved = await w.call('GET', `/api/v1/collections/${cid}`);
    assert.equal(privateSaved.status, 404);
    const counters = await w.db.prepare(`SELECT like_count, save_count FROM items WHERE id = 'wd00000001'`).first();
    assert.deepEqual({ ...counters }, { like_count: 1, save_count: 1 });
    const del = await w.call('DELETE', `/api/v1/collections/${made.json.collection.id}`, { as: 'wd-fan' });
    assert.deepEqual([del.status, del.json], [200, { ok: true }]);
    const unsave = await w.call('DELETE', '/api/v1/items/wd00000001/save', { as: 'wd-fan' });
    assert.deepEqual(unsave.json, { saved: false, saves: 0, collection_ids: [] });
    for (const text of [like.text, save.text, made.text, page.text]) assert.ok(!text.includes('wd-fan') && !text.includes('wd-owner'));
  } finally {
    await w.stop();
  }
});
