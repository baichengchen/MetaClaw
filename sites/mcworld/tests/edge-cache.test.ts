import assert from 'node:assert/strict';
import { test } from 'node:test';
import type { EdgeCache } from '../src/edge-cache.ts';
import { IMMUTABLE_CACHE } from '../src/http.ts';
import { createHarness } from './helpers/harness.ts';

function testCache() {
  let now = 0;
  const snapshots = new Map<string, { expiry: number; status: number; headers: Headers; bytes: ArrayBuffer }>();
  let lookups = 0;
  const cache: EdgeCache = {
    async match(request) {
      lookups += 1;
      const snapshot = snapshots.get(String((request as Request).url));
      if (!snapshot || now >= snapshot.expiry) return undefined;
      return new Response(snapshot.bytes, snapshot);
    },
    async put(request, response) {
      const headers = new Headers(response.headers);
      const control = headers.get('Cache-Control') ?? '';
      const seconds = Number(/s-maxage=(\d+)/.exec(control)?.[1] ?? /max-age=(\d+)/.exec(control)?.[1]);
      snapshots.set(String((request as Request).url), {
        expiry: now + seconds * 1_000, headers, status: response.status, bytes: await response.arrayBuffer(),
      });
    },
  };
  return { cache, snapshots, advance: (ms: number) => { now += ms; }, lookups: () => lookups };
}

test('public answers share an edge object across origins and expire after a write', async () => {
  const edge = testCache();
  const h = await createHarness({ edgeCache: edge.cache });
  const id = await h.seedItem('cache-maker');
  const path = `/api/v1/items/${id}`;
  const first = await h.call('GET', path, { origin: 'https://metahz.ai' });
  assert.equal(first.headers.get('Access-Control-Allow-Origin'), 'https://metahz.ai');
  assert.match(first.headers.get('Cache-Control') ?? '', /s-maxage=30/);
  assert.match(first.headers.get('Vary') ?? '', /Authorization/);
  const edgeCopy = [...edge.snapshots.values()][0];
  assert.equal(edgeCopy.headers.get('Access-Control-Allow-Origin'), null);
  h.db.raw.prepare("UPDATE items SET status = 'hidden' WHERE id = ?").run(id);

  const hot = await h.call('GET', path, { origin: 'http://localhost:8080' });
  assert.deepEqual(hot.json, first.json);
  assert.equal(hot.headers.get('Access-Control-Allow-Origin'), 'http://localhost:8080');
  assert.equal((await h.call('HEAD', path)).text, '');

  const previous = edge.lookups();
  const owner = await h.call('GET', path, { as: 'cache-maker' });
  assert.equal(owner.json.item.status, 'hidden');
  assert.match(owner.headers.get('Cache-Control') ?? '', /no-store/);
  assert.equal((await h.call('GET', path, { headers: { Cookie: 'session=user' } })).status, 404);
  assert.equal((await h.call('GET', path, { headers: { Authorization: '' } })).status, 404);
  assert.equal(edge.lookups(), previous);

  edge.advance(30_000);
  assert.equal((await h.call('GET', path)).status, 404);
  assert.equal(edge.snapshots.size, 1, '404 is never stored');
});

test('immutable part bytes stay at the edge while the public image can still be revoked', async () => {
  const edge = testCache();
  const h = await createHarness({ edgeCache: edge.cache });
  const id = await h.seedItem('official-part', { thumbnail: true });
  h.db.raw.prepare('UPDATE items SET library = 1 WHERE id = ?').run(id);
  const path = `/api/v1/items/${id}/thumbnail?v=0`;
  const first = await h.call('GET', path);
  assert.equal(first.status, 200);
  assert.match(first.headers.get('Cache-Control') ?? '', /s-maxage=60/);
  const bytes = [...edge.snapshots.entries()].find(([key]) => key.includes('/image/'))?.[1];
  assert.equal(bytes?.headers.get('Cache-Control'), IMMUTABLE_CACHE);

  await h.r2.delete(`items/${id}/thumbnail.png`);
  edge.advance(60_000);
  const warm = await h.call('GET', path);
  assert.equal(warm.headers.get('Content-Type'), 'image/png');
  assert.equal(warm.text, first.text);
  h.db.raw.prepare("UPDATE items SET status = 'hidden' WHERE id = ?").run(id);
  edge.advance(60_000);
  assert.equal((await h.call('GET', path)).status, 404);
});

test('likes and collections stop being public as soon as their owner makes them private', async () => {
  const edge = testCache();
  const h = await createHarness({ edgeCache: edge.cache });
  const owner = { as: 'private-maker' };
  const item = await h.seedItem('other-maker');
  const account = await h.call('GET', '/api/v1/me', owner);
  const maker = `/api/v1/makers/${account.json.account.public_id}`;
  const likes = `${maker}/likes`;
  const collections = `${maker}/collections`;
  assert.equal((await h.call('PUT', `/api/v1/items/${item}/like`, owner)).status, 200);
  const created = await h.call('POST', '/api/v1/me/collections', { ...owner, body: { name: 'Shared designs', is_public: true } });
  assert.equal(created.status, 201, created.text);
  const collection = `/api/v1/collections/${created.json.collection.id}`;
  assert.equal((await h.call('PUT', `${collection}/items/${item}`, owner)).status, 200);

  assert.equal((await h.call('GET', likes)).json.items[0].id, item);
  assert.equal((await h.call('GET', collections)).json.collections[0].id, created.json.collection.id);
  assert.equal((await h.call('GET', collection)).json.items[0].id, item);
  assert.equal((await h.call('PUT', '/api/v1/me/social', { ...owner, body: { likes_public: false } })).status, 200);
  assert.equal((await h.call('PATCH', collection, { ...owner, body: { is_public: false } })).status, 200);

  assert.equal((await h.call('GET', likes)).status, 403);
  assert.deepEqual((await h.call('GET', collections)).json.collections, []);
  assert.equal((await h.call('GET', collection)).status, 404);
  assert.equal((await h.call('GET', likes, owner)).json.items[0].id, item);
  assert.equal((await h.call('GET', collection, owner)).json.items[0].id, item);
  assert.equal(edge.lookups(), 0);
  assert.equal(edge.snapshots.size, 0);
});

test('a request that carries a ticket and a no-store reload cannot fill a public cache', async () => {
  const edge = testCache();
  const h = await createHarness({ edgeCache: edge.cache });
  assert.equal((await h.call('GET', '/api/v1/levels?ticket=do-not-cache')).status, 200);
  assert.equal((await h.call('GET', '/api/v1/levels', { headers: { 'Cache-Control': 'no-store' } })).status, 200);
  assert.equal(edge.lookups(), 0);
  assert.equal(edge.snapshots.size, 0);
});
