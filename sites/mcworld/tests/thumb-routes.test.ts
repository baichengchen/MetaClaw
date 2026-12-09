// DESIGN-THUMBS 1.6 and 5: the image routes in router mode (before MOUNT-THUMBS.patch) and mounted mode.
import assert from 'node:assert/strict';
import { test } from 'node:test';
import { assertSafeSvg } from '../../../demos/metaRayBan_antenna/site/lib/mcworld/thumbs/shared.ts';
import { RASTER_SENTENCES } from '../src/thumbs/raster-check.ts';
import { THUMB_SENTENCES } from '../src/thumbs/routes.ts';
import { pngFile, webpVp8, webpVp8l } from './helpers/thumb-fixtures.ts';
import { createThumbHarness } from './helpers/thumb-harness.ts';
import type { ThumbHarness } from './helpers/thumb-harness.ts';

const SVG = 'image/svg+xml; charset=utf-8';
const SVG_CSP = "default-src 'none'; style-src 'none'; img-src 'none'; sandbox";
const keysOf = (h: ThumbHarness, id: string) => [...h.r2.objects.keys()].filter((k) => k.startsWith(`items/${id}/`) && /\/(thumbnail|cover)\./.test(k)).sort();

async function put(h: ThumbHarness, path: string, as: string | null, bytes: Uint8Array, type = 'image/webp') {
  return h.call('PUT', path, { ...(as ? { as } : {}), rawBody: bytes as Uint8Array<ArrayBuffer>, headers: { 'Content-Type': type } });
}

test('a published row without a stored image is served the generated SVG on the fly (no R2 write); hidden, removed and unknown are 404', async () => {
  const h = await createThumbHarness();
  const id = await h.seedKindItem('owner', { kind: 'unit-cell', file: '{}', summary: { Period: '5 mm' } });
  const hidden = await h.seedKindItem('owner', { kind: 'unit-cell', file: '{}', status: 'hidden' });
  const removed = await h.seedKindItem('owner', { kind: 'unit-cell', file: '{}', status: 'removed' });
  const puts = h.r2.puts;
  const r = await h.call('GET', `/api/v1/items/${id}/thumbnail`, { origin: 'https://metahz.ai' });
  assert.equal(r.status, 200);
  assert.equal(r.headers.get('Content-Type'), SVG);
  assert.equal(r.headers.get('X-Content-Type-Options'), 'nosniff');
  assert.equal(r.headers.get('Content-Security-Policy'), SVG_CSP);
  assert.equal(r.headers.get('Content-Disposition'), 'inline; filename="thumbnail.svg"');
  assert.equal(r.headers.get('Cache-Control'), 'public, max-age=0, s-maxage=60, must-revalidate');
  assert.equal(r.headers.get('Access-Control-Allow-Origin'), 'https://metahz.ai');
  assertSafeSvg(r.text);
  assert.equal(h.r2.puts, puts, 'serving the fallback writes nothing');
  assert.equal(h.count('SELECT has_thumbnail FROM items WHERE id = ?', id), 0);
  const head = await h.send('HEAD', `/api/v1/items/${id}/thumbnail`, {});
  assert.equal(head.status, 200);
  assert.equal(head.headers.get('Content-Type'), SVG);
  assert.equal((await head.arrayBuffer()).byteLength, 0);
  for (const other of [hidden, removed, 'zzzzzzzzzz', 'not-an-id']) {
    assert.equal((await h.call('GET', `/api/v1/items/${other}/thumbnail`)).status, 404, other);
    assert.equal((await h.call('GET', `/api/v1/items/${other}/thumbnail`, { as: 'owner' })).status, 404, other);
  }
});

test('a stored image is served with its type and a short, revocable public cache', async () => {
  const h = await createThumbHarness();
  const png = pngFile({ width: 64, height: 48 });
  const real = await h.seedKindItem('owner', { kind: 'foreign-stl', fileName: 'p.stl', file: 'solid x\nendsolid x\n', hasThumbnail: 1, thumbnailType: 'png', thumbnailSource: 'client', thumbnailRev: 3 });
  await h.r2.put(`items/${real}/thumbnail.png`, png);
  const current = await h.call('GET', `/api/v1/items/${real}/thumbnail?v=3`);
  assert.equal(current.status, 200);
  assert.equal(current.headers.get('Content-Type'), 'image/png');
  assert.equal(current.headers.get('Content-Security-Policy'), "default-src 'none'");
  assert.equal(current.headers.get('Cache-Control'), 'public, max-age=0, s-maxage=60, must-revalidate');
  const older = await h.send('GET', `/api/v1/items/${real}/thumbnail?v=2`, {});
  assert.equal(older.headers.get('Cache-Control'), current.headers.get('Cache-Control'));
  assert.deepEqual(new Uint8Array(await older.arrayBuffer()), png);
  // A pre-0007 row (has_thumbnail = 1, no type) is its PNG.
  const legacy = await h.seedKindItem('owner', { kind: 'unit-cell', file: '{}', hasThumbnail: 1 });
  await h.r2.put(`items/${legacy}/thumbnail.png`, png);
  const served = await h.send('GET', `/api/v1/items/${legacy}/thumbnail`, {});
  assert.equal(served.headers.get('Content-Type'), 'image/png');
  assert.deepEqual(new Uint8Array(await served.arrayBuffer()), png);
});

test('PUT and DELETE thumbnail: owner only, checked, counted, one key kept, item answer with the new revision', async () => {
  const h = await createThumbHarness();
  const id = await h.seedKindItem('owner', { kind: 'unit-cell', file: '{}', hasThumbnail: 1, thumbnailType: 'png', thumbnailSource: 'client', thumbnailRev: 1 });
  await h.r2.put(`items/${id}/thumbnail.png`, pngFile());
  const removedId = await h.seedKindItem('owner', { kind: 'unit-cell', file: '{}', status: 'removed' });
  const path = `/api/v1/items/${id}/thumbnail`;
  const webp = webpVp8(800, 600);
  assert.equal((await put(h, path, null, webp)).status, 401);
  assert.equal((await put(h, path, 'stranger', webp)).status, 403);
  assert.equal((await put(h, `/api/v1/items/${removedId}/thumbnail`, 'owner', webp)).status, 404);
  const wrongType = await put(h, path, 'owner', webp, 'image/jpeg');
  assert.equal(wrongType.status, 400);
  assert.equal(wrongType.json.error.message, RASTER_SENTENCES.type);
  const polyglot = await put(h, path, 'owner', pngFile({ tail: new TextEncoder().encode('<script>') }), 'image/png');
  assert.equal(polyglot.status, 400);
  assert.equal(polyglot.json.error.message, RASTER_SENTENCES.damaged);
  const tooBig = await put(h, path, 'owner', new Uint8Array(256 * 1024 + 1));
  assert.equal(tooBig.status, 413);
  assert.deepEqual(keysOf(h, id), [`items/${id}/thumbnail.png`]);

  const ok = await put(h, path, 'owner', webp);
  assert.equal(ok.status, 200, ok.text);
  assert.equal(ok.json.item.thumbnail_url, `/api/v1/items/${id}/thumbnail?v=2`);
  assert.equal(ok.json.item.cover_url, null);
  assert.deepEqual(keysOf(h, id), [`items/${id}/thumbnail.webp`]);
  assert.deepEqual(h.r2.objects.get(`items/${id}/thumbnail.webp`)?.bytes, webp);
  assert.deepEqual(h.row('SELECT thumbnail_type, thumbnail_source, thumbnail_generator, image_changes FROM items WHERE id = ?', id),
    { thumbnail_type: 'webp', thumbnail_source: 'client', thumbnail_generator: null, image_changes: 1 });
  const served = await h.send('GET', `/api/v1/items/${id}/thumbnail?v=2`, {});
  assert.equal(served.headers.get('Content-Type'), 'image/webp');
  assert.deepEqual(new Uint8Array(await served.arrayBuffer()), webp);

  const reset = await h.call('DELETE', path, { as: 'owner' });
  assert.equal(reset.status, 200, reset.text);
  assert.equal(reset.json.item.thumbnail_url, `/api/v1/items/${id}/thumbnail?v=3`);
  assert.deepEqual(keysOf(h, id), [`items/${id}/thumbnail.svg`]);
  assert.deepEqual(h.row('SELECT thumbnail_type, thumbnail_source, thumbnail_generator FROM items WHERE id = ?', id),
    { thumbnail_type: 'svg', thumbnail_source: 'generated', thumbnail_generator: 1 });
  assertSafeSvg(new TextDecoder().decode(h.r2.objects.get(`items/${id}/thumbnail.svg`)!.bytes));
  assert.equal((await h.call('DELETE', path, { as: 'stranger' })).status, 403);
  assert.equal((await h.call('DELETE', path)).status, 401);
});

test('the owner may change the pictures of an item at most 50 times', async () => {
  const h = await createThumbHarness();
  const id = await h.seedKindItem('owner', { kind: 'unit-cell', file: '{}' });
  h.db.raw.prepare('UPDATE items SET image_changes = 49 WHERE id = ?').run(id);
  assert.equal((await put(h, `/api/v1/items/${id}/thumbnail`, 'owner', webpVp8l(64, 48))).status, 200);
  const capped = await put(h, `/api/v1/items/${id}/thumbnail`, 'owner', webpVp8l(80, 60));
  assert.equal(capped.status, 400);
  assert.equal(capped.json.error.message, THUMB_SENTENCES.tooManyChanges);
  const cover = await put(h, `/api/v1/items/${id}/cover`, 'owner', webpVp8(800, 600));
  assert.equal(cover.status, 400);
  assert.equal(cover.json.error.message, THUMB_SENTENCES.tooManyChanges);
  assert.deepEqual(keysOf(h, id), [`items/${id}/thumbnail.webp`]);
  assert.equal(h.count('SELECT image_changes FROM items WHERE id = ?', id), 50);
});

test('covers: owner PUT (4:3), public GET, owner DELETE, administrator remove-cover', async () => {
  const h = await createThumbHarness();
  const id = await h.seedKindItem('owner', { kind: 'foreign-step', fileName: 'a.step', file: 'ISO-10303-21;' });
  const path = `/api/v1/items/${id}/cover`;
  assert.equal((await h.call('GET', path)).status, 404);
  const square = await put(h, path, 'owner', webpVp8(800, 800));
  assert.equal(square.status, 400);
  assert.equal(square.json.error.message, RASTER_SENTENCES.coverAspect);
  assert.equal((await put(h, path, 'stranger', webpVp8(800, 600))).status, 403);
  const png = pngFile({ width: 1600, height: 1200 });
  const set = await put(h, path, 'owner', png, 'image/png');
  assert.equal(set.status, 200, set.text);
  assert.equal(set.json.item.cover_url, `/api/v1/items/${id}/cover?v=1`);
  const got = await h.send('GET', `/api/v1/items/${id}/cover?v=1`, {});
  assert.equal(got.status, 200);
  assert.equal(got.headers.get('Content-Type'), 'image/png');
  assert.equal(got.headers.get('Cache-Control'), 'public, max-age=0, s-maxage=60, must-revalidate');
  assert.deepEqual(new Uint8Array(await got.arrayBuffer()), png);
  const replaced = await put(h, path, 'owner', webpVp8(800, 600));
  assert.equal(replaced.json.item.cover_url, `/api/v1/items/${id}/cover?v=2`);
  assert.deepEqual(keysOf(h, id), [`items/${id}/cover.webp`]);
  const cleared = await h.call('DELETE', path, { as: 'owner' });
  assert.equal(cleared.status, 200);
  assert.equal(cleared.json.item.cover_url, null);
  assert.deepEqual(keysOf(h, id), []);
  assert.equal((await h.call('GET', path)).status, 404);

  await put(h, path, 'owner', webpVp8(800, 600));
  const removeCover = `/api/v1/admin/items/${id}/remove-cover`;
  assert.equal((await h.call('POST', removeCover)).status, 401);
  const refused = await h.call('POST', removeCover, { as: 'owner' });
  assert.equal(refused.status, 403);
  assert.equal(refused.json.error.message, THUMB_SENTENCES.admin);
  const removed = await h.call('POST', removeCover, { as: 'admin-1' });
  assert.equal(removed.status, 200);
  assert.deepEqual(removed.json, { ok: true });
  assert.deepEqual(keysOf(h, id), []);
  assert.equal(h.row('SELECT cover_type FROM items WHERE id = ?', id)?.cover_type, null);
  assert.equal((await h.call('POST', `/api/v1/admin/items/zzzzzzzzzz/remove-cover`, { as: 'admin-1' })).status, 404);
});

test('the administrator backfill route: administrators only, validated body, dry run writes nothing', async () => {
  const h = await createThumbHarness();
  const a = await h.seedKindItem('owner', { kind: 'unit-cell', file: '{}' });
  const b = await h.seedKindItem('owner', { kind: 'foreign-spice', fileName: 'a.cir', file: 'R1 a b 1k\n' });
  const path = '/api/v1/admin/thumbnails/backfill';
  assert.equal((await h.call('POST', path, { body: { dry_run: true } })).status, 401);
  assert.equal((await h.call('POST', path, { as: 'owner', body: { dry_run: true } })).status, 403);
  for (const body of [{}, { dry_run: 'yes' }, { dry_run: true, limit: 51 }, { dry_run: true, limit: 0 }, { dry_run: true, after: 'x' }, { dry_run: true, regenerate_below: -1 }, { dry_run: true, check_objects: 1 }]) {
    assert.equal((await h.call('POST', path, { as: 'admin-1', body })).status, 400, JSON.stringify(body));
  }
  const puts = h.r2.puts;
  const dry = await h.call('POST', path, { as: 'admin-1', body: { dry_run: true, limit: 50 } });
  assert.equal(dry.status, 200, dry.text);
  assert.deepEqual(dry.json.candidates.map((c: { id: string }) => c.id).sort(), [a, b].sort());
  assert.ok(dry.json.candidates.every((c: { reason: string }) => c.reason === 'missing'));
  assert.equal(dry.json.written, 0);
  assert.equal(dry.json.next_after, null);
  assert.equal(h.r2.puts, puts);
  const applied = await h.call('POST', path, { as: 'admin-1', body: { dry_run: false, limit: 1 } });
  assert.equal(applied.json.written, 1);
  assert.equal(applied.json.next_after, [a, b].sort()[0]);
  const rest = await h.call('POST', path, { as: 'admin-1', body: { dry_run: false, after: applied.json.next_after } });
  assert.equal(rest.json.written, 1);
  assert.equal((await h.call('POST', path, { as: 'admin-1', body: { dry_run: false } })).json.written, 0);
});

test('mounted: item answers carry thumbnail_url and cover_url, and deleting an item removes all five image keys', async (t) => {
  const h = await createThumbHarness();
  if (h.mode !== 'mounted') {
    t.skip('needs MOUNT-THUMBS.patch (toItem and deleteItemObjects)');
    return;
  }
  const id = await h.seedKindItem('owner', { kind: 'unit-cell', file: '{}' });
  const listed = await h.call('GET', `/api/v1/items/${id}`);
  assert.equal(listed.json.item.thumbnail_url, `/api/v1/items/${id}/thumbnail?v=0`);
  assert.equal(listed.json.item.cover_url, null);
  await put(h, `/api/v1/items/${id}/thumbnail`, 'owner', webpVp8(64, 48));
  await put(h, `/api/v1/items/${id}/cover`, 'owner', webpVp8(800, 600));
  for (const key of ['thumbnail.png', 'thumbnail.svg', 'cover.png']) await h.r2.put(`items/${id}/${key}`, new Uint8Array(4));
  const shown = await h.call('GET', `/api/v1/items/${id}`);
  assert.equal(shown.json.item.thumbnail_url, `/api/v1/items/${id}/thumbnail?v=1`);
  assert.equal(shown.json.item.cover_url, `/api/v1/items/${id}/cover?v=1`);
  assert.equal(keysOf(h, id).length, 5);
  assert.equal((await h.call('DELETE', `/api/v1/items/${id}`, { as: 'owner' })).status, 200);
  assert.deepEqual(keysOf(h, id), []);
});
