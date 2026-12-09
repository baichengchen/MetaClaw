// DESIGN-THUMBS 4 and 5: the backfill gives every stored item an image, idempotently, without touching client images.
import assert from 'node:assert/strict';
import { test } from 'node:test';
import { assertSafeSvg } from '../../../demos/metaRayBan_antenna/site/lib/mcworld/thumbs/shared.ts';
import { backfillThumbnails, storeGeneratedThumbnail } from '../src/thumbs/backfill.ts';
import type { BackfillOptions } from '../src/thumbs/backfill.ts';
import { storedThumbnailType, thumbnailObjectKey } from '../src/thumbs/store.ts';
import type { Bucket, Db } from '../src/store.ts';
import { FILTER_DRAFT, pngFile, text, toml, touchstoneV1, webpVp8 } from './helpers/thumb-fixtures.ts';
import { createThumbHarness } from './helpers/thumb-harness.ts';
import type { ThumbHarness } from './helpers/thumb-harness.ts';

const OPTIONS: BackfillOptions = { dryRun: true, limit: 100, after: null, regenerateBelow: null, checkObjects: false, now: 0 };
const run = (h: ThumbHarness, options: Partial<BackfillOptions>) =>
  backfillThumbnails(h.db as unknown as Db, h.r2 as unknown as Bucket, { ...OPTIONS, now: h.clock.now, ...options });
const snapshot = (h: ThumbHarness) => JSON.stringify(h.db.raw.prepare('SELECT * FROM items ORDER BY id').all());

async function seedMixed(h: ThumbHarness) {
  const ids = {
    json: await h.seedKindItem('owner', { kind: 'unit-cell', file: '{"schema":"metahz.unit-cell-project/1"}', summary: { Period: '5 mm' } }),
    touchstone: await h.seedKindItem('owner', { kind: 'foreign-touchstone', fileName: 'f.s2p', file: touchstoneV1(2, 101, 'DB'), summary: { Ports: 2 } }),
    filter: await h.seedKindItem('owner', { kind: 'filter-draft', format: 'toml', fileName: 'd.filter.toml', file: toml(FILTER_DRAFT) }),
    step: await h.seedKindItem('owner', { kind: 'foreign-step', fileName: 'a.step', file: 'ISO-10303-21;' }),
    aedt: await h.seedKindItem('owner', { kind: 'aedt-project', fileName: 'p.aedt', file: "$begin 'AnsoftProject'" }),
    legacyPng: await h.seedKindItem('owner', { kind: 'unit-cell', file: '{}', hasThumbnail: 1 }),
    legacyLost: await h.seedKindItem('owner', { kind: 'unit-cell', file: '{}', hasThumbnail: 1 }),
    client: await h.seedKindItem('owner', { kind: 'foreign-stl', fileName: 'p.stl', file: 'solid x', hasThumbnail: 1, thumbnailType: 'webp', thumbnailSource: 'client', thumbnailRev: 1 }),
    removed: await h.seedKindItem('owner', { kind: 'unit-cell', file: '{}', status: 'removed' }),
    hidden: await h.seedKindItem('owner', { kind: 'foreign-dxf', fileName: 'a.dxf', file: '0\nEOF\n', status: 'hidden' }),
  };
  await h.r2.put(`items/${ids.legacyPng}/thumbnail.png`, pngFile());
  await h.r2.put(`items/${ids.client}/thumbnail.webp`, webpVp8());
  return ids;
}

test('dry run lists the rows without an image and writes nothing; apply writes each; a second apply writes nothing', async () => {
  const h = await createThumbHarness();
  const ids = await seedMixed(h);
  const before = snapshot(h);
  const puts = h.r2.puts;
  const dry = await run(h, { dryRun: true });
  const expected = new Map([
    [ids.json, 'missing'], [ids.touchstone, 'missing'], [ids.filter, 'missing'], [ids.step, 'missing'], [ids.aedt, 'missing'],
    [ids.legacyPng, 'untyped'], [ids.legacyLost, 'untyped'], [ids.hidden, 'missing'],
  ]);
  assert.deepEqual(new Map(dry.candidates.map((c) => [c.id, c.reason])), expected);
  assert.equal(dry.written, 0);
  assert.equal(dry.nextAfter, null);
  assert.equal(snapshot(h), before);
  assert.equal(h.r2.puts, puts);

  const clientBytes = h.r2.objects.get(`items/${ids.client}/thumbnail.webp`)!.bytes;
  const applied = await run(h, { dryRun: false });
  assert.equal(applied.written, expected.size);
  for (const id of expected.keys()) {
    const row = h.row('SELECT has_thumbnail, thumbnail_type, thumbnail_source, thumbnail_generator, thumbnail_rev FROM items WHERE id = ?', id)!;
    assert.equal(row.has_thumbnail, 1, id);
    if (id === ids.legacyPng) {
      assert.deepEqual(row, { has_thumbnail: 1, thumbnail_type: 'png', thumbnail_source: 'client', thumbnail_generator: null, thumbnail_rev: 1 });
      continue;
    }
    assert.deepEqual(row, { has_thumbnail: 1, thumbnail_type: 'svg', thumbnail_source: 'generated', thumbnail_generator: 1, thumbnail_rev: 1 }, id);
    const svg = new TextDecoder().decode(h.r2.objects.get(thumbnailObjectKey(id, 'svg'))!.bytes);
    assertSafeSvg(svg);
  }
  // G1 reads the stored file: the Touchstone item gets its curves and the filter its mask.
  assert.equal((new TextDecoder().decode(h.r2.objects.get(thumbnailObjectKey(ids.touchstone, 'svg'))!.bytes).match(/<polyline /g) ?? []).length, 2);
  assert.ok(new TextDecoder().decode(h.r2.objects.get(thumbnailObjectKey(ids.filter, 'svg'))!.bytes).includes('<text '));
  // Client images and removed items are never touched.
  assert.deepEqual(h.r2.objects.get(`items/${ids.client}/thumbnail.webp`)!.bytes, clientBytes);
  assert.equal(h.row('SELECT thumbnail_rev FROM items WHERE id = ?', ids.client)!.thumbnail_rev, 1);
  assert.equal(h.row('SELECT has_thumbnail FROM items WHERE id = ?', ids.removed)!.has_thumbnail, 0);

  const after = snapshot(h);
  const putsAfter = h.r2.puts;
  const again = await run(h, { dryRun: false });
  assert.deepEqual(again, { candidates: [], written: 0, nextAfter: null });
  assert.equal(snapshot(h), after);
  assert.equal(h.r2.puts, putsAfter);
});

test('after the backfill every listed item has a thumbnail URL that answers 200 from a stored object', async () => {
  const h = await createThumbHarness();
  await seedMixed(h);
  for (let i = 0; i < 30; i += 1) await h.seedKindItem('owner', { kind: i % 2 ? 'foreign-spice' : 'lens-form', fileName: i % 2 ? 'a.cir' : 'l.lens.toml', file: 'x' });
  let after: string | null = null;
  let pages = 0;
  do {
    const r = await run(h, { dryRun: false, limit: 7, after });
    after = r.nextAfter;
    pages += 1;
  } while (after !== null && pages < 20);
  assert.ok(pages >= 5, 'paged through the candidates');
  assert.equal((await run(h, { dryRun: true })).candidates.length, 0);
  let cursor: string | null = null;
  let seen = 0;
  do {
    const page = await h.call('GET', `/api/v1/items?limit=48${cursor ? `&cursor=${encodeURIComponent(cursor)}` : ''}`);
    assert.equal(page.status, 200, page.text);
    for (const item of page.json.items as { id: string; thumbnail_url?: string }[]) {
      if (h.mode === 'mounted') assert.match(item.thumbnail_url ?? '', new RegExp(`^/api/v1/items/${item.id}/thumbnail\\?v=\\d+$`));
      const url = item.thumbnail_url ?? `/api/v1/items/${item.id}/thumbnail`;
      const image = await h.send('GET', url, {});
      assert.equal(image.status, 200, item.id);
      assert.match(image.headers.get('Content-Type') ?? '', /^image\/(png|webp|svg\+xml)/);
      const row = h.row('SELECT has_thumbnail, thumbnail_type FROM items WHERE id = ?', item.id)!;
      const type = storedThumbnailType(row);
      assert.ok(type && h.r2.objects.has(thumbnailObjectKey(item.id, type)), `${item.id} has a stored object`);
      seen += 1;
    }
    cursor = page.json.next_cursor;
  } while (cursor);
  assert.ok(seen >= 38);
});

test('regenerate_below rewrites only generated rows of an older version; check_objects finds a lost object', async () => {
  const h = await createThumbHarness();
  const old = await h.seedKindItem('owner', { kind: 'foreign-gdsii', fileName: 'c.gds', file: 'x', hasThumbnail: 1, thumbnailType: 'svg', thumbnailSource: 'generated', thumbnailGenerator: 0, thumbnailRev: 4 });
  const current = await h.seedKindItem('owner', { kind: 'foreign-gdsii', fileName: 'c.gds', file: 'x', hasThumbnail: 1, thumbnailType: 'svg', thumbnailSource: 'generated', thumbnailGenerator: 1, thumbnailRev: 2 });
  const client = await h.seedKindItem('owner', { kind: 'foreign-gdsii', fileName: 'c.gds', file: 'x', hasThumbnail: 1, thumbnailType: 'png', thumbnailSource: 'client', thumbnailRev: 1 });
  for (const id of [old, current]) await h.r2.put(`items/${id}/thumbnail.svg`, text('<svg/>'));
  await h.r2.put(`items/${client}/thumbnail.png`, pngFile());
  assert.deepEqual((await run(h, { dryRun: true })).candidates, []);
  const regen = await run(h, { dryRun: false, regenerateBelow: 1 });
  assert.deepEqual(regen.candidates, [{ id: old, kind: 'foreign-gdsii', reason: 'old-generator' }]);
  assert.equal(regen.written, 1);
  assert.deepEqual(h.row('SELECT thumbnail_generator, thumbnail_rev FROM items WHERE id = ?', old), { thumbnail_generator: 1, thumbnail_rev: 5 });
  assert.deepEqual(h.row('SELECT thumbnail_generator, thumbnail_rev FROM items WHERE id = ?', current), { thumbnail_generator: 1, thumbnail_rev: 2 });
  assert.equal((await run(h, { dryRun: false, regenerateBelow: 1 })).written, 0);

  await h.r2.delete(`items/${client}/thumbnail.png`);
  const lost = await run(h, { dryRun: true, checkObjects: true });
  assert.deepEqual(lost.candidates, [{ id: client, kind: 'foreign-gdsii', reason: 'object-missing' }]);
  assert.equal((await run(h, { dryRun: false, checkObjects: true })).written, 1);
  assert.deepEqual((await run(h, { dryRun: true, checkObjects: true })).candidates, []);
  assert.equal(h.row('SELECT thumbnail_type FROM items WHERE id = ?', client)!.thumbnail_type, 'svg');
});

test('storeGeneratedThumbnail stores the image of an imported row once', async () => {
  const h = await createThumbHarness();
  const id = await h.seedKindItem('owner', { kind: 'foreign-touchstone', fileName: 'p.s1p', file: touchstoneV1(1, 51) });
  const row = h.row('SELECT id, kind, summary, payload_bytes, format, file_name FROM items WHERE id = ?', id) as Parameters<typeof storeGeneratedThumbnail>[2];
  assert.equal(await storeGeneratedThumbnail(h.db as unknown as Db, h.r2 as unknown as Bucket, row, h.clock.now), true);
  assert.equal(await storeGeneratedThumbnail(h.db as unknown as Db, h.r2 as unknown as Bucket, row, h.clock.now), false);
  assert.deepEqual(h.row('SELECT has_thumbnail, thumbnail_type, thumbnail_rev FROM items WHERE id = ?', id), { has_thumbnail: 1, thumbnail_type: 'svg', thumbnail_rev: 1 });
  assert.ok(h.r2.objects.has(`items/${id}/thumbnail.svg`));
});
