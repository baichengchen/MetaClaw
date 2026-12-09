// DESIGN-THUMBS 1.1-1.4 and 5 (mounted mode only): every upload stores an image, whatever the client sends.
// MCWORLD_THUMB_SAMPLES=<folder> also writes each stored generated image there (for a visual check).
import assert from 'node:assert/strict';
import { mkdirSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';
import { test } from 'node:test';
import { assertSafeSvg } from '../../../demos/metaRayBan_antenna/site/lib/mcworld/thumbs/shared.ts';
import { RASTER_SENTENCES } from '../src/thumbs/raster-check.ts';
import { uploadBody } from './helpers/harness.ts';
import {
  AEDT_FILE, FOREIGN_FIXTURES, IDAT, JSON_FIXTURES, TOML_FIXTURES, base64, pngFile, text, webpVp8, webpVp8xAlpha,
} from './helpers/thumb-fixtures.ts';
import { createThumbHarness, fileEnvelope } from './helpers/thumb-harness.ts';
import type { ThumbHarness } from './helpers/thumb-harness.ts';

const probe = await createThumbHarness();
const skip = probe.mode !== 'mounted' ? 'needs MOUNT-THUMBS.patch (publishItem stores the image)' : false;
const SAMPLES = process.env.MCWORLD_THUMB_SAMPLES ?? '';
let makers = 0;

type Upload = { label: string; kind: string; route: 'json' | 'file' | 'aedt'; payload?: string; fileName?: string; bytes?: Uint8Array };

const UPLOADS: Upload[] = [
  ...JSON_FIXTURES.map((f) => ({ label: f.label, kind: f.kind, route: 'json' as const, payload: f.payload })),
  ...TOML_FIXTURES.map((f) => ({ label: f.label, kind: f.kind, route: 'file' as const, fileName: f.fileName, bytes: f.bytes })),
  ...FOREIGN_FIXTURES.map((f) => ({ label: f.label, kind: f.kind, route: 'file' as const, fileName: f.fileName, bytes: f.bytes })),
  { label: 'aedt', kind: 'aedt-project', route: 'aedt', fileName: 'patch.aedt', bytes: AEDT_FILE },
];

async function upload(h: ThumbHarness, u: Upload, extra: Record<string, unknown> = {}) {
  makers += 1;
  const uid = `maker-${makers}`;
  h.seedUser(uid, 5580);
  if (u.route === 'json') {
    return h.call('POST', '/api/v1/items', { as: uid, body: uploadBody({ kind: u.kind, payload: u.payload, summary: {}, ...extra }) });
  }
  const { payload: _payload, ...metadata } = uploadBody({ kind: u.kind, fileName: u.fileName, summary: {}, ...extra });
  const response = await h.send('POST', u.route === 'aedt' ? '/api/v1/items/aedt' : '/api/v1/items', {
    as: uid, body: fileEnvelope(metadata, u.bytes!), headers: { 'Content-Type': 'application/octet-stream' },
  });
  const body = await response.text();
  return { status: response.status, text: body, json: body.startsWith('{') ? JSON.parse(body) : null, headers: response.headers };
}

test('every kind and format uploaded without an image stores a safe generated SVG served at thumbnail_url', { skip }, async () => {
  const h = await createThumbHarness();
  const kinds = new Set<string>();
  if (SAMPLES) mkdirSync(SAMPLES, { recursive: true });
  for (const u of UPLOADS) {
    const r = await upload(h, u);
    assert.equal(r.status, 201, `${u.label}: ${r.text}`);
    assert.deepEqual(r.json.thumbnail, { source: 'generated' }, u.label);
    const item = r.json.item;
    kinds.add(item.kind);
    assert.equal(item.has_thumbnail, true);
    assert.equal(item.thumbnail_url, `/api/v1/items/${item.id}/thumbnail?v=1`);
    assert.equal(item.cover_url, null);
    assert.deepEqual(h.row('SELECT has_thumbnail, thumbnail_type, thumbnail_source, thumbnail_generator FROM items WHERE id = ?', item.id),
      { has_thumbnail: 1, thumbnail_type: 'svg', thumbnail_source: 'generated', thumbnail_generator: 1 }, u.label);
    const stored = h.r2.objects.get(`items/${item.id}/thumbnail.svg`);
    assert.ok(stored, u.label);
    assert.equal(stored.contentType, 'image/svg+xml; charset=utf-8');
    const svg = new TextDecoder().decode(stored.bytes);
    assertSafeSvg(svg);
    const served = await h.call('GET', item.thumbnail_url);
    assert.equal(served.status, 200);
    assert.equal(served.headers.get('Content-Type'), 'image/svg+xml; charset=utf-8');
    assert.equal(served.headers.get('Cache-Control'), 'public, max-age=0, s-maxage=60, must-revalidate');
    assert.equal(served.text, svg);
    if (SAMPLES) writeFileSync(join(SAMPLES, `${u.label}.svg`), svg);
  }
  // Every Studio kind and every foreign format the Worker admits went through this test.
  for (const kind of ['unit-cell', 'metasurface-scene', 'filter-draft', 'rfic-project', 'antenna-project', 'lens-form', 'aedt-project',
    'foreign-touchstone', 'foreign-kicad', 'foreign-gerber', 'foreign-gdsii', 'foreign-step', 'foreign-stl', 'foreign-3mf', 'foreign-dxf', 'foreign-spice', 'foreign-csv-pattern']) {
    assert.ok(kinds.has(kind), kind);
  }
});

test('a valid client WebP and the legacy PNG field are stored as sent (PNG metadata chunks dropped)', { skip }, async () => {
  const h = await createThumbHarness();
  const json = UPLOADS[0];
  const webp = webpVp8xAlpha(800, 600);
  const viaWebp = await upload(h, json, { require_thumbnail: true, thumbnail_base64: base64(webp), thumbnail_type: 'image/webp' });
  assert.equal(viaWebp.status, 201, viaWebp.text);
  assert.deepEqual(viaWebp.json.thumbnail, { source: 'client' });
  const id = viaWebp.json.item.id;
  assert.deepEqual(h.r2.objects.get(`items/${id}/thumbnail.webp`)?.bytes, webp);
  assert.ok(!h.r2.objects.has(`items/${id}/thumbnail.svg`));
  assert.deepEqual(h.row('SELECT thumbnail_type, thumbnail_source, thumbnail_generator FROM items WHERE id = ?', id), { thumbnail_type: 'webp', thumbnail_source: 'client', thumbnail_generator: null });
  const served = await h.send('GET', viaWebp.json.item.thumbnail_url, {});
  assert.equal(served.headers.get('Content-Type'), 'image/webp');
  assert.deepEqual(new Uint8Array(await served.arrayBuffer()), webp);

  const clean = pngFile({ width: 1024, height: 768 });
  const tagged = pngFile({ width: 1024, height: 768, chunks: [{ type: 'tEXt', data: text('Author\0someone') }, IDAT, { type: 'tIME', data: new Uint8Array(7) }] });
  const stl = UPLOADS.find((u) => u.kind === 'foreign-stl')!;
  const viaPng = await upload(h, stl, { thumbnail_png_base64: base64(tagged) });
  assert.equal(viaPng.status, 201, viaPng.text);
  assert.deepEqual(viaPng.json.thumbnail, { source: 'client' });
  assert.deepEqual(h.r2.objects.get(`items/${viaPng.json.item.id}/thumbnail.png`)?.bytes, clean);
});

test('a required snapshot is checked before storing any item or image', { skip }, async () => {
  const h = await createThumbHarness();
  for (const route of ['json', 'file', 'aedt']) {
    const design = UPLOADS.find(u => u.route === route)!;
    for (const fields of [{}, { thumbnail_type: 'image/png', thumbnail_base64: base64(text('<svg/>')) }]) {
      const reply = await upload(h, design, { ...fields, require_thumbnail: true });
      assert.equal(reply.status, 400, reply.text);
      assert.equal(reply.json.error.code, 'invalid');
    }
  }
  assert.equal(h.count('SELECT COUNT(*) FROM items'), 0);
  assert.equal(h.r2.objects.size, 0);
});

test('an unusable optional image is set aside and the generated image is stored', { skip }, async () => {
  const h = await createThumbHarness();
  const cases: [Record<string, unknown>, string][] = [
    [{ thumbnail_base64: base64(text('<svg xmlns="http://www.w3.org/2000/svg" onload="alert(1)"/>')), thumbnail_type: 'image/svg+xml' }, RASTER_SENTENCES.type],
    [{ thumbnail_base64: base64(text('<svg xmlns="http://www.w3.org/2000/svg"/>')), thumbnail_type: 'image/png' }, RASTER_SENTENCES.type],
    [{ thumbnail_png_base64: base64(pngFile({ tail: text('<html><script>alert(1)</script>') })) }, RASTER_SENTENCES.damaged],
    [{ thumbnail_png_base64: 12345 }, RASTER_SENTENCES.damaged],
    [{ thumbnail_png_base64: base64(pngFile({ chunks: [{ type: 'acTL', data: new Uint8Array(8) }, IDAT] })) }, RASTER_SENTENCES.still],
    [{ thumbnail_base64: base64(webpVp8(2000, 1500)), thumbnail_type: 'image/webp' }, RASTER_SENTENCES.thumbnailSides],
  ];
  for (const u of [UPLOADS[0], UPLOADS.find((x) => x.route === 'file')!, UPLOADS.find((x) => x.route === 'aedt')!]) {
    for (const [extra, sentence] of cases) {
      const r = await upload(h, u, extra);
      assert.equal(r.status, 201, `${u.label}: ${r.text}`);
      assert.deepEqual(r.json.thumbnail, { source: 'generated', set_aside: sentence });
      const id = r.json.item.id;
      assert.equal(h.row('SELECT thumbnail_type FROM items WHERE id = ?', id)!.thumbnail_type, 'svg');
      assert.deepEqual([...h.r2.objects.keys()].filter((k) => k.startsWith(`items/${id}/thumbnail.`)), [`items/${id}/thumbnail.svg`]);
    }
  }
});

test('a failed image put still removes the stored design and writes no item (L25)', { skip }, async () => {
  const h = await createThumbHarness();
  h.r2.failPutOfKey = /thumbnail\.svg$/;
  for (const u of [UPLOADS[0], UPLOADS.find((x) => x.kind === 'foreign-touchstone')!]) {
    const r = await upload(h, u);
    assert.equal(r.status, 500, r.text);
    assert.match(r.json.error.message, /still counts toward today's uploads/);
  }
  assert.equal(h.r2.objects.size, 0);
  assert.equal(h.count('SELECT COUNT(*) FROM items'), 0);
});
