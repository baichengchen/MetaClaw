import assert from 'node:assert/strict';
import { test } from 'node:test';
import { createHarness, PNG_BYTES, uploadBody } from './helpers/harness.ts';

const key = (id: string) => `items/${id}/payload.aedt`;
const PATH = '/api/v1/items/aedt';
const MAX = 32 * 1024 * 1024;
const fileName = "Nested (α) O'Brien.aedt";
const original = Uint8Array.from([
  ...new TextEncoder().encode("\uFEFF$begin 'AnsoftProject'\r\n$end 'AnsoftProject'\r\n"),
  0, 255, 240, 13, 10,
]);
const { payload: _payload, kind: _kind, ...metadata } = uploadBody({ fileName });
const envelope = (file = original, extra: Record<string, unknown> = {}) => {
  const meta = new TextEncoder().encode(JSON.stringify({ ...metadata, ...extra }));
  const prefix = new Uint8Array(4);
  new DataView(prefix.buffer).setUint32(0, meta.byteLength);
  return new Blob([prefix, meta, file], { type: 'application/octet-stream' });
};

type Harness = Awaited<ReturnType<typeof createHarness>>;
async function send(h: Harness, uid: string | null, body: BodyInit, extra: RequestInit = {}) {
  const headers = new Headers(extra.headers);
  headers.set('Content-Type', 'application/octet-stream');
  if (uid) headers.set('Authorization', `Bearer ${await h.tokenFor(uid)}`);
  return h.worker.fetch(new Request('https://mcworld.metahz.ai' + PATH, {
    method: 'POST', body, ...extra, headers, duplex: 'half',
  } as RequestInit), h.env);
}

test('AEDT file round-trips byte for byte with its original name and uses existing accounting', async () => {
  const h = await createHarness();
  assert.equal((await send(h, null, envelope())).status, 401);
  const added = await send(h, 'author', envelope());
  assert.equal(added.status, 201);
  const { item, account, points_awarded: points } = await added.json() as {
    item: { id: string; payload_bytes: number; kind: string; schema: string };
    account: { usage: { uploads: number } }; points_awarded: number;
  };
  assert.equal(item.kind, 'aedt-project');
  assert.equal(item.schema, 'metahz.aedt-project/1');
  assert.equal(item.payload_bytes, original.byteLength);
  assert.equal(account.usage.uploads, 1);
  assert.equal(points, 2);
  assert.equal((await send(h, 'author', envelope())).status, 429);
  assert.deepEqual(h.r2.objects.get(key(item.id))?.bytes, original);
  assert.equal(h.r2.objects.get(key(item.id))?.customMetadata?.fileName, fileName);

  const path = `/api/v1/items/${item.id}`;
  assert.equal((await h.call('GET', '/api/v1/items?kind=aedt-project')).json.items[0].id, item.id);
  assert.equal((await h.call('POST', path + '/open-ticket', { as: 'reader' })).status, 404);
  assert.equal((await h.call('POST', path + '/download', { as: 'reader' })).status, 404);
  assert.equal((await h.call('POST', path + '/download-aedt')).status, 401);
  assert.equal(h.points('reader'), 0);
  const download = async (uid: string, counted: boolean, awarded: number) => {
    const response = await h.worker.fetch(new Request('https://mcworld.metahz.ai' + path + '/download-aedt', {
      method: 'POST', headers: { Authorization: `Bearer ${await h.tokenFor(uid)}`, Origin: 'https://metahz.ai' },
    }), h.env);
    assert.equal(response.status, 200);
    assert.equal(response.headers.get('Content-Type'), 'application/octet-stream');
    assert.equal(response.headers.get('Cache-Control'), 'no-store');
    assert.equal(response.headers.get('X-Content-Type-Options'), 'nosniff');
    assert.equal(response.headers.get('Access-Control-Allow-Origin'), 'https://metahz.ai');
    assert.match(response.headers.get('Access-Control-Expose-Headers')!, /X-MCWorld-Download/);
    assert.match(response.headers.get('Content-Disposition')!, /^attachment; .*filename\*=UTF-8''Nested%20%28%ce%b1%29%20O%27Brien\.aedt$/i);
    assert.deepEqual(new Uint8Array(await response.arrayBuffer()), original);
    const receipt = JSON.parse(decodeURIComponent(response.headers.get('X-MCWorld-Download')!));
    assert.equal(receipt.schema, item.schema);
    assert.equal(receipt.filename, fileName);
    assert.equal(receipt.counted, counted);
    assert.equal(receipt.points_awarded, awarded);
    assert.equal(receipt.account.usage.downloads, uid === 'reader' ? 1 : 0);
  };
  await download('author', false, 0);
  await download('reader', true, 1);
  await h.r2.put(key(item.id), original, { httpMetadata: { contentType: 'application/octet-stream' } });
  assert.equal(h.r2.objects.get(key(item.id))?.customMetadata, undefined);
  await download('reader', false, 0);
  assert.equal(h.points('reader'), 1);
  assert.equal((await h.call('DELETE', path, { as: 'author' })).status, 200);
  assert.equal(h.r2.objects.has(key(item.id)), false);
  assert.equal((await h.call('POST', path + '/download-aedt', { as: 'reader' })).status, 404);
});

test('malformed, oversized and aborted bodies cannot write an object or spend an upload', async () => {
  const h = await createHarness();
  for (const name of ['../nested.aedt', 'CON.aedt', 'x.json', 'x\u202e.aedt']) {
    assert.equal((await send(h, 'checked', envelope(original, { fileName: name }))).status, 400);
  }
  const wrongHeader = new Uint8Array(original);
  wrongHeader.fill(0, 0, 12);
  assert.equal((await send(h, 'checked', envelope(wrongHeader))).status, 400);
  assert.equal((await send(h, 'checked', envelope(), { headers: { 'Content-Length': String(MAX + 384 * 1024 + 5) } })).status, 413);
  assert.equal((await send(h, 'checked', envelope(), { headers: { 'Content-Length': '1' } })).status, 400);
  const streamOversize = new ReadableStream<Uint8Array>({
    start(controller) { controller.enqueue(new Uint8Array(MAX + 384 * 1024 + 5)); controller.close(); },
  });
  assert.equal((await send(h, 'checked', streamOversize)).status, 413);
  const abort = new AbortController();
  const broken = new ReadableStream<Uint8Array>({ start(c) { c.error(new Error('socket disconnected')); } });
  assert.equal((await send(h, 'checked', broken)).status, 400);
  abort.abort();
  assert.equal((await send(h, 'checked', envelope(), { signal: abort.signal })).status, 400);
  assert.equal(h.r2.puts, 0);
  assert.equal(h.points('checked'), 0);
  assert.equal((await h.call('GET', '/api/v1/me', { as: 'checked' })).json.account.usage.uploads, 0);
});

test('R2 or D1 failures clean up and keep only the already reserved upload event', async () => {
  for (const mode of ['payload', 'thumbnail', 'database'] as const) {
    const h = await createHarness();
    if (mode === 'payload') h.r2.failPutOfKey = /payload\.aedt$/;
    if (mode === 'thumbnail') h.r2.failPutOfKey = /thumbnail\.png$/;
    if (mode === 'database') h.db.failBatches = 1;
    const response = await send(h, 'interrupted', envelope(original, { thumbnail_png_base64: Buffer.from(PNG_BYTES).toString('base64') }));
    assert.equal(response.status, 500);
    assert.equal(h.r2.objects.size, 0);
    assert.equal(h.points('interrupted'), 0);
    assert.equal((await h.call('GET', '/api/v1/me', { as: 'interrupted' })).json.account.usage.uploads, 1);
    assert.equal((await h.call('GET', '/api/v1/items')).json.items.length, 0);
  }
});
