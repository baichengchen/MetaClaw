// Part detail, curve image, attachment and archive downloads, the administrator check, privacy and
// HEAD (lane mcwparts DESIGN-PARTS 3.1, 3.5, 3.6).

import assert from 'node:assert/strict';
import { test } from 'node:test';
import { attachmentKey, plotKey } from '../src/parts/files.ts';
import { DAY_MS, pngHeader } from './helpers/harness.ts';
import { createPartsHarness } from './helpers/parts-harness.ts';
import { OFFICIAL_UID, partValues, seedCommunity, seedParts } from './helpers/parts-fixture.ts';

const ORIGIN = 'https://metahz.ai';

function details(headers: Headers): any {
  const raw = headers.get('X-MCWorld-Download');
  return raw ? JSON.parse(decodeURIComponent(raw)) : null;
}

test("a part's detail has facts, files and six published neighbours; a non-part is 404", async () => {
  const h = await createPartsHarness();
  await seedParts(h, { family: 'signal-via', idCode: 'v', count: 12 });
  const [community] = await seedCommunity(h, 1);
  const r = await h.call('GET', '/api/v1/parts/pv00000003');
  assert.equal(r.status, 200, r.text);
  const v = partValues(3);
  const part = r.json.part;
  assert.equal(part.item_id, 'pv00000003');
  assert.equal(part.family, 'signal-via');
  assert.equal(part.number, 3);
  assert.deepEqual(part.values, { w_mm: v.w, drill_mm: v.drill, via_span: v.span });
  assert.equal(part.return_loss_worst_db, v.rl);
  assert.equal(part.facts.schema, 'metahz.part-facts/1');
  assert.equal(part.facts.number, 3);
  assert.deepEqual(part.files.map((f: { slot: string }) => f.slot), ['parameters', 'geometry', 'plot']);
  assert.deepEqual(part.files[0], { slot: 'parameters', file_name: 'signal-via-0003.toml', bytes: part.files[0].bytes, content_type: 'application/toml; charset=utf-8' });
  assert.equal(r.json.neighbours.length, 6);
  assert.deepEqual(
    r.json.neighbours.map((e: { item: { id: string }; part: { number: number } }) => [e.item.id, e.part.number]),
    [4, 5, 6, 7, 8, 9].map((n) => [`pv0000000${n}`, n]),
  );
  for (const e of r.json.neighbours) {
    assert.equal(e.item.owner.official, true);
    assert.equal(e.part.family, 'signal-via');
  }
  for (const id of [community, 'pv00000099', 'pb00000003', 'not-a-part']) {
    const missing = await h.call('GET', `/api/v1/parts/${id}`);
    assert.equal(missing.status, 404, id);
    assert.equal(missing.json.error.message, 'That part does not exist.');
  }
});

test('the plot image is public with the thumbnail headers', async () => {
  const h = await createPartsHarness();
  const { parts } = await seedParts(h, { family: 'signal-via', idCode: 'v', count: 3 });
  const [community] = await seedCommunity(h, 1, { createdAt: h.clock.now - 10 });
  h.db.raw.prepare('UPDATE items SET has_thumbnail = 1 WHERE id = ?').run(community);
  await h.r2.put(`items/${community}/thumbnail.png`, pngHeader(64, 48));
  const plot = await h.call('GET', '/api/v1/parts/pv00000002/plot', { origin: ORIGIN });
  assert.equal(plot.status, 200);
  assert.deepEqual(plot.bytes, parts[1].plot);
  const thumb = await h.call('GET', `/api/v1/items/${community}/thumbnail`, { origin: ORIGIN });
  assert.equal(thumb.status, 200);
  for (const name of ['Content-Type', 'Cache-Control', 'Content-Security-Policy', 'X-Content-Type-Options', 'Referrer-Policy', 'Access-Control-Allow-Origin', 'Vary']) {
    assert.equal(plot.headers.get(name), thumb.headers.get(name), name);
  }
  assert.equal(plot.headers.get('Content-Type'), 'image/png');
  await h.r2.delete(plotKey('pv00000003'));
  const missing = await h.call('GET', '/api/v1/parts/pv00000003/plot');
  assert.equal(missing.status, 404);
  assert.equal(missing.json.error.message, 'That part has no curve image.');
});

test("attachment downloads need sign-in, count like the item's download and give no point for an official part", async () => {
  const h = await createPartsHarness();
  const { parts } = await seedParts(h, { family: 'signal-via', idCode: 'v', count: 8 });
  const signedOut = await h.call('POST', '/api/v1/parts/pv00000001/files/parameters');
  assert.equal(signedOut.status, 401);
  assert.equal(signedOut.json.error.code, 'unauthenticated');
  const unverified = await h.call('POST', '/api/v1/parts/pv00000001/files/parameters', { token: await h.tokenFor('reader-x', { email_verified: false }) });
  assert.equal(unverified.status, 403);
  const before = h.points('reader-1');
  const r = await h.call('POST', '/api/v1/parts/pv00000001/files/parameters', { as: 'reader-1' });
  assert.equal(r.status, 200, r.text);
  assert.equal(new TextDecoder().decode(r.bytes), parts[0].toml);
  assert.equal(r.headers.get('Content-Type'), 'application/toml; charset=utf-8');
  assert.match(r.headers.get('Content-Disposition') ?? '', /^attachment; filename="pv00000001-parameters\.toml"; filename\*=UTF-8''signal-via-0001\.toml$/);
  const d = details(r.headers);
  assert.equal(d.slot, 'parameters');
  assert.equal(d.filename, 'signal-via-0001.toml');
  assert.equal(d.counted, true);
  assert.equal(d.points_awarded, 0);
  assert.equal(d.account.usage.downloads, 1);
  assert.equal(h.points('reader-1'), before);
  const item = () => h.db.raw.prepare('SELECT downloads FROM items WHERE id = ?').get('pv00000001') as { downloads: number };
  assert.equal(item().downloads, 1);
  // The geometry the same day is the same daily event of the same item: not counted again.
  const geometry = await h.call('POST', '/api/v1/parts/pv00000001/files/geometry', { as: 'reader-1' });
  assert.equal(geometry.status, 200);
  assert.equal(new TextDecoder().decode(geometry.bytes), parts[0].dxf);
  assert.equal(geometry.headers.get('Content-Type'), 'application/dxf');
  assert.equal(details(geometry.headers).counted, false);
  assert.equal(item().downloads, 1);
  // The item's own Touchstone download is that same event too.
  const own = await h.call('POST', '/api/v1/items/pv00000001/download-file', { as: 'reader-1' });
  assert.equal(own.status, 200, own.text);
  assert.equal(details(own.headers).counted, false);
  assert.equal(item().downloads, 1);
  // The next day it counts again; a level-1 account has 5 downloads a day, attachments included.
  h.clock.now += DAY_MS;
  for (let n = 2; n <= 6; n += 1) {
    const ok = await h.call('POST', `/api/v1/parts/pv0000000${n}/files/geometry`, { as: 'reader-2' });
    assert.equal(ok.status, 200, ok.text);
  }
  const over = await h.call('POST', '/api/v1/parts/pv00000007/files/geometry', { as: 'reader-2' });
  assert.equal(over.status, 429);
  assert.equal(h.points('reader-2'), 0);
  // An official account downloading its own part is not counted.
  const self = await h.call('POST', '/api/v1/parts/pv00000008/files/parameters', { as: OFFICIAL_UID });
  assert.equal(self.status, 200);
  assert.equal(details(self.headers).counted, false);
  // A missing object or slot answers one sentence.
  await h.r2.delete(attachmentKey('pv00000008', 'geometry'));
  const gone = await h.call('POST', '/api/v1/parts/pv00000008/files/geometry', { as: 'reader-3' });
  assert.equal(gone.status, 404);
  assert.equal(gone.json.error.message, 'That file is not available.');
  const notPart = await h.call('POST', '/api/v1/parts/pv00000099/files/geometry', { as: 'reader-3' });
  assert.equal(notPart.status, 404);
  assert.equal(notPart.json.error.message, 'That part does not exist.');
  const wrongMethod = await h.call('GET', '/api/v1/parts/pv00000001/files/geometry');
  assert.equal(wrongMethod.status, 405);
});

test('the archive needs sign-in, is counted once per account and day and is not an item download', async () => {
  const h = await createPartsHarness();
  const { archiveBytes } = await seedParts(h, { family: 'signal-via', idCode: 'v', count: 4, archive: {} });
  const signedOut = await h.call('POST', '/api/v1/parts/families/signal-via/archive');
  assert.equal(signedOut.status, 401);
  const r = await h.call('POST', '/api/v1/parts/families/signal-via/archive', { as: 'reader-1' });
  assert.equal(r.status, 200, r.text);
  assert.deepEqual(r.bytes, archiveBytes);
  assert.equal(r.headers.get('Content-Type'), 'application/zip');
  assert.match(r.headers.get('Content-Disposition') ?? '', /^attachment; filename="signal-via-parts\.zip"/);
  assert.deepEqual(details(r.headers), { family: 'signal-via', parts: 4, built_at: '2026-12-01T19:10:30.470Z', counted: true });
  const again = await h.call('POST', '/api/v1/parts/families/signal-via/archive', { as: 'reader-1' });
  assert.equal(details(again.headers).counted, false);
  await h.call('POST', '/api/v1/parts/families/signal-via/archive', { as: 'reader-2' });
  h.clock.now += DAY_MS;
  const nextDay = await h.call('POST', '/api/v1/parts/families/signal-via/archive', { as: 'reader-1' });
  assert.equal(details(nextDay.headers).counted, true);
  const family = await h.call('GET', '/api/v1/parts/families/signal-via');
  assert.equal(family.json.family.archive_downloads, 3);
  const events = h.db.raw.prepare('SELECT COUNT(*) AS n FROM download_events').get() as { n: number };
  assert.equal(events.n, 0);
  assert.equal((h.db.raw.prepare('SELECT SUM(downloads) AS n FROM items').get() as { n: number }).n, 0);
  assert.equal(h.points('reader-1'), 0);
  // Not limited by the daily download allowance.
  for (let i = 0; i < 7; i += 1) {
    h.clock.now += DAY_MS;
    for (let j = 0; j < 6; j += 1) assert.equal((await h.call('POST', '/api/v1/parts/families/signal-via/archive', { as: 'reader-4' })).status, 200);
  }
});

test('an archive over the size limit or a missing object is refused with one sentence', async () => {
  const h = await createPartsHarness();
  await seedParts(h, { family: 'signal-via', idCode: 'v', count: 2, archive: { bytes: null } });
  const over = await h.call('POST', '/api/v1/parts/families/signal-via/archive', { as: 'reader-1' });
  assert.equal(over.status, 404);
  assert.equal(over.json.error.message, 'That archive is not available.');
  const h2 = await createPartsHarness();
  const seeded = await seedParts(h2, { family: 'signal-via', idCode: 'v', count: 2, archive: {} });
  await h2.r2.delete(seeded.archiveKey as string);
  const missing = await h2.call('POST', '/api/v1/parts/families/signal-via/archive', { as: 'reader-1' });
  assert.equal(missing.status, 404);
  assert.equal(missing.json.error.message, 'That archive is not available.');
  // The stored size is checked too: an object larger than the limit is never read into memory.
  await h2.r2.put(seeded.archiveKey as string, new Uint8Array(64 * 1024 * 1024 + 1));
  const big = await h2.call('POST', '/api/v1/parts/families/signal-via/archive', { as: 'reader-1' });
  assert.equal(big.status, 404);
  assert.equal(big.json.error.message, 'That archive is not available.');
  const none = await createPartsHarness();
  await seedParts(none, { family: 'signal-via', idCode: 'v', count: 2 });
  const noArchive = await none.call('POST', '/api/v1/parts/families/signal-via/archive', { as: 'reader-1' });
  assert.equal(noArchive.json.error.message, 'That archive is not available.');
  const unknown = await none.call('POST', '/api/v1/parts/families/nope/archive', { as: 'reader-1' });
  assert.equal(unknown.status, 404);
  assert.equal(unknown.json.error.message, 'That parts family does not exist.');
  assert.equal((h2.db.raw.prepare('SELECT COUNT(*) AS n FROM part_archive_events').get() as { n: number }).n, 0);
});

test('only an administrator can check the parts objects; missing and wrong-size objects are reported and paging ends', async () => {
  const h = await createPartsHarness();
  await seedParts(h, { family: 'signal-via', idCode: 'v', count: 7 });
  const signedOut = await h.call('GET', '/api/v1/admin/parts/check?family=signal-via');
  assert.equal(signedOut.status, 401);
  const member = await h.call('GET', '/api/v1/admin/parts/check?family=signal-via', { as: 'reader-1' });
  assert.equal(member.status, 403);
  assert.equal(member.json.error.message, 'Only an administrator can do this.');
  const clean = await h.call('GET', '/api/v1/admin/parts/check?family=signal-via', { as: 'admin-1' });
  assert.equal(clean.status, 200, clean.text);
  assert.deepEqual(clean.json, { family: 'signal-via', checked: 7, problems: [], next_cursor: null });
  await h.r2.delete(plotKey('pv00000002'));
  await h.r2.put(attachmentKey('pv00000005', 'geometry'), 'short');
  await h.r2.delete('items/pv00000006/thumbnail.png');
  const problems: any[] = [];
  let cursor: string | null = null;
  let pages = 0;
  let checked = 0;
  do {
    const r = await h.call('GET', `/api/v1/admin/parts/check?family=signal-via&limit=3${cursor ? `&cursor=${cursor}` : ''}`, { as: 'admin-1' });
    assert.equal(r.status, 200, r.text);
    problems.push(...r.json.problems);
    checked += r.json.checked;
    cursor = r.json.next_cursor;
    pages += 1;
  } while (cursor && pages < 10);
  assert.equal(pages, 3);
  assert.equal(checked, 7);
  assert.deepEqual(
    problems.map((p) => [p.item_id, p.key, p.problem, p.found]),
    [
      ['pv00000002', 'items/pv00000002/plot.png', 'missing', null],
      ['pv00000005', 'items/pv00000005/geometry.dxf', 'size', 5],
      ['pv00000006', 'items/pv00000006/thumbnail.png', 'missing', null],
    ],
  );
  assert.equal(typeof problems[1].expected, 'number');
  assert.ok(h.r2.heads > 0, 'head() is used when the binding has it');
  await h.db.prepare("UPDATE items SET status = 'removed' WHERE id IN ('pv00000001', 'pv00000002', 'pv00000003')").run();
  const emptyPage = await h.call('GET', '/api/v1/admin/parts/check?family=signal-via&limit=3', { as: 'admin-1' });
  assert.deepEqual(emptyPage.json, { family: 'signal-via', checked: 0, problems: [], next_cursor: '3' });
  for (const [query, status, message] of [
    ['', 400, 'Choose a parts family.'],
    ['family=nope', 404, 'That parts family does not exist.'],
    ['family=signal-via&limit=201', 400, 'The limit must be 1 to 200.'],
    ['family=signal-via&cursor=x', 400, 'The page cursor is not valid.'],
  ] as const) {
    const r = await h.call('GET', `/api/v1/admin/parts/check?${query}`, { as: 'admin-1' });
    assert.equal(r.status, status, query);
    assert.equal(r.json.error.message, message);
  }
});

test('no answer contains a uid or an email address', async () => {
  const h = await createPartsHarness();
  await seedParts(h, { family: 'signal-via', idCode: 'v', count: 8, archive: {} });
  await h.call('GET', '/api/v1/parts/families');
  await h.call('GET', '/api/v1/parts/families/signal-via');
  await h.call('GET', '/api/v1/parts?family=signal-via&counts=1');
  await h.call('GET', '/api/v1/parts/pv00000001');
  await h.call('GET', '/api/v1/parts/pv00000001/plot');
  await h.call('GET', '/api/v1/admin/parts/check?family=signal-via', { as: 'admin-1' });
  const file = await h.call('POST', '/api/v1/parts/pv00000001/files/parameters', { as: 'reader-1' });
  const archive = await h.call('POST', '/api/v1/parts/families/signal-via/archive', { as: 'reader-1' });
  await h.call('GET', '/api/v1/parts/pv00000099');
  const json = h.seen.filter((s) => s.contentType.startsWith('application/json'));
  assert.ok(json.length >= 6);
  for (const s of json) {
    assert.ok(!s.text.includes(OFFICIAL_UID), `${s.method} ${s.path} names the official uid`);
    assert.ok(!s.text.includes('reader-1'), `${s.method} ${s.path} names a uid`);
    assert.ok(!s.text.includes('admin-1'), `${s.method} ${s.path} names a uid`);
    assert.ok(!/[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}/.test(s.text), `${s.method} ${s.path} contains an email address`);
    assert.ok(!/owner_uid/.test(s.text));
  }
  // The download details carry the downloader's own account view (as the item download does), never the owner's uid or an email.
  for (const r of [file, archive]) {
    const raw = decodeURIComponent(r.headers.get('X-MCWorld-Download') ?? '');
    assert.ok(!raw.includes(OFFICIAL_UID));
    assert.ok(!raw.includes('@'));
  }
});

test('every GET parts route answers HEAD like GET with CORS headers', async () => {
  const h = await createPartsHarness();
  await seedParts(h, { family: 'signal-via', idCode: 'v', count: 3, archive: {} });
  const paths: [string, string | undefined][] = [
    ['/api/v1/parts/families', undefined],
    ['/api/v1/parts/families/signal-via', undefined],
    ['/api/v1/parts?family=signal-via', undefined],
    ['/api/v1/parts/pv00000001', undefined],
    ['/api/v1/parts/pv00000001/plot', undefined],
    ['/api/v1/parts/pv00000099', undefined],
    ['/api/v1/admin/parts/check?family=signal-via', 'admin-1'],
  ];
  for (const [path, as] of paths) {
    const get = await h.call('GET', path, { origin: ORIGIN, as });
    const head = await h.call('HEAD', path, { origin: ORIGIN, as });
    assert.equal(head.status, get.status, path);
    assert.equal(head.bytes.byteLength, 0, path);
    assert.equal(head.headers.get('Content-Type'), get.headers.get('Content-Type'), path);
    assert.equal(head.headers.get('Cache-Control'), get.headers.get('Cache-Control'), path);
    assert.equal(head.headers.get('Access-Control-Allow-Origin'), ORIGIN, path);
    assert.match(head.headers.get('Vary') ?? '', /Origin/, path);
  }
  const preflight = await h.call('OPTIONS', '/api/v1/parts/families/signal-via/archive', { origin: ORIGIN });
  assert.equal(preflight.status, 204);
  assert.equal(preflight.headers.get('Access-Control-Allow-Methods'), 'POST, OPTIONS');
  const headPost = await h.call('HEAD', '/api/v1/parts/families/signal-via/archive', { origin: ORIGIN });
  assert.equal(headPost.status, 405);
  const list = await h.call('OPTIONS', '/api/v1/parts', { origin: ORIGIN });
  assert.equal(list.headers.get('Access-Control-Allow-Methods'), 'GET, HEAD, OPTIONS');
});
