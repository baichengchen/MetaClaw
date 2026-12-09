// Uploads, downloads, points, levels, tickets, administration and concurrency through worker.fetch.

import assert from 'node:assert/strict';
import { test } from 'node:test';
import type { SQLInputValue } from 'node:sqlite';
import { MAX_LIVE_TICKETS } from '../src/store.ts';
import { DAY_MS, PNG_BYTES, createHarness, uploadBody } from './helpers/harness.ts';
import type { Harness } from './helpers/harness.ts';

async function upload(h: Harness, uid: string, extra: Record<string, unknown> = {}) {
  return h.call('POST', '/api/v1/items', { as: uid, body: uploadBody(extra) });
}

function assertQuota(r: { status: number; json: any }, limit: number, used: number, resetsAt: string): void {
  assert.equal(r.status, 429);
  assert.equal(r.json.error.code, 'quota_exceeded');
  assert.equal(r.json.error.limit, limit);
  assert.equal(r.json.error.used, used);
  assert.equal(r.json.error.resets_at, resetsAt);
  assert.equal(typeof r.json.error.message, 'string');
}

test('upload limit per level: 1, 3, 10, 50, unlimited', async () => {
  const cases: Array<[number, number | null]> = [[0, 1], [10, 3], [30, 10], [80, 50], [580, null]];
  for (const [points, limit] of cases) {
    const h = await createHarness();
    const uid = `uploader-${points}`;
    h.seedUser(uid, points);
    const attempts = limit === null ? 55 : limit;
    for (let i = 0; i < attempts; i += 1) {
      const r = await upload(h, uid, { title: `Design number ${i}` });
      assert.equal(r.status, 201, `points ${points} upload ${i}: ${r.text}`);
    }
    if (limit !== null) {
      // A refused upload stores nothing in R2 (L23): the slot is checked before the puts.
      const puts = h.r2.puts;
      const objects = h.r2.objects.size;
      const refused = await upload(h, uid);
      assertQuota(refused, limit, limit, '2026-12-03T00:00:00.000Z');
      assert.deepEqual([h.r2.puts, h.r2.objects.size], [puts, objects]);
      assert.equal(
        refused.json.error.message,
        limit === 1
          ? "You have used today's upload; the limit resets at 00:00 UTC."
          : `You have used all ${limit} uploads for today; the limit resets at 00:00 UTC.`,
      );
    }
  }
});

test('the upload slot is not refunded after delete; a new UTC day resets it', async () => {
  const h = await createHarness();
  const first = await upload(h, 'maker');
  assert.equal(first.status, 201);
  const id = first.json.item.id;
  assert.equal((await h.call('DELETE', `/api/v1/items/${id}`, { as: 'other' })).status, 403);
  const del = await h.call('DELETE', `/api/v1/items/${id}`, { as: 'maker' });
  assert.deepEqual([del.status, del.json], [200, { ok: true }]);
  assert.ok(!h.r2.objects.has(`items/${id}/payload.json`));
  assert.equal((await h.call('GET', `/api/v1/items/${id}`)).status, 404);
  assert.equal((await h.call('DELETE', `/api/v1/items/${id}`, { as: 'maker' })).status, 404);
  assertQuota(await upload(h, 'maker'), 1, 1, '2026-12-03T00:00:00.000Z');
  assert.equal(h.points('maker'), 2);
  // One millisecond before midnight is still today; midnight is a new day.
  h.clock.now = Date.UTC(2026, 11, 2, 23, 59, 59, 999);
  assertQuota(await upload(h, 'maker'), 1, 1, '2026-12-03T00:00:00.000Z');
  h.clock.now = Date.UTC(2026, 11, 3, 0, 0, 0, 0);
  const next = await upload(h, 'maker');
  assert.equal(next.status, 201);
  assert.equal(next.json.account.usage.day, '2026-12-03');
  assert.equal(next.json.account.usage.uploads, 1);
  assert.equal(next.json.account.points, 4);
});

test('a failed R2 put keeps the slot spent and writes no item', async () => {
  const h = await createHarness();
  h.r2.failPuts = true;
  const r = await upload(h, 'maker');
  assert.equal(r.status, 500);
  assert.equal(r.json.error.code, 'internal');
  assert.match(r.json.error.message, /still counts toward today's uploads/);
  h.r2.failPuts = false;
  assertQuota(await upload(h, 'maker'), 1, 1, '2026-12-03T00:00:00.000Z');
  assert.equal((h.db.raw.prepare('SELECT COUNT(*) AS n FROM items').get() as { n: number }).n, 0);
  assert.equal(h.points('maker'), 0);
});

test('a failed thumbnail put removes the payload already stored and writes no item (L25)', async () => {
  const h = await createHarness();
  h.r2.failPutOfKey = /thumbnail\.png$/;
  const r = await upload(h, 'maker', { thumbnail_png_base64: Buffer.from(PNG_BYTES).toString('base64') });
  assert.equal(r.status, 500);
  assert.equal(r.json.error.code, 'internal');
  assert.match(r.json.error.message, /still counts toward today's uploads/);
  assert.equal(h.r2.puts, 2, 'the payload put succeeded before the thumbnail put failed');
  assert.equal(h.r2.objects.size, 0);
  assert.equal((h.db.raw.prepare('SELECT COUNT(*) AS n FROM items').get() as { n: number }).n, 0);
});

test('a failed item batch after the R2 puts removes the stored objects and says the slot is spent (L9)', async () => {
  const h = await createHarness();
  h.db.failBatches = 1;
  const r = await upload(h, 'maker', { thumbnail_png_base64: Buffer.from(PNG_BYTES).toString('base64') });
  assert.equal(r.status, 500);
  assert.equal(r.json.error.code, 'internal');
  assert.equal(r.json.error.message, "The design could not be published, and it still counts toward today's uploads.");
  assert.equal(h.r2.objects.size, 0);
  assert.equal((h.db.raw.prepare('SELECT COUNT(*) AS n FROM items').get() as { n: number }).n, 0);
  assert.equal(h.points('maker'), 0);
  assertQuota(await upload(h, 'maker'), 1, 1, '2026-12-03T00:00:00.000Z');
});

test('download counting: owner free, once per item per day, again on a new day, point once ever', async () => {
  const h = await createHarness();
  const item = (await upload(h, 'owner')).json.item.id;

  const own = await h.call('POST', `/api/v1/items/${item}/download`, { as: 'owner' });
  assert.equal(own.status, 200);
  assert.deepEqual([own.json.counted, own.json.points_awarded, own.json.account.usage.downloads], [false, 0, 0]);
  assert.equal(h.points('owner'), 2);

  const d1 = await h.call('POST', `/api/v1/items/${item}/download`, { as: 'reader' });
  assert.deepEqual([d1.json.counted, d1.json.points_awarded, d1.json.account.points, d1.json.account.usage.downloads], [true, 1, 1, 1]);
  const d2 = await h.call('POST', `/api/v1/items/${item}/download`, { as: 'reader' });
  assert.deepEqual([d2.json.counted, d2.json.points_awarded, d2.json.account.points, d2.json.account.usage.downloads], [false, 0, 1, 1]);
  const t1 = await h.call('POST', `/api/v1/items/${item}/open-ticket`, { as: 'reader' });
  assert.deepEqual([t1.json.counted, t1.json.points_awarded], [false, 0]);
  assert.equal((await h.call('GET', `/api/v1/items/${item}`)).json.item.downloads, 1);

  h.clock.now += DAY_MS;
  const d3 = await h.call('POST', `/api/v1/items/${item}/download`, { as: 'reader' });
  assert.deepEqual([d3.json.counted, d3.json.points_awarded, d3.json.account.points, d3.json.account.usage.downloads], [true, 0, 1, 1]);
  assert.equal((await h.call('GET', `/api/v1/items/${item}`)).json.item.downloads, 2);
  // The owner's points never grow from others' downloads.
  assert.equal(h.points('owner'), 2);
});

test('the item count includes every account that downloaded it (L24)', async () => {
  const h = await createHarness();
  const item = await h.seedItem('owner');
  for (const uid of ['r1', 'r2', 'r3']) {
    const r = await h.call('POST', `/api/v1/items/${item}/download`, { as: uid });
    assert.deepEqual([r.status, r.json.counted], [200, true]);
  }
  assert.equal((await h.call('GET', `/api/v1/items/${item}`)).json.item.downloads, 3);
  await h.call('POST', `/api/v1/items/${item}/download`, { as: 'r1' });
  assert.equal((await h.call('GET', `/api/v1/items/${item}`)).json.item.downloads, 3);
});

test('the daily download limit answers 429 with limit, used and resets_at; re-fetching today is still free', async () => {
  const h = await createHarness();
  const items: string[] = [];
  for (let i = 0; i < 7; i += 1) items.push(await h.seedItem('owner'));
  for (let i = 0; i < 5; i += 1) {
    const r = await h.call('POST', `/api/v1/items/${items[i]}/download`, { as: 'reader' });
    assert.equal(r.status, 200);
    assert.equal(r.json.account.usage.downloads, i + 1);
  }
  assertQuota(await h.call('POST', `/api/v1/items/${items[5]}/download`, { as: 'reader' }), 5, 5, '2026-12-03T00:00:00.000Z');
  assertQuota(await h.call('POST', `/api/v1/items/${items[5]}/open-ticket`, { as: 'reader' }), 5, 5, '2026-12-03T00:00:00.000Z');
  // The ticket taken for the refused open-ticket was removed again.
  assert.equal((h.db.raw.prepare('SELECT COUNT(*) AS n FROM tickets').get() as { n: number }).n, 0);
  const again = await h.call('POST', `/api/v1/items/${items[0]}/download`, { as: 'reader' });
  assert.deepEqual([again.status, again.json.counted], [200, false]);
  assert.equal(h.points('reader'), 5);
  h.clock.now = Date.UTC(2026, 11, 3);
  const nextDay = await h.call('POST', `/api/v1/items/${items[5]}/download`, { as: 'reader' });
  assert.deepEqual([nextDay.status, nextDay.json.counted, nextDay.json.account.usage.downloads], [200, true, 1]);
});

test('levels 2 and 3 have 10 and 50 downloads; levels 4 to 6 are unlimited', async () => {
  for (const [points, limit] of [[10, 10], [30, 50], [80, null], [580, null], [5580, null]] as Array<[number, number | null]>) {
    const h = await createHarness();
    h.seedUser('reader', points);
    const n = limit ?? 60;
    const items: string[] = [];
    for (let i = 0; i <= n; i += 1) items.push(await h.seedItem('owner'));
    // The reader already earned (zero-point) ledger rows for these items on earlier days,
    // so today's downloads are counted but cannot raise the level during the test.
    for (const id of items) {
      h.db.raw.prepare(`INSERT INTO points_ledger (uid, delta, reason, item_id, created_at) VALUES ('reader', 0, 'download', ?, 0)`).run(id);
    }
    for (let i = 0; i < n; i += 1) {
      const r = await h.call('POST', `/api/v1/items/${items[i]}/download`, { as: 'reader' });
      assert.equal(r.status, 200, `points ${points} download ${i}`);
      assert.deepEqual([r.json.counted, r.json.points_awarded, r.json.account.points], [true, 0, points]);
    }
    const last = await h.call('POST', `/api/v1/items/${items[n]}/download`, { as: 'reader' });
    if (limit === null) assert.equal(last.status, 200);
    else assertQuota(last, limit, limit, '2026-12-03T00:00:00.000Z');
    if (limit === null) assert.equal(last.json.account.limits.downloads_per_day, null);
  }
});

test('a level-up changes the limit on the next request', async () => {
  const h = await createHarness();
  h.seedUser('reader', 9);
  const items: string[] = [];
  for (let i = 0; i < 12; i += 1) items.push(await h.seedItem('owner'));
  const first = await h.call('POST', `/api/v1/items/${items[0]}/download`, { as: 'reader' });
  assert.deepEqual([first.json.account.points, first.json.account.level, first.json.account.limits.downloads_per_day], [10, 2, 10]);
  for (let i = 1; i < 10; i += 1) {
    const r = await h.call('POST', `/api/v1/items/${items[i]}/download`, { as: 'reader' });
    assert.equal(r.status, 200, `download ${i}`);
  }
  assertQuota(await h.call('POST', `/api/v1/items/${items[10]}/download`, { as: 'reader' }), 10, 10, '2026-12-03T00:00:00.000Z');
  // The same applies to uploads: level 2 allows 3.
  for (let i = 0; i < 3; i += 1) assert.equal((await upload(h, 'reader', { title: `Upload ${i}` })).status, 201);
  assertQuota(await upload(h, 'reader'), 3, 3, '2026-12-03T00:00:00.000Z');
});

test('open-ticket: single use, 120 s, bound to its item; payload served as nosniff JSON with CORS', async () => {
  const h = await createHarness();
  const item = await h.seedItem('owner');
  const other = await h.seedItem('owner');
  const t = await h.call('POST', `/api/v1/items/${item}/open-ticket`, { as: 'reader', origin: 'https://mcworld.metahz.ai' });
  assert.equal(t.status, 200);
  assert.match(t.json.ticket, /^[0-9a-f]{32}$/);
  assert.equal(t.json.open_url, `https://metahz.ai/unitcell?mcitem=${item}&ticket=${t.json.ticket}`);
  assert.equal(t.json.expires_at, new Date(h.clock.now + 120_000).toISOString());
  assert.deepEqual([t.json.counted, t.json.points_awarded, t.json.account.points], [true, 1, 1]);

  const wrong = await h.call('GET', `/api/v1/items/${other}/payload?ticket=${t.json.ticket}`, { origin: 'https://metahz.ai' });
  assert.equal(wrong.status, 403);
  assert.equal(wrong.json.error.code, 'forbidden');
  const ok = await h.call('GET', `/api/v1/items/${item}/payload?ticket=${t.json.ticket}`, { origin: 'https://metahz.ai' });
  assert.equal(ok.status, 200);
  assert.equal(ok.headers.get('Content-Type'), 'application/json; charset=utf-8');
  assert.equal(ok.headers.get('X-Content-Type-Options'), 'nosniff');
  assert.equal(ok.headers.get('Access-Control-Allow-Origin'), 'https://metahz.ai');
  assert.equal(JSON.parse(ok.text).schema, 'metahz.unit-cell-project/1');
  const reused = await h.call('GET', `/api/v1/items/${item}/payload?ticket=${t.json.ticket}`);
  assert.equal(reused.status, 403);

  const t2 = await h.call('POST', `/api/v1/items/${item}/open-ticket`, { as: 'reader' });
  h.clock.now += 120_000;
  assert.equal((await h.call('GET', `/api/v1/items/${item}/payload?ticket=${t2.json.ticket}`)).status, 403);
  const t3 = await h.call('POST', `/api/v1/items/${item}/open-ticket`, { as: 'reader' });
  h.clock.now += 119_999;
  assert.equal((await h.call('GET', `/api/v1/items/${item}/payload?ticket=${t3.json.ticket}`)).status, 200);

  for (const bad of ['', 'zz', 'A'.repeat(32), '0'.repeat(32), `${'0'.repeat(32)}&x=1`]) {
    assert.equal((await h.call('GET', `/api/v1/items/${item}/payload?ticket=${bad}`)).status, 403, bad);
  }
  assert.equal((await h.call('GET', `/api/v1/items/${item}/payload`)).status, 403);

  // A ticket for an item hidden afterwards no longer opens it.
  const t4 = await h.call('POST', `/api/v1/items/${item}/open-ticket`, { as: 'reader' });
  h.db.raw.prepare(`UPDATE items SET status = 'hidden' WHERE id = ?`).run(item);
  assert.equal((await h.call('GET', `/api/v1/items/${item}/payload?ticket=${t4.json.ticket}`)).status, 404);
});

test('administrators hide, restore and remove; removal takes back the upload points once', async () => {
  const h = await createHarness({ adminUids: ' admin-1 , admin-2 ' });
  const up = await upload(h, 'maker');
  const id = up.json.item.id;
  assert.equal(h.points('maker'), 2);
  assert.equal((await h.call('POST', `/api/v1/admin/items/${id}/hide`, { as: 'maker' })).status, 403);
  assert.equal((await h.call('POST', `/api/v1/admin/items/${id}/hide`, { as: 'admin-x' })).status, 403);

  const hide = await h.call('POST', `/api/v1/admin/items/${id}/hide`, { as: 'admin-2' });
  assert.deepEqual([hide.status, hide.json.status], [200, 'hidden']);
  assert.equal((await h.call('GET', `/api/v1/items/${id}`)).status, 404);
  assert.equal((await h.call('GET', '/api/v1/items')).json.items.length, 0);
  assert.equal((await h.call('GET', `/api/v1/items/${id}`, { as: 'maker' })).status, 200);

  const restore = await h.call('POST', `/api/v1/admin/items/${id}/restore`, { as: 'admin-1' });
  assert.deepEqual([restore.status, restore.json.status], [200, 'published']);
  assert.equal((await h.call('GET', `/api/v1/items/${id}`)).status, 200);

  const remove = await h.call('POST', `/api/v1/admin/items/${id}/remove`, { as: 'admin-1' });
  assert.deepEqual([remove.status, remove.json.status], [200, 'removed']);
  assert.equal(h.points('maker'), 0);
  assert.ok(!h.r2.objects.has(`items/${id}/payload.json`));
  assert.equal((await h.call('POST', `/api/v1/admin/items/${id}/remove`, { as: 'admin-1' })).status, 200);
  assert.equal(h.points('maker'), 0);
  const ledger = h.db.raw.prepare(`SELECT reason, delta FROM points_ledger WHERE uid = 'maker' ORDER BY id`).all();
  assert.deepEqual(ledger.map((r) => ({ ...r })), [{ reason: 'upload', delta: 2 }, { reason: 'admin_removal', delta: -2 }]);
  assert.equal((await h.call('POST', `/api/v1/admin/items/${id}/restore`, { as: 'admin-1' })).status, 404);
  assert.equal((await h.call('POST', `/api/v1/admin/items/${id}/hide`, { as: 'admin-1' })).status, 404);
  assert.equal((await h.call('POST', '/api/v1/admin/items/abcdefghjk/hide', { as: 'admin-1' })).status, 404);
  assert.equal((await h.call('GET', `/api/v1/admin/items/${id}/hide`, { as: 'admin-1' })).status, 405);
  // Removal does not return the upload slot either.
  assertQuota(await upload(h, 'maker'), 1, 1, '2026-12-03T00:00:00.000Z');
});

test('with ADMIN_UIDS empty nobody is an administrator', async () => {
  const h = await createHarness({ adminUids: '' });
  const id = await h.seedItem('owner');
  assert.equal((await h.call('POST', `/api/v1/admin/items/${id}/hide`, { as: 'admin-1' })).status, 403);
  // A correctly signed token whose sub is empty is not an account.
  const emptySub = await h.tokenFor('placeholder', { sub: '' });
  assert.equal((await h.call('POST', `/api/v1/admin/items/${id}/hide`, { token: emptySub })).status, 401);
});

test('concurrent downloads of distinct items admit exactly the limit', async () => {
  const h = await createHarness();
  const items: string[] = [];
  for (let i = 0; i < 12; i += 1) items.push(await h.seedItem('owner'));
  const tokens = await Promise.all(items.map(() => h.tokenFor('reader')));
  h.db.maxInFlight = 0;
  const results = await Promise.all(items.map((id, i) => h.call('POST', `/api/v1/items/${id}/download`, { token: tokens[i] })));
  assert.ok(h.db.maxInFlight > 1, `requests did not interleave (maxInFlight ${h.db.maxInFlight})`);
  const statuses = results.map((r) => r.status);
  assert.equal(statuses.filter((s) => s === 200).length, 5, statuses.join(','));
  assert.equal(statuses.filter((s) => s === 429).length, 7);
  const used = h.db.raw.prepare(`SELECT COUNT(*) AS n FROM download_events WHERE uid = 'reader'`).get() as { n: number };
  assert.equal(used.n, 5);
  assert.equal(h.points('reader'), 5);
});

test('concurrent requests for the same item count once and grant one point', async () => {
  const h = await createHarness();
  const id = await h.seedItem('owner');
  h.db.maxInFlight = 0;
  const results = await Promise.all(
    Array.from({ length: 8 }, (_, i) => h.call('POST', `/api/v1/items/${id}/${i % 2 ? 'download' : 'open-ticket'}`, { as: 'reader' })),
  );
  assert.ok(h.db.maxInFlight > 1, `requests did not interleave (maxInFlight ${h.db.maxInFlight})`);
  assert.ok(results.every((r) => r.status === 200));
  assert.equal(results.filter((r) => r.json.counted).length, 1);
  assert.equal(results.reduce((sum, r) => sum + r.json.points_awarded, 0), 1);
  assert.equal(h.points('reader'), 1);
  assert.equal((await h.call('GET', `/api/v1/items/${id}`)).json.item.downloads, 1);
});

test('concurrent uploads admit exactly the limit', async () => {
  const h = await createHarness();
  h.seedUser('maker', 10); // level 2: 3 uploads a day
  const tokens = await Promise.all(Array.from({ length: 8 }, () => h.tokenFor('maker')));
  h.db.maxInFlight = 0;
  const results = await Promise.all(
    tokens.map((token, i) => h.call('POST', '/api/v1/items', { token, body: uploadBody({ title: `Concurrent ${i}` }) })),
  );
  assert.ok(h.db.maxInFlight > 1, `requests did not interleave (maxInFlight ${h.db.maxInFlight})`);
  const statuses = results.map((r) => r.status);
  assert.equal(statuses.filter((s) => s === 201).length, 3, statuses.join(','));
  assert.equal(statuses.filter((s) => s === 429).length, 5);
  assert.equal((h.db.raw.prepare('SELECT COUNT(*) AS n FROM items').get() as { n: number }).n, 3);
  assert.equal(h.points('maker'), 16);
});

// ---------------------------------------------------------------- tickets (C12, L22)

function ticketCount(h: Harness, uid?: string): number {
  const row = (uid === undefined
    ? h.db.raw.prepare('SELECT COUNT(*) AS n FROM tickets').get()
    : h.db.raw.prepare('SELECT COUNT(*) AS n FROM tickets WHERE uid = ?').get(uid)) as { n: number };
  return Number(row.n);
}

test('an account holds at most MAX_LIVE_TICKETS live tickets; the next one answers 429 with the earliest expiry', async () => {
  assert.equal(MAX_LIVE_TICKETS, 10);
  const h = await createHarness();
  const item = await h.seedItem('owner');
  const start = h.clock.now;
  for (let i = 0; i < MAX_LIVE_TICKETS; i += 1) {
    const r = await h.call('POST', `/api/v1/items/${item}/open-ticket`, { as: 'owner' });
    assert.equal(r.status, 200, `ticket ${i}`);
    h.clock.now += 1_000;
  }
  const refused = await h.call('POST', `/api/v1/items/${item}/open-ticket`, { as: 'owner' });
  assert.equal(refused.status, 429);
  assert.deepEqual(refused.json.error, {
    code: 'quota_exceeded',
    message: 'Too many Open in Studio links are waiting; try again in two minutes.',
    limit: MAX_LIVE_TICKETS,
    used: MAX_LIVE_TICKETS,
    resets_at: new Date(start + 120_000).toISOString(),
  });
  assert.equal(ticketCount(h), MAX_LIVE_TICKETS);
  // When the first ticket expires, one more may be taken, and the expired row is gone.
  h.clock.now = start + 120_000;
  assert.equal((await h.call('POST', `/api/v1/items/${item}/open-ticket`, { as: 'owner' })).status, 200);
  assert.equal(ticketCount(h), MAX_LIVE_TICKETS);
  // After every ticket has expired the next request leaves exactly one row.
  h.clock.now += 120_001 + MAX_LIVE_TICKETS * 1_000;
  assert.equal((await h.call('POST', `/api/v1/items/${item}/open-ticket`, { as: 'owner' })).status, 200);
  assert.equal(ticketCount(h), 1);
});

test('a refused ticket does not spend a daily download; another account is not limited by it', async () => {
  const h = await createHarness();
  const a = await h.seedItem('owner');
  const b = await h.seedItem('owner');
  for (let i = 0; i < MAX_LIVE_TICKETS; i += 1) {
    assert.equal((await h.call('POST', `/api/v1/items/${a}/open-ticket`, { as: 'reader' })).status, 200);
  }
  const refused = await h.call('POST', `/api/v1/items/${b}/open-ticket`, { as: 'reader' });
  assert.equal(refused.status, 429);
  assert.equal(refused.json.error.limit, MAX_LIVE_TICKETS);
  const events = h.db.raw.prepare(`SELECT item_id FROM download_events WHERE uid = 'reader'`).all().map((r) => (r as { item_id: string }).item_id);
  assert.deepEqual(events, [a]);
  assert.equal(h.points('reader'), 1);
  assert.equal((await h.call('GET', '/api/v1/me', { as: 'reader' })).json.account.usage.downloads, 1);
  // Another account is unaffected; a redeemed ticket frees its slot at once.
  assert.equal((await h.call('POST', `/api/v1/items/${b}/open-ticket`, { as: 'reader-2' })).status, 200);
  const used = h.db.raw.prepare(`SELECT token FROM tickets WHERE uid = 'reader' LIMIT 1`).get() as { token: string };
  assert.equal((await h.call('GET', `/api/v1/items/${a}/payload?ticket=${used.token}`)).status, 200);
  const again = await h.call('POST', `/api/v1/items/${b}/open-ticket`, { as: 'reader' });
  assert.deepEqual([again.status, again.json.counted], [200, true]);
});

test('a redeemed ticket is deleted: 30 take-and-redeem rounds at one instant leave no ticket rows', async () => {
  const h = await createHarness();
  const item = await h.seedItem('owner');
  for (let i = 0; i < 30; i += 1) {
    const t = await h.call('POST', `/api/v1/items/${item}/open-ticket`, { as: 'reader' });
    assert.equal(t.status, 200, `round ${i}: ${t.text}`);
    assert.equal((await h.call('GET', `/api/v1/items/${item}/payload?ticket=${t.json.ticket}`)).status, 200, `round ${i}`);
    assert.equal(ticketCount(h, 'reader'), 0, `round ${i}`);
  }
  assert.equal(ticketCount(h), 0);
  // The same item counts once per account per day.
  const events = h.db.raw.prepare(`SELECT COUNT(*) AS n FROM download_events WHERE uid = 'reader'`).get() as { n: number };
  assert.equal(Number(events.n), 1);
});

test('concurrent ticket requests by one account admit exactly MAX_LIVE_TICKETS', async () => {
  const h = await createHarness();
  const item = await h.seedItem('owner');
  const tokens = await Promise.all(Array.from({ length: 16 }, () => h.tokenFor('owner')));
  h.db.maxInFlight = 0;
  const results = await Promise.all(tokens.map((token) => h.call('POST', `/api/v1/items/${item}/open-ticket`, { token })));
  assert.ok(h.db.maxInFlight > 1, `requests did not interleave (maxInFlight ${h.db.maxInFlight})`);
  const statuses = results.map((r) => r.status);
  assert.equal(statuses.filter((s) => s === 200).length, MAX_LIVE_TICKETS, statuses.join(','));
  assert.equal(statuses.filter((s) => s === 429).length, 16 - MAX_LIVE_TICKETS);
  assert.equal(ticketCount(h), MAX_LIVE_TICKETS);
});

test('expired tickets are deleted by the next ticket request, live ones of other accounts stay', async () => {
  const h = await createHarness();
  const item = await h.seedItem('owner');
  const old = await h.call('POST', `/api/v1/items/${item}/open-ticket`, { as: 'a' });
  h.clock.now += 60_000;
  const live = await h.call('POST', `/api/v1/items/${item}/open-ticket`, { as: 'b' });
  h.clock.now += 60_000; // a's ticket has now expired, b's has 60 s left
  await h.call('POST', `/api/v1/items/${item}/open-ticket`, { as: 'c' });
  const tokens = h.db.raw.prepare('SELECT token FROM tickets ORDER BY uid').all().map((r) => (r as { token: string }).token);
  assert.ok(!tokens.includes(old.json.ticket));
  assert.ok(tokens.includes(live.json.ticket));
  assert.equal(tokens.length, 2);
  assert.equal((await h.call('GET', `/api/v1/items/${item}/payload?ticket=${live.json.ticket}`)).status, 200);
});

test('the ticket cleanup and the live-ticket count use indexes, not a table scan', async () => {
  const h = await createHarness();
  const plan = (sql: string, ...binds: SQLInputValue[]) =>
    h.db.raw
      .prepare(`EXPLAIN QUERY PLAN ${sql}`)
      .all(...binds)
      .map((r) => String((r as { detail: string }).detail))
      .join(' | ');
  const cleanup = plan('DELETE FROM tickets WHERE expires_at <= ?', 1);
  assert.match(cleanup, /tickets_expiry/);
  assert.ok(!/SCAN tickets/.test(cleanup), cleanup);
  const live = plan('SELECT COUNT(*) FROM tickets WHERE uid = ? AND expires_at > ? AND used_at IS NULL', 'u', 1);
  assert.match(live, /tickets_uid/);
  assert.ok(!/SCAN tickets/.test(live), live);
});

test('two accounts each redeem their own ticket; one ticket redeemed eight times at once succeeds once', async () => {
  const h = await createHarness();
  const item = await h.seedItem('owner');
  const ta = (await h.call('POST', `/api/v1/items/${item}/open-ticket`, { as: 'a' })).json.ticket;
  const tb = (await h.call('POST', `/api/v1/items/${item}/open-ticket`, { as: 'b' })).json.ticket;
  assert.equal((await h.call('GET', `/api/v1/items/${item}/payload?ticket=${ta}`)).status, 200);
  assert.equal((await h.call('GET', `/api/v1/items/${item}/payload?ticket=${tb}`)).status, 200);
  const t = (await h.call('POST', `/api/v1/items/${item}/open-ticket`, { as: 'c' })).json.ticket;
  h.db.maxInFlight = 0;
  const results = await Promise.all(Array.from({ length: 8 }, () => h.call('GET', `/api/v1/items/${item}/payload?ticket=${t}`)));
  assert.ok(h.db.maxInFlight > 1, `requests did not interleave (maxInFlight ${h.db.maxInFlight})`);
  const statuses = results.map((r) => r.status);
  assert.equal(statuses.filter((s) => s === 200).length, 1, statuses.join(','));
  assert.equal(statuses.filter((s) => s === 403).length, 7);
});

test('Google and verified password accounts qualify before quota, ticket and report changes', async () => {
  const h = await createHarness();
  const item = await h.seedItem('owner');
  const base = '/api/v1/items';
  const actions = [
    { path: base, body: uploadBody(), status: 201 },
    { path: `${base}/${item}/download`, body: {}, status: 200 },
    { path: `${base}/${item}/open-ticket`, body: {}, status: 200 },
    { path: `${base}/${item}/report`, body: { reason: 'Review this design' }, status: 200 },
  ];
  const token = await h.tokenFor('reader', { email_verified: false });
  assert.equal((await h.call('GET', base)).status, 200);
  assert.equal((await h.call('GET', `${base}/${item}`, { token })).status, 200);
  const puts = h.r2.puts;
  for (const action of actions) {
    const response = await h.call('POST', action.path, { token, body: action.body });
    assert.equal(response.status, 403);
    assert.match(response.json.error.message, /verify your email address or sign in with google/i);
  }
  assert.equal(h.r2.puts, puts);
  for (const table of ['upload_events', 'download_events', 'tickets', 'reports']) {
    assert.equal(h.db.raw.prepare(`SELECT COUNT(*) AS n FROM ${table}`).get()?.n, 0, table);
  }
  for (const [uid, claims] of [
    ['reader', { email_verified: true }],
    ['google-reader', { firebase: { sign_in_provider: 'google.com' }, email_verified: false }],
  ] as const) {
    const eligible = await h.tokenFor(uid, claims);
    for (const action of actions) {
      const response = await h.call('POST', action.path, { token: eligible, body: action.body });
      assert.equal(response.status, action.status, action.path);
    }
  }
});
