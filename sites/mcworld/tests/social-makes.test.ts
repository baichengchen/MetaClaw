// Package s3-discussion: makes (DESIGN-SOCIAL 2.5, 3.2, 3.4, 3.6, 3.7, 4).

import assert from 'node:assert/strict';
import { test } from 'node:test';
import { createSocialHarness } from './helpers/social-harness.ts';
import type { SocialHarness } from './helpers/social-harness.ts';

const HOUR = 3_600_000;
const STEP = 61_000;

function cat(...parts: Uint8Array[]): Uint8Array {
  const out = new Uint8Array(parts.reduce((n, p) => n + p.length, 0));
  let at = 0;
  for (const p of parts) {
    out.set(p, at);
    at += p.length;
  }
  return out;
}

function be32(n: number): Uint8Array {
  return new Uint8Array([(n >>> 24) & 255, (n >>> 16) & 255, (n >>> 8) & 255, n & 255]);
}

function chunk(type: string, data: Uint8Array): Uint8Array {
  return cat(be32(data.length), new TextEncoder().encode(type), data, new Uint8Array(4));
}

/** A small PNG with a text chunk that the Worker must strip. */
function pngWithText(w = 64, h = 48): Uint8Array {
  return cat(
    new Uint8Array([0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a]),
    chunk('IHDR', cat(be32(w), be32(h), new Uint8Array([8, 2, 0, 0, 0]))),
    chunk('tEXt', new TextEncoder().encode('Author\0secret person')),
    chunk('IDAT', new Uint8Array([7, 7, 7])),
    chunk('IEND', new Uint8Array(0)),
  );
}

function b64(bytes: Uint8Array): string {
  return Buffer.from(bytes).toString('base64');
}

function members(h: SocialHarness, ...uids: string[]): void {
  for (const uid of uids) {
    h.seedUser(uid);
    h.age(uid, 2 * HOUR);
  }
}

const BASIC = { method: 'simulation', note: 'Ran it in HARP.' };

async function post(h: SocialHarness, as: string, itemId: string, body: unknown, step = STEP) {
  h.clock.now += step;
  return h.call('POST', `/api/v1/items/${itemId}/makes`, { as, body });
}

function imageKeys(h: SocialHarness): string[] {
  return [...h.r2.objects.keys()].filter((k) => k.startsWith('makes/'));
}

test('a make with results and a PNG image is stored, listed and its image served with safe headers', async () => {
  const h = await createSocialHarness();
  const item = await h.seedItem('mk-owner', { title: 'Patch antenna' });
  members(h, 'mk-owner', 'mk-a');
  const body = {
    method: 'measurement',
    agreement: 'partial',
    tool: 'VNA E5071C',
    note: 'Printed on PLA, measured S11.\nShifted by 40 MHz.',
    results: [
      { quantity: 's11_db', frequency_hz: 2.44e9, value: -18.5 },
      { quantity: 'other', label: 'Axial ratio', unit: 'dB', frequency_hz: null, value: 2.1 },
    ],
    image_base64: b64(pngWithText()),
  };
  const r = await post(h, 'mk-a', item, body);
  assert.equal(r.status, 201, r.text);
  const make = r.json.make;
  assert.match(make.id, /^[0-9a-hjkmnp-tv-z]{10}$/);
  assert.deepEqual(make.item, { id: item, title: 'Patch antenna' });
  assert.deepEqual(make.author, { id: h.publicId('mk-a'), display_name: 'Seed mk-a', level: 1 });
  assert.equal(make.by_owner, false);
  assert.deepEqual([make.method, make.agreement, make.tool], ['measurement', 'partial', 'VNA E5071C']);
  assert.deepEqual(make.results, [
    { quantity: 's11_db', frequency_hz: 2.44e9, value: -18.5 },
    { quantity: 'other', label: 'Axial ratio', unit: 'dB', frequency_hz: null, value: 2.1 },
  ]);
  assert.deepEqual(make.image, { url: `/api/v1/makes/${make.id}/image`, type: 'png', width: 64, height: 48 });
  assert.equal(r.json.make_count, 1);
  assert.equal(r.json.points_awarded, 1);
  const stored = h.r2.objects.get(`makes/${make.id}/image.png`);
  assert.ok(stored);
  assert.equal(stored.contentType, 'image/png');
  assert.ok(!Buffer.from(stored.bytes).includes(Buffer.from('secret person')), 'the text chunk was stripped');

  const list = await h.call('GET', `/api/v1/items/${item}/makes`);
  assert.equal(list.status, 200, list.text);
  assert.deepEqual(list.json.makes.map((m: { id: string }) => m.id), [make.id]);
  assert.deepEqual(list.json.summary, { total: 1, matches: 0, partial: 1, differs: 0 });
  const one = await h.call('GET', `/api/v1/makes/${make.id}`);
  assert.equal(one.json.make.note, body.note);
  assert.ok(!/"mk-a"|"mk-owner"/.test(one.text + list.text), 'no uid in answers');

  const image = await h.call('GET', `/api/v1/makes/${make.id}/image`);
  assert.equal(image.status, 200);
  assert.equal(image.headers.get('Content-Type'), 'image/png');
  assert.equal(image.headers.get('Content-Security-Policy'), "default-src 'none'; sandbox");
  assert.equal(image.headers.get('X-Content-Type-Options'), 'nosniff');
  assert.equal(image.headers.get('Cache-Control'), 'public, max-age=0, s-maxage=60, must-revalidate');
  assert.equal(image.headers.get('Content-Disposition'), 'inline');
  assert.equal(Buffer.from(image.text, 'latin1').length > 0, true);
  // The notification to the design owner.
  assert.equal(h.count(`SELECT COUNT(*) FROM notifications WHERE recipient_uid = 'mk-owner' AND kind = 'make' AND ref = ?`, make.id), 1);
  // Unknown ids.
  assert.equal((await h.call('GET', '/api/v1/makes/0000000000')).status, 404);
  assert.equal((await h.call('GET', '/api/v1/makes/bad!/image')).status, 404);
  // Not served once its design is hidden.
  h.db.raw.prepare(`UPDATE items SET status = 'hidden' WHERE id = ?`).run(item);
  assert.equal((await h.call('GET', `/api/v1/makes/${make.id}/image`)).status, 404);
  assert.equal((await h.call('GET', `/api/v1/makes/${make.id}`)).json.error.message, 'That make does not exist.');
});

test('a failed make notification rolls back the make and permits an immediate retry', async (t) => {
  t.mock.method(console, 'error', () => undefined);
  const h = await createSocialHarness();
  const item = await h.seedItem('notify-owner');
  const author = 'notify-author';
  members(h, author);
  const body = { ...BASIC, image_base64: b64(pngWithText()) };
  h.db.raw.exec(`CREATE TRIGGER refuse_make_notification BEFORE INSERT ON notifications WHEN NEW.kind = 'make'
    BEGIN SELECT RAISE(ABORT, 'notification unavailable'); END;`);
  const failed = await post(h, author, item, body);
  assert.equal(failed.status, 500, failed.text);
  assert.equal(h.count('SELECT COUNT(*) FROM makes WHERE item_id = ?', item), 0);
  assert.equal(h.points(author), 0);
  assert.deepEqual(imageKeys(h), []);

  h.db.raw.exec('DROP TRIGGER refuse_make_notification');
  const retry = await post(h, author, item, body, 0);
  assert.equal(retry.status, 201, retry.text);
  assert.equal(retry.json.make_count, 1);
  assert.equal(h.points(author), 1);
  assert.equal(h.count("SELECT COUNT(*) FROM notifications WHERE kind = 'make' AND ref = ?", retry.json.make.id), 1);
});

test('make validation: method, agreement, tool, note, at most 8 results, units only for other', async () => {
  const h = await createSocialHarness();
  const item = await h.seedItem('mv-owner');
  members(h, 'mv-a');
  const bad = async (body: unknown, message?: string) => {
    const r = await post(h, 'mv-a', item, body);
    assert.equal(r.status, 400, `${JSON.stringify(body).slice(0, 120)} -> ${r.text}`);
    if (message) assert.equal(r.json.error.message, message);
  };
  const resultMessage = 'Each result needs a known quantity, a value and an optional frequency.';
  await bad({ note: 'x' }, 'The method must be simulation, fabrication or measurement.');
  await bad({ ...BASIC, method: 'guess' });
  await bad({ ...BASIC, agreement: 'maybe' }, 'The agreement must be matches, partial or differs.');
  await bad({ ...BASIC, tool: 'x'.repeat(61) });
  await bad({ ...BASIC, tool: 'tab\u0007' });
  await bad({ method: 'simulation' });
  await bad({ ...BASIC, note: 'x'.repeat(1001) });
  await bad({ ...BASIC, results: Array.from({ length: 9 }, () => ({ quantity: 's11_db', value: -10, frequency_hz: 1e9 })) }, 'A make may list at most 8 results.');
  await bad({ ...BASIC, results: [{ quantity: 'loudness', value: 1 }] }, resultMessage);
  await bad({ ...BASIC, results: [{ quantity: 's11_db', value: 'x' }] }, resultMessage);
  await bad({ ...BASIC, results: [{ quantity: 's11_db', value: 1e14 }] }, resultMessage);
  await bad({ ...BASIC, results: [{ quantity: 's11_db', value: 1, frequency_hz: 0 }] }, resultMessage);
  await bad({ ...BASIC, results: [{ quantity: 's11_db', value: 1, unit: 'dB' }] }, resultMessage);
  await bad({ ...BASIC, results: [{ quantity: 'gain_dbi', value: 1, label: 'Gain' }] }, resultMessage);
  await bad({ ...BASIC, results: [{ quantity: 'other', value: 1 }] }, resultMessage);
  await bad({ ...BASIC, results: [{ quantity: 'other', value: 1, label: 'x'.repeat(41) }] });
  await bad({ ...BASIC, results: [{ quantity: 'other', value: 1, label: 'Q', unit: 'x'.repeat(17) }] });
  await bad({ ...BASIC, image_base64: b64(new TextEncoder().encode('GIF89a not a picture')) }, 'The picture must be a PNG, JPEG or WebP image.');
  await bad({ ...BASIC, image_base64: b64(pngWithText(8, 8)) }, 'The picture must be 16 to 4096 pixels on each side.');
  assert.equal(h.count('SELECT COUNT(*) FROM makes'), 0);
  assert.deepEqual(imageKeys(h), []);
  const ok = await post(h, 'mv-a', item, {
    ...BASIC,
    agreement: null,
    tool: '',
    results: Array.from({ length: 8 }, (_, i) => ({ quantity: 'other', label: `Q${i}`, value: i, frequency_hz: 1e13 })),
  });
  assert.equal(ok.status, 201, ok.text);
  assert.deepEqual([ok.json.make.agreement, ok.json.make.tool, ok.json.make.image], [null, '', null]);
});

test('the first make on a design earns 1 point once; own designs and second makes earn nothing', async () => {
  const h = await createSocialHarness();
  const item = await h.seedItem('pt-owner');
  const item2 = await h.seedItem('pt-owner');
  members(h, 'pt-owner', 'pt-a');
  const first = await post(h, 'pt-a', item, BASIC);
  assert.deepEqual([first.status, first.json.points_awarded], [201, 1]);
  assert.equal(h.points('pt-a'), 1);
  const second = await post(h, 'pt-a', item, BASIC);
  assert.deepEqual([second.status, second.json.points_awarded], [201, 0]);
  assert.equal(h.points('pt-a'), 1);
  // Deleting keeps the point; a make after the deletion earns nothing either.
  assert.equal((await h.call('DELETE', `/api/v1/makes/${first.json.make.id}`, { as: 'pt-a' })).status, 200);
  assert.equal((await h.call('DELETE', `/api/v1/makes/${second.json.make.id}`, { as: 'pt-a' })).status, 200);
  assert.equal(h.points('pt-a'), 1);
  h.clock.now += 86_400_000;
  const third = await post(h, 'pt-a', item, BASIC);
  assert.equal(third.json.points_awarded, 0);
  const own = await post(h, 'pt-owner', item2, BASIC);
  assert.deepEqual([own.status, own.json.points_awarded, own.json.make.by_owner], [201, 0, true]);
  assert.equal(h.points('pt-owner'), 0);
  assert.equal(h.count(`SELECT COUNT(*) FROM notifications WHERE actor_uid = 'pt-owner'`), 0, 'no notification for oneself');
  assert.equal(h.count(`SELECT COUNT(*) FROM points_ledger WHERE uid = 'pt-a' AND reason = 'make'`), 1);
});

test('makes summary counts matches, partial and differs', async () => {
  const h = await createSocialHarness();
  const item = await h.seedItem('sm-owner');
  members(h, 'sm-a', 'sm-b', 'sm-c', 'sm-d');
  await post(h, 'sm-a', item, { ...BASIC, agreement: 'matches' });
  await post(h, 'sm-b', item, { ...BASIC, agreement: 'matches' });
  await post(h, 'sm-c', item, { ...BASIC, agreement: 'differs' });
  const d = await post(h, 'sm-d', item, { ...BASIC, agreement: 'partial' });
  await post(h, 'sm-d', item, BASIC);
  const list = await h.call('GET', `/api/v1/items/${item}/makes?limit=2`);
  assert.deepEqual(list.json.summary, { total: 5, matches: 2, partial: 1, differs: 1 });
  assert.equal(list.json.makes.length, 2);
  const next = await h.call('GET', `/api/v1/items/${item}/makes?limit=2&cursor=${encodeURIComponent(list.json.next_cursor)}`);
  assert.equal(next.json.makes.length, 2);
  const last = await h.call('GET', `/api/v1/items/${item}/makes?limit=2&cursor=${encodeURIComponent(next.json.next_cursor)}`);
  assert.deepEqual([last.json.makes.length, last.json.next_cursor], [1, null]);
  assert.equal((await h.call('DELETE', `/api/v1/makes/${d.json.make.id}`, { as: 'sm-d' })).json.make_count, 4);
  const after = await h.call('GET', `/api/v1/items/${item}/makes`);
  assert.deepEqual(after.json.summary, { total: 4, matches: 2, partial: 0, differs: 1 });
  assert.equal((await h.call('GET', `/api/v1/items/${item}/makes?cursor=bad`)).status, 400);
});

test('the author may delete a make; the design owner may not', async () => {
  const h = await createSocialHarness();
  const item = await h.seedItem('md-owner');
  members(h, 'md-owner', 'md-a', 'md-b', 'admin-1');
  const r = await post(h, 'md-a', item, { ...BASIC, image_base64: b64(pngWithText()) });
  const id = r.json.make.id as string;
  const owner = await h.call('DELETE', `/api/v1/makes/${id}`, { as: 'md-owner' });
  assert.deepEqual([owner.status, owner.json.error.message], [403, 'Only the author can delete this make.']);
  assert.equal((await h.call('DELETE', `/api/v1/makes/${id}`)).status, 401);
  assert.equal((await h.call('DELETE', `/api/v1/makes/${id}`, { token: await h.tokenFor('md-a', { email_verified: false }) })).status, 403);
  const del = await h.call('DELETE', `/api/v1/makes/${id}`, { as: 'md-a' });
  assert.deepEqual([del.status, del.json], [200, { ok: true, make_count: 0 }]);
  assert.deepEqual(imageKeys(h), [], 'the image is deleted');
  const again = await h.call('DELETE', `/api/v1/makes/${id}`, { as: 'md-a' });
  assert.deepEqual([again.status, again.json], [200, { ok: true, make_count: 0 }]);
  assert.equal(h.count(`SELECT COUNT(*) FROM makes WHERE id = ? AND status = 'deleted'`, id), 1);
  assert.equal((await h.call('GET', `/api/v1/makes/${id}`)).status, 404);
  // An administrator may delete someone's make.
  const other = await post(h, 'md-b', item, BASIC);
  const admin = await h.call('DELETE', `/api/v1/makes/${other.json.make.id}`, { as: 'admin-1' });
  assert.equal(admin.status, 200, admin.text);
});

test('a refused make leaves no image object behind', async () => {
  const h = await createSocialHarness();
  const item = await h.seedItem('rf-owner');
  members(h, 'rf-a');
  assert.equal((await post(h, 'rf-a', item, { ...BASIC, image_base64: b64(pngWithText()) })).status, 201);
  assert.equal(imageKeys(h).length, 1);
  // The burst limit (1 a minute) refuses the next one before any put.
  const puts = h.r2.puts;
  const burst = await post(h, 'rf-a', item, { ...BASIC, image_base64: b64(pngWithText()) }, 1000);
  assert.equal(burst.status, 429);
  assert.equal(h.r2.puts, puts);
  // A make admitted by the read but refused by the conditional insert (a concurrent make) deletes its image.
  const raw = h.db.raw;
  h.clock.now += STEP;
  const realBatch = h.db.batch.bind(h.db);
  let injected = false;
  (h.db as unknown as { batch: typeof realBatch }).batch = async (statements) => {
    if (!injected) {
      injected = true;
      raw.prepare(`INSERT INTO makes (id, item_id, author_uid, method, note, created_at) VALUES ('racemake00', ?, 'rf-a', 'simulation', 'race', ?)`).run(item, h.clock.now);
    }
    return realBatch(statements);
  };
  const raced = await h.call('POST', `/api/v1/items/${item}/makes`, { as: 'rf-a', body: { ...BASIC, image_base64: b64(pngWithText()) } });
  (h.db as unknown as { batch: typeof realBatch }).batch = realBatch;
  assert.equal(raced.status, 429, raced.text);
  assert.equal(imageKeys(h).length, 1, 'only the first make keeps an image');
  assert.equal(h.count(`SELECT COUNT(*) FROM makes WHERE author_uid = 'rf-a' AND image_type IS NOT NULL`), 1);
});

test('a maker\'s makes tab lists visible makes on published designs', async () => {
  const h = await createSocialHarness();
  const shown = await h.seedItem('tb-owner', { title: 'Shown' });
  const later = await h.seedItem('tb-owner', { title: 'Hidden later' });
  h.seedUser('tb-a', 10); // level 2: 5 makes a day
  members(h, 'tb-a', 'admin-1');
  const m1 = await post(h, 'tb-a', shown, BASIC);
  const m2 = await post(h, 'tb-a', later, BASIC);
  const m3 = await post(h, 'tb-a', shown, BASIC);
  const m4 = await post(h, 'tb-a', shown, BASIC);
  h.db.raw.prepare(`UPDATE items SET status = 'hidden' WHERE id = ?`).run(later);
  assert.equal((await h.call('DELETE', `/api/v1/makes/${m3.json.make.id}`, { as: 'tb-a' })).status, 200);
  assert.equal((await h.call('POST', `/api/v1/admin/makes/${m4.json.make.id}/hide`, { as: 'admin-1' })).status, 200);
  const tab = await h.call('GET', `/api/v1/makers/${h.publicId('tb-a')}/makes`);
  assert.equal(tab.status, 200, tab.text);
  assert.deepEqual(tab.json.makes.map((m: { id: string }) => m.id), [m1.json.make.id]);
  assert.equal(tab.json.next_cursor, null);
  assert.ok(m2.json.make.id);
  assert.equal((await h.call('GET', '/api/v1/makers/0000000000/makes')).status, 404);
  assert.equal((await h.call('GET', '/api/v1/makers/bad/makes')).status, 404);
});

test('the daily make limit answers 429 with today\'s make when the limit is 1', async () => {
  const h = await createSocialHarness();
  const item = await h.seedItem('dm-owner');
  members(h, 'dm-a');
  // Level 1: 2 a day.
  assert.equal((await post(h, 'dm-a', item, BASIC)).status, 201);
  assert.equal((await post(h, 'dm-a', item, BASIC)).status, 201);
  const third = await post(h, 'dm-a', item, BASIC);
  assert.deepEqual([third.status, third.json.error.message], [429, 'You have used all 2 makes for today; the limit resets at 00:00 UTC.']);
  // No level has a daily make limit of 1 today; the wording for a limit of 1 is the shared quota answer's.
  const one = await import('../src/social/limits.ts');
  assert.equal(one.socialQuotaError('make', 1, 1, h.clock.now).message, "You have used today's make; the limit resets at 00:00 UTC.");
  h.seedUser('dm-new');
  const fresh = await post(h, 'dm-new', item, BASIC);
  assert.deepEqual([fresh.status, fresh.json.error.message], [403, 'New accounts can post a make an hour after joining.']);
  assert.equal((await h.call('POST', `/api/v1/items/${item}/makes`, { body: BASIC })).status, 401);
  // The next UTC day opens again.
  h.clock.now += 86_400_000;
  assert.equal((await post(h, 'dm-a', item, BASIC)).status, 201);
});
