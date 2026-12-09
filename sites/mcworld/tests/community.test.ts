// MCW community interface: public maker ids, the official and featured flags, Studio opens,
// listing filters and sorts, facets and makers (migration 0004).

import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { DatabaseSync } from 'node:sqlite';
import { test } from 'node:test';
import { MIGRATION_URLS } from './helpers/d1.ts';
import { DAY_MS, createHarness } from './helpers/harness.ts';

type Harness = Awaited<ReturnType<typeof createHarness>>;
type Json = Record<string, any>;

const ID = /^[0-9a-hjkmnp-tv-z]{10}$/;
const admin = { as: 'admin-1' };

/** Seeds an item and sets the 0004 and listing columns the seed helper does not take. */
async function seed(
  h: Harness,
  owner: string,
  fields: { title?: string; tags?: string[]; kind?: string; license?: string; createdAt?: number; downloads?: number; featuredAt?: number | null; status?: string } = {},
): Promise<string> {
  const id = await h.seedItem(owner, { title: fields.title, tags: fields.tags, createdAt: fields.createdAt, downloads: fields.downloads, status: fields.status });
  if (fields.kind) h.db.raw.prepare('UPDATE items SET kind = ? WHERE id = ?').run(fields.kind, id);
  if (fields.license) h.db.raw.prepare('UPDATE items SET license = ? WHERE id = ?').run(fields.license, id);
  if (fields.featuredAt !== undefined) h.db.raw.prepare('UPDATE items SET featured_at = ? WHERE id = ?').run(fields.featuredAt, id);
  return id;
}

function setPublicId(h: Harness, uid: string, publicId: string, official = false): void {
  h.db.raw.prepare('UPDATE users SET public_id = ?, official = ? WHERE uid = ?').run(publicId, official ? 1 : 0, uid);
}

async function ids(h: Harness, query: string): Promise<string[]> {
  const r = await h.call('GET', `/api/v1/items${query}`);
  assert.equal(r.status, 200, r.text);
  return (r.json as Json).items.map((it: Json) => it.id);
}

async function refused(h: Harness, path: string, message: string): Promise<void> {
  const r = await h.call('GET', path);
  assert.equal(r.status, 400, `${path}: ${r.text}`);
  assert.equal((r.json as Json).error.code, 'invalid');
  assert.equal((r.json as Json).error.message, message);
}

/** No uid field, no account uid among `uids`, and no email address in an answer. */
function noPrivateFields(text: string, uids: string[]): void {
  assert.ok(!/"uid"|owner_uid|@example\.test|"email"/.test(text), text);
  for (const uid of uids) assert.ok(!text.includes(uid), `${uid} in ${text}`);
}

test('migration 0004 gives every existing user a public id and keeps old rows readable', () => {
  const db = new DatabaseSync(':memory:');
  for (const url of MIGRATION_URLS.slice(0, 3)) db.exec(readFileSync(url, 'utf8'));
  for (const uid of ['old-1', 'old-2', 'old-3']) {
    db.prepare('INSERT INTO users (uid, display_name, points, created_at) VALUES (?, ?, 4, 1)').run(uid, uid);
  }
  db.prepare(
    `INSERT INTO items (id, owner_uid, kind, schema, title, description, tags, license, summary, payload_bytes,
       has_thumbnail, remix_of, status, downloads, created_at, updated_at)
     VALUES ('s000000001', 'old-1', 'unit-cell', 'metahz.unit-cell-project/1', 'Old', '', '[]', 'CC0-1.0', '{}', 10, 0, NULL, 'published', 3, 1, 1)`,
  ).run();
  db.exec(readFileSync(MIGRATION_URLS[3], 'utf8'));
  const users = db.prepare('SELECT uid, public_id, official FROM users ORDER BY uid').all() as Json[];
  assert.equal(users.length, 3);
  for (const u of users) {
    assert.match(String(u.public_id), ID);
    assert.equal(u.official, 0);
  }
  assert.equal(new Set(users.map((u) => u.public_id)).size, 3);
  assert.deepEqual({ ...db.prepare('SELECT featured_at, opens, downloads FROM items').get() }, { featured_at: null, opens: 0, downloads: 3 });
  // The previous Worker's statements still work on the migrated database.
  db.prepare('INSERT OR IGNORE INTO users (uid, display_name, points, created_at) VALUES (?, ?, 0, ?)').run('new-1', 'New', 2);
  const old = db
    .prepare(
      `SELECT i.id, i.owner_uid, u.display_name AS owner_name, i.kind, i.schema, i.title, i.description, i.tags, i.license,
         i.summary, i.payload_bytes, i.has_thumbnail, i.remix_of, i.status, i.downloads, i.created_at, i.updated_at,
         i.format, i.file_name FROM items i JOIN users u ON u.uid = i.owner_uid WHERE i.id = ?`,
    )
    .get('s000000001') as Json;
  assert.equal(old.owner_name, 'old-1');
  const indexes = (db.prepare(`SELECT name FROM sqlite_master WHERE type = 'index' AND name IN ('users_public_id', 'items_featured', 'download_events_item_time') ORDER BY name`).all() as Json[]).map((r) => r.name);
  assert.deepEqual(indexes, ['download_events_item_time', 'items_featured', 'users_public_id']);
  db.close();
});

test('an item carries owner id, official, level, featured, opens, updated_at and opens_in_studio', async () => {
  const h = await createHarness();
  h.seedUser('u-off', 35);
  const id = await seed(h, 'u-off', { featuredAt: 5 });
  setPublicId(h, 'u-off', 'k3m9x2p4q8', true);
  const plain = await seed(h, 'u-plain');
  h.db.raw.prepare('UPDATE users SET public_id = NULL WHERE uid = ?').run('u-plain');
  const aedt = await seed(h, 'u-off', { kind: 'aedt-project' });
  const item = (await h.call('GET', `/api/v1/items/${id}`)).json.item as Json;
  assert.deepEqual(item.owner, { display_name: 'Seed u-off', id: 'k3m9x2p4q8', official: true, level: 3 });
  assert.equal(item.featured, true);
  assert.equal(item.opens, 0);
  assert.equal(item.updated_at, new Date(h.clock.now).toISOString());
  assert.equal(item.opens_in_studio, true);
  const other = (await h.call('GET', `/api/v1/items/${plain}`)).json.item as Json;
  assert.deepEqual(other.owner, { display_name: 'Seed u-plain', official: false, level: 1 });
  assert.equal(other.featured, false);
  assert.equal((await h.call('GET', `/api/v1/items/${aedt}`)).json.item.opens_in_studio, false);
  const listed = (await h.call('GET', '/api/v1/items')).json.items as Json[];
  assert.deepEqual(listed.find((it) => it.id === id)?.owner, item.owner);
});

test('kind accepts a comma list and refuses unknown kinds and more than 20', async () => {
  const h = await createHarness();
  const cell = await seed(h, 'u-a');
  const scene = await seed(h, 'u-a', { kind: 'metasurface-scene' });
  const filter = await seed(h, 'u-a', { kind: 'filter-draft' });
  assert.deepEqual((await ids(h, '?kind=unit-cell,filter-draft')).sort(), [cell, filter].sort());
  assert.deepEqual(await ids(h, '?kind=metasurface-scene,metasurface-scene'), [scene]);
  assert.deepEqual(await ids(h, '?kind=unit-cell'), [cell]);
  await refused(h, '/api/v1/items?kind=unit-cell,antenna-x', 'The kind of design is not supported.');
  await refused(h, '/api/v1/items?kind=unit-cell,', 'The kind of design is not supported.');
  const many = Array.from({ length: 21 }, () => 'unit-cell');
  // Duplicates merge, so 21 copies of one kind are one kind.
  assert.deepEqual(await ids(h, `?kind=${many.join(',')}`), [cell]);
  const { KINDS } = await import('../src/validate.ts');
  const known = Object.keys(KINDS);
  if (known.length > 20) await refused(h, `/api/v1/items?kind=${known.slice(0, 21).join(',')}`, 'Choose at most 20 kinds.');
  else {
    const { parseListFilters } = await import('../src/validate.ts');
    assert.equal(parseListFilters(new URLSearchParams(`kind=${known.join(',')}`)).kinds.length, known.length);
  }
});

test('tag filters by one whole tag and refuses a bad tag', async () => {
  const h = await createHarness();
  const a = await seed(h, 'u-a', { tags: ['ris', 'mmwave'] });
  const b = await seed(h, 'u-a', { tags: ['ris-array'] });
  await seed(h, 'u-a', { tags: [] });
  assert.deepEqual(await ids(h, '?tag=ris'), [a]);
  assert.deepEqual(await ids(h, '?tag=ris-array'), [b]);
  assert.deepEqual(await ids(h, '?tag=mmwave'), [a]);
  assert.deepEqual(await ids(h, '?tag=array'), []);
  for (const bad of ['RIS', 'a b', 'x'.repeat(25), '', 'ris%22']) {
    await refused(h, `/api/v1/items?tag=${bad}`, 'The tag must be 1 to 24 lower-case letters, digits or hyphens.');
  }
});

test('license, owner, official, featured and since_days filter the listing', async () => {
  const h = await createHarness();
  const now = h.clock.now;
  const byOff = await seed(h, 'u-off', { license: 'CC-BY-4.0', featuredAt: now });
  setPublicId(h, 'u-off', 'aaaaaaaaaa', true);
  const old = await seed(h, 'u-b', { createdAt: now - 40 * DAY_MS });
  setPublicId(h, 'u-b', 'bbbbbbbbbb');
  const recent = await seed(h, 'u-b', { createdAt: now - 2 * DAY_MS });
  assert.deepEqual(await ids(h, '?license=CC-BY-4.0'), [byOff]);
  assert.deepEqual((await ids(h, '?owner=bbbbbbbbbb')).sort(), [old, recent].sort());
  assert.deepEqual(await ids(h, '?owner=cccccccccc'), []);
  assert.deepEqual(await ids(h, '?official=1'), [byOff]);
  assert.deepEqual(await ids(h, '?featured=1'), [byOff]);
  assert.deepEqual((await ids(h, '?since_days=7')).sort(), [byOff, recent].sort());
  assert.deepEqual((await ids(h, '?since_days=365')).length, 3);
  assert.deepEqual(await ids(h, '?owner=bbbbbbbbbb&since_days=30'), [recent]);
  await refused(h, '/api/v1/items?license=GPL', 'The licence is not supported.');
  await refused(h, '/api/v1/items?owner=u-b', 'That maker address is not valid.');
  await refused(h, '/api/v1/items?official=true', 'Use official=1.');
  await refused(h, '/api/v1/items?featured=0', 'Use featured=1.');
  for (const bad of ['0', '366', '-1', '1.5', 'abc', '']) await refused(h, `/api/v1/items?since_days=${bad}`, 'Use since_days from 1 to 365.');
  await refused(h, '/api/v1/items?sort=hot', 'The sort must be new, popular, trending or featured.');
});

test('featured sort lists only featured items, newest first, with a working cursor', async () => {
  const h = await createHarness();
  const now = h.clock.now;
  const f1 = await seed(h, 'u-a', { featuredAt: now - 3000 });
  const f2 = await seed(h, 'u-a', { featuredAt: now - 1000 });
  const f3 = await seed(h, 'u-a', { featuredAt: now - 2000 });
  await seed(h, 'u-a');
  const first = await h.call('GET', '/api/v1/items?sort=featured&limit=2');
  assert.deepEqual((first.json as Json).items.map((it: Json) => it.id), [f2, f3]);
  const cursor = (first.json as Json).next_cursor as string;
  assert.match(cursor, /^f\.\d+\.[0-9a-hjkmnp-tv-z]{10}$/);
  const second = await h.call('GET', `/api/v1/items?sort=featured&limit=2&cursor=${cursor}`);
  assert.deepEqual((second.json as Json).items.map((it: Json) => it.id), [f1]);
  assert.equal((second.json as Json).next_cursor, null);
  await refused(h, `/api/v1/items?sort=new&cursor=${cursor}`, 'The page cursor is not valid.');
  await refused(h, '/api/v1/items?sort=featured&cursor=n.1.s000000001', 'The page cursor is not valid.');
});

test('trending orders by downloads in the last 7 days and has no cursor', async () => {
  const h = await createHarness();
  const now = h.clock.now;
  const stale = await seed(h, 'u-a', { downloads: 50 });
  const hot = await seed(h, 'u-a', { downloads: 2 });
  const warm = await seed(h, 'u-a', { downloads: 1 });
  const cold = await seed(h, 'u-a', { downloads: 0 });
  const event = h.db.raw.prepare('INSERT INTO download_events (uid, item_id, day, created_at) VALUES (?, ?, ?, ?)');
  for (let i = 0; i < 50; i += 1) event.run(`old-${i}`, stale, '2026-11-01', now - 20 * DAY_MS);
  event.run('d-1', hot, '2026-12-01', now - DAY_MS);
  event.run('d-2', hot, '2026-12-02', now);
  event.run('d-3', warm, '2026-11-28', now - 4 * DAY_MS);
  const r = await h.call('GET', '/api/v1/items?sort=trending&limit=3');
  assert.deepEqual((r.json as Json).items.map((it: Json) => it.id), [hot, warm, stale]);
  assert.equal((r.json as Json).next_cursor, null);
  assert.deepEqual((await ids(h, '?sort=trending')).at(-1), cold);
  await refused(h, '/api/v1/items?sort=trending&cursor=n.1.s000000001', 'The page cursor is not valid.');
});

test('facets count every dimension without its own filter', async () => {
  const h = await createHarness();
  await seed(h, 'u-off', { kind: 'unit-cell', license: 'CC-BY-4.0', featuredAt: 1 });
  setPublicId(h, 'u-off', 'aaaaaaaaaa', true);
  await seed(h, 'u-b', { kind: 'unit-cell', license: 'CC0-1.0' });
  await seed(h, 'u-b', { kind: 'filter-draft', license: 'CC0-1.0' });
  await seed(h, 'u-b', { kind: 'filter-draft', status: 'hidden' });
  const all = (await h.call('GET', '/api/v1/facets')).json as Json;
  assert.deepEqual(all, {
    total: 3,
    kinds: { 'filter-draft': 1, 'unit-cell': 2 },
    licenses: { 'CC-BY-4.0': 1, 'CC0-1.0': 2 },
    tags: [],
    official: 1,
    featured: 1,
  });
  const filtered = (await h.call('GET', '/api/v1/facets?kind=unit-cell&license=CC0-1.0&sort=popular&limit=1&cursor=junk')).json as Json;
  assert.equal(filtered.total, 1);
  assert.deepEqual(filtered.kinds, { 'filter-draft': 1, 'unit-cell': 1 });
  assert.deepEqual(filtered.licenses, { 'CC-BY-4.0': 1, 'CC0-1.0': 1 });
  assert.equal(filtered.official, 0);
  const official = (await h.call('GET', '/api/v1/facets?official=1')).json as Json;
  assert.equal(official.total, 1);
  assert.equal(official.official, 1);
  assert.deepEqual(official.kinds, { 'unit-cell': 1 });
  const featured = (await h.call('GET', '/api/v1/facets?featured=1&kind=filter-draft')).json as Json;
  assert.equal(featured.total, 0);
  assert.equal(featured.featured, 0);
  assert.deepEqual(featured.kinds, { 'unit-cell': 1 });
  const bad = await h.call('GET', '/api/v1/facets?kind=nope');
  assert.equal(bad.status, 400);
});

test('facets list the top tags with counts', async () => {
  const h = await createHarness();
  await seed(h, 'u-a', { tags: ['ris', 'mmwave'] });
  await seed(h, 'u-a', { tags: ['ris', 'beam-steering'] });
  await seed(h, 'u-a', { tags: ['ris'] });
  await seed(h, 'u-a', { tags: ['absorber'] });
  for (let i = 0; i < 45; i += 1) await seed(h, 'u-a', { tags: [`t${String(i).padStart(2, '0')}`] });
  const r = (await h.call('GET', '/api/v1/facets')).json as Json;
  assert.equal(r.tags.length, 40);
  assert.deepEqual(r.tags.slice(0, 4), [
    { tag: 'ris', count: 3 },
    { tag: 'absorber', count: 1 },
    { tag: 'beam-steering', count: 1 },
    { tag: 'mmwave', count: 1 },
  ]);
  const withTag = (await h.call('GET', '/api/v1/facets?tag=mmwave')).json as Json;
  assert.equal(withTag.total, 1);
  assert.equal(withTag.tags.length, 40);
  const scoped = (await h.call('GET', '/api/v1/facets?q=nothing-matches')).json as Json;
  assert.deepEqual(scoped.tags, []);
});

test('Discover items and facets match kind names, alongside existing content matches', async () => {
  const h = await createHarness();
  const kinds = [
    ['unit-cell', 'UNIT CELL'],
    ['filter-draft', 'filter'],
    ['metasurface-scene', 'metasurface'],
    ['aedt-project', 'aedt'],
    ['lens-form', 'Lenses'],
    ['rfic-project', 'rfic'],
    ['antenna-project', 'antenna'],
    ['foreign-touchstone', 'touchstone'],
    ['foreign-csv-pattern', 'Pattern table'],
  ] as const;
  for (const [kind] of kinds) await seed(h, 'u-a', { kind, title: 'Sample design' });
  const item = await seed(h, 'u-b', { kind: 'foreign-step', title: 'A unit cell companion' });
  await seed(h, 'u-b', { kind: 'unit-cell', title: 'Hidden match', status: 'hidden' });

  for (const [kind, q] of kinds) {
    const query = new URLSearchParams({ q });
    const list = await h.call('GET', `/api/v1/items?${query}`);
    assert.equal(list.status, 200, list.text);
    const expected = kind === 'unit-cell' ? ['foreign-step', kind] : [kind];
    assert.deepEqual(list.json.items.map((row: Json) => row.kind).sort(), expected);
    const counts = await h.call('GET', `/api/v1/facets?${query}`);
    assert.equal(counts.status, 200, counts.text);
    assert.equal(counts.json.total, expected.length);
    assert.deepEqual(counts.json.kinds, Object.fromEntries(expected.map((id) => [id, 1])));
  }
  assert.deepEqual(await ids(h, '?q=unit%20cell&kind=foreign-step'), [item]);
  assert.equal((await ids(h, '?q=unit-cell')).length, 1);
});

test('maker pages show public facts with zero or more published designs; unknown makers return 404', async () => {
  const h = await createHarness();
  h.seedUser('u-maker', 12, 'Ada');
  await seed(h, 'u-maker', { downloads: 4 });
  await seed(h, 'u-maker', { downloads: 3 });
  await seed(h, 'u-maker', { downloads: 9, status: 'hidden' });
  setPublicId(h, 'u-maker', 'mmmmmmmmmm', true);
  h.seedUser('u-empty', 0, 'New maker');
  setPublicId(h, 'u-empty', 'eeeeeeeeee');
  await seed(h, 'u-empty', { downloads: 9, status: 'hidden' });
  const r = await h.call('GET', '/api/v1/makers/mmmmmmmmmm');
  assert.equal(r.status, 200);
  assert.deepEqual((r.json as Json).maker, {
    id: 'mmmmmmmmmm',
    display_name: 'Ada',
    joined_at: new Date(h.clock.now).toISOString(),
    level: 2,
    official: true,
    designs: 2,
    downloads: 7,
  });
  noPrivateFields(r.text, ['u-maker']);
  const empty = await h.call('GET', '/api/v1/makers/eeeeeeeeee');
  assert.equal(empty.status, 200, empty.text);
  assert.deepEqual(empty.json.maker, {
    id: 'eeeeeeeeee',
    display_name: 'New maker',
    joined_at: new Date(h.clock.now).toISOString(),
    level: 1,
    official: false,
    designs: 0,
    downloads: 0,
  });
  noPrivateFields(empty.text, ['u-empty']);
  assert.deepEqual(await ids(h, '?owner=eeeeeeeeee'), []);
  for (const path of ['/api/v1/makers/zzzzzzzzzz', '/api/v1/makers/u-maker', '/api/v1/makers/ABC']) {
    const miss = await h.call('GET', path);
    assert.equal(miss.status, 404, path);
    assert.equal((miss.json as Json).error.message, 'That maker does not exist.');
  }
});

test('maker search needs 2 to 40 characters and lists makers with published designs only', async () => {
  const h = await createHarness();
  for (const [uid, name, pid, downloads] of [
    ['u-1', 'Ada Antenna', 'aaaaaaaaa1', 1],
    ['u-2', 'ada lens', 'aaaaaaaaa2', 9],
    ['u-3', 'Adam Hidden', 'aaaaaaaaa3', 0],
    ['u-4', 'Bob', 'aaaaaaaaa4', 5],
  ] as const) {
    h.seedUser(uid, 0, name);
    await seed(h, uid, { downloads, status: uid === 'u-3' ? 'hidden' : 'published' });
    setPublicId(h, uid, pid);
  }
  const r = await h.call('GET', '/api/v1/makers?q=%20ADA%20');
  assert.equal(r.status, 200);
  assert.deepEqual((r.json as Json).makers.map((m: Json) => [m.id, m.display_name, m.downloads]), [
    ['aaaaaaaaa2', 'ada lens', 9],
    ['aaaaaaaaa1', 'Ada Antenna', 1],
  ]);
  noPrivateFields(r.text, ['u-1', 'u-2', 'u-3', 'u-4']);
  for (let i = 0; i < 8; i += 1) {
    h.seedUser(`u-x${i}`, 0, `Xavier ${i}`);
    await seed(h, `u-x${i}`);
    setPublicId(h, `u-x${i}`, `xxxxxxxxx${i}`);
  }
  assert.equal(((await h.call('GET', '/api/v1/makers?q=xavier')).json as Json).makers.length, 6);
  for (const bad of ['', 'a', '%20a%20', 'x'.repeat(41), 'a%01b']) {
    await refused(h, `/api/v1/makers?q=${bad}`, 'Search makers with 2 to 40 characters.');
  }
  await refused(h, '/api/v1/makers', 'Search makers with 2 to 40 characters.');
});

test('only an administrator can feature or unfeature an item', async () => {
  const h = await createHarness();
  const id = await seed(h, 'u-a');
  const removed = await seed(h, 'u-a', { status: 'removed' });
  assert.equal((await h.call('POST', `/api/v1/admin/items/${id}/feature`)).status, 401);
  assert.equal((await h.call('POST', `/api/v1/admin/items/${id}/feature`, { as: 'u-a' })).status, 403);
  const on = await h.call('POST', `/api/v1/admin/items/${id}/feature`, admin);
  assert.deepEqual(on.json, { ok: true, featured: true });
  assert.equal((await h.call('GET', `/api/v1/items/${id}`)).json.item.featured, true);
  assert.deepEqual(await ids(h, '?sort=featured'), [id]);
  const off = await h.call('POST', `/api/v1/admin/items/${id}/unfeature`, admin);
  assert.deepEqual(off.json, { ok: true, featured: false });
  assert.equal((await h.call('GET', `/api/v1/items/${id}`)).json.item.featured, false);
  for (const target of [removed, 'zzzzzzzzzz']) {
    const r = await h.call('POST', `/api/v1/admin/items/${target}/feature`, admin);
    assert.equal(r.status, 404);
    assert.equal((r.json as Json).error.message, 'That MCItem does not exist.');
  }
  assert.equal((await h.call('GET', `/api/v1/admin/items/${id}/feature`, admin)).status, 405);
});

test("an admitted Open in Studio adds one open; a download, a repeat or the owner's own open does not", async () => {
  const h = await createHarness();
  const id = await seed(h, 'u-owner');
  const opens = () => Number((h.db.raw.prepare('SELECT opens FROM items WHERE id = ?').get(id) as Json).opens);
  const open = (as: string) => h.call('POST', `/api/v1/items/${id}/open-ticket`, { as });
  assert.equal((await open('u-owner')).status, 200);
  assert.equal(opens(), 0);
  assert.equal((await h.call('POST', `/api/v1/items/${id}/download`, { as: 'u-reader' })).status, 200);
  assert.equal(opens(), 0);
  const first = await open('u-opener');
  assert.equal(first.status, 200);
  assert.equal((first.json as Json).counted, true);
  assert.equal(opens(), 1);
  const repeat = await open('u-opener');
  assert.equal(repeat.status, 200);
  assert.equal((repeat.json as Json).counted, false);
  assert.equal(opens(), 1);
  // The reader downloaded today already, so opening is a repeat too.
  await open('u-reader');
  assert.equal(opens(), 1);
  h.clock.now += DAY_MS;
  await open('u-opener');
  assert.equal(opens(), 2);
  assert.equal((await h.call('GET', `/api/v1/items/${id}`)).json.item.opens, 2);
});

test('no answer contains a uid or an email address', async () => {
  const h = await createHarness();
  h.seedUser('u-secret', 0, 'Secret maker');
  const id = await seed(h, 'u-secret', { tags: ['ris'], featuredAt: 1 });
  setPublicId(h, 'u-secret', 'ssssssssss', true);
  const me = await h.call('GET', '/api/v1/me', { as: 'u-fresh' });
  const fresh = (me.json as Json).account.public_id as string;
  assert.match(fresh, ID);
  await seed(h, 'u-fresh');
  for (const path of [
    '/api/v1/items',
    '/api/v1/items?sort=trending',
    '/api/v1/items?sort=featured',
    '/api/v1/items?official=1&tag=ris&owner=ssssssssss',
    `/api/v1/items/${id}`,
    '/api/v1/facets',
    '/api/v1/facets?official=1',
    '/api/v1/makers/ssssssssss',
    `/api/v1/makers/${fresh}`,
    '/api/v1/makers?q=maker',
  ]) {
    const r = await h.call('GET', path);
    assert.equal(r.status, 200, path);
    noPrivateFields(r.text, ['u-secret', 'u-fresh']);
  }
  const feature = await h.call('POST', `/api/v1/admin/items/${id}/unfeature`, admin);
  noPrivateFields(feature.text, ['u-secret', 'admin-1']);
});

test('the new public routes answer HEAD like GET with CORS headers', async () => {
  const h = await createHarness();
  await seed(h, 'u-a');
  setPublicId(h, 'u-a', 'hhhhhhhhhh');
  for (const path of ['/api/v1/facets', '/api/v1/makers?q=seed', '/api/v1/makers/hhhhhhhhhh', '/api/v1/makers/zzzzzzzzzz', '/api/v1/items?sort=trending']) {
    const get = await h.call('GET', path, { origin: 'https://metahz.ai' });
    const head = await h.call('HEAD', path, { origin: 'https://metahz.ai' });
    assert.equal(head.status, get.status, path);
    assert.equal(head.text, '', path);
    for (const name of ['Content-Type', 'Cache-Control', 'X-Content-Type-Options', 'Access-Control-Allow-Origin', 'Vary']) {
      assert.equal(head.headers.get(name), get.headers.get(name), `${path} ${name}`);
    }
    assert.equal(get.headers.get('Access-Control-Allow-Origin'), 'https://metahz.ai');
    const pre = await h.call('OPTIONS', path.split('?')[0], { origin: 'https://metahz.ai' });
    const methods = path.startsWith('/api/v1/items') ? 'GET, HEAD, POST, OPTIONS' : 'GET, HEAD, OPTIONS';
    assert.equal(pre.headers.get('Access-Control-Allow-Methods'), methods, path);
  }
});
