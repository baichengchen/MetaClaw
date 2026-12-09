// The feed rule of the parts library (lane mcwparts DESIGN-PARTS 3.4, rules P1 and P2).

import assert from 'node:assert/strict';
import { test } from 'node:test';
import { ApiError } from '../src/http.ts';
import { CAP_EVERY, listScoped, mixCapped, parsePartsScope, scopedFacets } from '../src/parts/mix.ts';
import type { ItemScopeArg, ScopedListFn } from '../src/parts/mix.ts';
import type { Db, Facets, ItemRow } from '../src/store.ts';
import type { ListQuery } from '../src/validate.ts';
import { createPartsHarness } from './helpers/parts-harness.ts';
import { seedCommunity, seedParts } from './helpers/parts-fixture.ts';

const MODE = (await createPartsHarness()).mode;

test('mixCapped puts at most one part in every eight positions and never before seven community items', () => {
  const community = Array.from({ length: 100 }, (_, i) => `c${i}`);
  const parts = Array.from({ length: 100 }, (_, i) => `p${i}`);
  for (const limit of [1, 5, 7, 8, 9, 15, 16, 24, 48]) {
    const { page, usedCommunity, usedParts } = mixCapped(community, parts, limit);
    assert.equal(page.length, limit);
    assert.equal(usedParts, Math.floor(limit / CAP_EVERY), `limit ${limit}`);
    assert.equal(usedCommunity + usedParts, limit);
    page.forEach((x, i) => {
      const k = i + 1;
      assert.equal(x.startsWith('p'), k % 8 === 0, `limit ${limit} position ${k}`);
    });
    assert.deepEqual(page.filter((x) => x.startsWith('c')), community.slice(0, usedCommunity));
    assert.deepEqual(page.filter((x) => x.startsWith('p')), parts.slice(0, usedParts));
  }
  assert.deepEqual(mixCapped(community.slice(0, 5), parts, 24).page, community.slice(0, 5));
  assert.deepEqual(mixCapped(community.slice(0, 6), parts, 24).page, community.slice(0, 6));
  assert.deepEqual(mixCapped([], parts, 24), { page: [], usedCommunity: 0, usedParts: 0 });
  // No part left: every position is a community item.
  assert.deepEqual(mixCapped(community, [], 16).page, community.slice(0, 16));
});

test('mixCapped ends the page when the community items end', () => {
  const parts = ['p0', 'p1', 'p2'];
  const ten = Array.from({ length: 10 }, (_, i) => `c${i}`);
  assert.deepEqual(mixCapped(ten, parts, 24), { page: [...ten.slice(0, 7), 'p0', ...ten.slice(7)], usedCommunity: 10, usedParts: 1 });
  const seven = ten.slice(0, 7);
  const r = mixCapped(seven, parts, 24);
  assert.equal(r.usedCommunity, 7);
  assert.ok(r.page.length <= 8);
  assert.ok(r.usedParts <= 1);
  assert.deepEqual(r.page.slice(0, 7), seven);
  const fifteen = Array.from({ length: 15 }, (_, i) => `c${i}`);
  const f = mixCapped(fifteen, parts, 24);
  assert.equal(f.usedParts, 2);
  assert.equal(f.page.length, 17);
});

type FakeRow = ItemRow & { library: number };

function fakeRows(): FakeRow[] {
  const rows: FakeRow[] = [];
  for (let i = 0; i < 50; i += 1) rows.push({ id: `c${String(i).padStart(9, '0')}`, created_at: 1_000 + i * 3, downloads: i % 4, featured_at: null, library: 0 } as unknown as FakeRow);
  for (let i = 0; i < 20; i += 1) rows.push({ id: `pv${String(i).padStart(8, '0')}`, created_at: 1_001 + i * 7, downloads: 9, featured_at: null, library: 1 } as unknown as FakeRow);
  return rows;
}

/** listItems over memory rows: newest first with the 'new' cursor, scope by the library flag. */
function fakeList(rows: FakeRow[], calls: ItemScopeArg[] = []): ScopedListFn {
  return async (_db: Db, query: ListQuery, _now: number, scope: ItemScopeArg) => {
    calls.push(scope);
    let list = rows.filter((r) => (scope === 'all' ? true : scope === 'community' ? r.library === 0 : r.library === 1));
    list = [...list].sort((a, b) => b.created_at - a.created_at || (a.id < b.id ? 1 : -1));
    const c = query.cursor;
    if (c && c.sort === 'new') list = list.filter((r) => r.created_at < c.createdAt || (r.created_at === c.createdAt && r.id < c.id));
    const page = list.slice(0, query.limit + 1);
    const out = page.slice(0, query.limit);
    const last = out[out.length - 1];
    return { rows: out, nextCursor: page.length > query.limit && last ? `n.${last.created_at}.${last.id}` : null };
  };
}

test('a capped feed pages through every community item once with an x cursor', async () => {
  const rows = fakeRows();
  const community = rows.filter((r) => r.library === 0).sort((a, b) => b.created_at - a.created_at).map((r) => r.id);
  const parts = rows.filter((r) => r.library === 1).sort((a, b) => b.created_at - a.created_at).map((r) => r.id);
  for (const limit of [5, 16, 24]) {
    const seenCommunity: string[] = [];
    const seenParts: string[] = [];
    let cursor: string | null = null;
    let pages = 0;
    do {
      const params = new URLSearchParams({ limit: String(limit) });
      if (cursor) params.set('cursor', cursor);
      const page = await listScoped({} as Db, params, 'cap', 0, fakeList(rows));
      page.rows.forEach((r, i) => {
        const isPart = (r as FakeRow).library === 1;
        if (isPart) assert.equal((i + 1) % CAP_EVERY, 0, `limit ${limit}: a part at position ${i + 1}`);
        (isPart ? seenParts : seenCommunity).push(r.id);
      });
      assert.ok(page.rows.filter((r) => (r as FakeRow).library === 1).length <= Math.floor(limit / CAP_EVERY));
      cursor = page.nextCursor;
      // Once a part was shown the cursor carries both streams; before that it is today's plain cursor.
      if (cursor) assert.match(cursor, seenParts.length > 0 ? /^x~n\.\d+\.[0-9a-z]{10}~n\.\d+\.[0-9a-z]{10}$/ : /^n\.\d+\.[0-9a-z]{10}$/);
      pages += 1;
    } while (cursor && pages < 40);
    assert.deepEqual(seenCommunity, community, `limit ${limit}`);
    assert.deepEqual(seenParts, parts.slice(0, seenParts.length), `limit ${limit}: parts in order, none repeated`);
    if (limit >= CAP_EVERY) assert.ok(seenParts.length > 0);
    else assert.equal(seenParts.length, 0);
  }
  // A plain cursor applies to the community stream only; a broken x cursor is refused.
  const plain = await listScoped({} as Db, new URLSearchParams({ limit: '8', cursor: `n.${1_000 + 49 * 3}.c000000049` }), 'cap', 0, fakeList(rows));
  assert.equal(plain.rows[0].id, 'c000000048');
  for (const bad of ['x~', 'x~a~b~c', 'x~n.1.c000000001', 'x~zz~-', 'x~n.1.c000000001~p.1.2.c000000001']) {
    await assert.rejects(
      listScoped({} as Db, new URLSearchParams({ cursor: bad }), 'cap', 0, fakeList(rows)),
      (e: unknown) => e instanceof ApiError && e.code === 'invalid' && e.message === 'The page cursor is not valid.',
      bad,
    );
  }
  // Trending has no cursor.
  const trending = await listScoped({} as Db, new URLSearchParams({ sort: 'trending', limit: '8' }), 'cap', 0, fakeList(rows));
  assert.equal(trending.nextCursor, null);
});

test('parts=exclude, only and include pass the right scope and a bad value is refused', async () => {
  assert.equal(parsePartsScope(new URLSearchParams(), 'cap'), 'cap');
  assert.equal(parsePartsScope(new URLSearchParams(), 'exclude'), 'exclude');
  for (const s of ['include', 'exclude', 'only', 'cap'] as const) assert.equal(parsePartsScope(new URLSearchParams({ parts: s }), 'cap'), s);
  for (const bad of ['', 'all', 'INCLUDE', 'none']) {
    assert.throws(
      () => parsePartsScope(new URLSearchParams({ parts: bad }), 'cap'),
      (e: unknown) => e instanceof ApiError && e.code === 'invalid' && e.message === 'Use parts=include, exclude, only or cap.',
    );
  }
  const rows = fakeRows();
  const calls: ItemScopeArg[] = [];
  const excluded = await listScoped({} as Db, new URLSearchParams({ limit: '48' }), 'exclude', 0, fakeList(rows, calls));
  assert.ok(excluded.rows.every((r) => (r as FakeRow).library === 0));
  assert.equal(excluded.rows.length, 48);
  const only = await listScoped({} as Db, new URLSearchParams({ limit: '48' }), 'only', 0, fakeList(rows, calls));
  assert.ok(only.rows.every((r) => (r as FakeRow).library === 1));
  assert.equal(only.rows.length, 20);
  await listScoped({} as Db, new URLSearchParams({ limit: '24' }), 'cap', 0, fakeList(rows, calls));
  await listScoped({} as Db, new URLSearchParams({ limit: '7' }), 'cap', 0, fakeList(rows, calls));
  assert.deepEqual(calls, ['community', 'parts', 'community', 'parts', 'community']);
  if (MODE === 'mounted') {
    const h = await createPartsHarness();
    const bad = await h.call('GET', '/api/v1/items?parts=everything');
    assert.equal(bad.status, 400);
    assert.equal(bad.json.error.message, 'Use parts=include, exclude, only or cap.');
  }
});

test('scoped facets count community designs by default', async () => {
  const calls: ItemScopeArg[] = [];
  const facetsFn = async (_db: Db, _f: unknown, _now: number, scope: ItemScopeArg): Promise<Facets> => {
    calls.push(scope);
    return { total: scope === 'all' ? 3 : 1 } as unknown as Facets;
  };
  const filters = {} as never;
  const byDefault = parsePartsScope(new URLSearchParams(), 'exclude');
  assert.equal((await scopedFacets({} as Db, filters, byDefault, 0, facetsFn)).total, 1);
  await scopedFacets({} as Db, filters, 'cap', 0, facetsFn);
  await scopedFacets({} as Db, filters, 'only', 0, facetsFn);
  await scopedFacets({} as Db, filters, 'include', 0, facetsFn);
  assert.deepEqual(calls, ['community', 'community', 'parts', 'all']);
});

test(
  'GET /items caps parts in Newest and Most downloaded and GET /facets leaves them out',
  { skip: MODE === 'mounted' ? false : 'needs MOUNT-PARTS.patch' },
  async () => {
    const h = await createPartsHarness();
    // Parts are the newest and the most downloaded items, so without the cap they would fill every page.
    await seedCommunity(h, 30, { createdAt: h.clock.now - 5_000_000, downloads: (i) => i % 3 });
    await seedParts(h, { family: 'signal-via', idCode: 'v', count: 20, createdAt: h.clock.now - 1_000 });
    h.db.raw.prepare('UPDATE items SET downloads = 50 WHERE library = 1').run();
    for (const sort of ['new', 'popular']) {
      const seen = new Set<string>();
      let communityCount = 0;
      let cursor: string | null = null;
      let pages = 0;
      do {
        const r = await h.call('GET', `/api/v1/items?sort=${sort}&limit=24${cursor ? `&cursor=${encodeURIComponent(cursor)}` : ''}`);
        assert.equal(r.status, 200, r.text);
        r.json.items.forEach((item: { id: string; part?: { family: string; number: number } }, i: number) => {
          assert.ok(!seen.has(item.id), `${sort}: ${item.id} repeated`);
          seen.add(item.id);
          if (item.id.startsWith('pv')) {
            assert.equal((i + 1) % 8, 0, `${sort}: a part at position ${i + 1}`);
            assert.deepEqual(item.part, { family: 'signal-via', number: Number(item.id.slice(2)) });
          } else {
            communityCount += 1;
            assert.equal(item.part, undefined);
          }
        });
        assert.ok(r.json.items.filter((x: { id: string }) => x.id.startsWith('pv')).length <= 3);
        cursor = r.json.next_cursor;
        pages += 1;
      } while (cursor && pages < 10);
      assert.equal(communityCount, 30, sort);
      const include = await h.call('GET', `/api/v1/items?sort=${sort}&limit=24&parts=include`);
      assert.ok(include.json.items.slice(0, 20).every((x: { id: string }) => x.id.startsWith('pv')), `${sort} include`);
    }
    const facets = await h.call('GET', '/api/v1/facets');
    assert.equal(facets.status, 200, facets.text);
    assert.equal(facets.json.total, 30);
    assert.equal(facets.json.kinds['foreign-touchstone'] ?? 0, 0);
    const capped = await h.call('GET', '/api/v1/facets?parts=cap');
    assert.equal(capped.json.total, 30);
    const all = await h.call('GET', '/api/v1/facets?parts=include');
    assert.equal(all.json.total, 50);
    const only = await h.call('GET', '/api/v1/facets?parts=only');
    assert.equal(only.json.total, 20);
  },
);
