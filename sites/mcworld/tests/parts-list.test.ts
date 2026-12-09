// The families list and the parts list and filter API (lane mcwparts DESIGN-PARTS 3.1).

import assert from 'node:assert/strict';
import { test } from 'node:test';
import { createPartsHarness } from './helpers/parts-harness.ts';
import type { PartsHarness } from './helpers/parts-harness.ts';
import { TEST_SPECS, partValues, seedParts } from './helpers/parts-fixture.ts';

async function seeded(count = 30): Promise<{ h: PartsHarness; ids: string[] }> {
  const h = await createPartsHarness();
  const { ids } = await seedParts(h, { family: 'signal-via', idCode: 'v', count, archive: {} });
  return { h, ids };
}

function expectedNumbers(count: number, keep: (v: ReturnType<typeof partValues>, n: number) => boolean): number[] {
  const out: number[] = [];
  for (let n = 1; n <= count; n += 1) if (keep(partValues(n), n)) out.push(n);
  return out;
}

test('the families list is in position order with counts, covers, specs and archive facts, and leaves out empty families', async () => {
  const h = await createPartsHarness();
  await seedParts(h, { family: 'microstrip-bend', idCode: 'b', position: 2, count: 4 });
  await seedParts(h, { family: 'signal-via', idCode: 'v', position: 1, count: 3, archive: {} });
  await seedParts(h, { family: 'microstrip-step', idCode: 's', position: 3, count: 0, partCount: 0 });
  const r = await h.call('GET', '/api/v1/parts/families');
  assert.equal(r.status, 200, r.text);
  assert.equal(r.json.total, 2);
  assert.deepEqual(r.json.families.map((f: { id: string }) => f.id), ['signal-via', 'microstrip-bend']);
  const via = r.json.families[0];
  assert.equal(via.count, 3);
  assert.equal(via.ports, 2);
  assert.deepEqual(via.frequency, { start_hz: 500000000, stop_hz: 20000000000, points: 40 });
  assert.deepEqual(via.cover, { item_id: 'pv00000001', thumbnail: true, thumbnail_url: '/api/v1/items/pv00000001/thumbnail?v=0' });
  assert.deepEqual(via.params, TEST_SPECS);
  assert.deepEqual(via.categories, ['Narrow', 'Wide']);
  assert.deepEqual(via.archive, { bytes: 22, parts: 3, built_at: '2026-12-01T19:10:30.470Z' });
  assert.equal(via.archive_downloads, 0);
  assert.equal(r.json.families[1].archive, null);
  assert.deepEqual(Object.keys(via).sort(), ['archive', 'archive_downloads', 'categories', 'count', 'cover', 'description', 'frequency', 'id', 'label', 'params', 'plural', 'ports'].sort());
  const one = await h.call('GET', '/api/v1/parts/families/microstrip-bend');
  assert.equal(one.status, 200);
  assert.equal(one.json.family.id, 'microstrip-bend');
  for (const path of ['/api/v1/parts/families/microstrip-step', '/api/v1/parts/families/nope', '/api/v1/parts/families/BAD!']) {
    const missing = await h.call('GET', path);
    assert.equal(missing.status, 404, path);
    assert.equal(missing.json.error.message, 'That parts family does not exist.');
  }
});

test('a range filter, a numeric choice, a text choice and a category combine and total counts the matches', async () => {
  const count = 40;
  const { h } = await seeded(count);
  const all = await h.call('GET', '/api/v1/parts?family=signal-via&limit=96');
  assert.equal(all.status, 200, all.text);
  assert.equal(all.json.total, count);
  assert.equal(all.json.parts.length, count);
  assert.equal(all.json.next_cursor, null);
  const first = all.json.parts[0];
  assert.equal(first.item.id, 'pv00000001');
  assert.deepEqual(first.part, {
    family: 'signal-via',
    number: 1,
    category: partValues(1).category,
    ports: 2,
    values: { w_mm: partValues(1).w, drill_mm: partValues(1).drill, via_span: partValues(1).span },
    return_loss_worst_db: partValues(1).rl,
    insertion_loss_worst_db: partValues(1).il,
  });
  assert.equal(first.item.owner.official, true);
  assert.equal(first.item.owner.id, 'metahz0000');
  const cases: [string, (v: ReturnType<typeof partValues>) => boolean][] = [
    ['f.w_mm=0.2~0.3', (v) => v.w >= 0.2 && v.w <= 0.3],
    ['f.w_mm=~0.15', (v) => v.w <= 0.15],
    ['f.w_mm=0.35~', (v) => v.w >= 0.35],
    ['f.drill_mm=0.25,0.3', (v) => v.drill === 0.25 || v.drill === 0.3],
    ['f.via_span=blind', (v) => v.span === 'blind'],
    ['category=Wide', (v) => v.category === 'Wide'],
    [
      'f.w_mm=0.15~0.35&f.drill_mm=0.2,0.3&f.via_span=through&category=Narrow,Wide',
      (v) => v.w >= 0.15 && v.w <= 0.35 && (v.drill === 0.2 || v.drill === 0.3) && v.span === 'through',
    ],
    ['f.w_mm=0.25~0.4&category=Narrow', () => false],
  ];
  for (const [query, keep] of cases) {
    const r = await h.call('GET', `/api/v1/parts?family=signal-via&limit=96&${query}`);
    assert.equal(r.status, 200, `${query}: ${r.text}`);
    const want = expectedNumbers(count, keep);
    assert.deepEqual(r.json.parts.map((e: { part: { number: number } }) => e.part.number), want, query);
    assert.equal(r.json.total, want.length, query);
    // total counts every match, not just the page.
    const paged = await h.call('GET', `/api/v1/parts?family=signal-via&limit=2&${query}`);
    assert.equal(paged.json.total, want.length, query);
    assert.equal(paged.json.parts.length, Math.min(2, want.length));
  }
});

test('every sort pages with a keyset cursor without repeats or gaps in both directions', async () => {
  const count = 37;
  const { h } = await seeded(count);
  const sortValue = (n: number, sort: string): number | string => {
    const v = partValues(n);
    if (sort === 'number') return n;
    if (sort === 'w_mm') return v.w;
    if (sort === 'drill_mm') return v.drill;
    if (sort === 'via_span') return v.span;
    if (sort === 'return_loss') return v.rl;
    return v.il;
  };
  const id = (n: number) => `pv${String(n).padStart(8, '0')}`;
  for (const sort of ['number', 'w_mm', 'drill_mm', 'via_span', 'return_loss', 'insertion_loss']) {
    for (const order of ['asc', 'desc']) {
      const expected = Array.from({ length: count }, (_, i) => i + 1).sort((a, b) => {
        const va = sortValue(a, sort);
        const vb = sortValue(b, sort);
        const c = va < vb ? -1 : va > vb ? 1 : id(a) < id(b) ? -1 : id(a) > id(b) ? 1 : 0;
        return order === 'desc' ? -c : c;
      });
      const seen: number[] = [];
      let cursor: string | null = null;
      let pages = 0;
      do {
        const query: string = `/api/v1/parts?family=signal-via&sort=${sort}&order=${order}&limit=5${cursor ? `&cursor=${encodeURIComponent(cursor)}` : ''}`;
        const r = await h.call('GET', query);
        assert.equal(r.status, 200, `${query}: ${r.text}`);
        assert.equal(r.json.total, count);
        seen.push(...r.json.parts.map((e: { part: { number: number } }) => e.part.number));
        cursor = r.json.next_cursor;
        if (cursor) assert.match(cursor, sort === 'number' ? /^n~\d+~pv\d{8}$/ : /^v~[^~]+~pv\d{8}$/);
        pages += 1;
      } while (cursor && pages < 20);
      assert.deepEqual(seen, expected, `${sort} ${order}`);
      assert.equal(pages, Math.ceil(count / 5));
    }
  }
});

test('unknown filters, bad ranges, values outside the choices, a foreign cursor and limits outside 1..96 are refused with one sentence', async () => {
  const { h } = await seeded(12);
  const page = await h.call('GET', '/api/v1/parts?family=signal-via&sort=w_mm&limit=2');
  const numberPage = await h.call('GET', '/api/v1/parts?family=signal-via&limit=2');
  const cases: [string, number, string][] = [
    ['', 400, 'Choose a parts family.'],
    ['family=', 400, 'Choose a parts family.'],
    ['family=nope', 404, 'That parts family does not exist.'],
    ['family=signal-via&f.colour=red', 400, 'That filter is not a parameter of this family.'],
    ['family=signal-via&f.w_mm=0.2', 400, 'Use a range like 0.2~0.8.'],
    ['family=signal-via&f.w_mm=~', 400, 'Use a range like 0.2~0.8.'],
    ['family=signal-via&f.w_mm=a~1', 400, 'Use a range like 0.2~0.8.'],
    ['family=signal-via&f.w_mm=0.5~0.2', 400, 'Use a range like 0.2~0.8.'],
    ['family=signal-via&f.w_mm=1e999~', 400, 'Use a range like 0.2~0.8.'],
    [`family=signal-via&f.w_mm=${'1'.repeat(33)}~`, 400, 'Use a range like 0.2~0.8.'],
    ['family=signal-via&f.drill_mm=0.21', 400, 'That value is not one of the choices.'],
    ['family=signal-via&f.drill_mm=', 400, 'That value is not one of the choices.'],
    ['family=signal-via&f.via_span=BLIND', 400, 'That value is not one of the choices.'],
    [`family=signal-via&f.drill_mm=${Array(17).fill('0.2').join(',')}`, 400, 'That value is not one of the choices.'],
    ['family=signal-via&f.w_mm=0.1~0.2&f.w_mm=0.2~0.3', 400, 'Use each parameter filter once.'],
    ['family=signal-via&category=Huge', 400, "That category is not one of this family's categories."],
    ['family=signal-via&sort=colour', 400, 'Sort by number, return_loss, insertion_loss or a parameter of this family.'],
    ['family=signal-via&order=up', 400, 'The order must be asc or desc.'],
    ['family=signal-via&limit=0', 400, 'The limit must be 1 to 96.'],
    ['family=signal-via&limit=97', 400, 'The limit must be 1 to 96.'],
    ['family=signal-via&limit=x', 400, 'The limit must be 1 to 96.'],
    ['family=signal-via&counts=yes', 400, 'Use counts=1.'],
    [`family=signal-via&sort=w_mm&cursor=${encodeURIComponent(numberPage.json.next_cursor)}`, 400, 'The page cursor is not valid.'],
    [`family=signal-via&cursor=${encodeURIComponent(page.json.next_cursor)}`, 400, 'The page cursor is not valid.'],
    ['family=signal-via&sort=via_span&cursor=v~sideways~pv00000001', 400, 'The page cursor is not valid.'],
    ['family=signal-via&sort=w_mm&cursor=v~~pv00000001', 400, 'The page cursor is not valid.'],
    ['family=signal-via&sort=w_mm&cursor=v~0.2~a000000001', 400, 'The page cursor is not valid.'],
    ['family=signal-via&cursor=n.123.a000000001', 400, 'The page cursor is not valid.'],
  ];
  for (const [query, status, message] of cases) {
    const r = await h.call('GET', `/api/v1/parts?${query}`);
    assert.equal(r.status, status, `${query}: ${r.text}`);
    assert.equal(r.json.error.message, message, query);
    assert.equal(r.json.error.message.split('. ').length, 1, `one sentence: ${query}`);
  }
  for (const limit of ['1', '96']) {
    const r = await h.call('GET', `/api/v1/parts?family=signal-via&limit=${limit}`);
    assert.equal(r.status, 200, limit);
  }
});

test('counts=1 gives category and choice counts each without its own filter', async () => {
  const count = 30;
  const { h } = await seeded(count);
  const tally = (keep: (v: ReturnType<typeof partValues>) => boolean, key: (v: ReturnType<typeof partValues>) => string) => {
    const out: Record<string, number> = {};
    for (let n = 1; n <= count; n += 1) {
      const v = partValues(n);
      if (keep(v)) out[key(v)] = (out[key(v)] ?? 0) + 1;
    }
    return out;
  };
  const plain = await h.call('GET', '/api/v1/parts?family=signal-via&limit=1');
  assert.equal(plain.json.counts, undefined);
  const r = await h.call('GET', '/api/v1/parts?family=signal-via&limit=1&counts=1&category=Wide&f.via_span=blind&f.w_mm=0.1~0.35');
  assert.equal(r.status, 200, r.text);
  const inRange = (v: ReturnType<typeof partValues>) => v.w >= 0.1 && v.w <= 0.35;
  assert.equal(r.json.counts.total, expectedNumbers(count, (v) => inRange(v) && v.category === 'Wide' && v.span === 'blind').length);
  assert.equal(r.json.total, r.json.counts.total);
  assert.deepEqual(r.json.counts.category, tally((v) => inRange(v) && v.span === 'blind', (v) => v.category));
  assert.deepEqual(r.json.counts.choices.via_span, tally((v) => inRange(v) && v.category === 'Wide', (v) => v.span));
  assert.deepEqual(r.json.counts.choices.drill_mm, tally((v) => inRange(v) && v.category === 'Wide' && v.span === 'blind', (v) => String(v.drill)));
  assert.deepEqual(Object.keys(r.json.counts.choices).sort(), ['drill_mm', 'via_span']);
});

test('hidden and removed parts are not listed, counted or offered as neighbours', async () => {
  const h = await createPartsHarness();
  await seedParts(h, { family: 'signal-via', idCode: 'v', count: 10, hidden: [2], removed: [3] });
  const r = await h.call('GET', '/api/v1/parts?family=signal-via&counts=1');
  assert.equal(r.status, 200, r.text);
  const numbers = r.json.parts.map((e: { part: { number: number } }) => e.part.number);
  assert.deepEqual(numbers, [1, 4, 5, 6, 7, 8, 9, 10]);
  assert.equal(r.json.total, 8);
  assert.equal(r.json.counts.total, 8);
  const sum = (o: Record<string, number>) => Object.values(o).reduce((a, b) => a + b, 0);
  assert.equal(sum(r.json.counts.category), 8);
  assert.equal(sum(r.json.counts.choices.via_span), 8);
  const detail = await h.call('GET', '/api/v1/parts/pv00000001');
  assert.equal(detail.status, 200, detail.text);
  const neighbourIds = detail.json.neighbours.map((e: { item: { id: string } }) => e.item.id);
  assert.deepEqual(neighbourIds, ['pv00000004', 'pv00000005', 'pv00000006', 'pv00000007']);
  for (const id of ['pv00000002', 'pv00000003']) {
    const hidden = await h.call('GET', `/api/v1/parts/${id}`);
    assert.equal(hidden.status, 404, id);
    assert.equal(hidden.json.error.message, 'That part does not exist.');
    const plot = await h.call('GET', `/api/v1/parts/${id}/plot`);
    assert.equal(plot.status, 404, id);
  }
  assert.equal((await h.call('POST', '/api/v1/admin/items/pv00000001/hide', { as: 'admin-1' })).status, 200);
  const hidden = await h.call('GET', '/api/v1/parts?family=signal-via&counts=1');
  assert.equal(hidden.json.total, 7);
  assert.equal(sum(hidden.json.counts.choices.via_span), 7);
  const family = await h.call('GET', '/api/v1/parts/families/signal-via');
  assert.equal(family.json.family.count, 7);
  assert.equal(family.json.family.cover, null);
  assert.equal((await h.call('POST', '/api/v1/admin/items/pv00000001/restore', { as: 'admin-1' })).status, 200);
  const restored = await h.call('GET', '/api/v1/parts?family=signal-via&counts=1');
  assert.equal(restored.json.total, 8);
  assert.equal(sum(restored.json.counts.choices.via_span), 8);
});
