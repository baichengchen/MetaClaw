// The parts import tool's offline commands (tools/parts/import-parts.ts plan, status, verify-rows;
// DESIGN-PARTS 2.2 to 2.4) on a synthetic export. No network, no wrangler.

import assert from 'node:assert/strict';
import { existsSync, mkdirSync, mkdtempSync, readFileSync, readdirSync, rmSync, statSync, writeFileSync } from 'node:fs';
import { tmpdir, userInfo } from 'node:os';
import { join } from 'node:path';
import { DatabaseSync } from 'node:sqlite';
import { after, before, test } from 'node:test';
import { readZip } from '../tools/parts/archive.ts';
import { buildParamSpecs, familyById } from '../tools/parts/families.ts';
import type { TomlParam } from '../tools/parts/families.ts';
import { REPO_ROOT, main, runPlan, runStatus, runVerifyRows } from '../tools/parts/import-parts.ts';
import { nearestNeighbours } from '../tools/parts/neighbours.ts';
import { sqlLiteral } from '../tools/parts/sql.ts';
import type { ExpectedPart } from '../tools/parts/verify.ts';
import { withLocalSql } from '../tools/parts/write-budget.ts';
import type { WriteBudget } from '../tools/parts/write-budget.ts';
import { createHarness } from './helpers/harness.ts';
import { bendParams, pngImage, writeExport } from './helpers/parts-export-fixture.ts';

let root = '';
let failures = 0;
const PUBLISHED = '2026-12-03T17:00:00.000Z';
const exportDir = () => join(root, 'export');
const planDir = () => join(root, 'plan');

before(async () => {
  root = mkdtempSync(join(tmpdir(), 'mcworld-parts-import-'));
  writeExport(exportDir(), {
    families: { bend: [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12], tee: [1, 2, 3, 4, 5, 6, 7] },
    broken: { longTitle: true, shortTouchstone: true, missingLabel: true, bigThumbnail: true },
  });
  await runPlan({ exports: [exportDir()], out: planDir(), license: 'CC-BY-4.0', publishedAt: PUBLISHED, batchItems: 5 });
});

after(() => {
  if (failures === 0 && root) rmSync(root, { recursive: true, force: true });
});

function tracked(name: string, body: () => void | Promise<void>): void {
  test(name, async () => {
    try {
      await body();
    } catch (error) {
      failures += 1;
      throw error;
    }
  });
}

const sql = (file: string) => readFileSync(join(planDir(), 'sql', file), 'utf8');
const expectedParts = (family: string): ExpectedPart[] =>
  readFileSync(join(planDir(), 'expected', `${family}.jsonl`), 'utf8').split('\n').filter((l) => l).map((l) => JSON.parse(l));

function filesUnder(dir: string): string[] {
  return readdirSync(dir).flatMap((name) => {
    const path = join(dir, name);
    return statSync(path).isDirectory() ? filesUnder(path) : [path];
  });
}

tracked('plan writes the account, families, part batches and finish batch with one statement per line', () => {
  const files = readdirSync(join(planDir(), 'sql'));
  assert.deepEqual(files, [
    '0000-account.sql',
    '0001-families.sql',
    '0100-microstrip-bend-001.sql',
    '0100-microstrip-bend-002.sql',
    '0100-microstrip-bend-003.sql',
    '0100-microstrip-tee-001.sql',
    '0100-microstrip-tee-002.sql',
    '9000-finish.sql',
  ]);
  for (const file of files) {
    const text = sql(file);
    assert.ok(text.endsWith(';\n'), file);
    for (const line of text.slice(0, -1).split('\n')) {
      assert.ok(/^(INSERT|UPDATE) /.test(line) && line.endsWith(';'), `${file}: one statement per line`);
      assert.ok(!line.slice(0, -1).includes(';') || /'[^']*;[^']*'/.test(line), `${file}: no inner statement end outside text`);
      assert.ok(!/--/.test(line.replace(/'(?:[^']|'')*'/g, "''")), `${file}: no comment marker`);
    }
  }
  const account = sql('0000-account.sql').split('\n');
  assert.match(account[0], /^INSERT INTO users \(uid, display_name, points, created_at, public_id, official\) VALUES \('metahz-official', 'MetaHz', 0, \d+, 'metahz0000', 1\) ON CONFLICT\(uid\) DO UPDATE SET official = 1, display_name = excluded.display_name, public_id = COALESCE\(users.public_id, excluded.public_id\) WHERE /);
  assert.match(account[1], /^INSERT INTO part_imports .*'0000-account'.* ON CONFLICT\(batch\) DO UPDATE .*WHERE part_imports\.source_version IS NOT excluded\.source_version OR part_imports\.items IS NOT excluded\.items;$/);
  assert.ok(!/upload_events|points_ledger|collection/.test(filesUnder(join(planDir(), 'sql')).map((f) => readFileSync(f, 'utf8')).join('')));
  assert.equal(sql('0001-families.sql').split('\n').filter((l) => l.startsWith('INSERT INTO part_families')).length, 2);
  // Batch 1 of the bend: 5 parts x (item, part, 3 files, 6 neighbours) + the ledger row.
  const b1 = sql('0100-microstrip-bend-001.sql').slice(0, -1).split('\n');
  assert.equal(b1.length, 5 * 11 + 1);
  assert.match(b1[0], /^INSERT INTO items \(id, owner_uid, kind, schema, title, description, tags, license, summary, payload_bytes, has_thumbnail, remix_of, status, downloads, created_at, updated_at, format, file_name, library\) VALUES \('pb00000001', 'metahz-official', 'foreign-touchstone', 'metahz.foreign\/touchstone\/1', /);
  assert.ok(b1[0].endsWith("WHERE items.owner_uid = excluded.owner_uid AND items.status != 'removed' AND (items.title IS NOT excluded.title OR items.description IS NOT excluded.description OR items.tags IS NOT excluded.tags OR items.license IS NOT excluded.license OR items.summary IS NOT excluded.summary OR items.payload_bytes IS NOT excluded.payload_bytes OR items.file_name IS NOT excluded.file_name OR items.library != 1);"));
  assert.match(b1.at(-1)!, /'0100-microstrip-bend-001', '2026-12-01T19:10:30.470Z', 5, /);
  assert.equal(sql('0100-microstrip-bend-003.sql').slice(0, -1).split('\n').length, 2 * 11 + 1);
  const finish = sql('9000-finish.sql').slice(0, -1).split('\n');
  assert.equal(finish.length, 5);
  assert.match(finish[0], /^UPDATE part_families SET part_count = \(SELECT COUNT\(\*\) FROM parts p JOIN items i ON i.id = p.item_id AND i.status = 'published' WHERE p.family = 'microstrip-bend'\), cover_item_id = 'pb\d{8}', archive_key = 'parts\/archives\/microstrip-bend\/20261201T191030Z.zip', archive_bytes = \d+, archive_parts = 12, /);
  const plan = JSON.parse(readFileSync(join(planDir(), 'plan.json'), 'utf8'));
  assert.equal(plan.totals.parts, 19);
  assert.equal(plan.batches.length, 8);
  assert.equal(plan.write_budget.daily_write_budget, 90_000);
  assert.deepEqual(plan.official, { uid: 'metahz-official', public_id: 'metahz0000', display_name: 'MetaHz' });
  const state = JSON.parse(readFileSync(join(planDir(), 'state.json'), 'utf8'));
  assert.ok(state.batches.every((b: { status: string }) => b.status === 'planned'));
  const png = JSON.parse(readFileSync(join(planDir(), 'objects', 'png.json'), 'utf8'));
  assert.equal(png.length, 38);
  assert.ok(png.every((e: { key: string; file: string }) => /^items\/p[bt]\d{8}\/(thumbnail|plot)\.png$/.test(e.key) && existsSync(join(planDir(), e.file))));
});

tracked('plan refuses each broken part with its reason and keeps the others', () => {
  const dry = readFileSync(join(planDir(), 'dry-run.txt'), 'utf8');
  assert.match(dry, /microstrip-bend-0901: The title must be 3 to 80 characters long\./);
  assert.match(dry, /microstrip-bend-0902: The Touchstone file holds 39 frequencies; 40 are required\./);
  assert.match(dry, /microstrip-bend-0903: TOML parameters\.eps_r has no label/);
  assert.match(dry, /microstrip-bend-0904: The thumbnail must be at most 1024 by 1024 pixels\./);
  assert.match(dry, /microstrip-bend: 12 accepted, 4 refused/);
  assert.match(dry, /microstrip-tee: 7 accepted, 0 refused/);
  const ids = expectedParts('microstrip-bend').map((p) => p.item_id);
  assert.equal(ids.length, 12);
  assert.ok(!ids.some((id) => /pb000009/.test(id)));
  const all = filesUnder(join(planDir(), 'sql')).map((f) => readFileSync(f, 'utf8')).join('');
  assert.ok(!all.includes('pb00000901') && !all.includes('pb00000904'), 'a refused part writes no row at all');
});

tracked('parameter specs follow the control rule and the slot order of the TOML', () => {
  const families = readFileSync(join(planDir(), 'expected', 'families.jsonl'), 'utf8').split('\n').filter((l) => l).map((l) => JSON.parse(l));
  const bend = JSON.parse(families.find((f: { family: string }) => f.family === 'microstrip-bend').params);
  assert.deepEqual(bend.map((s: { slot: string; name: string; control: string }) => [s.slot, s.name, s.control]), [
    ['p1', 'h_mm', 'range'],
    ['p2', 'eps_r', 'choice'],
    ['p3', 'w_mm', 'range'],
    ['p4', 'mitre_frac', 'choice'],
  ]);
  assert.deepEqual(bend[0], { slot: 'p1', name: 'h_mm', label: 'Substrate height', short: 'h', unit: 'mm', control: 'range', min: 0.15, max: 0.7, step: 0.05, main: true });
  assert.deepEqual(bend[1].values, [2.9, 3.3, 3.7]);
  assert.equal(bend[1].unit, '');
  assert.equal(bend[2].step, 0.1);
  // Tee: 7 parts, so every numeric parameter has at most 8 distinct values and is a choice.
  const tee = JSON.parse(families.find((f: { family: string }) => f.family === 'microstrip-tee').params);
  assert.ok(tee.every((s: { control: string }) => s.control === 'choice'));
  // Slot rule with a text parameter in the middle of the TOML order (ms2sl: via_span is 9th, gnd_r_mm 10th).
  const def = familyById('microstrip-to-stripline')!;
  const order = ['eps_r', 'd1_mm', 'd2_mm', 'd3_mm', 'w_ms_mm', 'w_sl_mm', 'drill_mm', 'antipad_mm', 'via_span', 'gnd_r_mm'];
  const part = (n: number): TomlParam[] =>
    order.map((name) => ({ name, label: name, unit: name.endsWith('_mm') ? 'mm' : '1', value: name === 'via_span' ? (n % 2 ? 'blind' : 'through') : name === 'drill_mm' ? [0.2, 0.3][n % 2] : 0.1 + n * 0.01 }));
  const specs = buildParamSpecs(def, part(0), Array.from({ length: 12 }, (_, n) => part(n)));
  assert.deepEqual(specs.map((s) => [s.slot, s.name, s.control]), [
    ['p1', 'eps_r', 'range'], ['p2', 'd1_mm', 'range'], ['p3', 'd2_mm', 'range'], ['p4', 'd3_mm', 'range'], ['p5', 'w_ms_mm', 'range'],
    ['p6', 'w_sl_mm', 'range'], ['p7', 'drill_mm', 'choice'], ['p8', 'antipad_mm', 'range'], ['p9', 'gnd_r_mm', 'range'], ['c1', 'via_span', 'choice'],
  ]);
  assert.deepEqual(specs.find((s) => s.name === 'via_span')!.values, ['blind', 'through']);
  // The slot values of the parts row are the TOML values.
  const p3 = expectedParts('microstrip-bend')[2];
  const v = bendParams(3);
  assert.deepEqual([p3.parts.p1, p3.parts.p2, p3.parts.p3, p3.parts.p4, p3.parts.p5, p3.parts.c1], [v[0].value, v[1].value, v[2].value, v[3].value, null, null]);
});

tracked('neighbours are the six nearest in normalised parameter space with ties by part number', () => {
  const specs = [
    { slot: 'p1', name: 'x', label: 'x', short: 'x', unit: 'mm', control: 'range', min: 0, max: 10, step: 1, main: true },
    { slot: 'c1', name: 'k', label: 'k', short: 'k', unit: '', control: 'choice', values: ['a', 'b'], main: true },
  ] as const;
  const points = [
    { id: 'p0', number: 1, values: { x: 5, k: 'a' } },
    { id: 'p1', number: 2, values: { x: 6, k: 'a' } }, // 0.1
    { id: 'p2', number: 3, values: { x: 4, k: 'a' } }, // 0.1 (tie with number 2)
    { id: 'p3', number: 4, values: { x: 5, k: 'b' } }, // 1 (choice differs)
    { id: 'p4', number: 5, values: { x: 8, k: 'a' } }, // 0.3
    { id: 'p5', number: 6, values: { x: 0, k: 'a' } }, // 0.5
    { id: 'p6', number: 7, values: { x: 10, k: 'a' } }, // 0.5
    { id: 'p7', number: 8, values: { x: 7, k: 'b' } }, // sqrt(1.04)
  ];
  const got = nearestNeighbours(points, specs as never).get('p0')!;
  assert.deepEqual(got.map((n) => [n.rank, n.neighbourId, n.distance]), [
    [1, 'p1', 0.1], [2, 'p2', 0.1], [3, 'p4', 0.3], [4, 'p5', 0.5], [5, 'p6', 0.5], [6, 'p3', 1],
  ]);
  const close = [points[0], { ...points[1], values: { x: 6.000001, k: 'a' } }, points[2]];
  assert.deepEqual(nearestNeighbours(close, specs as never).get('p0')?.map((n) => [n.neighbourId, n.distance]), [['p2', 0.1], ['p1', 0.1]]);
  for (const part of expectedParts('microstrip-bend')) {
    assert.equal(part.part_neighbours.length, 6);
    assert.ok(part.part_neighbours.every((n) => n.neighbour_id !== part.item_id && /^pb\d{8}$/.test(n.neighbour_id)));
    const d = part.part_neighbours.map((n) => n.distance);
    assert.deepEqual(d, [...d].sort((a, b) => a - b));
    assert.ok(d.every((x) => Math.round(x * 1e6) / 1e6 === x));
  }
});

tracked('the item rows equal what an upload of the same files would store', async () => {
  const h = await createHarness();
  h.seedUser('maker', 5580);
  const encoder = new TextEncoder();
  for (const folder of ['microstrip-bend-0002', 'microstrip-tee-0003']) {
    const dir = join(exportDir(), folder);
    const item = JSON.parse(readFileSync(join(dir, 'item.json'), 'utf8'));
    const file = readFileSync(join(dir, item.file_name));
    const metadata = {
      kind: 'foreign-touchstone', fileName: item.file_name, title: item.title, description: item.description, tags: item.tags,
      summary: item.summary, license: 'CC-BY-4.0', thumbnail_png_base64: readFileSync(join(dir, 'thumbnail.png'), 'base64'),
    };
    const meta = encoder.encode(JSON.stringify(metadata));
    const prefix = new Uint8Array(4);
    new DataView(prefix.buffer).setUint32(0, meta.byteLength);
    const response = await h.worker.fetch(
      new Request('https://mcworld.metahz.ai/api/v1/items', {
        method: 'POST',
        body: new Blob([prefix, meta, new Uint8Array(file)], { type: 'application/octet-stream' }),
        headers: { 'Content-Type': 'application/octet-stream', Authorization: `Bearer ${await h.tokenFor('maker')}` },
      }),
      h.env,
    );
    const body = await response.json() as { item: { id: string } };
    assert.equal(response.status, 201, JSON.stringify(body));
    const stored = h.db.raw.prepare('SELECT * FROM items WHERE id = ?').get(body.item.id) as Record<string, unknown>;
    const family = folder.replace(/-\d{4}$/, '');
    const expected = expectedParts(family).find((p) => p.items.file_name === item.file_name)!.items as unknown as Record<string, unknown>;
    for (const column of ['kind', 'schema', 'title', 'description', 'tags', 'license', 'summary', 'payload_bytes', 'has_thumbnail', 'remix_of', 'status', 'format', 'file_name']) {
      assert.equal(expected[column], stored[column], `${folder} ${column}`);
    }
    assert.equal(Object.keys(JSON.parse(String(expected.summary))).length <= 16, true);
    assert.equal(JSON.parse(String(expected.summary))['Frequency points'], 40);
    assert.equal(expected.payload_bytes, file.byteLength);
    // The stored Touchstone object is the same file: the import uploads it byte for byte.
    const object = await h.r2.get(`items/${body.item.id}/design.${item.file_name.split('.').pop()}`);
    assert.deepEqual(Buffer.from(await object!.arrayBuffer()), file);
  }
});

tracked('a second plan of the same export is byte-identical', async () => {
  const again = join(root, 'plan-again');
  await runPlan({ exports: [exportDir()], out: again, license: 'CC-BY-4.0', publishedAt: PUBLISHED, batchItems: 5 });
  // And --force into the first folder rewrites the same bytes.
  const forced = main(['plan', '--export', exportDir(), '--out', planDir(), '--license', 'CC-BY-4.0', '--published-at', PUBLISHED, '--batch-items', '5', '--force']);
  return forced.then((r) => {
    assert.equal(r.code, 0, r.lines.join('\n'));
    const a = filesUnder(planDir()).map((f) => f.slice(planDir().length)).sort();
    const b = filesUnder(again).map((f) => f.slice(again.length)).sort();
    assert.deepEqual(a, b);
    for (const rel of a) {
      const x = readFileSync(join(planDir(), rel));
      const y = readFileSync(join(again, rel));
      if (rel.endsWith('plan.json')) {
        const strip = (buf: Buffer) => ({ ...JSON.parse(buf.toString()), written_utc: null });
        assert.deepEqual(strip(x), strip(y));
        assert.match(JSON.parse(x.toString()).written_utc, /^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}\.\d{3}Z$/);
      } else {
        assert.deepEqual(new Uint8Array(x), new Uint8Array(y), rel);
      }
    }
  });
});

tracked('SQL literals survive quotes, newlines, carriage returns and non-ASCII text', () => {
  const db = new DatabaseSync(':memory:');
  db.exec('CREATE TABLE t (id INTEGER PRIMARY KEY, v)');
  const texts = ["it's", "''", 'a\nb', 'c\r\nd', '\n', 'end\n', '\r\r', 'x\ty', 'εr = 3.3 · Ω ✓ 日本語 😀', '', 'semi; colon -- not a comment'];
  const numbers = [0, -0, 0.1, 3.09, 1e-12, 6.02214076e23, 123456789012345, -2.5e-7, 0.30000000000000004, 1.590990257669732, 0.9999957394723388];
  // Values of the data set's magnitude (1e-12 to 1e8), from a fixed pseudo-random sequence.
  let seed = 7;
  for (let i = 0; i < 500; i += 1) {
    seed = (seed * 48271) % 2147483647;
    numbers.push((seed / 2147483647) * 10 ** ((seed % 21) - 12));
  }
  const all: (string | number | null)[] = [...texts, ...numbers, null];
  all.forEach((value, i) => {
    const literal = sqlLiteral(value);
    assert.ok(!/[\n\r]|--/.test(literal), 'one line without comment markers');
    db.exec(`INSERT INTO t (id, v) VALUES (${i}, ${literal});`);
    const row = db.prepare('SELECT v FROM t WHERE id = ?').get(i) as { v: unknown };
    const want = typeof value === 'number' && Object.is(value, -0) ? 0 : value;
    assert.deepEqual(row.v, want, JSON.stringify(value));
  });
  assert.equal(sqlLiteral("it's"), "'it''s'");
  assert.equal(sqlLiteral('a\nb'), "'a' || char(10) || 'b'");
  assert.equal(sqlLiteral('c\r\n'), "'c' || char(13) || char(10)");
  assert.throws(() => sqlLiteral(Number.NaN), /finite/);
  assert.throws(() => sqlLiteral('a\u0000b'), /NUL/);
  // A planned statement with the description that holds quotes, newlines and non-ASCII runs in SQLite.
  const line = sql('0100-microstrip-bend-001.sql').split('\n').find((l) => l.includes("'pb00000002'") && l.startsWith('INSERT INTO items'))!;
  // The Worker's blockText turns CR LF into LF, so the planned row holds char(10) and no char(13).
  assert.ok(line.includes('char(10)') && !line.includes('char(13)'));
  const db2 = new DatabaseSync(':memory:');
  db2.exec('CREATE TABLE items (id TEXT PRIMARY KEY, owner_uid TEXT, kind TEXT, schema TEXT, title TEXT, description TEXT, tags TEXT, license TEXT, summary TEXT, payload_bytes INTEGER, has_thumbnail INTEGER, remix_of TEXT, status TEXT, downloads INTEGER, created_at INTEGER, updated_at INTEGER, format TEXT, file_name TEXT, library INTEGER)');
  db2.exec(line);
  const description = (db2.prepare('SELECT description FROM items').get() as { description: string }).description;
  assert.equal(description, expectedParts('microstrip-bend')[1].items.description);
  assert.equal(description, JSON.parse(readFileSync(join(exportDir(), 'microstrip-bend-0002', 'item.json'), 'utf8')).description.replace(/\r\n?/g, '\n').trim());
  assert.ok(description.includes("'quote'") && description.includes('εr'));
});

tracked('plan refuses an output folder inside the repository or a non-empty one without --force', async () => {
  const inside = join(REPO_ROOT, 'sites', 'mcworld', 'tmp-parts-plan-refused');
  const r1 = await main(['plan', '--export', exportDir(), '--out', inside, '--license', 'CC-BY-4.0', '--published-at', PUBLISHED]);
  assert.equal(r1.code, 2);
  assert.match(r1.lines.join('\n'), /outside the repository/);
  assert.equal(existsSync(inside), false);
  const busy = join(root, 'busy');
  mkdirSync(busy);
  writeFileSync(join(busy, 'keep.txt'), 'x');
  const r2 = await main(['plan', '--export', exportDir(), '--out', busy, '--license', 'CC-BY-4.0', '--published-at', PUBLISHED]);
  assert.equal(r2.code, 2);
  assert.match(r2.lines.join('\n'), /not empty; add --force/);
  assert.deepEqual(readdirSync(busy), ['keep.txt']);
  const r3 = await main(['plan', '--export', exportDir(), '--out', busy, '--license', 'CC-BY-4.0', '--published-at', PUBLISHED, '--force']);
  assert.equal(r3.code, 0);
  assert.ok(readdirSync(busy).includes('keep.txt'), '--force replaces only the plan entries');
  const r4 = await main(['plan', '--export', exportDir(), '--out', join(root, 'x'), '--license', 'All rights reserved', '--published-at', PUBLISHED]);
  assert.equal(r4.code, 2);
  const noVersion = join(root, 'export-noversion');
  writeExport(noVersion, { families: { bend: [1] }, buildUtc: null });
  const r5 = await main(['plan', '--export', noVersion, '--out', join(root, 'y'), '--license', 'CC-BY-4.0', '--published-at', PUBLISHED]);
  assert.equal(r5.code, 2);
  assert.match(r5.lines.join('\n'), /--source-version/);
});

tracked('status reads a ledger and lists the batches still to run', () => {
  const before = runStatus({ out: planDir() });
  assert.equal(before.pending.length, 8);
  const ledger = join(root, 'ledger.json');
  const source_version = '2026-12-01T19:10:30.470Z';
  writeFileSync(
    ledger,
    JSON.stringify([{ results: [
      { batch: '0000-account', items: 0, source_version },
      { batch: '0001-families', items: 0, source_version },
      { batch: '0100-microstrip-bend-001', items: 5, source_version },
      { batch: '0100-microstrip-bend-002', items: 4, source_version },
      { batch: '0100-microstrip-bend-003', items: 2, source_version: PUBLISHED },
    ], success: true, meta: {} }]),
  );
  const status = runStatus({ out: planDir(), ledger });
  // 0100-microstrip-bend-002 holds 5 parts; a ledger row with another count is not taken as applied.
  assert.deepEqual(status.pending, ['0100-microstrip-bend-002.sql', '0100-microstrip-bend-003.sql', '0100-microstrip-tee-001.sql', '0100-microstrip-tee-002.sql', '9000-finish.sql']);
  assert.match(status.lines.join('\n'), /still to run, in order \(5\)/);
  const state = JSON.parse(readFileSync(join(planDir(), 'state.json'), 'utf8'));
  assert.deepEqual(state.batches.slice(0, 3).map((b: { status: string }) => b.status), ['applied-remote', 'applied-remote', 'applied-remote']);
  const complete = JSON.stringify([{ results: state.batches.map(({ batch, items }: { batch: string; items: number }) => ({ batch, items, source_version })) }]);
  writeFileSync(ledger, Buffer.from('\uFEFF' + complete, 'utf16le'));
  assert.deepEqual(runStatus({ out: planDir(), ledger }).pending, []);
  assert.throws(() => runStatus({ out: planDir(), ledger: join(planDir(), 'plan.json') }), /wrangler d1 execute --json/);
});

tracked('local D1 counts index writes, and the planner schedules each measured batch within a UTC day', async () => {
  await withLocalSql(async execute => {
    const counts = await execute([
      'CREATE TABLE budget_probe (id TEXT PRIMARY KEY, label TEXT, value INT)',
      'CREATE INDEX budget_probe_label ON budget_probe(label)',
      "INSERT INTO budget_probe VALUES ('one', 'label', 0)",
      "UPDATE budget_probe SET value = 1 WHERE id = 'one'",
      "UPDATE budget_probe SET label = 'edited' WHERE id = 'one'",
    ]);
    assert.deepEqual(counts.slice(2), [3, 1, 2]);
  });

  const out = join(root, 'split-plan');
  const result = await main([
    'plan', '--export', exportDir(), '--out', out, '--license', 'CC-BY-4.0', '--published-at', PUBLISHED,
    '--batch-items', '2', '--daily-write-budget', '400',
  ]);
  assert.equal(result.code, 0, result.lines.join('\n'));
  const plan = JSON.parse(readFileSync(join(out, 'plan.json'), 'utf8')) as {
    source_version: string; write_budget: WriteBudget; batches: { file: string }[];
  };
  const budget = plan.write_budget;
  assert.equal(budget.daily_write_budget, 400);
  assert.ok(budget.rows_written > budget.fresh_rows_written);
  assert.ok(budget.days.length > 1);
  assert.ok(budget.days.every(day => day.rows_written <= 400));
  assert.equal(budget.rows_written, budget.days.reduce((sum, day) => sum + day.rows_written, 0));
  assert.deepEqual(budget.days.flatMap(day => day.batches.map(batch => batch.file)), plan.batches.map(batch => batch.file));
  await withLocalSql(async execute => {
    for (const { file, fresh_rows_written } of budget.days.flatMap(day => day.batches)) {
      const lines = readFileSync(join(out, 'sql', file), 'utf8').trim().split('\n');
      const measured = (await execute(lines)).reduce((sum, rows) => sum + rows, 0);
      assert.equal(measured, fresh_rows_written, file);
    }
  });
  const dry = readFileSync(join(out, 'dry-run.txt'), 'utf8');
  for (const { day } of budget.days) assert.match(dry, new RegExp(`Day ${day} \\(UTC\\)`));
  const commands = dry.match(/wrangler d1 execute mcworld --remote --file sql\/[^\r\n]+/g);
  assert.equal(commands?.length, plan.batches.length, 'only one schedule of D1 commands');

  const completed = budget.days[0];
  const ledger = join(out, 'ledger.json');
  const state = JSON.parse(readFileSync(join(out, 'state.json'), 'utf8')) as { batches: { batch: string; items: number }[] };
  writeFileSync(ledger, JSON.stringify([{ results: state.batches.slice(0, completed.batches.length).map(batch => ({
    ...batch, source_version: plan.source_version,
  })) }]));
  const status = runStatus({ out, ledger });
  assert.match(status.lines.join('\n'), /Day 1 \(UTC\): 0 D1 writes left/);
  assert.match(status.lines.join('\n'), /Day 2 \(UTC\): [1-9]\d* D1 writes left/);
  assert.equal(status.pending.length, plan.batches.length - completed.batches.length);
});

tracked('an indivisible SQL file over the write budget has no executable schedule', async () => {
  const out = join(root, 'over-budget-plan');
  const result = await main([
    'plan', '--export', exportDir(), '--out', out, '--license', 'CC-BY-4.0', '--published-at', PUBLISHED,
    '--daily-write-budget', '1',
  ]);
  assert.equal(result.code, 2);
  assert.match(result.lines.join('\n'), /exceeding the 1 daily budget/);
  assert.equal(existsSync(join(out, 'dry-run.txt')), false);
  assert.equal(existsSync(join(out, 'plan.json')), false);
  assert.deepEqual(readdirSync(join(out, 'sql')), []);
});

tracked('verify-rows finds a changed, a missing and an extra row', async () => {
  const rows = join(root, 'rows');
  mkdirSync(rows);
  const families = readFileSync(join(planDir(), 'expected', 'families.jsonl'), 'utf8').split('\n').filter((l) => l).map((l) => JSON.parse(l));
  const write = (name: string, results: unknown[]) => writeFileSync(join(rows, name), JSON.stringify([{ results, success: true, meta: {} }]));
  for (const f of families) {
    const parts = expectedParts(f.family);
    write(`${f.family}-part_families.json`, [f]);
    write(`${f.family}-items.json`, parts.map((p) => p.items));
    write(`${f.family}-parts.json`, parts.map((p) => p.parts));
    write(`${f.family}-part_files.json`, parts.flatMap((p) => p.part_files));
    write(`${f.family}-part_neighbours.json`, parts.flatMap((p) => p.part_neighbours));
  }
  const clean = runVerifyRows({ out: planDir(), rows });
  assert.equal(clean.differences.length, 0, clean.lines.join('\n'));
  assert.equal(clean.checked, 2 + 19 + 19 + 57 + 114);
  const bend = expectedParts('microstrip-bend');
  write('microstrip-bend-items.json', bend.map((p, i) => (i === 4 ? { ...p.items, title: 'Changed title' } : p.items)));
  write('microstrip-bend-parts.json', bend.slice(1).map((p) => p.parts));
  write('microstrip-bend-part_neighbours.json', [...bend.flatMap((p) => p.part_neighbours), { item_id: 'pb00000001', rank: 7, neighbour_id: 'pb00000009', distance: 1 }]);
  const found = runVerifyRows({ out: planDir(), rows });
  assert.deepEqual(
    found.differences.map((d) => [d.table, d.key, d.problem, d.columns ?? null]),
    [['items', 'pb00000005', 'changed', ['title']], ['parts', 'pb00000001', 'missing', null], ['part_neighbours', 'pb00000001/7', 'extra', null]],
  );
  assert.match(found.lines[0], /3 differences/);
  const empty = join(root, 'empty-rows');
  mkdirSync(empty);
  assert.equal((await main(['verify-rows', '--out', planDir(), '--rows', empty])).code, 1);
});

tracked('no output file contains an email address, a local user folder or a local user name', () => {
  const texts: [string, string][] = [];
  for (const file of filesUnder(planDir())) {
    if (/\.(sql|json|jsonl|txt)$/.test(file)) texts.push([file.slice(root.length), readFileSync(file, 'utf8')]);
    if (file.endsWith('.zip')) for (const e of readZip(readFileSync(file))) if (/\.(txt|csv)$/.test(e.name)) texts.push([e.name, new TextDecoder().decode(e.data)]);
  }
  assert.ok(texts.length > 20);
  let user = '';
  try {
    user = userInfo().username;
  } catch {
    user = '';
  }
  for (const [name, text] of texts) {
    assert.ok(!/[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+\.[A-Za-z]{2,}/.test(text), `${name}: email address`);
    assert.ok(!/[A-Za-z]:[\\/]+Users[\\/]/i.test(text) && !/\/home\/[^/\s]+/.test(text) && !/AppData/i.test(text), `${name}: local user folder`);
    if (user.length >= 3) assert.ok(!new RegExp(`\\b${user.replace(/[.*+?^${}()|[\]\\]/g, '\\$&')}\\b`, 'i').test(text), `${name}: local user name`);
    assert.ok(!text.includes(tmpdir()) && !text.includes(tmpdir().replace(/\\/g, '/')), `${name}: temporary folder`);
  }
  // The fixture's PNGs are real images: the tool does not change them.
  assert.equal(pngImage(4, 3).byteLength > 33, true);
});
