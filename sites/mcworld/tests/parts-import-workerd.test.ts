// The parts import applied to the Worker in local workerd (tools/parts/local-workerd.ts, DESIGN-PARTS 2.8):
// real D1 and R2 bindings in memory, every migration, no network, no wrangler.

import assert from 'node:assert/strict';
import { mkdtempSync, readFileSync, rmSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { after, before, test } from 'node:test';
import { readZip } from '../tools/parts/archive.ts';
import { runPlan } from '../tools/parts/import-parts.ts';
import { READER_UID, applyPlan, snapshot, startLocal, verifyLocal } from '../tools/parts/local-workerd.ts';
import type { LocalWorkerd } from '../tools/parts/local-workerd.ts';
import { bendParams, writeExport } from './helpers/parts-export-fixture.ts';

let root = '';
let failures = 0;
let local: LocalWorkerd;
let verified: Awaited<ReturnType<typeof verifyLocal>>;
const planDir = () => join(root, 'plan');

before(async () => {
  root = mkdtempSync(join(tmpdir(), 'mcworld-parts-import-workerd-'));
  writeExport(join(root, 'export'), { families: { bend: [1, 2, 3, 4, 5, 6, 7, 8], tee: [1, 2, 3, 4, 5, 6, 7] }, broken: { longTitle: true } });
  await runPlan({ exports: [join(root, 'export')], out: planDir(), license: 'CC-BY-4.0', publishedAt: '2026-12-03T17:00:00.000Z', batchItems: 5 });
  local = await startLocal();
  verified = await verifyLocal(planDir(), { local, twice: true });
});

after(async () => {
  await local?.dispose();
  if (failures === 0 && root) rmSync(root, { recursive: true, force: true });
});

function tracked(name: string, body: () => Promise<void>): void {
  test(name, async () => {
    try {
      await body();
    } catch (error) {
      failures += 1;
      throw error;
    }
  });
}

tracked('verify-local applies the plan to local workerd and reads every row and object back', async () => {
  const result = verified;
  assert.equal(result.ok, true, result.lines.join('\n'));
  assert.equal(result.objects, 15 * 5 + 2);
  assert.equal(result.objectsChecked, 15 * 5 + 2);
  assert.equal(result.rowsChecked, 2 + 15 + 15 + 15 * 3 + 15 * 6);
  assert.deepEqual(result.rowDifferences, []);
  assert.deepEqual(result.objectProblems, []);
  assert.deepEqual(result.apiProblems, []);
  const state = JSON.parse(readFileSync(join(planDir(), 'state.json'), 'utf8'));
  assert.ok(state.batches.every((b: { status: string }) => b.status === 'verified-local'));
  assert.ok(result.lines.every((l) => !l.includes(root)), 'the report names no local folder');
});

tracked('applying the plan twice changes nothing', async () => {
  const result = verified;
  assert.equal(result.ok, true, result.lines.join('\n'));
  assert.ok(result.secondRun);
  assert.deepEqual(result.secondRun.changedTables, []);
  assert.deepEqual(result.secondRun.rows, { users: 1, items: 15, parts: 15, part_files: 45, part_neighbours: 90, part_families: 2, part_imports: 7 });
});

tracked('the parts API on local workerd lists, filters, details and serves the archive of the imported families', async () => {
    const families = await local.call('GET', '/api/v1/parts/families');
    assert.equal(families.status, 200, JSON.stringify(families.json));
    assert.deepEqual(families.json.families.map((f: { id: string; count: number }) => [f.id, f.count]), [['microstrip-bend', 8], ['microstrip-tee', 7]]);
    const bend = families.json.families[0];
    assert.equal(bend.label, 'Microstrip bend');
    assert.deepEqual(bend.categories, ['No or small mitre', 'Large mitre']);
    assert.equal(bend.frequency.points, 40);
    assert.ok(bend.cover && /^pb\d{8}$/.test(bend.cover.item_id) && bend.cover.thumbnail === true);
    assert.equal(bend.archive.parts, 8);
    assert.equal(bend.archive.built_at, '2026-12-01T19:10:30.470Z');

    // Filter: mitre 0 or 0.25 (choice), sorted by h descending.
    const want = Array.from({ length: 8 }, (_, i) => i + 1).filter((n) => [0, 0.25].includes(bendParams(n)[3].value));
    const list = await local.call('GET', '/api/v1/parts?family=microstrip-bend&f.mitre_frac=0,0.25&sort=h_mm&order=desc&limit=4&counts=1');
    assert.equal(list.status, 200, JSON.stringify(list.json));
    assert.equal(list.json.total, want.length);
    assert.deepEqual(list.json.parts.map((e: { part: { number: number } }) => e.part.number), [...want].sort((a, b) => b - a).slice(0, 4));
    assert.equal(list.json.parts[0].item.owner.official, true);

    const detail = await local.call('GET', '/api/v1/parts/pb00000003');
    assert.equal(detail.status, 200);
    assert.equal(detail.json.part.facts.schema, 'metahz.part-facts/1');
    assert.equal(detail.json.part.facts.parameters[0].name, 'h_mm');
    assert.equal(detail.json.part.values.w_mm, bendParams(3)[2].value);
    assert.equal(detail.json.neighbours.length, 6);
    assert.deepEqual(detail.json.part.files.map((f: { slot: string }) => f.slot).sort(), ['geometry', 'parameters', 'plot']);
    const tee = await local.call('GET', '/api/v1/parts/pt00000002');
    assert.equal(tee.json.part.ports, 3);

    const plot = await local.call('GET', '/api/v1/parts/pb00000003/plot');
    assert.equal(plot.status, 200);
    assert.deepEqual(Buffer.from(plot.bytes), readFileSync(join(root, 'export', 'microstrip-bend-0003', 'sparams.png')));
    const geometry = await local.call('POST', '/api/v1/parts/pb00000003/files/geometry', READER_UID);
    assert.equal(geometry.status, 200);
    assert.deepEqual(Buffer.from(geometry.bytes), readFileSync(join(root, 'export', 'microstrip-bend-0003', 'microstrip-bend-0003.dxf')));

    const archive = await local.call('POST', '/api/v1/parts/families/microstrip-tee/archive', READER_UID);
    assert.equal(archive.status, 200);
    const names = readZip(archive.bytes).map((e) => e.name);
    assert.equal(names.length, 9);
    assert.ok(names.includes('microstrip-tee/parameters.csv') && names.includes('microstrip-tee/touchstone/microstrip-tee-0007.s3p'));

    // The capped community listing and the item route see a part as an official item.
    const item = await local.call('GET', '/api/v1/items/pb00000003');
    assert.equal(item.status, 200);
    assert.equal(item.json.item.kind, 'foreign-touchstone');
    assert.equal(item.json.item.file_name, 'microstrip-bend-0003.s2p');
    const missing = await local.call('GET', '/api/v1/parts/pb00000901');
    assert.equal(missing.status, 404, 'a refused part has no row');
});

tracked('an upsert never touches a community item with the same id or revives a removed part', async () => {
    const db = local.db;
    await db.batch(['part_archive_events', 'download_events', 'part_imports', 'part_neighbours', 'part_files', 'parts', 'part_families', 'items', 'users']
      .map((table) => db.prepare(`DELETE FROM ${table}`)));
    await db.prepare(`INSERT INTO users (uid, display_name, points, created_at) VALUES ('maker-x', 'Maker X', 0, 1)`).run();
    await db
      .prepare(
        `INSERT INTO items (id, owner_uid, kind, schema, title, description, tags, license, summary, payload_bytes, has_thumbnail, remix_of, status, downloads, created_at, updated_at)
         VALUES ('pb00000003', 'maker-x', 'unit-cell', 'metahz.unit-cell-project/1', 'A community design', '', '[]', 'CC0-1.0', '{}', 10, 0, NULL, 'published', 4, 5, 5)`,
      )
      .run();
    const community = async () => (await db.prepare(`SELECT * FROM items WHERE id = 'pb00000003'`).first()) as Record<string, unknown>;
    const before = await community();
    await applyPlan(local, planDir());
    assert.deepEqual(await community(), before, 'the community row is untouched');
    assert.equal(await db.prepare(`SELECT COUNT(*) AS n FROM parts WHERE item_id = 'pb00000003'`).first('n'), 0);
    assert.equal(await db.prepare(`SELECT COUNT(*) AS n FROM part_files WHERE item_id = 'pb00000003'`).first('n'), 0);
    assert.equal(await db.prepare(`SELECT COUNT(*) AS n FROM part_neighbours WHERE item_id = 'pb00000003'`).first('n'), 0);
    assert.equal(await db.prepare(`SELECT part_count FROM part_families WHERE family = 'microstrip-bend'`).first('part_count'), 7);

    // An administrator removes a part; a second import leaves it removed and unchanged.
    await db.prepare(`UPDATE items SET status = 'removed', updated_at = 77 WHERE id = 'pb00000002'`).run();
    await db.prepare(`DELETE FROM part_files WHERE item_id = 'pb00000002' AND slot = 'plot'`).run();
    const removed = await db.prepare(`SELECT * FROM items WHERE id = 'pb00000002'`).first();
    const removedParts = await db.prepare(`SELECT * FROM parts WHERE item_id = 'pb00000002'`).first();
    const snap = await snapshot(local);
    await applyPlan(local, planDir());
    assert.deepEqual(await db.prepare(`SELECT * FROM items WHERE id = 'pb00000002'`).first(), removed);
    assert.deepEqual(await db.prepare(`SELECT * FROM parts WHERE item_id = 'pb00000002'`).first(), removedParts);
    assert.equal(await db.prepare(`SELECT COUNT(*) AS n FROM part_files WHERE item_id = 'pb00000002'`).first('n'), 2, 'no row of a removed part is written again');
    assert.deepEqual(await community(), before);
    assert.equal(await db.prepare(`SELECT part_count FROM part_families WHERE family = 'microstrip-bend'`).first('part_count'), 6);
    const after = await snapshot(local);
    for (const table of ['users', 'items', 'parts', 'part_files', 'part_neighbours', 'part_imports']) assert.equal(after[table].text, snap[table].text, table);
    const gone = await local.call('GET', '/api/v1/parts/pb00000002');
    assert.equal(gone.status, 404);
    const list = await local.call('GET', '/api/v1/parts?family=microstrip-bend&limit=48');
    assert.equal(list.json.total, 6);
});
