// MCW-006: TOML design files and Studio tickets.
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { test } from 'node:test';
import { DEFAULT_LENS_FORM } from '../../../demos/metaRayBan_antenna/site/lib/lens-closed-form/spec.ts';
import { encodeDesign, serializeToml } from '../../../demos/metaRayBan_antenna/site/lib/toml-codec.ts';
import { KINDS, validateTomlDesign } from '../src/validate.ts';
import { DatabaseSync } from 'node:sqlite';
import { createHarness, uploadBody } from './helpers/harness.ts';

type Harness = Awaited<ReturnType<typeof createHarness>>;

// Fixtures made by the site's own builders (initialFilterDraft, metamaterialProjectDocument,
// createProject('rc_lowpass')) on 2026-12-03 and pasted here as data.
const FILTER_DRAFT = {"schema": "metahz.filter-studio.draft/1", "spec": {"schema": "metaclaw.filter-studio.spec/1", "f_start_hz": 2100000000, "f_stop_hz": 2800000000, "points": 176, "z0_ohm": 50, "substrate": {"id": "ro4350b-0.508", "er": 3.66, "h_mm": 0.508, "tan_d": 0.0037, "t_um": 35, "sigma_s_per_m": 58000000}, "topology": {"kind": "parallel_paths", "paths": 3, "resonators_per_path": [2, 2, 2], "cross_couplings": [], "divider": {"mode": "free", "split_percent": null}, "phase": {"mode": "free", "deg": null}, "min_path_power_fraction": 0.1}, "mask": {"passbands": [{"start_hz": 2400000000, "stop_hz": 2483500000, "min_s21_db": -3.25, "max_s11_db": -12, "max_dissipated_fraction": 0.48}], "stopbands": [{"start_hz": 2100000000, "stop_hz": 2280000000, "max_s21_db": -25}, {"start_hz": 2635000000, "stop_hz": 2800000000, "max_s21_db": -25}]}, "robustness": {"mode": "worst_case", "corners": [{"er_delta": -0.05, "h_fraction": 0, "etch_mm": 0}, {"er_delta": 0.05, "h_fraction": 0, "etch_mm": 0}, {"er_delta": 0, "h_fraction": -0.05, "etch_mm": 0}, {"er_delta": 0, "h_fraction": 0.05, "etch_mm": 0}, {"er_delta": 0, "h_fraction": 0, "etch_mm": 0.013}, {"er_delta": 0, "h_fraction": 0, "etch_mm": -0.013}, {"er_delta": -0.05, "h_fraction": -0.05, "etch_mm": -0.013}, {"er_delta": -0.05, "h_fraction": -0.05, "etch_mm": 0.013}, {"er_delta": -0.05, "h_fraction": 0.05, "etch_mm": -0.013}, {"er_delta": -0.05, "h_fraction": 0.05, "etch_mm": 0.013}, {"er_delta": 0.05, "h_fraction": -0.05, "etch_mm": -0.013}, {"er_delta": 0.05, "h_fraction": -0.05, "etch_mm": 0.013}, {"er_delta": 0.05, "h_fraction": 0.05, "etch_mm": -0.013}, {"er_delta": 0.05, "h_fraction": 0.05, "etch_mm": 0.013}]}}, "search": {"population": 64, "generations": 1500, "max_seconds": 150, "seed": 1, "include_controls": true}} as Record<string, unknown>;
const METAMATERIAL = {"schema": "metahz.antenna-project/1", "name": "Compact Metamaterial Antenna · 5 mm", "preset": "metamaterial-antenna", "draft": {"schema": "metaclaw.surface3d-draft/4", "name": "Compact Metamaterial Antenna · 5 mm", "revision": 0, "tile_ids": ["front:4:1", "front:5:1"], "support": {"kind": "hollow", "wall_thickness_mm": 1}, "feed_profile": "finite_strip_v1"}, "history": {"schema": "metahz.surface3d-edit-history/1", "project_id": "metamaterial-antenna", "current_version": "ca713818-1858-42fc-ac89-11a35850de31", "versions": [{"id": "ca713818-1858-42fc-ac89-11a35850de31", "parent_id": null, "restored_from": null, "created_at": "2026-12-03T10:35:33.737Z", "origin": "initial", "summary": "Initial working draft", "changed_ids": [], "request": null, "draft": {"schema": "metaclaw.surface3d-draft/4", "name": "Compact Metamaterial Antenna · 5 mm", "revision": 0, "tile_ids": ["front:4:1", "front:5:1"], "support": {"kind": "hollow", "wall_thickness_mm": 1}, "feed_profile": "finite_strip_v1"}}]}} as Record<string, unknown>;
const RFIC_PROJECT = {"schema": "metahz.rfic-project/1", "id": "rfic_fixture", "name": "RC low-pass", "revision": 0, "nets": [{"id": "0", "name": "Ground", "initial_v": 0}, {"id": "input", "name": "Input", "initial_v": 0}, {"id": "output", "name": "Output", "initial_v": 0}], "components": [{"id": "V1", "name": "V1", "kind": "voltage_source", "terminals": {"p": "input", "n": "0"}, "parameters": {"dc_v": 0, "ac_peak_v": 1, "phase_deg": 0, "tone_index": 0}, "placement": {"x_mm": -4, "y_mm": 0, "rotation_deg": 0}, "model": null}, {"id": "R1", "name": "R1", "kind": "resistor", "terminals": {"p": "input", "n": "output"}, "parameters": {"ohms": 1000}, "placement": {"x_mm": 0, "y_mm": 0, "rotation_deg": 0}, "model": null}, {"id": "C1", "name": "C1", "kind": "capacitor", "terminals": {"p": "output", "n": "0"}, "parameters": {"farads": 1e-12}, "placement": {"x_mm": 4, "y_mm": 0, "rotation_deg": 90}, "model": null}], "ports": [{"id": "P1", "name": "Output probe", "positive": "output", "negative": "0", "reference_ohms": 50}], "analysis": {"kind": "ac", "frequencies_hz": [1000000, 10000000, 100000000, 1000000000], "fundamentals_hz": [10000000], "orders": [7], "oversample": 4}} as Record<string, unknown>;

const SCENE = {
  schema: 'metahz.metasurface-scene/1',
  name: 'Shared geometry',
  environment: 'empty',
  frequencyHz: 3.5e9,
  tx: { positionM: [-1, 0, 1], powerDbm: 20 },
  rx: { positionM: [1, 0, 1] },
  surface: {
    positionM: [0, 2, 1], yawDeg: 1.123456789012345, tiltDeg: 0, mode: 'reflect',
    rows: 6, cols: 8, pitch: { kind: 'fraction', divisor: 2 },
    cell: { kind: 'custom', phasesDeg: [0.012345678912345, 179.9] },
  },
  objects: [{ id: 'wall-1', name: 'QA wall', kind: 'wall', centerM: [2, 4, 1], sizeM: [4, 0.15, 2], rotationDeg: -19.123456789012345, material: 't50' }],
  extentM: [-5, -5, 5, 5],
};

const UNIT_CELL = { schema: 'metahz.unit-cell-project/1', name: 'Test cell', cell: { period_mm: 5, layers: [{ kind: 'copper' }] } };
const RFIC_FILE = { schema: 'metahz.rfic-project-file/2', saved_at_utc: '2026-12-03T10:00:00.000Z', project: RFIC_PROJECT };
const LENS_FILE = { schema: 'metahz.lens-closed-form/1', ...DEFAULT_LENS_FORM };
const RAYBAN = {
  schema: 'metahz.antenna-project/1', name: 'Temple', preset: 'metarayban',
  draft: {
    schema: 'metaclaw.antenna-studio/1', id: 'studio-design', revision: 0, name: 'Temple',
    asset: {
      preset: 'metarayban', model_url: '/models/rayban_meta.glb', scale_mm_per_unit: 3.175,
      material: { epsilon_r: 3, loss_tangent: 0.01, wall_mm: 1, assumed: true },
    },
    placement: null, board: null, feed: null,
    grid: { pitch_mm: 0.6, min_feature_mm: 0.1524, keepouts: [] },
    bands: [{ id: 'wifi24', start_ghz: 2.4, stop_ghz: 2.5, samples: 11, target_db: -10 }],
    search: { solver: 'witwin_maxwell', method: 'genetic', population: 16, batch_size: 4, generations: 10, max_seconds: 1800, seed: 42 },
  },
};

const encoder = new TextEncoder();
const toml = (value: Record<string, unknown>) => encoder.encode(encodeDesign(value, { schema: String(value.schema) }));

function envelope(kind: string, fileName: string, file: Uint8Array, extra: Record<string, unknown> = {}): Blob {
  const { payload: _payload, ...metadata } = uploadBody({ kind, fileName, ...extra });
  const meta = encoder.encode(JSON.stringify(metadata));
  const prefix = new Uint8Array(4);
  new DataView(prefix.buffer).setUint32(0, meta.byteLength);
  return new Blob([prefix, meta, file as Uint8Array<ArrayBuffer>], { type: 'application/octet-stream' });
}

async function send(h: Harness, uid: string, body: Blob, path = '/api/v1/items') {
  const response = await h.worker.fetch(new Request('https://mcworld.metahz.ai' + path, {
    method: 'POST',
    body,
    headers: { 'Content-Type': 'application/octet-stream', Authorization: `Bearer ${await h.tokenFor(uid)}` },
  }), h.env);
  const text = await response.text();
  return { status: response.status, text, json: text.startsWith('{') ? JSON.parse(text) : null, headers: response.headers };
}

async function upload(h: Harness, kind: string, fileName: string, file: Uint8Array, uid = 'maker') {
  h.seedUser(uid, 5580);
  return send(h, uid, envelope(kind, fileName, file));
}

async function post(h: Harness, path: string, uid: string) {
  return h.worker.fetch(new Request('https://mcworld.metahz.ai' + path, {
    method: 'POST', headers: { Authorization: `Bearer ${await h.tokenFor(uid)}` },
  }), h.env);
}

function designObjects(h: Harness): string[] {
  return [...h.r2.objects.keys()].filter((key) => /\/design\./.test(key));
}

async function assertStudioTicket(
  h: Harness,
  item: { id: string; kind: string; opens_in_studio: boolean; format: string },
  studioPath: string,
  file: Uint8Array,
) {
  assert.equal(KINDS[item.kind].studioPath, studioPath);
  assert.equal(item.opens_in_studio, true);
  assert.equal(item.format, 'toml');
  const itemPath = '/api/v1/items/' + item.id;
  const shown = await h.call('GET', itemPath);
  assert.equal(shown.status, 200);
  assert.equal(shown.json.item.opens_in_studio, true);
  const issued = await h.call('POST', itemPath + '/open-ticket', { as: 'reader' });
  assert.equal(issued.status, 200, issued.text);
  const address = new URL(issued.json.open_url);
  assert.equal(address.pathname, '/' + studioPath);
  assert.deepEqual([...address.searchParams], [['mcitem', item.id], ['ticket', issued.json.ticket]]);
  const payloadPath = itemPath + '/payload?ticket=' + address.searchParams.get('ticket');
  const redeemed = await h.call('GET', payloadPath, { headers: { Origin: address.origin } });
  assert.equal(redeemed.status, 200, redeemed.text);
  assert.equal(redeemed.headers.get('Content-Type'), 'application/toml; charset=utf-8');
  assert.equal(redeemed.headers.get('Access-Control-Allow-Origin'), address.origin);
  assert.deepEqual(encoder.encode(redeemed.text), file);
  assert.equal((await h.call('GET', payloadPath)).status, 403);
}

test('a unit-cell TOML file is stored byte for byte and served by every route', async () => {
  const h = await createHarness();
  const file = toml(UNIT_CELL);
  const fileName = 'Ring cell (α).unitcell.toml';
  const added = await upload(h, 'unit-cell', fileName, file);
  assert.equal(added.status, 201, added.text);
  const item = added.json.item;
  assert.equal(item.kind, 'unit-cell');
  assert.equal(item.format, 'toml');
  assert.equal(item.file_name, fileName);
  assert.equal(item.payload_bytes, file.byteLength);
  const stored = h.r2.objects.get(`items/${item.id}/design.toml`);
  assert.ok(stored);
  assert.deepEqual(stored.bytes, file);
  assert.equal(stored.customMetadata?.fileName, fileName);
  assert.ok(!h.r2.objects.has(`items/${item.id}/payload.json`));
  const shown = await h.call('GET', `/api/v1/items/${item.id}`);
  assert.equal(shown.json.item.format, 'toml');

  const download = await h.call('POST', `/api/v1/items/${item.id}/download`, { as: 'reader' });
  assert.equal(download.status, 200, download.text);
  assert.equal(download.json.payload, new TextDecoder().decode(file));
  assert.equal(download.json.format, 'toml');
  assert.equal(download.json.filename, fileName);

  const raw = await post(h, `/api/v1/items/${item.id}/download-file`, 'second-reader');
  assert.equal(raw.status, 200);
  assert.match(raw.headers.get('Content-Type')!, /^application\/toml; charset=utf-8$/);
  assert.equal(raw.headers.get('X-Content-Type-Options'), 'nosniff');
  assert.match(raw.headers.get('Content-Disposition')!, /^attachment; filename="design\.toml"; filename\*=UTF-8''Ring%20cell%20%28%ce%b1%29\.unitcell\.toml$/i);
  assert.deepEqual(new Uint8Array(await raw.arrayBuffer()), file);
  const details = JSON.parse(decodeURIComponent(raw.headers.get('X-MCWorld-Download')!));
  assert.equal(details.format, 'toml');
  assert.equal(details.counted, true);

  const ticket = await h.call('POST', `/api/v1/items/${item.id}/open-ticket`, { as: 'reader' });
  assert.equal(ticket.status, 200, ticket.text);
  assert.equal(new URL(ticket.json.open_url).pathname, '/unitcell');
  const redeemed = await h.call('GET', `/api/v1/items/${item.id}/payload?ticket=${ticket.json.ticket}`);
  assert.equal(redeemed.status, 200);
  assert.equal(redeemed.headers.get('Content-Type'), 'application/toml; charset=utf-8');
  assert.equal(redeemed.text, new TextDecoder().decode(file));
});

test('metasurface and filter TOML files pass the strict Studio parsers after nulls are restored', async () => {
  const h = await createHarness();
  const scene = await upload(h, 'metasurface-scene', 'scene.scene.toml', toml(SCENE));
  assert.equal(scene.status, 201, scene.text);
  const filterText = new TextDecoder().decode(toml(FILTER_DRAFT));
  assert.ok(!/split_percent/.test(filterText) && !/\bdeg\b/.test(filterText), 'the TOML file leaves the null values out');
  const filter = await upload(h, 'filter-draft', 'draft.filter.toml', encoder.encode(filterText));
  assert.equal(filter.status, 201, filter.text);
  assert.equal(filter.json.item.format, 'toml');
  const badScene = await upload(h, 'metasurface-scene', 'bad.scene.toml', toml({ ...SCENE, surface: { ...SCENE.surface, rows: 129 } }));
  assert.equal(badScene.status, 400, badScene.text);
  assert.equal(KINDS['filter-draft'].studioPath, 'filter');
});

test('an RFIC project file is admitted only as metahz.rfic-project-file/2 with its envelope', async () => {
  const h = await createHarness();
  const components = RFIC_PROJECT.components as Record<string, unknown>[];
  const disconnected = { ...components[1], terminals: { p: null, n: 'output' } };
  const file = toml({ ...RFIC_FILE, project: { ...RFIC_PROJECT, components: [components[0], disconnected, components[2]] } });
  const added = await upload(h, 'rfic-project', 'rc.rfic.toml', file);
  assert.equal(added.status, 201, added.text);
  assert.equal(added.json.item.schema, 'metahz.rfic-project-file/2');
  assert.equal(added.json.item.kind, 'rfic-project');
  await assertStudioTicket(h, added.json.item, 'rfic', file);
  for (const value of [
    { ...RFIC_FILE, schema: 'metahz.rfic-project-file/1' },
    { ...RFIC_FILE, extra: 1 },
    { ...RFIC_FILE, saved_at_utc: '2026-12-03 10:00' },
    { ...RFIC_FILE, project: { ...RFIC_PROJECT, schema: 'metahz.rfic-project/9' } },
    { ...RFIC_FILE, project: { ...RFIC_PROJECT, nets: [] } },
    { ...RFIC_FILE, project: { ...RFIC_PROJECT, analysis: { kind: 'ac', frequencies_hz: [1e9, 1e6] } } },
    { ...RFIC_FILE, project: { ...RFIC_PROJECT, components: [{ ...disconnected, terminals: { p: 'unknown-net', n: '0' } }] } },
    { ...RFIC_FILE, project: { ...RFIC_PROJECT, components: [{ ...disconnected, parameters: { ohms: -1 } }] } },
  ]) {
    const refused = await upload(h, 'rfic-project', 'rc.rfic.toml', toml(value));
    assert.equal(refused.status, 400, refused.text);
  }
  h.seedUser('json-maker', 5580);
  const viaJson = await h.call('POST', '/api/v1/items', {
    as: 'json-maker',
    body: uploadBody({ kind: 'rfic-project', payload: JSON.stringify(RFIC_FILE) }),
  });
  assert.equal(viaJson.status, 400);
  assert.equal(viaJson.json.error.message, 'The kind of design is not supported for a JSON upload.');
});

test('antenna projects are admitted for the Metamaterial and MetaRayBan presets only', async () => {
  const h = await createHarness();
  for (const [name, project] of [['meta.antenna.toml', METAMATERIAL], ['temple.antenna.toml', RAYBAN]] as const) {
    const file = toml(project);
    const added = await upload(h, 'antenna-project', name, file);
    assert.equal(added.status, 201, added.text);
    assert.equal(added.json.item.kind, 'antenna-project');
    await assertStudioTicket(h, added.json.item, 'antenna', file);
  }
  const draft = RAYBAN.draft;
  const surface = METAMATERIAL.draft as Record<string, unknown>;
  const history = METAMATERIAL.history as Record<string, unknown>;
  for (const value of [
    { schema: 'metahz.antenna-project/1', name: 'Recent antenna projects', preset: 'workspace', selection: { preset: 'metarayban' } },
    { ...RAYBAN, draft: { ...draft, name: 'Other' } },
    { ...RAYBAN, draft: { schema: draft.schema, name: draft.name } },
    { ...RAYBAN, draft: { ...draft, asset: { ...draft.asset, model_url: '/other-model.glb' } } },
    { ...RAYBAN, draft: { ...draft, grid: { ...draft.grid, keepouts: ['unexpected'] } } },
    { ...METAMATERIAL, history: { schema: 'metahz.surface3d-edit-history/1', versions: [] } },
    { ...METAMATERIAL, history: { ...history, current_version: 'missing' } },
    { ...METAMATERIAL, draft: { ...surface, revision: 1 } },
    { ...METAMATERIAL, draft: { ...surface, tile_ids: ['front:4:1', 'front:4:1'] } },
  ]) {
    const refused = await upload(h, 'antenna-project', 'x.antenna.toml', toml(value as Record<string, unknown>));
    assert.equal(refused.status, 400, refused.text);
  }
});

test('lens drafts and earlier lens-form items open in Lens Designer with the original TOML', async () => {
  const h = await createHarness();
  const file = toml(LENS_FILE);
  for (const kind of ['lens-draft', 'lens-form']) {
    const added = await upload(h, kind, 'lens.lens.toml', file);
    assert.equal(added.status, 201, added.text);
    assert.equal(added.json.item.kind, kind);
    await assertStudioTicket(h, added.json.item, 'metasurface/lens', file);
  }
  const zero = await upload(h, 'lens-draft', 'lens.lens.toml', toml({ ...LENS_FILE, frequency: '0' }));
  assert.equal(zero.status, 400);
  assert.equal(zero.json.error.message, 'Enter a frequency above zero.');
  assert.equal((await upload(h, 'lens-draft', 'lens.lens.toml', toml({ ...LENS_FILE, extra: 'x' }))).status, 400);
  assert.equal((await upload(h, 'lens-draft', 'lens.lens.toml', toml({ ...LENS_FILE, shape: 'hexagonal' }))).status, 400);
  const padded = encoder.encode(`# ${'x'.repeat(17 * 1024)}\n${new TextDecoder().decode(toml(LENS_FILE))}`);
  assert.equal((await upload(h, 'lens-draft', 'lens.lens.toml', padded)).status, 413);
});

test('Worker validation admits the Studio-generated design fixtures', () => {
  const fixtures = new URL('../../../demos/metaRayBan_antenna/site/tests/fixtures/mcworld-thumbs/studio/', import.meta.url);
  for (const [kind, names] of [
    ['rfic-project', ['rfic-rc-schematic.rfic.toml', 'rfic-lc-layout.rfic.toml']],
    ['antenna-project', ['antenna-metarayban.antenna.toml', 'antenna-metamaterial.antenna.toml']],
    ['lens-draft', ['lens-flat-square.lens.toml', 'lens-curved-circular.lens.toml']],
  ] as const) {
    for (const name of names) {
      const bytes = readFileSync(new URL(name, fixtures));
      assert.doesNotThrow(() => validateTomlDesign(bytes, KINDS[kind]), name);
    }
  }
});

test('TOML refusals keep the codec bounds and the forbidden keys', async () => {
  const h = await createHarness();
  const head = 'schema = "metahz.unit-cell-project/1"\n';
  let deep = head + 'a = ';
  for (let i = 0; i < 33; i += 1) deep += '[';
  deep += '1';
  for (let i = 0; i < 33; i += 1) deep += ']';
  const cases: Array<[string, Uint8Array]> = [
    ['datetime', encoder.encode(head + 'saved = 2026-12-03T10:00:00Z\n')],
    ['nan', encoder.encode(head + 'x = nan\n')],
    ['duplicate key', encoder.encode(head + 'x = 1\nx = 2\n')],
    ['BOM', encoder.encode('﻿' + head)],
    ['invalid UTF-8', Uint8Array.from([...encoder.encode(head + 'name = "'), 0xff, 0xfe, ...encoder.encode('"\n')])],
    ['depth 33', encoder.encode(deep + '\n')],
    ['forbidden key', encoder.encode(head + '"__proto__" = 1\n')],
    ['wrong schema', encoder.encode('schema = "metahz.unit-cell-project/2"\n')],
  ];
  for (const [label, file] of cases) {
    const refused = await upload(h, 'unit-cell', 'cell.toml', file);
    assert.equal(refused.status, 400, `${label}: ${refused.text}`);
    assert.ok(typeof refused.json.error.message === 'string' && !/\n\s+at /.test(refused.json.error.message), label);
  }
  const good = toml(UNIT_CELL);
  assert.equal((await upload(h, 'unit-cell', 'cell.json', good)).status, 400);
  assert.equal((await upload(h, 'unit-cell', '../cell.toml', good)).status, 400);
  assert.equal((await upload(h, 'unit-cell', '.toml', good)).status, 400);
  assert.equal((await upload(h, 'no-such-kind', 'cell.toml', good)).status, 400);
  const big = encoder.encode(serializeToml({ schema: 'metahz.unit-cell-project/1', pad: 'x'.repeat(256 * 1024) }));
  assert.equal((await upload(h, 'unit-cell', 'cell.toml', big)).status, 413);
  h.seedUser('aedt-maker', 5580);
  const onAedtRoute = await send(h, 'aedt-maker', envelope('unit-cell', 'cell.aedt', good), '/api/v1/items/aedt');
  assert.equal(onAedtRoute.status, 400);
  assert.deepEqual(designObjects(h), []);
  const events = h.db.raw.prepare('SELECT COUNT(*) AS n FROM upload_events').get() as { n: number };
  assert.equal(Number(events.n), 0);
});

test('stored format and file name survive listing, own items and deletion', async () => {
  const h = await createHarness();
  const added = await upload(h, 'unit-cell', 'listed.unitcell.toml', toml(UNIT_CELL));
  assert.equal(added.status, 201, added.text);
  const id = added.json.item.id;
  const listed = await h.call('GET', '/api/v1/items?kind=unit-cell');
  const row = listed.json.items.find((i: { id: string }) => i.id === id);
  assert.equal(row.format, 'toml');
  assert.equal(row.file_name, 'listed.unitcell.toml');
  const own = await h.call('GET', '/api/v1/me/items', { as: 'maker' });
  assert.equal(own.json.items.find((i: { id: string }) => i.id === id).format, 'toml');
  const json = await h.call('POST', '/api/v1/items', { as: 'maker', body: uploadBody() });
  assert.equal(json.status, 201, json.text);
  assert.ok(!('format' in json.json.item) && !('file_name' in json.json.item), 'JSON-text items keep the original field set');
  const db = h.db.raw.prepare('SELECT format, file_name FROM items WHERE id = ?').get(json.json.item.id) as { format: string; file_name: string | null };
  assert.deepEqual({ ...db }, { format: 'json', file_name: null });
  assert.ok(h.r2.objects.has(`items/${id}/design.toml`));
  assert.equal((await h.call('DELETE', `/api/v1/items/${id}`, { as: 'maker' })).status, 200);
  assert.ok(!h.r2.objects.has(`items/${id}/design.toml`));
});

test('the migration marks existing AEDT rows as binary', () => {
  // A fresh database at migration 0002, then 0003 applied over existing rows.
  const fresh = new DatabaseSync(':memory:');
  for (const name of ['0001_init.sql', '0002_report_resolution.sql']) {
    fresh.exec(readFileSync(new URL(`../migrations/${name}`, import.meta.url), 'utf8'));
  }
  fresh.exec(`INSERT INTO users (uid, display_name, points, created_at) VALUES ('u', 'U', 0, 1)`);
  for (const [id, kind] of [['aaaaaaaaaa', 'aedt-project'], ['bbbbbbbbbb', 'unit-cell']]) {
    fresh.prepare(`INSERT INTO items (id, owner_uid, kind, schema, title, description, tags, license, summary, payload_bytes, created_at, updated_at)
      VALUES (?, 'u', ?, 's', 'Title', '', '[]', 'CC0-1.0', '{}', 1, 1, 1)`).run(id, kind);
  }
  fresh.exec(readFileSync(new URL('../migrations/0003_item_format.sql', import.meta.url), 'utf8'));
  const rows = fresh.prepare('SELECT id, format, file_name FROM items ORDER BY id').all().map((r) => ({ ...r }));
  assert.deepEqual(rows, [
    { id: 'aaaaaaaaaa', format: 'binary', file_name: null },
    { id: 'bbbbbbbbbb', format: 'json', file_name: null },
  ]);
});
