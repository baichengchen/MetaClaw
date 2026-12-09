import assert from 'node:assert/strict';
import { test } from 'node:test';
import { KINDS } from '../src/validate.ts';
import { createHarness, uploadBody } from './helpers/harness.ts';

const scene = {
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

test('strict metasurface upload and single-use signed-out Studio redemption preserve the payload', async () => {
  const h = await createHarness();
  const body = (value: unknown) => uploadBody({ kind: 'metasurface-scene', payload: JSON.stringify(value) });
  for (const value of [
    { ...scene, surface: { ...scene.surface, rows: 129 } },
    { ...scene, surface: { ...scene.surface, rows: 6.5 } },
    { ...scene, surface: { ...scene.surface, pitch: { kind: 'custom', metres: 500 } } },
    { ...scene, objects: [{ ...scene.objects[0], children: [] }] },
    { ...scene, objects: [scene.objects[0], scene.objects[0]] },
  ]) {
    const rejected = await h.call('POST', '/api/v1/items', { as: 'maker', body: body(value) });
    assert.equal(rejected.status, 400, rejected.text);
  }
  const upload = await h.call('POST', '/api/v1/items', { as: 'maker', body: body(scene) });
  assert.equal(upload.status, 201, upload.text);
  const id = upload.json.item.id;
  const path = `/api/v1/items/${id}`;
  assert.equal((await h.call('POST', `${path}/open-ticket`)).status, 401);
  const ticket = await h.call('POST', `${path}/open-ticket`, { as: 'maker' });
  assert.equal(ticket.status, 200, ticket.text);
  const address = new URL(ticket.json.open_url);
  assert.equal(address.pathname, '/metasurface/designer');
  assert.equal(address.searchParams.get('mcitem'), id);
  assert.equal(address.searchParams.get('ticket'), ticket.json.ticket);
  const redeemed = await h.call('GET', `${path}/payload?ticket=${ticket.json.ticket}`, { headers: { Origin: address.origin } });
  assert.equal(redeemed.status, 200, redeemed.text);
  assert.equal(redeemed.text, body(scene).payload);
  assert.equal((await h.call('GET', `${path}/payload?ticket=${ticket.json.ticket}`)).status, 403);
  assert.equal(KINDS['filter-draft'].studioPath, 'filter');
});
