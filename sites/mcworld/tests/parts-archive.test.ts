// The family archive of the parts import tool (tools/parts/archive.ts, DESIGN-PARTS 2.6).

import assert from 'node:assert/strict';
import { mkdtempSync, readFileSync, rmSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { after, before, test } from 'node:test';
import { inflateRawSync } from 'node:zlib';
import { readZip, writeZip } from '../tools/parts/archive.ts';
import { runPlan } from '../tools/parts/import-parts.ts';
import { writeExport } from './helpers/parts-export-fixture.ts';

let root = '';
let ok = false;
const published = '2026-12-03T17:00:00.000Z';

before(async () => {
  root = mkdtempSync(join(tmpdir(), 'mcworld-parts-archive-'));
  writeExport(join(root, 'export'), { families: { bend: Array.from({ length: 12 }, (_, i) => i + 1), tee: [1, 2, 3, 4, 5, 6, 7] } });
  await runPlan({ exports: [join(root, 'export')], out: join(root, 'plan'), license: 'CC-BY-4.0', publishedAt: published });
});

after(() => {
  if (ok && root) rmSync(root, { recursive: true, force: true });
});

let passed = 0;
function done(): void {
  passed += 1;
  if (passed === 3) ok = true;
}

const bendZip = () => readFileSync(join(root, 'plan', 'archives', 'microstrip-bend-20261201T191030Z.zip'));

test('the family archive holds README, parameters.csv and every Touchstone file byte for byte', () => {
  const entries = readZip(bendZip());
  const names = entries.map((e) => e.name);
  const parts = Array.from({ length: 12 }, (_, i) => `microstrip-bend-${String(i + 1).padStart(4, '0')}.s2p`);
  assert.deepEqual(names, ['microstrip-bend/README.txt', 'microstrip-bend/parameters.csv', ...parts.map((p) => `microstrip-bend/touchstone/${p}`)].sort());
  for (const p of parts) {
    const entry = entries.find((e) => e.name === `microstrip-bend/touchstone/${p}`);
    assert.ok(entry);
    assert.deepEqual(Buffer.from(entry.data), readFileSync(join(root, 'export', p.replace(/\.s2p$/, ''), p)));
  }
  const tee = readZip(readFileSync(join(root, 'plan', 'archives', 'microstrip-tee-20261201T191030Z.zip')));
  assert.equal(tee.filter((e) => e.name.endsWith('.s3p')).length, 7);
  done();
});

test('the archive is deterministic and its CSV has one row per part with units in README', async () => {
  await runPlan({ exports: [join(root, 'export')], out: join(root, 'plan2'), license: 'CC-BY-4.0', publishedAt: '2026-12-04T00:00:00.000Z' });
  assert.deepEqual(readFileSync(join(root, 'plan2', 'archives', 'microstrip-bend-20261201T191030Z.zip')), bendZip());
  const same = writeZip([{ name: 'b.txt', data: new Uint8Array([1, 2]) }, { name: 'a.txt', data: new Uint8Array([3]) }], new Date('2026-12-01T19:10:30.470Z'));
  const again = writeZip([{ name: 'a.txt', data: new Uint8Array([3]) }, { name: 'b.txt', data: new Uint8Array([1, 2]) }], new Date('2026-12-01T19:10:30.470Z'));
  assert.deepEqual(same, again);

  const entries = readZip(bendZip());
  const csv = new TextDecoder().decode(entries.find((e) => e.name.endsWith('parameters.csv'))!.data);
  const lines = csv.split('\n');
  assert.equal(lines.at(-1), '');
  assert.equal(lines.length - 2, 12);
  assert.equal(lines[0], 'number,title,category,h_mm,eps_r,w_mm,mitre_frac,ports,return_loss_worst_db,insertion_loss_worst_db,touchstone_file,url');
  assert.ok(lines[1].startsWith('1,"Microstrip right-angle 1, 0.8 mm line",No or small mitre,0.15,3.3,0.8,0.125,2,'), 'a title with a comma is quoted');
  assert.ok(lines[1].endsWith(',microstrip-bend-0001.s2p,https://mcworld.metahz.ai/item/pb00000001'));
  assert.ok(!csv.includes('\r'));
  const readme = new TextDecoder().decode(entries.find((e) => e.name.endsWith('README.txt'))!.data);
  assert.match(readme, /h_mm: Substrate height \(mm; range\)/);
  assert.match(readme, /eps_r: Relative permittivity \(no unit; one of 2\.9, 3\.3, 3\.7\)/);
  assert.match(readme, /return_loss_worst_db: .*\(dB\)/);
  assert.match(readme, /CC-BY-4\.0/);
  assert.match(readme, /https:\/\/mcworld\.metahz\.ai\/parts\/microstrip-bend/);
  // Every entry carries the source version's time (DOS format, 2-second steps).
  const view = new DataView(bendZip().buffer, bendZip().byteOffset);
  assert.equal(view.getUint16(10, true), (19 << 11) | (10 << 5) | 15);
  done();
});

test('the ZIP reader of the tool and node:zlib inflate agree on every entry', () => {
  const bytes = new Uint8Array(bendZip());
  const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  const entries = readZip(bytes);
  // Walk the local headers independently of the central directory.
  let at = 0;
  let n = 0;
  while (view.getUint32(at, true) === 0x04034b50) {
    assert.equal(view.getUint16(at + 8, true), 8, 'DEFLATE');
    assert.equal(view.getUint16(at + 28, true), 0, 'no extra field');
    const size = view.getUint32(at + 18, true);
    const nameLength = view.getUint16(at + 26, true);
    const name = new TextDecoder().decode(bytes.subarray(at + 30, at + 30 + nameLength));
    const data = inflateRawSync(bytes.subarray(at + 30 + nameLength, at + 30 + nameLength + size));
    const mine = entries.find((e) => e.name === name);
    assert.ok(mine, name);
    assert.deepEqual(Buffer.from(mine.data), data);
    assert.equal(data.byteLength, view.getUint32(at + 22, true));
    at += 30 + nameLength + size;
    n += 1;
  }
  assert.equal(n, entries.length);
  assert.throws(() => readZip(new Uint8Array(30)), /not a ZIP/);
  done();
});
