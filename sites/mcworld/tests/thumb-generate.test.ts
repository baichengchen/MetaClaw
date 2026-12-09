// DESIGN-THUMBS 1.5 and 5: the generated image for every kind, the G1 design drawings and their fallbacks.
import assert from 'node:assert/strict';
import { test } from 'node:test';
import { GENERATED_SVG_MAX_BYTES, assertSafeSvg } from '../../../demos/metaRayBan_antenna/site/lib/mcworld/thumbs/shared.ts';
import { FRAME_SCENE, FRAME_SVG, checkedSvg, generateThumbnail } from '../src/thumbs/generate.ts';
import { readTouchstone } from '../src/thumbs/plots.ts';
import { KINDS } from '../src/validate.ts';
import {
  FILTER_DRAFT, FOREIGN_FIXTURES, HOSTILE_STRINGS, HOSTILE_SUMMARY, TOML_FIXTURES, TYPICAL_SUMMARY, gridCsv, polarCsv, text, toml, touchstoneV1, touchstoneV2,
} from './helpers/thumb-fixtures.ts';

const decoder = new TextDecoder();
const svgOf = (bytes: Uint8Array) => decoder.decode(bytes);
const ID = 'abcdefghjk';

function generate(kind: string, file: Uint8Array | string | null, fileName: string | null, summary: Record<string, string | number> = {}, format?: string) {
  return generateThumbnail({ id: ID, kind, summary, payloadBytes: typeof file === 'string' ? file.length : file?.byteLength ?? 1234, file, fileName, format });
}

test('every kind and summary (empty, typical, hostile) gives a small, safe, deterministic SVG', () => {
  const kinds = Object.keys(KINDS);
  assert.ok(kinds.length >= 17);
  for (const kind of [...kinds, 'not-a-kind']) {
    for (const summary of [{}, TYPICAL_SUMMARY, HOSTILE_SUMMARY]) {
      const bytes = generate(kind, null, null, summary);
      const again = generate(kind, null, null, summary);
      assert.ok(bytes.byteLength > 200 && bytes.byteLength <= GENERATED_SVG_MAX_BYTES, `${kind}: ${bytes.byteLength} bytes`);
      const svg = svgOf(bytes);
      assertSafeSvg(svg);
      for (const s of HOSTILE_STRINGS) assert.ok(!svg.includes(s), `${kind} contains ${JSON.stringify(s)}`);
      assert.deepEqual(again, bytes, `${kind} is not deterministic`);
      // A G0 glyph is a drawing, not a blank frame: more than the background and one shape.
      assert.ok((svg.match(/<(rect|circle|line|polyline|polygon|path) /g) ?? []).length >= 3, `${kind} draws almost nothing`);
    }
  }
  // Different ids vary the drawing a little; the same id never does.
  const a = generateThumbnail({ id: 'aaaaaaaaaa', kind: 'unit-cell', summary: {}, payloadBytes: 1, file: null, fileName: null });
  const b = generateThumbnail({ id: 'zzzzzzzzzz', kind: 'unit-cell', summary: {}, payloadBytes: 1, file: null, fileName: null });
  assert.notDeepEqual(a, b);
});

test('G1 draws Touchstone traces for 1-, 2- and 4-port files (versions 1 and 2) with numeric ticks', () => {
  const cases: [string, string, number][] = [
    [touchstoneV1(1, 201, 'RI'), 'a.s1p', 1],
    [touchstoneV1(2, 201, 'DB'), 'b.s2p', 2],
    [touchstoneV1(4, 101, 'MA'), 'c.s4p', 4],
    [touchstoneV2(101), 'd.ts', 2],
  ];
  for (const [file, name, traces] of cases) {
    const curves = readTouchstone(file, name);
    assert.equal(curves.traces.length, traces);
    assert.ok(curves.traces.every((t) => t.length === curves.frequenciesGhz.length));
    const svg = svgOf(generate('foreign-touchstone', text(file), name));
    assertSafeSvg(svg);
    assert.equal((svg.match(/<polyline /g) ?? []).length, traces, name);
    assert.ok((svg.match(/<text /g) ?? []).length >= 6, `${name} has axis ticks`);
  }
  // S21 of the two-port fixture peaks near 0 dB and S11 dips to about -25 dB at 2 GHz.
  const two = readTouchstone(touchstoneV1(2, 201, 'DB'), 'b.s2p');
  const mid = two.frequenciesGhz.findIndex((f) => Math.abs(f - 2) < 1e-6);
  assert.ok(two.traces[0][mid] < -20 && two.traces[1][mid] > -5);
  // Decimation: at most 400 plotted points per trace.
  const dense = svgOf(generate('foreign-touchstone', text(touchstoneV1(1, 5000, 'DB')), 'dense.s1p'));
  const points = /<polyline points="([^"]*)"/.exec(dense)![1].split(' ').length;
  assert.equal(points, 400);
});

test('G1 draws the CSV pattern (polar trace, heat grid, single curve) and the filter mask (JSON and TOML)', () => {
  const polar = svgOf(generate('foreign-csv-pattern', text(polarCsv()), 'p.csv'));
  assertSafeSvg(polar);
  assert.equal((polar.match(/<polyline /g) ?? []).length, 2);
  assert.ok((polar.match(/<circle /g) ?? []).length >= 3);
  const grid = svgOf(generate('foreign-csv-pattern', text(gridCsv()), 'g.csv'));
  assertSafeSvg(grid);
  assert.ok((grid.match(/<rect /g) ?? []).length > 40);
  const json = svgOf(generate('filter-draft', JSON.stringify(FILTER_DRAFT), null, {}, 'json'));
  const tomlSvg = svgOf(generate('filter-draft', toml(FILTER_DRAFT), 'draft.filter.toml', {}, 'toml'));
  assert.equal(json, tomlSvg);
  assertSafeSvg(json);
  // Three paths of two resonators: six accent dots, plus numeric GHz ticks.
  assert.equal((json.match(/<circle [^>]*fill="#d9702a"/g) ?? []).length, 6);
  assert.ok(json.includes('>2.2<') || json.includes('>2.4<'), 'GHz ticks');
});

test('G1 falls back to the G0 glyph for a file over 2 MiB, an unreadable file and a throwing reader', () => {
  const glyph = generate('foreign-touchstone', null, null);
  const huge = text(touchstoneV1(1, 201, 'DB') + '! ' + 'x'.repeat(2 * 1024 * 1024) + '\n');
  assert.ok(huge.byteLength > 2 * 1024 * 1024);
  assert.deepEqual(generate('foreign-touchstone', huge, 'big.s1p'), glyph);
  assert.deepEqual(generate('foreign-touchstone', text('# GHz S DB R 50\n1 x y\n'), 'bad.s1p'), glyph);
  assert.deepEqual(generate('foreign-touchstone', text('[Version] 2.0\n[Number of Ports] 2\n[Matrix Format] Lower\n[Network Data]\n1 0 0 0 0 0 0\n[End]\n'), 'l.ts'), glyph);
  assert.deepEqual(generate('foreign-touchstone', text(touchstoneV1(3, 10)), 'noext.dat'), glyph);
  assert.deepEqual(generate('foreign-csv-pattern', text('only one column\n1\n'), 'x.csv'), generate('foreign-csv-pattern', null, null));
  assert.deepEqual(generate('filter-draft', '{"schema":"metahz.filter-studio.draft/1"}', null, {}, 'json'), generate('filter-draft', null, null));
  // Kinds without a G1 drawing ignore the file.
  for (const fixture of [...FOREIGN_FIXTURES, ...TOML_FIXTURES].filter((f) => !f.g1)) {
    assert.deepEqual(generate(fixture.kind, fixture.bytes, fixture.fileName), generate(fixture.kind, null, null), fixture.label);
  }
});

test('a throwing glyph gives the constant frame scene, which is itself safe', () => {
  assertSafeSvg(svgOf(FRAME_SVG));
  assert.deepEqual(checkedSvg(FRAME_SCENE), FRAME_SVG);
  const summary = {} as Record<string, string | number>;
  Object.defineProperty(summary, 'Band', { enumerable: true, get() { throw new Error('hostile getter'); } });
  Object.defineProperty(summary, 'Period', { enumerable: true, get() { throw new Error('hostile getter'); } });
  Object.defineProperty(summary, 'Panel', { enumerable: true, get() { throw new Error('hostile getter'); } });
  assert.deepEqual(generateThumbnail({ id: ID, kind: 'unit-cell', summary, payloadBytes: 1, file: null, fileName: null }), FRAME_SVG);
  assert.deepEqual(generateThumbnail(null as unknown as Parameters<typeof generateThumbnail>[0]).byteLength > 0, true);
});
