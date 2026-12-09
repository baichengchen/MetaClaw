// The Touchstone 1 reader of the parts import tool (tools/parts/touchstone.ts).

import assert from 'node:assert/strict';
import { test } from 'node:test';
import { readTouchstone, worstInsertionLossDb, worstReturnLossDb } from '../tools/parts/touchstone.ts';
import { FREQUENCIES_GHZ, threePortMagnitudes, touchstoneFile, twoPortMagnitudes } from './helpers/parts-export-fixture.ts';

/** Rewrites an MA file's data in RI or DB, keeping the option line's other tokens. */
function convert(text: string, to: 'RI' | 'DB'): string {
  return text
    .split('\n')
    .map((line) => {
      if (line.startsWith('#')) return line.replace(' MA ', ` ${to} `);
      if (line.startsWith('!') || line.trim() === '') return line;
      const tokens = line.trim().split(/\s+/).map(Number);
      const lead = tokens.length % 2 === 1 ? [tokens.shift() as number] : [];
      const out: number[] = [...lead];
      for (let i = 0; i < tokens.length; i += 2) {
        const mag = tokens[i];
        const deg = tokens[i + 1];
        if (to === 'DB') out.push(20 * Math.log10(mag), deg);
        else out.push(mag * Math.cos((deg * Math.PI) / 180), mag * Math.sin((deg * Math.PI) / 180));
      }
      return (lead.length ? '' : '    ') + out.join(' ');
    })
    .join('\n');
}

test('reads two-port and wrapped three-port Touchstone in MA, RI and DB and refuses a wrong point count', () => {
  const two = touchstoneFile(2, 3);
  const ma = readTouchstone(two, { ports: 2, points: 40 });
  assert.equal(ma.ports, 2);
  assert.equal(ma.format, 'MA');
  assert.equal(ma.referenceOhm, 50);
  assert.equal(ma.frequenciesHz.length, 40);
  assert.equal(ma.frequenciesHz[0], 0.5e9);
  assert.equal(ma.frequenciesHz[39], 20e9);
  // S11 S21 S12 S22 order of a 2-port: |S21| lands in row-major position [1][0].
  const { s11, s21 } = twoPortMagnitudes(3, 7);
  assert.equal(ma.magnitudes[7][0], s11);
  assert.equal(ma.magnitudes[7][2], s21);
  for (const format of ['RI', 'DB'] as const) {
    const other = readTouchstone(convert(two, format), { ports: 2, points: 40 });
    assert.equal(other.format, format);
    other.magnitudes.forEach((row, k) => row.forEach((m, i) => assert.ok(Math.abs(m - ma.magnitudes[k][i]) < 1e-12, `${format} ${k} ${i}`)));
  }

  const three = touchstoneFile(3, 5);
  assert.ok(three.split('\n').filter((l) => l.startsWith('    ')).length === 80, 'the fixture wraps each 3-port point over three lines');
  const t = readTouchstone(three, { ports: 3, points: 40 });
  assert.equal(t.frequenciesHz.length, 40);
  assert.deepEqual(t.frequenciesHz.map((f) => f / 1e9), FREQUENCIES_GHZ);
  const m = threePortMagnitudes(5, 11);
  assert.equal(t.magnitudes[11][0], m.s11);
  assert.equal(t.magnitudes[11][3], m.s21);
  assert.equal(t.magnitudes[11][8], m.s11);
  const db3 = readTouchstone(convert(three, 'DB'), { ports: 3 });
  assert.ok(Math.abs(db3.magnitudes[11][3] - m.s21) < 1e-12);

  assert.throws(() => readTouchstone(touchstoneFile(2, 3, 39), { ports: 2, points: 40 }), /39 frequencies; 40 are required/);
  assert.throws(() => readTouchstone(two, { ports: 3 }), /does not match a 3-port/);
  assert.throws(() => readTouchstone(two.replace('# GHz S MA R 50', '# GHz Y MA R 50'), { ports: 2 }), /Only S-parameter/);
  assert.throws(() => readTouchstone(two.replace(/^0\.5 /m, 'x '), { ports: 2 }), /finite numbers/);
});

test('worst return loss and insertion loss match a hand computation', () => {
  const ts = readTouchstone(touchstoneFile(2, 4), { ports: 2, points: 40 });
  let rl = Infinity;
  let il = -Infinity;
  for (let k = 0; k < 40; k += 1) {
    const { s11, s21 } = twoPortMagnitudes(4, k);
    rl = Math.min(rl, -20 * Math.log10(s11));
    il = Math.max(il, -20 * Math.log10(s21));
  }
  assert.ok(Math.abs(worstReturnLossDb(ts) - rl) < 1e-12);
  assert.ok(Math.abs(worstInsertionLossDb(ts) - il) < 1e-12);
  // Last point: |S11| = 0.05 + 0.004 * 39 + 0.012 = 0.218 -> 13.23 dB; |S21| = sqrt(1 - 0.218^2) * 0.995.
  assert.ok(Math.abs(worstReturnLossDb(ts) - 13.2309) < 1e-4);
  assert.ok(Math.abs(worstInsertionLossDb(ts) - -20 * Math.log10(Math.sqrt(1 - 0.218 ** 2) * 0.995)) < 1e-12);

  const tee = readTouchstone(touchstoneFile(3, 2), { ports: 3, points: 40 });
  const last = threePortMagnitudes(2, 39);
  assert.ok(Math.abs(worstReturnLossDb(tee) - -20 * Math.log10(last.s11)) < 1e-12);
  assert.ok(Math.abs(worstInsertionLossDb(tee) - -20 * Math.log10(last.s21)) < 1e-12);

  // A perfect null is floored at 1e-12 (240 dB), never Infinity.
  const nul = readTouchstone('# GHz S MA R 50\n1 0 0 1 0 1 0 0 0\n', { ports: 2 });
  assert.equal(worstReturnLossDb(nul), 240);
  assert.equal(worstInsertionLossDb(nul), 0);
});
