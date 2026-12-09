// Touchstone 1 reader for the parts import (DESIGN-PARTS 2.3 rule 6): the option line, MA / RI / DB data,
// any port count, rows wrapped over several lines, `!` comments. It reads magnitudes only; the import
// needs the worst return loss and the worst insertion loss over the band.

export type TouchstoneFormat = 'MA' | 'RI' | 'DB';

export type Touchstone = {
  ports: number;
  format: TouchstoneFormat;
  /** The frequency unit of the option line. */
  unit: 'HZ' | 'KHZ' | 'MHZ' | 'GHZ';
  referenceOhm: number;
  /** Frequencies in Hz. */
  frequenciesHz: number[];
  /** Per frequency, |S| in row-major order: magnitudes[k][i * ports + j] = |S(i+1)(j+1)|. */
  magnitudes: number[][];
};

const UNIT_SCALE: Record<Touchstone['unit'], number> = { HZ: 1, KHZ: 1e3, MHZ: 1e6, GHZ: 1e9 };
const DECIMAL = /^[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:e[+-]?\d+)?$/i;

/** |S| is floored here before taking a logarithm, so a perfect null stays finite. */
export const MAGNITUDE_FLOOR = 1e-12;

function fail(message: string): never {
  throw new Error(message);
}

/** The port count of a Touchstone 1 file name (`.s2p` -> 2), or 0 when the name is not one. */
export function portsOfFileName(fileName: string): number {
  const match = /\.s(\d{1,2})p$/i.exec(fileName);
  return match ? Number(match[1]) : 0;
}

/**
 * Reads a Touchstone 1 file. `ports` is required (Touchstone 1 says it only in the file name);
 * `points`, when given, is the exact number of frequencies the file must hold.
 */
export function readTouchstone(text: string, options: { ports: number; points?: number }): Touchstone {
  const ports = options.ports;
  if (!Number.isInteger(ports) || ports < 1 || ports > 16) fail('The port count must be 1 to 16.');
  let unit: Touchstone['unit'] = 'GHZ';
  let format: TouchstoneFormat = 'MA';
  let referenceOhm = 50;
  let option = false;
  const numbers: number[] = [];
  for (const rawLine of text.split(/\r?\n|\r/)) {
    const bang = rawLine.indexOf('!');
    const line = (bang >= 0 ? rawLine.slice(0, bang) : rawLine).trim();
    if (line === '') continue;
    if (line.startsWith('#')) {
      if (option) fail('The Touchstone file has a second option line.');
      option = true;
      const tokens = line.slice(1).trim().split(/\s+/).filter((t) => t !== '').map((t) => t.toUpperCase());
      for (let i = 0; i < tokens.length; i += 1) {
        const t = tokens[i];
        if (t === 'HZ' || t === 'KHZ' || t === 'MHZ' || t === 'GHZ') unit = t;
        else if (t === 'MA' || t === 'RI' || t === 'DB') format = t;
        else if (t === 'S') continue;
        else if (t === 'Y' || t === 'Z' || t === 'H' || t === 'G') fail('Only S-parameter Touchstone files are read.');
        else if (t === 'R') {
          const r = Number(tokens[i + 1]);
          if (!DECIMAL.test(tokens[i + 1]) || !Number.isFinite(r) || r <= 0) fail('The Touchstone reference resistance is not valid.');
          referenceOhm = r;
          i += 1;
        } else fail('The Touchstone option line is not valid.');
      }
      continue;
    }
    if (!option) fail('A Touchstone file needs its # option line before the data.');
    for (const token of line.split(/\s+/)) {
      const value = Number(token);
      if (!DECIMAL.test(token) || !Number.isFinite(value)) fail('The Touchstone data must be finite numbers.');
      numbers.push(value);
    }
  }
  if (!option) fail('A Touchstone file needs its # option line before the data.');
  const perPoint = 1 + 2 * ports * ports;
  if (numbers.length === 0 || numbers.length % perPoint !== 0) fail(`The data does not match a ${ports}-port Touchstone file.`);
  const count = numbers.length / perPoint;
  if (options.points !== undefined && count !== options.points) {
    fail(`The Touchstone file holds ${count} frequencies; ${options.points} are required.`);
  }
  const frequenciesHz: number[] = [];
  const magnitudes: number[][] = [];
  for (let k = 0; k < count; k += 1) {
    const base = k * perPoint;
    const f = numbers[base] * UNIT_SCALE[unit];
    if (!Number.isFinite(f) || f < 0) fail('The Touchstone frequencies must be finite and non-negative.');
    if (k > 0 && !(f > frequenciesHz[k - 1])) fail('The Touchstone frequencies must increase.');
    frequenciesHz.push(f);
    const row = new Array<number>(ports * ports).fill(0);
    for (let p = 0; p < ports * ports; p += 1) {
      const a = numbers[base + 1 + 2 * p];
      const b = numbers[base + 2 + 2 * p];
      let magnitude: number;
      if (format === 'MA') magnitude = a;
      else if (format === 'DB') magnitude = 10 ** (a / 20);
      else magnitude = Math.hypot(a, b);
      if (!Number.isFinite(magnitude) || magnitude < 0) fail('The Touchstone magnitude is not valid.');
      // Touchstone 1 writes a 2-port as S11 S21 S12 S22; every other port count is row-major.
      let index = p;
      if (ports === 2) index = [0, 2, 1, 3][p];
      row[index] = magnitude;
    }
    magnitudes.push(row);
  }
  return { ports, format, unit, referenceOhm, frequenciesHz, magnitudes };
}

function lossDb(magnitude: number): number {
  const db = -20 * Math.log10(Math.max(magnitude, MAGNITUDE_FLOOR));
  return db === 0 ? 0 : db; // never -0
}

/** min over f of -20 log10 |S11|. */
export function worstReturnLossDb(ts: Touchstone): number {
  let worst = Infinity;
  for (const row of ts.magnitudes) worst = Math.min(worst, lossDb(row[0]));
  return worst;
}

/** max over f of -20 log10 |S21| (needs at least 2 ports). */
export function worstInsertionLossDb(ts: Touchstone): number {
  if (ts.ports < 2) fail('Insertion loss needs at least two ports.');
  let worst = -Infinity;
  for (const row of ts.magnitudes) worst = Math.max(worst, lossDb(row[ts.ports]));
  return worst;
}
