// Deterministic ZIP writer and reader of the family archive (DESIGN-PARTS 2.6), parameters.csv and
// README.txt. DEFLATE level 9 through node:zlib; the CRC-32 field the ZIP format requires is filled by
// zlib.crc32 and is never printed, logged, stored elsewhere or compared by this tool.

import { crc32, deflateRawSync, inflateRawSync } from 'node:zlib';
import type { ParamSpec } from '../../src/parts/types.ts';

export type ZipInput = { name: string; data: Uint8Array };
export type ZipEntry = { name: string; method: number; compressedSize: number; data: Uint8Array };

/** The DOS date and time fields of a UTC instant (2-second resolution). */
export function dosDateTime(date: Date): { time: number; date: number } {
  const year = Math.min(Math.max(date.getUTCFullYear(), 1980), 2107);
  return {
    time: (date.getUTCHours() << 11) | (date.getUTCMinutes() << 5) | Math.floor(date.getUTCSeconds() / 2),
    date: ((year - 1980) << 9) | ((date.getUTCMonth() + 1) << 5) | date.getUTCDate(),
  };
}

/** Entries sorted by name, one entry time, no extra fields: the same inputs give the same bytes. */
export function writeZip(inputs: readonly ZipInput[], when: Date): Uint8Array {
  const entries = [...inputs].sort((a, b) => (a.name < b.name ? -1 : a.name > b.name ? 1 : 0));
  const { time, date } = dosDateTime(when);
  const encoder = new TextEncoder();
  const locals: Uint8Array[] = [];
  const centrals: Uint8Array[] = [];
  let offset = 0;
  for (const entry of entries) {
    const name = encoder.encode(entry.name);
    const ascii = name.every((b) => b < 0x80);
    const flags = ascii ? 0 : 0x0800;
    const compressed = deflateRawSync(entry.data, { level: 9 });
    const check = crc32(entry.data) >>> 0;
    const local = new Uint8Array(30 + name.byteLength);
    const lv = new DataView(local.buffer);
    lv.setUint32(0, 0x04034b50, true);
    lv.setUint16(4, 20, true);
    lv.setUint16(6, flags, true);
    lv.setUint16(8, 8, true);
    lv.setUint16(10, time, true);
    lv.setUint16(12, date, true);
    lv.setUint32(14, check, true);
    lv.setUint32(18, compressed.byteLength, true);
    lv.setUint32(22, entry.data.byteLength, true);
    lv.setUint16(26, name.byteLength, true);
    lv.setUint16(28, 0, true);
    local.set(name, 30);
    const central = new Uint8Array(46 + name.byteLength);
    const cv = new DataView(central.buffer);
    cv.setUint32(0, 0x02014b50, true);
    cv.setUint16(4, 20, true);
    cv.setUint16(6, 20, true);
    cv.setUint16(8, flags, true);
    cv.setUint16(10, 8, true);
    cv.setUint16(12, time, true);
    cv.setUint16(14, date, true);
    cv.setUint32(16, check, true);
    cv.setUint32(20, compressed.byteLength, true);
    cv.setUint32(24, entry.data.byteLength, true);
    cv.setUint16(28, name.byteLength, true);
    cv.setUint32(42, offset, true);
    central.set(name, 46);
    locals.push(local, compressed);
    centrals.push(central);
    offset += local.byteLength + compressed.byteLength;
  }
  const centralSize = centrals.reduce((n, c) => n + c.byteLength, 0);
  if (offset > 0xffffffff || entries.length > 0xffff) throw new Error('The archive is too large for a ZIP without ZIP64.');
  const end = new Uint8Array(22);
  const ev = new DataView(end.buffer);
  ev.setUint32(0, 0x06054b50, true);
  ev.setUint16(8, entries.length, true);
  ev.setUint16(10, entries.length, true);
  ev.setUint32(12, centralSize, true);
  ev.setUint32(16, offset, true);
  const out = new Uint8Array(offset + centralSize + 22);
  let at = 0;
  for (const part of [...locals, ...centrals, end]) {
    out.set(part, at);
    at += part.byteLength;
  }
  return out;
}

/** Reads every entry through the central directory and inflates it (stored and DEFLATE entries). */
export function readZip(bytes: Uint8Array): ZipEntry[] {
  const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  let endAt = -1;
  for (let i = bytes.byteLength - 22; i >= Math.max(0, bytes.byteLength - 22 - 0xffff); i -= 1) {
    if (view.getUint32(i, true) === 0x06054b50) {
      endAt = i;
      break;
    }
  }
  if (endAt < 0) throw new Error('The file is not a ZIP archive.');
  const count = view.getUint16(endAt + 10, true);
  let at = view.getUint32(endAt + 16, true);
  const decoder = new TextDecoder();
  const out: ZipEntry[] = [];
  for (let n = 0; n < count; n += 1) {
    if (view.getUint32(at, true) !== 0x02014b50) throw new Error('The ZIP central directory is damaged.');
    const method = view.getUint16(at + 10, true);
    const compressedSize = view.getUint32(at + 20, true);
    const size = view.getUint32(at + 24, true);
    const nameLength = view.getUint16(at + 28, true);
    const extraLength = view.getUint16(at + 30, true);
    const commentLength = view.getUint16(at + 32, true);
    const localAt = view.getUint32(at + 42, true);
    const name = decoder.decode(bytes.subarray(at + 46, at + 46 + nameLength));
    if (view.getUint32(localAt, true) !== 0x04034b50) throw new Error('A ZIP entry header is damaged.');
    const dataAt = localAt + 30 + view.getUint16(localAt + 26, true) + view.getUint16(localAt + 28, true);
    const raw = bytes.subarray(dataAt, dataAt + compressedSize);
    let data: Uint8Array;
    if (method === 0) data = raw.slice();
    else if (method === 8) data = new Uint8Array(inflateRawSync(raw));
    else throw new Error('A ZIP entry uses an unsupported compression method.');
    if (data.byteLength !== size) throw new Error('A ZIP entry has the wrong size.');
    out.push({ name, method, compressedSize, data });
    at += 46 + nameLength + extraLength + commentLength;
  }
  return out;
}

export type CsvPart = {
  number: number;
  title: string;
  category: string;
  values: Record<string, number | string>;
  ports: number;
  rl: number;
  il: number;
  touchstoneFile: string;
  url: string;
};

function csvCell(value: string | number): string {
  if (typeof value === 'number') return String(value);
  return /[",\n\r]/.test(value) ? `"${value.replace(/"/g, '""')}"` : value;
}

/** One row per part in part-number order; LF line ends. */
export function parametersCsv(specs: readonly ParamSpec[], parts: readonly CsvPart[]): string {
  const header = ['number', 'title', 'category', ...specs.map((s) => s.name), 'ports', 'return_loss_worst_db', 'insertion_loss_worst_db', 'touchstone_file', 'url'];
  const lines = [header.join(',')];
  for (const p of [...parts].sort((a, b) => a.number - b.number)) {
    lines.push(
      [p.number, p.title, p.category, ...specs.map((s) => p.values[s.name]), p.ports, p.rl, p.il, p.touchstoneFile, p.url].map(csvCell).join(','),
    );
  }
  return lines.join('\n') + '\n';
}

export type ReadmeInput = {
  family: string;
  plural: string;
  description: string;
  ports: number;
  parts: number;
  specs: readonly ParamSpec[];
  sourceVersion: string;
  license: string;
  fStartHz: number;
  fStopHz: number;
  fPoints: number;
};

const ghz = (hz: number) => String(hz / 1e9);

export function readmeText(r: ReadmeInput): string {
  const units = r.specs.map((s) => {
    const unit = s.unit === '' ? 'no unit' : s.unit;
    const kind = s.control === 'range' ? 'range' : `one of ${(s.values ?? []).join(', ')}`;
    return `  ${s.name}: ${s.label} (${unit}; ${kind})`;
  });
  return [
    `${r.plural} from the MetaHz MCWorld parts library`,
    '',
    r.description,
    '',
    `Parts: ${r.parts}. Ports: ${r.ports}. Data set version: ${r.sourceVersion}.`,
    `Address: https://mcworld.metahz.ai/parts/${r.family}`,
    '',
    'Files',
    '  parameters.csv: one row per part.',
    `  touchstone/: every part's Touchstone 1 file (.s${r.ports}p), byte for byte as published.`,
    '',
    'Columns of parameters.csv',
    '  number: the part number within the family.',
    '  title, category: as on the part page.',
    ...units,
    '  ports: the number of ports.',
    '  return_loss_worst_db: the smallest return loss over the band, min over f of -20 log10 |S11| (dB).',
    '  insertion_loss_worst_db: the largest insertion loss over the band, max over f of -20 log10 |S21| (dB).',
    '  touchstone_file: the file name inside touchstone/.',
    '  url: the part page.',
    '',
    'Conventions',
    `  S-parameters from a full-wave 3D electromagnetic simulation, ${ghz(r.fStartHz)} to ${ghz(r.fStopHz)} GHz, ${r.fPoints} points.`,
    '  Touchstone option line "# GHz S MA R 50": magnitude and angle in degrees, 50 ohm reference at every port.',
    '  The feed lines between the structure and the ports are included (not de-embedded).',
    '  Lossless model: perfect conductors and lossless dielectrics.',
    '',
    'Licence',
    `  ${r.license}. Attribution: "MetaHz MCWorld parts library, ${r.plural}, data set version ${r.sourceVersion}".`,
    '',
  ].join('\n');
}
