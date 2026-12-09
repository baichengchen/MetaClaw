// WEB-075 (lane web075c) reference table for the Rust ports in
// `rust/metaclaw-runtime/src/rfic_math/{evidence,flexible}.rs`. It evaluates the
// TypeScript originals, cut verbatim out of the site sources by declaration name,
// on a fixed input table:
//   lib/result-evidence.ts          parseTouchstoneS1P, parseNativeS11Csv, splitCsvRow, normalizedPhaseDelta
//   lib/radiation-efficiency.ts     gaussLegendreNodes
//   lib/flexible-antenna.ts         curvature, bentPoint
//   lib/flexible-antenna-sweep.ts   sweepDb, sweepFrequencies, summarizeSweep
//   lib/flexible-antenna-current.ts currentMagnitudes
//   lib/platform/guards.ts          finite
//
//   node rust/metaclaw-runtime/src/rfic_math/parity/web075c_original.mjs <out.json>          write the table
//   node rust/metaclaw-runtime/src/rfic_math/parity/web075c_original.mjs --check <table.json> compare with the originals
// Run from the repository root. Non-finite numbers are written as the strings
// "NaN", "Infinity", "-Infinity"; an input number written that way reaches the
// Rust route as a non-number, which the route reads as NaN.
//
// Thresholds frozen 2026-12-04T01:49:06.919-08:00, before the Rust code was
// written: |rust - ts| <= 1e-12 * max(|rust|, |ts|) + abs, with abs = 1e-12 for
// dB and degrees, 1e-15 for Legendre nodes/weights, metres, |S11| and currents,
// 0 for frequencies and zero-crossing frequencies; sweep frequencies, indices,
// counts, booleans, strings, key sets, list lengths and error text exact; a
// TypeScript non-finite number must arrive as null.
import assert from 'node:assert/strict';
import { readFile, writeFile, mkdtemp, rm } from 'node:fs/promises';
import { createRequire } from 'node:module';
import { tmpdir } from 'node:os';
import path from 'node:path';
import { pathToFileURL } from 'node:url';

const require = createRequire(new URL('../../../../../package.json', import.meta.url));
const esbuild = require('esbuild');
const LIB = 'demos/metaRayBan_antenna/site/lib/';
const SOURCES = {
  'result-evidence.ts': ['parseTouchstoneS1P', 'parseNativeS11Csv', 'splitCsvRow', 'normalizedPhaseDelta'],
  'radiation-efficiency.ts': ['gaussLegendreNodes'],
  'flexible-antenna.ts': ['curvature', 'bentPoint'],
  'flexible-antenna-sweep.ts': ['sweepDb', 'sweepFrequencies', 'summarizeSweep'],
  'flexible-antenna-current.ts': ['currentMagnitudes'],
  'platform/guards.ts': ['finite'],
};
const check = process.argv[2] === '--check';
const target = path.resolve(process.argv[check ? 3 : 2] ?? '');
if (!process.argv[check ? 3 : 2]) throw Error('usage: web075c_original.mjs [--check] <table.json>');

/** One top-level declaration: a single line ending in ';', or through the first column-0 `}` / `};`. */
function declaration(text, name, file) {
  const lines = text.split(/\r?\n/);
  const head = new RegExp(`^(?:export )?(?:function ${name}\\b|const ${name}\\b)`);
  const start = lines.findIndex(line => head.test(line));
  if (start < 0) throw Error(`${file}: ${name} not found`);
  if (lines[start].trimEnd().endsWith(';')) return lines[start].replace(/^export /, '');
  const end = lines.findIndex((line, i) => i > start && /^};?\s*$/.test(line));
  if (end < 0) throw Error(`${file}: end of ${name} not found`);
  return lines.slice(start, end + 1).join('\n').replace(/^export /, '');
}

const scratch = await mkdtemp(path.join(tmpdir(), 'web075c-original-'));
let ts;
try {
  const parts = [];
  const names = [];
  for (const [file, wanted] of Object.entries(SOURCES)) {
    const text = await readFile(LIB + file, 'utf8');
    for (const name of wanted) { parts.push(`// ${file}: ${name}\n${declaration(text, name, file)}`); names.push(name); }
  }
  parts.push(`export { ${names.join(', ')} };`);
  const code = esbuild.transformSync(parts.join('\n\n'), { loader: 'ts', format: 'esm', sourcefile: 'web075c-cut.ts' }).code;
  const module = path.join(scratch, 'cut.mjs');
  await writeFile(module, code);
  ts = await import(pathToFileURL(module).href);
} finally {
  await rm(scratch, { recursive: true, force: true });
}

const enc = x => typeof x === 'number' && !Number.isFinite(x) ? String(x) : x;
const encode = value => Array.isArray(value) || ArrayBuffer.isView(value) ? Array.from(value, encode)
  : value && typeof value === 'object' ? Object.fromEntries(Object.entries(value).map(([k, v]) => [k, encode(v)])) : enc(value);
const run = fn => { try { return { value: encode(fn()) }; } catch (error) { return { error: String(error.message) }; } };

// Deterministic mulberry32 stream.
let seed = 0x075c2026;
const random = () => { seed |= 0; seed = seed + 0x6D2B79F5 | 0; let t = Math.imul(seed ^ seed >>> 15, 1 | seed); t = t + Math.imul(t ^ t >>> 7, 61 | t) ^ t; return ((t ^ t >>> 14) >>> 0) / 4294967296; };
const uniform = (a, b) => a + (b - a) * random();

/* ───────────── result evidence ───────────── */
const touchstone = [];
const ts1 = (text) => touchstone.push({ text });
const header = (option, rows) => `! generated\n${option}\n${rows.join('\n')}\n`;
for (const unit of ['Hz', 'kHz', 'MHz', 'GHz', 'hz', 'GHZ']) {
  const scale = { hz: 1e9, khz: 1e6, mhz: 1e3, ghz: 1 }[unit.toLowerCase()];
  for (const format of ['RI', 'MA', 'DB', 'ri']) for (const tail of ['', ' R 50']) {
    const rows = [];
    for (let i = 0; i < 9; i++) {
      const f = (2.4 + 0.01 * i) * scale;
      const re = uniform(-0.9, 0.9), im = uniform(-0.9, 0.9);
      const row = format.toLowerCase() === 'ri' ? [re, im] : format === 'MA' ? [Math.hypot(re, im), uniform(-180, 180)] : [uniform(-40, 0), uniform(-180, 180)];
      rows.push(`${f} ${row[0]} ${row[1]}`);
    }
    ts1(header(`# ${unit} S ${format}${tail}`, rows));
  }
}
for (let n = 0; n < 12; n++) {
  const rows = Array.from({ length: 81 }, (_, i) => `${(2.4e9 + 1.25e6 * i).toPrecision(12)}\t${uniform(-1, 1).toExponential(9)}  ${uniform(-1, 1).toExponential(9)} ! row ${i}`);
  ts1(header('#  Hz   S   RI   R   50', rows).replace(/\n/g, n % 2 ? '\r\n' : '\n'));
}
for (const text of [
  '', '! only comment\n', '1 0.5 0\n', '# GHz S RI\n', '# GHz S RI R 50\n2.4 0.5 0.1\n2.5 0.4 0.2\n',
  '# GHz S RI R\n2.4 0.5 0.1\n', '# GHz S RI R 50 X\n2.4 0.5 0.1\n', '# GHz S\n2.4 0.5 0.1\n',
  '# GHz Y RI\n2.4 0.5 0.1\n', '# GHz S XX\n2.4 0.5 0.1\n', '# THz S RI\n2.4 0.5 0.1\n', '# GHz S RI R 75\n2.4 0.5 0.1\n',
  '# GHz S RI Z 50\n2.4 0.5 0.1\n', '# GHz S RI R 50.0\n2.4 0.5 0.1\n', '# GHz S RI R 5e1\n2.4 0.5 0.1\n', '# GHz S RI R 0x32\n2.4 0.5 0.1\n',
  '# GHz S RI R +50\n2.4 0.5 0.1\n', '# GHz S RI R 050\n2.4 0.5 0.1\n', '# GHz S RI R 50.\n2.4 0.5 0.1\n', '# GHz S RI R .5e2\n2.4 0.5 0.1\n',
  '# GHz S RI R 0b110010\n2.4 0.5 0.1\n', '# GHz S RI R 0o62\n2.4 0.5 0.1\n', '# GHz S RI R -50\n2.4 0.5 0.1\n',
  '# GHz S RI\n2.4 0 0\n', '# GHz S RI\n2.4 0.0 -0.0\n', '# GHz S MA\n2.4 0 10\n', '# GHz S MA\n2.4 -0.5 10\n', '# GHz S DB\n2.4 -300 720\n',
  '# GHz S RI\n2.4 0.5 0.1\n2.4 0.5 0.1\n', '# GHz S RI\n2.5 0.5 0.1\n2.4 0.5 0.1\n', '# GHz S RI\n2.4 0.5\n', '# GHz S RI\n2.4 0.5 0.1 0.2\n',
  '# GHz S RI\n2.4 NaN 0.1\n', '# GHz S RI\n2.4 Infinity 0.1\n', '# GHz S RI\n2.4 inf 0.1\n', '# GHz S RI\n2.4 1e400 0.1\n', '# GHz S RI\n2.4 nan 0.1\n',
  '# GHz S RI\n0x10 0.5 0.1\n', '# GHz S RI\n-0x10 0.5 0.1\n', '# GHz S RI\n+2.4 .5 5.\n', '# GHz S RI\n2.4e0 5E-1 1e-1\n', '# GHz S RI\n2.4 0.5 1_0\n',
  '# GHz S RI\n2.4 0.5 0.1e\n', '# GHz S RI\n2.4 0.5 e1\n', '# GHz S RI\n2.4 0.5 1e+\n', '# GHz S RI\n2.4 0.5 --1\n', '# GHz S RI\n2.4 . 0.1\n',
  '﻿# GHz S RI\n2.4 0.5 0.1\n', '# GHz S RI\n 2.4 0.5　0.1 \n', '# GHz S RI\n2.4\u00850.5 0.1\n', '# GHz\u000BS\u000CRI\n2.4 0.5 0.1\n',
  '# GHz S RI\r\n\r\n  \r\n2.4 0.5 0.1 ! trailing\r\n! 2.5 0 0\r\n2.6 -0.3 -0.4\r\n', '# GHz S RI ! comment on option\n2.4 0.5 0.1\n',
  '[Version] 2.0\n# GHz S RI R 50\n[Number of Ports] 1\n2.4 0.5 0.1\n[End]\n', '# GHz S RI\n# MHz S DB\n2.4 0.5 0.1\n',
  '#GHz S RI\n2.4 0.5 0.1\n', '#\tghz\ts\tri\tr\t50\n2.4 0.5 0.1\n', '# GHz S RI\n0 0.5 0.1\n-1 0.5 0.1\n', '# GHz S RI\n-2 0.5 0.1\n-1 0.5 0.1\n',
  '# GHz S RI\n2.4 1e-200 1e-200\n', '# GHz S RI\n2.4 1e200 1e200\n', '# GHz S RI\n2.4 -1 0\n2.5 -1 -0\n2.6 0 -1\n', '# GHz S RI\n2.4 5e-324 0\n',
  '# Hz S RI\n1.7976931348623157e308 0.5 0.1\n', '# GHz S DB\n2.4 1e308 1e308\n', '# GHz S MA\n2.4 1e-320 33\n',
  '# GHz S RI\n2.4 ̀0.5 0.1\n', '# GHz S RI\n2.4 0,5 0.1\n', '# GHz S RI\n\n\n',
]) ts1(text);

const csv = [];
const csv1 = text => csv.push({ text });
for (let n = 0; n < 10; n++) {
  const delimiter = n % 2 ? ';' : ',';
  const head = [['"Freq [GHz]"', '"dB(S(1,1)) []"'], ['Freq [GHz]', '"dB(S(Excitation_Lumped_Feed,Excitation_Lumped_Feed)) []"'],
    ['frequency [GHz]', 'dB(S(1,1))'], ['FREQ  [ghz]', '"dB(S(1,1))[]"'], ['"dB(S(1,1)) []"', 'Freq [GHz]']][n % 5];
  const rows = Array.from({ length: 81 }, (_, i) => [2.4 + 0.00125 * i, uniform(-40, 0)]);
  const lines = rows.map(r => (n % 5 === 4 ? [r[1], r[0]] : r).map(v => (n % 3 ? `"${v}"` : String(v))).join(delimiter));
  csv1([head.join(delimiter), ...lines].join(n % 2 ? '\r\n' : '\n'));
}
for (let n = 0; n < 8; n++) {
  const rows = Array.from({ length: 41 + n }, (_, i) => [(2.3 + 0.005 * i).toPrecision(8), uniform(-60, 3).toExponential(n + 3)]);
  csv1([`"Freq [GHz]","dB(S(${n % 2 ? 'Excitation_Lumped_Feed,Excitation_Lumped_Feed' : '1,1'})) ${n % 3 ? '[]' : ''}"`, ...rows.map(r => r.join(', '))].join('\n'));
}
for (const text of [
  '', 'Freq [GHz],dB(S(1,1)) []', 'Freq [GHz],dB(S(1,1)) []\n2.4,-10', 'Freq [GHz];dB(S(1,1)) []\n2.4;-10\n2.5;-12',
  'Freq [GHz],"dB(S(1,1)) []"\n2.4,-10\n2.5,-12', 'Freq [GHz],"dB(S(1,1)) []",x\n2.4,-10,1', 'Freq [MHz],"dB(S(1,1)) []"\n2.4,-10',
  'Freq [GHz],"dB(S(2,2)) []"\n2.4,-10', 'Freq [GHz],"mag(S(1,1)) []"\n2.4,-10', '"Freq [GHz]","Freq [GHz]"\n2.4,-10',
  'Freq [GHz],"dB(S(1,1)) []"\n2.4,', 'Freq [GHz],"dB(S(1,1)) []"\n2.4', 'Freq [GHz],"dB(S(1,1)) []"\n2.4,-10,3', 'Freq [GHz],"dB(S(1,1)) []"\n2.4,"-10',
  'Freq [GHz],"dB(S(1,1)) []"\n2.4,NaN', 'Freq [GHz],"dB(S(1,1)) []"\n2.4,Infinity', 'Freq [GHz],"dB(S(1,1)) []"\n0x1,-10', 'Freq [GHz],"dB(S(1,1)) []"\n2.5,-10\n2.4,-11',
  'Freq [GHz],"dB(S(1,1)) []"\n2.4,-10\n2.4,-11', 'Freq [GHz],"dB(S(1,1)) []"\n "2.4" , " -10 " ', 'Freq [GHz],"dB(S(1,1)) []"\n2.4,"-1""0"',
  'Freq [GHz],"dB(S(1,1)) []"\n2.4,""', '"Freq [GHz]";"dB(S(1,1)) []";\n2.4;-10;', 'a;b,c,d\n1;2', 'Freq [GHz];dB(S(1,1)) []\n2,4;-10',
  'Freq [GHz]\t,dB(S(1,1)) []\n2.4,-10', 'Freq [GHz],dB(S(1,1)) []\n2.4,-10', 'Freq\u0085[GHz],dB(S(1,1)) []\n2.4,-10',
  '﻿Freq [GHz],dB(S(1,1)) []\n2.4,-10', 'Freq [GHz],dB(S(1,1)) [x]\n2.4,-10', 'Freq [GHz],"dB(S(1,1)) []"\n\n\n2.4,-10\n   \n2.5,-9\n',
  'Freq [GHz],"dB(S(1,1)) []"\n2.4,-10\n"unterminated', 'Freq [GHz],"dB(S(1,1)) []"\n+2.4,.5\n5.,-1e1', 'Freq [GHz],"dB(S(1,1)) []"\n2.4,1e400',
]) csv1(text);

const phase = [];
const special = [0, 180, -180, 360, -360, 179.999999, 540, 1e6 + 0.25, -1e6, 1e-300, 'NaN', 'Infinity', '-Infinity'];
for (const a of special) for (const b of special) phase.push({ a, b });
for (let n = 0; n < 200; n++) phase.push({ a: uniform(-720, 720), b: uniform(-720, 720) });
const toNumber = v => typeof v === 'string' ? Number(v) : v;

const gauss = [];
for (let count = 1; count <= 64; count++) gauss.push({ count });

/* ───────────── flexible antenna ───────────── */
const curvatureCases = [];
for (let i = -5; i <= 35; i++) curvatureCases.push({ state_index: i });
for (const i of [0.5, 14.999, 15.000001, 1e300, -1e300, 'NaN', 'Infinity']) curvatureCases.push({ state_index: i });

const sweepFrequencyCases = [];
for (const [startGHz, stopGHz, count] of [[2, 3, 11], [1, 4, 41], [1, 4, 2], [2.4, 2.5, 21], [1.000000001, 1.000000003, 3], [1, 1.000000001, 3],
  [1, 1 + 1e-12, 2], [0.999, 3, 11], [1, 4.001, 11], [3, 3, 5], [3, 2, 5], [2, 3, 1], [2, 3, 42], [2, 3, 2.5], [2, 3, 'NaN'], ['NaN', 3, 5],
  [2, 'Infinity', 5], [2.45, 2.55, 7], [1.1, 3.3, 23], [2.0000000005, 2.0000000015, 2], [2.00000000049, 2.0000000015, 3], [1.5, 2.5, 40]])
  sweepFrequencyCases.push({ startGHz, stopGHz, count });
for (let n = 0; n < 40; n++) {
  const a = uniform(1, 4), b = uniform(1, 4);
  sweepFrequencyCases.push({ startGHz: Math.min(a, b), stopGHz: Math.max(a, b), count: 2 + Math.floor(uniform(0, 40)) });
}

const sweepDbCases = [];
for (const s11 of [[0, 0], [1, 0], [0, 1], [0.5, -0.5], [1e-200, 0], [1e-320, 1e-320], [-0.999, 0.01], [3, 4]]) sweepDbCases.push({ s11 });
for (let n = 0; n < 60; n++) sweepDbCases.push({ s11: [uniform(-1, 1), uniform(-1, 1)] });

const summaryCases = [];
const sample = (point_index, frequency_hz, x, s11) => ({ point_index, frequency_hz, z_in_ohm: [uniform(5, 120), x], s11 });
summaryCases.push({ samples: [], frequencies: [] });
summaryCases.push({ samples: [], frequencies: [1e9, 2e9] });
summaryCases.push({ samples: [sample(0, 2e9, 0, [0.2, 0.1])], frequencies: [2e9, 3e9] });
summaryCases.push({ samples: [sample(0, 2e9, -5, [0.2, 0.1]), sample(1, 3e9, 15, [0.2, 0.1])], frequencies: [2e9, 3e9] });
summaryCases.push({ samples: [sample(0, 2e9, 5, [0.3, 0]), sample(2, 3e9, -15, [0.1, 0])], frequencies: [2e9, 2.5e9, 3e9] });
summaryCases.push({ samples: [sample(1, 2.5e9, 0, [0, 0]), sample(0, 2e9, -3, [0.5, 0]), sample(2, 3e9, 4, [0, 0])], frequencies: [2e9, 2.5e9, 3e9] });
summaryCases.push({ samples: [sample(0, 2e9, 1e-300, [0.5, 0]), sample(1, 3e9, -1e300, [0.5, 0])], frequencies: [2e9, 3e9] });
summaryCases.push({ samples: [sample(0, 2e9, 7, [0.5, 0]), sample(1, 3e9, 0, [0.4, 0]), sample(2, 4e9, -7, [0.6, 0])], frequencies: [2e9, 3e9, 4e9, 5e9] });
for (let n = 0; n < 40; n++) {
  const count = 2 + Math.floor(uniform(0, 40));
  const frequencies = Array.from({ length: count }, (_, i) => Math.round((1 + 3 * i / (count - 1)) * 1e9));
  const taken = Math.max(0, count - Math.floor(uniform(0, 4)));
  const samples = Array.from({ length: taken }, (_, i) => sample(i, frequencies[i], n % 7 === 0 && i % 5 === 0 ? 0 : uniform(-80, 80), [uniform(-1, 1), uniform(-1, 1)]));
  for (let i = samples.length - 1; i > 0; i--) { const j = Math.floor(uniform(0, i + 1)); [samples[i], samples[j]] = [samples[j], samples[i]]; }
  if (n % 9 === 0 && samples.length > 3) samples.splice(2, 1);
  summaryCases.push({ samples, frequencies });
}

const currentCases = [];
for (const components of [1, 3]) for (const instantaneous of [false, true]) for (const phaseDeg of [0, 30, 90, -45, 180, 1234.5]) {
  const count = 1 + Math.floor(uniform(0, 25));
  const mask = Array.from({ length: count }, () => (random() < 0.8 ? 1 : 0));
  const values = Array.from({ length: count * components * 2 }, () => uniform(-50, 50) * (random() < 0.1 ? 1e-9 : 1));
  currentCases.push({ values, mask, components, phase: phaseDeg, instantaneous });
}
currentCases.push({ values: [], mask: [], components: 3, phase: 0, instantaneous: false });
currentCases.push({ values: [3, 4, 0, 0, 0, 0], mask: [1], components: 3, phase: 0, instantaneous: false });
currentCases.push({ values: [3, 4, 0, 0, 0, 0], mask: [1], components: 3, phase: 90, instantaneous: true });
currentCases.push({ values: [1e200, 1e200], mask: [1], components: 1, phase: 0, instantaneous: false });
currentCases.push({ values: [2, -2, 5, 5], mask: [0, 1], components: 1, phase: 45, instantaneous: true });

const bentCases = [];
for (const u of [-0.032, -0.02, -0.0021, -0.002, -0.001, 0, 0.001, 0.002, 0.0020001, 0.015, 0.032])
  for (const offset of [-0.000125, 0, 0.000125]) for (const q of [-40, -13.3333, 0, 1e-12, 2.6666666666666665, 40])
    bentCases.push({ u, v: uniform(-0.006, 0.006), offset, q });
for (let n = 0; n < 60; n++) bentCases.push({ u: uniform(-0.032, 0.032), v: uniform(-0.006, 0.006), offset: random() < 0.5 ? -0.000125 : 0.000125, q: uniform(-40, 40) });

const table = {
  schema: 'metahz.web075c-original/1',
  sources: Object.keys(SOURCES).map(file => LIB + file),
  touchstone_s1p: touchstone.map(input => ({ input, ...run(() => ts.parseTouchstoneS1P(input.text)) })),
  native_s11_csv: csv.map(input => ({ input, ...run(() => ts.parseNativeS11Csv(input.text)) })),
  phase_delta: phase.map(input => ({ input, ...run(() => ts.normalizedPhaseDelta(toNumber(input.a), toNumber(input.b))) })),
  gauss_legendre_nodes: gauss.map(input => ({ input, ...run(() => ts.gaussLegendreNodes(input.count)) })),
  curvature: curvatureCases.map(input => ({ input, ...run(() => ts.curvature(toNumber(input.state_index))) })),
  sweep_frequencies: sweepFrequencyCases.map(input => ({ input, ...run(() => ts.sweepFrequencies(toNumber(input.startGHz), toNumber(input.stopGHz), toNumber(input.count))) })),
  sweep_db: sweepDbCases.map(input => ({ input, ...run(() => ts.sweepDb(input)) })),
  summarize_sweep: summaryCases.map(input => ({ input, ...run(() => ts.summarizeSweep(input.samples, input.frequencies)) })),
  current_magnitudes: currentCases.map(input => ({ input, ...run(() => ts.currentMagnitudes({ values: Float64Array.from(input.values), mask: Uint8Array.from(input.mask), components: input.components }, input.phase, input.instantaneous)) })),
  bent_point: bentCases.map(input => ({ input, ...run(() => ts.bentPoint(input.u, input.v, input.offset, input.q)) })),
};
const text = JSON.stringify(table);
if (check) {
  assert.deepEqual(JSON.parse(text), JSON.parse(await readFile(target, 'utf8')));
  console.log(`table matches the TypeScript originals: ${target}`);
} else {
  await writeFile(target, text);
  console.log(`wrote ${target}: ${Object.entries(table).filter(([, v]) => Array.isArray(v) && typeof v[0] === 'object').map(([k, v]) => `${k} ${v.length}`).join(', ')}`);
}
