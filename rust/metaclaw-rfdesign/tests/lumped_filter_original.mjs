// WEB-075 reference table for the Rust port of the lumped-element filter synthesis
// (`src/lumped_filter.rs`): evaluates the TypeScript original
// `demos/metaRayBan_antenna/site/lib/rfic-ads/tools/filters.ts` on a fixed input table.
//   node rust/metaclaw-rfdesign/tests/lumped_filter_original.mjs <out.json>          write the table
//   node rust/metaclaw-rfdesign/tests/lumped_filter_original.mjs --check <table.json> compare with the original
// Run from the repository root. Non-finite numbers are written as the strings "NaN", "Infinity", "-Infinity".
import assert from 'node:assert/strict';
import { readFile, writeFile, mkdtemp, rm } from 'node:fs/promises';
import { createRequire } from 'node:module';
import { tmpdir } from 'node:os';
import path from 'node:path';
import { pathToFileURL } from 'node:url';

const require = createRequire(new URL('../../../package.json', import.meta.url));
const esbuild = require('esbuild');
const SOURCE = 'demos/metaRayBan_antenna/site/lib/rfic-ads/tools/filters.ts';
const check = process.argv[2] === '--check';
const target = path.resolve(process.argv[check ? 3 : 2] ?? '');
if (!process.argv[check ? 3 : 2]) throw Error('usage: lumped_filter_original.mjs [--check] <table.json>');

const scratch = await mkdtemp(path.join(tmpdir(), 'lumped-filter-original-'));
let original;
try {
  const code = esbuild.transformSync(await readFile(SOURCE, 'utf8'), { loader: 'ts', format: 'esm', sourcefile: SOURCE }).code;
  const module = path.join(scratch, 'filters.mjs');
  await writeFile(module, code);
  original = await import(pathToFileURL(module).href);
} finally {
  await rm(scratch, { recursive: true, force: true });
}

const enc = x => typeof x === 'number' && !Number.isFinite(x) ? String(x) : x;
const encode = value => Array.isArray(value) ? value.map(encode)
  : value && typeof value === 'object' ? Object.fromEntries(Object.entries(value).map(([k, v]) => [k, encode(v)])) : enc(value);
const run = fn => { try { return { value: encode(fn()) }; } catch (error) { return { error: String(error.message) }; } };

const prototype = [];
for (const kind of ['butterworth', 'chebyshev']) for (let n = 1; n <= 9; n++) for (const ripple of kind === 'butterworth' ? [0.5] : [0.01, 0.1, 0.5, 1, 3])
  prototype.push({ kind, n, ripple });
for (const [kind, n, ripple] of [['butterworth', 0, 0.5], ['butterworth', 10, 0.5], ['butterworth', 2.5, 0.5], ['butterworth', NaN, 0.5],
  ['chebyshev', 3, 0.005], ['chebyshev', 3, 3.5], ['chebyshev', 3, NaN], ['chebyshev', 3, Infinity], ['elliptic', 3, 0.5]])
  prototype.push({ kind, n, ripple });

const responses = [{ response: 'butterworth' }, { response: 'chebyshev', rippleDb: 0.5 }, { response: 'chebyshev', rippleDb: 3 }, { response: 'chebyshev' }];
const ladder = [];
for (const r of responses) for (const type of ['lowpass', 'highpass', 'bandpass', 'bandstop']) for (const firstElement of ['shunt', 'series'])
  for (const order of [1, 2, 5, 9]) for (const Z0 of [50, 75])
    ladder.push({ ...r, order, type, f1: 1e9, f2: 1.5e9, Z0, firstElement });
ladder.push({ response: 'butterworth', order: 3, type: 'lowpass', f1: 2.4e9, Z0: 50, firstElement: 'shunt' });
for (const bad of [{ f1: 0 }, { f1: NaN }, { Z0: -50 }, { Z0: Infinity }, { type: 'allpass' }, { firstElement: 'both' }, { order: 0 }, { order: 3.5 },
  { type: 'bandpass', f2: undefined }, { type: 'bandstop', f2: 1e9 }, { type: 'bandpass', f2: 5e8 }, { type: 'bandpass', f2: NaN }, { response: 'elliptic' },
  { response: 'chebyshev', rippleDb: 4 }])
  ladder.push({ response: 'butterworth', order: 3, type: 'lowpass', f1: 1e9, f2: 1.5e9, Z0: 50, firstElement: 'shunt', ...bad });

// One response case is a spec and a frequency list; `values` (or `error`) holds idealResponseDb at each frequency.
const response = [];
const frequencies = [0, 1e8, 5e8, 9e8, 1e9, 1.1e9, 1.5e9, 2e9, 3e9, 3.9e9, 4e9, 4.5e9, 8e9, 5e10];
for (const r of responses) for (const type of ['lowpass', 'highpass', 'bandpass', 'bandstop']) for (const order of [1, 3, 6, 9])
  response.push({ spec: { ...r, order, type, f1: 1e9, f2: 4e9, Z0: 50, firstElement: 'shunt' }, frequencies });
for (const f of [-1, NaN, Infinity]) response.push({ spec: { response: 'butterworth', order: 3, type: 'lowpass', f1: 1e9, Z0: 50, firstElement: 'shunt' }, frequencies: [f] });
response.push({ spec: { response: 'butterworth', order: 3, type: 'bandpass', f1: 1e9, Z0: 50, firstElement: 'shunt' }, frequencies: [1e9] });

const table = {
  schema: 'metahz.lumped-filter-original/1',
  source: SOURCE,
  prototype: prototype.map(c => ({ input: encode(c), ...run(() => original.prototype(c.kind, c.n, c.ripple)) })),
  ladder: ladder.map(spec => ({ input: encode(spec), ...run(() => original.ladder(spec)) })),
  response: response.map(c => ({ input: encode(c), ...run(() => c.frequencies.map(f => original.idealResponseDb(c.spec, f))) })),
};
const text = JSON.stringify(table) + '\n';
if (check) {
  assert.deepEqual(JSON.parse(await readFile(target, 'utf8')), JSON.parse(text));
  console.log(`The TypeScript original reproduces ${target}.`);
} else {
  await writeFile(target, text);
  console.log(`Wrote ${table.prototype.length + table.ladder.length + table.response.length} cases to ${target}.`);
}
