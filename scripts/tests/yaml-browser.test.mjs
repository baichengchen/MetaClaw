import test from 'node:test';
import assert from 'node:assert/strict';
import vm from 'node:vm';
import { browserSource } from '../generate-yaml-browser.mjs';
import { readFileSync } from 'node:fs';
import { loads } from '../../src/utils/yaml-codec.mjs';
function classic(name, dependency) {
  const source = readFileSync(new URL('../../python/simulation/static/' + name, import.meta.url), 'utf8');
  const target = { exports: {} };
  vm.runInThisContext('(function(module, require) {\n' + source + '\n})', { filename: name })(target, () => dependency);
  return target.exports;
}
const browser = classic('yaml-data.js');

test('runtime classic script is the exact shared-codec projection', () => {
  assert.equal(readFileSync(new URL('../../python/simulation/static/yaml-data.js', import.meta.url), 'utf8'), browserSource());
  const value = { units: 'mm', absent: undefined, inputs: [0, 3.25, '001'], note: 'a\nb\n' };
  const text = browser.serialize(value, null, 2);
  assert.match(text, /^units: mm\n/);
  assert.deepEqual(loads(text), { units: 'mm', inputs: [0, 3.25, '001'], note: 'a\nb\n' });
  assert.equal(browser.parse(null), null);
  assert.throws(() => browser.serialize([undefined]), /Undefined/);
  assert.throws(() => browser.serialize({ get value() { throw new Error('must not run'); } }), /Accessors/);
  assert.throws(() => browser.parse('value: 1\nvalue: 2'), /Duplicate/);
});

test('modeler draft saves YAML and reads legacy originals without storage mutation', () => {
  const draft = classic('modeler-draft.js', browser);
  const values = new Map();
  const storage = { getItem: key => values.get(key) ?? null, setItem: (key, value) => values.set(key, value) };
  const geometry = [];
  draft.save(storage, geometry);
  const saved = values.get(draft.STORAGE_KEY);
  assert.match(saved, /^version: 1\n/);
  assert.deepEqual(draft.load(storage), geometry);
  const original = '{"version":1,"geometry_ir":[]}';
  storage.setItem(draft.STORAGE_KEY, original);
  assert.deepEqual(draft.load(storage), geometry);
  assert.equal(storage.getItem(draft.STORAGE_KEY), original);
});
