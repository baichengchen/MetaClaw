import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { test } from 'node:test';
import { loads, dumps, loadAll, dumpAll, YamlError, DEFAULT_LIMITS } from '../utils/yaml-codec.mjs';

export const DATA = {
  '': 'empty key', unicode: '铜 π 😀 𠜎', windows: 'D:\\MetaClaw\\Learning\\new',
  url: 'https://metahz.ai/antenna?x=1#results', apostrophe: "don't repair", "John's key": 'safe',
  escaped: '"quotes": # comment\nnext\tline\r\n', numbers: [0, -0, 42, -12, 0.125, 1e-17, 1e30, 9007199254740993n],
  literals: ['', 'true', 'FALSE', 'null', '~', '0123', '+01', '1.2', '1e3', '2026-09-20', 'yes', 'OFF', 'N'],
  booleans: [true, false, null], empty: [{}, []],
  blocks: ['one\ntwo', 'one\ntwo\n', 'one\ntwo\n\n', '\n', '\n\n', '  leading\n  indented\n', '  \n   \n', '\nstart\nend'],
  nested: [[{ material: { name: 'copper', enabled: true }, values: [1, 2], notes: 'line1\nline2' }], [[], {}]],
};

test('readable writer round-trips representative data at every supported indentation', () => {
  for (let indent = 1; indent <= 8; indent++) {
    const text = dumps(DATA, { indent });
    assert.match(text, /^'': empty key\n/);
    assert.match(text, /blocks:\n/);
    assert.deepEqual(loads(text), DATA, `indent ${indent}`);
  }
});

test('single-document scalars, comments and numeric resolution are explicit', () => {
  assert.equal(loads(''), null);
  assert.equal(loads('# empty\n'), null);
  assert.equal(loads('---\n...\n'), null);
  assert.deepEqual(loads('---\na: true # comment\nb: https://x/#y\nc: a,b\n...\n'), { a: true, b: 'https://x/#y', c: 'a,b' });
  for (const text of ['true', 'True', 'TRUE']) assert.equal(loads(text), true);
  for (const text of ['false', 'False', 'FALSE']) assert.equal(loads(text), false);
  for (const text of ['null', 'Null', 'NULL', '~']) assert.equal(loads(text), null);
  for (const text of ['tRuE', 'nUlL', 'yes', 'on', 'off', '0123', '+01', '2026-09-20', '0xFF']) assert.equal(loads(text), text);
  assert.equal(loads('9007199254740993'), 9007199254740993n);
  assert.equal(loads('-9007199254740993'), -9007199254740993n);
  assert.ok(Object.is(loads('-0'), -0));
  assert.ok(Object.is(loads(dumps(-0)), -0));
  for (const value of [-1.2e10, 1e30, 1e-300, Number.MAX_VALUE, Number.MIN_VALUE]) assert.equal(loads(dumps(value)), value);
});

test('own flow reader accepts legacy JSON syntax and YAML flow syntax without a JSON codec', () => {
  const parse = JSON.parse, stringify = JSON.stringify;
  try {
    JSON.parse = JSON.stringify = () => { throw new Error('JSON delegation is forbidden'); };
    assert.deepEqual(loads('{"name":"铜\\ud83d\\ude00","empty":"","list":[1,true,null],"escaped":"C:\\\\new"}'), { name: '铜😀', empty: '', list: [1, true, null], escaped: 'C:\\new' });
    assert.deepEqual(loads("a: {label: 'Bob''s', list: [1, # comment\n 2,],}\n"), { a: { label: "Bob's", list: [1, 2] } });
    assert.equal(loads(dumps('first\nsecond')), 'first\nsecond');
  } finally { JSON.parse = parse; JSON.stringify = stringify; }
});

test('streams preserve empty documents, trailing newlines and indented separators', () => {
  const values = [null, DATA, 'line\n\n', { notes: '---\n...\n' }, [], null];
  assert.deepEqual(loadAll(dumpAll(values)), values);
  assert.deepEqual(loadAll('---\n---\n'), [null, null]);
  assert.deepEqual(loadAll('# none\n'), []);
  assert.deepEqual(loadAll('---\na: |2+\n  first\n\n---\nb: 2\n'), [{ a: 'first\n\n' }, { b: 2 }]);
  assert.throws(() => loads('---\na: 1\n---\na: 2\n'), YamlError);
  assert.throws(() => loads('---\n---\n'), YamlError);
});

test('literal/folded block strings retain physical whitespace and chomp semantics', () => {
  const text = 'literal: |2-\n  first\n  second\nfolded: >2-\n  first\n  second\n\n  next\nspace: |2+\n    \nblank: |2\n  \n';
  assert.deepEqual(loads(text), { literal: 'first\nsecond', folded: 'first second\nnext', space: '  \n', blank: '' });
  for (const value of DATA.blocks) assert.equal(loads(dumps(value)), value);
  for (const value of ['\0', '\x1b', '\x7f', '\x85', '\u2028', '\u2029', 'a\nb\r\tc']) assert.equal(loads(dumps(value)), value);
});

test('Unicode bytes, paired escapes, empty keys and inert prototype keys are safe data', () => {
  assert.deepEqual(loads(new TextEncoder().encode('\ufeff汉字: "\\U0001F600"\r\n')), { 汉字: '😀' });
  const value = loads('__proto__: data\nconstructor: safe\n"": empty\n');
  assert.equal(Object.getPrototypeOf(value), Object.prototype);
  assert.equal(Object.getOwnPropertyDescriptor(value, '__proto__').value, 'data');
  assert.deepEqual(loads(dumps(value)), value);
  for (const text of ['"\\ud800"', '"\\udc00"', '"\\U00110000"', '"\\q"', '\ud800']) assert.throws(() => loads(text), YamlError);
  assert.throws(() => loads(new Uint8Array([0xc3, 0x28])), YamlError);
  assert.throws(() => dumps('\ud800'), YamlError);
});

test('unsafe and ambiguous inputs reject rather than repairing or silently dropping data', () => {
  const cases = [
    'a: 1\na: 2\n', '{a: 1, a: 2}', '1: x', '{true: x}',
    'x: &a hi\ny: *a', '!!python/object:foo {}', '%YAML 1.2\n---\na: 1',
    '<<: {a: 1}', "'<<': {a: 1}", '{"<<": {a: 1}}',
    'x: .inf', 'x: .NaN', 'x: 1e9999', 'a: [1, 2', 'a: {x:}',
    'a:\n\tb: 1', 'a: 1\n b: 2', 'a: foo: bar', 'a: "x" trailing',
    '"multi\nline"', 'a: \u0000', 'a: 1\n...\na: 2',
  ];
  for (const text of cases) assert.throws(() => loads(text), YamlError, text);
});

test('writer rejects unsupported values without invoking getters or custom conversion', () => {
  const cycle = {}; cycle.self = cycle;
  const getter = Object.defineProperty({}, 'secret', { enumerable: true, get() { throw new Error('must never execute'); } });
  const decorated = [1]; decorated.extra = 2;
  const sparse = Array(2);
  for (const value of [undefined, Infinity, NaN, new Date(), new Map(), new Set(), () => 1, Symbol(), cycle, getter, sparse, decorated, { x: undefined }, { [Symbol()]: 1 }, { '<<': {} }]) {
    assert.throws(() => dumps(value), YamlError);
  }
});

test('wide bounded collections and multiline values do not exhaust the argument stack', () => {
  const values = Array.from({ length: 160000 }, (_, index) => index);
  const message = 'retained numerical evidence\n'.repeat(140000);
  for (const value of [{ values }, [values], { message }, [message]]) {
    const encoded = dumps(value);
    assert.deepEqual(loads(encoded), value);
  }
  assert.throws(() => dumps({ values }, { maxNodes: 1000 }), /item limit/);
  assert.throws(() => dumps({ values }, { maxBytes: 1024 }), /byte limit/);
});

test('limits cover input/output bytes, recursive collections and entire streams', () => {
  assert.deepEqual(DEFAULT_LIMITS, { maxBytes: 16777216, maxDepth: 64, maxNodes: 1000000 });
  assert.throws(() => loads('铜', { maxBytes: 2 }), /byte limit/);
  assert.throws(() => dumps('铜', { maxBytes: 3 }), /byte limit/);
  assert.throws(() => loads('[[[1]]]', { maxDepth: 2 }), /nesting/);
  assert.throws(() => dumps([[[1]]], { maxDepth: 2 }), /nesting/);
  assert.equal(loads('1', { maxNodes: 1 }), 1);
  assert.throws(() => loadAll('---\n1\n---\n2\n', { maxNodes: 1 }), /item limit/);
  assert.throws(() => loadAll('---\n---\n', { maxNodes: 1 }), /item limit/);
  assert.throws(() => dumpAll([1, 2], { maxNodes: 1 }), /item limit/);
  assert.throws(() => dumpAll(['abc', 'abc'], { maxBytes: 12 }), /byte limit/);
  for (const options of [{ maxDepth: -1 }, { maxBytes: 0 }, { maxNodes: Infinity }, { indent: 9 }]) assert.throws(() => dumps({}, options), YamlError);
});

test('writer conservatively quotes legacy-resolved strings and sorts by Unicode code point', () => {
  for (const text of ['yes', 'NO', 'y', 'Off', '0123', '+12foo', '.1', '2026-09-20']) assert.match(dumps(text), /^'/);
  const keys = { '😀': 1, '\ue000': 2, a: 3 };
  assert.equal(dumps(keys, { sortKeys: true }), 'a: 3\n\ue000: 2\n😀: 1\n');
});

test('core source has no JSON delegation or host-specific module imports', () => {
  const source = readFileSync(new URL('../utils/yaml-codec.mjs', import.meta.url), 'utf8');
  assert.doesNotMatch(source, /JSON\s*\.\s*(?:parse|stringify)|from\s+['"](?:node:|fs|path)/);
});
