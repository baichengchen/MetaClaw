import assert from 'node:assert/strict';
import { test } from 'node:test';
import { ApiError } from '../src/http.ts';
import {
  ITEM_ID_PATTERN,
  KINDS,
  MAX_THUMBNAIL_BYTES,
  checkTree,
  isItemId,
  isTicket,
  newItemId,
  newTicket,
  parseCursor,
  parseListQuery,
  safeFilename,
  validateDisplayName,
  validateReportReason,
  validateUpload,
} from '../src/validate.ts';
import { PNG_BYTES, pngHeader, unitCellPayload, uploadBody } from './helpers/harness.ts';

function refusal(fn: () => unknown, code: string, pattern?: RegExp): void {
  assert.throws(fn, (error: unknown) => {
    assert.ok(error instanceof ApiError, String(error));
    assert.equal(error.code, code, error.message);
    if (pattern) assert.match(error.message, pattern);
    return true;
  });
}

const MAX = KINDS['unit-cell'].maxBytes;

test('a well-formed upload is admitted and normalised', () => {
  const out = validateUpload(uploadBody({ title: '  Square ring  ', thumbnail_png_base64: Buffer.from(PNG_BYTES).toString('base64') }));
  assert.equal(out.title, 'Square ring');
  assert.equal(out.kind, 'unit-cell');
  assert.equal(out.schema, 'metahz.unit-cell-project/1');
  assert.deepEqual(out.tags, ['ring', 'ka-band']);
  assert.equal(out.thumbnail.image?.bytes.length, PNG_BYTES.length);
  assert.equal(out.thumbnail.setAside, null);
  assert.equal(out.payloadBytes, Buffer.byteLength(out.payload));
});

test('title, description, tags and licence limits', () => {
  refusal(() => validateUpload(uploadBody({ title: 'ab' })), 'invalid', /3 to 80/);
  validateUpload(uploadBody({ title: 'abc' }));
  validateUpload(uploadBody({ title: 'x'.repeat(80) }));
  refusal(() => validateUpload(uploadBody({ title: 'x'.repeat(81) })), 'invalid', /3 to 80/);
  refusal(() => validateUpload(uploadBody({ title: 'abc\u0007' })), 'invalid', /control/);
  refusal(() => validateUpload(uploadBody({ title: 'abc\u202Eevil' })), 'invalid', /control/);
  refusal(() => validateUpload(uploadBody({ title: 42 })), 'invalid');
  validateUpload(uploadBody({ description: '' }));
  validateUpload(uploadBody({ description: 'line one\nline two\ttabbed' }));
  validateUpload(uploadBody({ description: 'x'.repeat(2000) }));
  refusal(() => validateUpload(uploadBody({ description: 'x'.repeat(2001) })), 'invalid', /0 to 2000/);
  validateUpload(uploadBody({ tags: [] }));
  validateUpload(uploadBody({ tags: ['a', 'b', 'c', 'd', 'e', 'f', 'g', 'h'] }));
  refusal(() => validateUpload(uploadBody({ tags: ['a', 'b', 'c', 'd', 'e', 'f', 'g', 'h', 'i'] })), 'invalid', /8 tags/);
  refusal(() => validateUpload(uploadBody({ tags: ['Upper'] })), 'invalid', /lower-case/);
  refusal(() => validateUpload(uploadBody({ tags: ['x'.repeat(25)] })), 'invalid', /1 to 24/);
  refusal(() => validateUpload(uploadBody({ tags: [''] })), 'invalid');
  refusal(() => validateUpload(uploadBody({ tags: ['a b'] })), 'invalid');
  refusal(() => validateUpload(uploadBody({ tags: ['dup', 'dup'] })), 'invalid', /twice/);
  refusal(() => validateUpload(uploadBody({ tags: 'ring' })), 'invalid');
  for (const license of ['CC-BY-4.0', 'CC-BY-SA-4.0', 'CC-BY-NC-4.0', 'CC0-1.0', 'MetaHz-Community']) {
    validateUpload(uploadBody({ license }));
  }
  refusal(() => validateUpload(uploadBody({ license: 'MIT' })), 'invalid', /licence/);
  refusal(() => validateUpload(uploadBody({ kind: 'antenna' })), 'invalid', /kind/);
  refusal(() => validateUpload(uploadBody({ kind: 'constructor' })), 'invalid', /kind/);
  refusal(() => validateUpload(uploadBody({ remix_of: 'bad id' })), 'invalid', /remix/);
  refusal(() => validateUpload([]), 'invalid');
  refusal(() => validateUpload(null), 'invalid');
});

test('summary: flat, at most 16 keys, string or finite number, at most 2 KiB', () => {
  const sixteen = Object.fromEntries(Array.from({ length: 16 }, (_, i) => [`k${i}`, i]));
  validateUpload(uploadBody({ summary: sixteen }));
  refusal(() => validateUpload(uploadBody({ summary: { ...sixteen, k16: 1 } })), 'invalid', /16/);
  refusal(() => validateUpload(uploadBody({ summary: { a: { nested: 1 } } })), 'invalid', /finite number/);
  refusal(() => validateUpload(uploadBody({ summary: { a: [1] } })), 'invalid');
  refusal(() => validateUpload(uploadBody({ summary: { a: true } })), 'invalid');
  refusal(() => validateUpload(uploadBody({ summary: { a: null } })), 'invalid');
  refusal(() => validateUpload(uploadBody({ summary: [] })), 'invalid');
  // Sixteen facts of 80 three-byte characters each pass the per-value rule but not the 2 KiB total.
  const long = Object.fromEntries(Array.from({ length: 16 }, (_, i) => [`fact${i}`, '中'.repeat(80)]));
  refusal(() => validateUpload(uploadBody({ summary: long })), 'invalid', /2048 bytes/);
  // A summary key __proto__ (an own key, as JSON.parse makes it) is refused by name.
  refusal(() => validateUpload(uploadBody({ summary: JSON.parse('{"__proto__":"x"}') })), 'invalid', /__proto__/);
  refusal(() => validateUpload(uploadBody({ summary: { constructor: 1 } })), 'invalid', /constructor/);
  // Control and bidi characters in values.
  refusal(() => validateUpload(uploadBody({ summary: { band: '28\u0007GHz' } })), 'invalid', /invalid characters/);
  refusal(() => validateUpload(uploadBody({ summary: { band: '\u202E28 GHz' } })), 'invalid', /invalid characters/);
});

test('summary (C4): bidi controls in names refused, names counted in characters, text values at most 80', () => {
  refusal(() => validateUpload(uploadBody({ summary: { ['\u202E' + 'k'.repeat(10)]: 'v' } })), 'invalid', /invalid characters/);
  refusal(() => validateUpload(uploadBody({ summary: { ['\u2066band']: 'v' } })), 'invalid', /invalid characters/);
  refusal(() => validateUpload(uploadBody({ summary: { ['a\u0001']: 'v' } })), 'invalid', /invalid characters/);
  refusal(() => validateUpload(uploadBody({ summary: { '': 'v' } })), 'invalid', /1 to 40/);
  // 40 astral characters are 80 UTF-16 units: admitted, because the limit is in characters.
  validateUpload(uploadBody({ summary: { ['\u{1F4E1}'.repeat(40)]: 'v' } }));
  refusal(() => validateUpload(uploadBody({ summary: { ['\u{1F4E1}'.repeat(41)]: 'v' } })), 'invalid', /1 to 40/);
  refusal(() => validateUpload(uploadBody({ summary: { ['k'.repeat(41)]: 'v' } })), 'invalid', /1 to 40/);
  const out = validateUpload(uploadBody({ summary: { band: 'W'.repeat(80), wide: '\u{1F4E1}'.repeat(80) } }));
  assert.equal(out.summary.band, 'W'.repeat(80));
  refusal(() => validateUpload(uploadBody({ summary: { band: 'W'.repeat(81) } })), 'invalid', /at most 80/);
  refusal(() => validateUpload(uploadBody({ summary: { band: 'W'.repeat(1900) } })), 'invalid', /at most 80/);
  // Numbers have no character limit.
  validateUpload(uploadBody({ summary: { big: 1.2345678901234567e300 } }));
  // A name or text of invisible characters would show as a blank fact.
  const zeroWidth = String.fromCodePoint(0x200b);
  refusal(() => validateUpload(uploadBody({ summary: { [zeroWidth + zeroWidth]: 'v' } })), 'invalid', /invalid characters/);
  refusal(() => validateUpload(uploadBody({ summary: { ['band' + zeroWidth]: 'v' } })), 'invalid', /invalid characters/);
  refusal(() => validateUpload(uploadBody({ summary: { band: 'X' + String.fromCodePoint(0x3164) } })), 'invalid', /invalid characters/);
  refusal(() => validateUpload(uploadBody({ summary: { ['  ']: 'v' } })), 'invalid', /invalid characters/);
});

test('description refuses control and bidi characters other than newline and tab', () => {
  refusal(() => validateUpload(uploadBody({ description: 'a\u0000b' })), 'invalid', /control/);
  refusal(() => validateUpload(uploadBody({ description: 'a\u001bb' })), 'invalid', /control/);
  refusal(() => validateUpload(uploadBody({ description: 'a\u202Eb' })), 'invalid', /control/);
  assert.equal(validateUpload(uploadBody({ description: 'one\r\ntwo' })).description, 'one\ntwo');
});

test('titles and display names of invisible characters are refused (L2)', () => {
  for (const name of ['\u200B\u200B', '\u2800\u2800\u2800', '\u3164\u3164', '\uFFA0\uFFA0', 'MetaHz\u200B Staff', 'A\uFEFFda', 'Ada\u2028Lovelace', 'Ada\u00ADx']) {
    refusal(() => validateDisplayName(name), 'invalid', /invisible/);
  }
  refusal(() => validateUpload(uploadBody({ title: '\u200B\u200B\u200B' })), 'invalid', /invisible/);
  refusal(() => validateUpload(uploadBody({ title: 'a\u115Fb\u1160c' })), 'invalid', /invisible/);
  // Too few visible characters, although long enough.
  refusal(() => validateUpload(uploadBody({ title: 'a  b' })), 'invalid', /visible/);
  refusal(() => validateDisplayName('\u0301\u0301'), 'invalid', /visible/);
  // Joiners stay allowed inside real text: an emoji family sequence and a Persian word.
  assert.equal(validateDisplayName('Ada \u{1F468}\u200D\u{1F469}\u200D\u{1F467}'), 'Ada \u{1F468}\u200D\u{1F469}\u200D\u{1F467}');
  assert.equal(validateDisplayName('می\u200Cخواهم'), 'می\u200Cخواهم');
  assert.equal(validateDisplayName('张三'), '张三');
  // Vowel signs are combining marks and count as visible: a Hindi title of 5 code points
  // (2 base letters) and a Thai name of 2 code points (1 base letter) are accepted.
  const hindi = String.fromCodePoint(0x939, 0x93f, 0x902, 0x926, 0x940);
  const thai = String.fromCodePoint(0xe14, 0xe35);
  assert.equal(validateUpload(uploadBody({ title: hindi })).title, hindi);
  assert.equal(validateDisplayName(thai), thai);
});

test('payload: size limit at 256 KiB, UTF-8, JSON, schema', () => {
  const base = unitCellPayload();
  const fill = MAX - Buffer.byteLength(base) - ',"pad":""'.length;
  const exact = unitCellPayload({ pad: 'x'.repeat(fill) });
  assert.equal(Buffer.byteLength(exact), MAX);
  validateUpload(uploadBody({ payload: exact }));
  refusal(() => validateUpload(uploadBody({ payload: unitCellPayload({ pad: 'x'.repeat(fill + 1) }) })), 'too_large');
  // Multi-byte characters count in bytes, not UTF-16 units.
  refusal(() => validateUpload(uploadBody({ payload: unitCellPayload({ pad: '\u00e9'.repeat(fill / 2 + 1) }) })), 'too_large');
  // A raw lone surrogate cannot be encoded as UTF-8 (JSON.stringify would have escaped it).
  const lone = String.fromCharCode(0xd800);
  refusal(() => validateUpload(uploadBody({ payload: `{"schema":"metahz.unit-cell-project/1","x":"${lone}"}` })), 'invalid', /UTF-8/);
  refusal(() => validateUpload(uploadBody({ payload: '{"schema":' })), 'invalid', /not valid JSON/);
  refusal(() => validateUpload(uploadBody({ payload: JSON.stringify({ schema: 'metahz.other/1' }) })), 'invalid', /schema/);
  refusal(() => validateUpload(uploadBody({ payload: JSON.stringify([{ schema: 'metahz.unit-cell-project/1' }]) })), 'invalid', /schema/);
  refusal(() => validateUpload(uploadBody({ payload: { schema: 'metahz.unit-cell-project/1' } })), 'invalid', /JSON text/);
});

test('payload: depth at most 32 and at most 200,000 nodes', () => {
  // Root object is depth 1; 31 nested arrays make depth 32 with the innermost number at 33.
  const nest = (n: number) => '['.repeat(n) + ']'.repeat(n);
  validateUpload(uploadBody({ payload: `{"schema":"metahz.unit-cell-project/1","d":${nest(31)}}` }));
  refusal(() => validateUpload(uploadBody({ payload: `{"schema":"metahz.unit-cell-project/1","d":${nest(32)}}` })), 'invalid', /deeper/);
  // A deeply nested but small text is refused without exhausting the stack.
  refusal(() => validateUpload(uploadBody({ payload: `{"schema":"metahz.unit-cell-project/1","d":${nest(5000)}}` })), 'invalid');
  // Nodes: root + schema + array + n zeros.
  const zeros = (n: number) => `{"schema":"metahz.unit-cell-project/1","z":[${new Array(n).fill(0).join(',')}]}`;
  checkTree(JSON.parse(zeros(200_000 - 3)));
  refusal(() => checkTree(JSON.parse(zeros(200_000 - 2))), 'invalid', /200000/);
});

test('payload: forbidden keys anywhere', () => {
  for (const key of ['__proto__', 'constructor', 'prototype']) {
    const nested = `{"schema":"metahz.unit-cell-project/1","a":[{"b":{"${key}":{"polluted":true}}}]}`;
    refusal(() => validateUpload(uploadBody({ payload: nested })), 'invalid', new RegExp(key));
    refusal(() => validateUpload(uploadBody({ payload: `{"schema":"metahz.unit-cell-project/1","${key}":1}` })), 'invalid');
  }
  refusal(() => validateUpload(JSON.parse('{"__proto__":{"x":1},"kind":"unit-cell"}')), 'invalid', /__proto__/);
  assert.equal(({} as Record<string, unknown>).polluted, undefined);
});

/** A thumbnail problem sets the picture aside with one sentence; the upload itself is admitted (migration 0007). */
function setAside(value: unknown, sentence: RegExp): void {
  const out = validateUpload(uploadBody({ thumbnail_png_base64: value }));
  assert.equal(out.thumbnail.image, null);
  assert.match(out.thumbnail.setAside ?? '', sentence);
}

test('thumbnail: base64 PNG at most 256 KiB; a problem sets it aside and never refuses the upload', () => {
  const png = (n: number) => {
    const bytes = new Uint8Array(n);
    bytes.set(PNG_BYTES);
    return Buffer.from(bytes).toString('base64');
  };
  setAside(png(MAX_THUMBNAIL_BYTES), /damaged/); // bytes after IEND
  setAside(png(MAX_THUMBNAIL_BYTES + 1), /larger than 256 KiB/);
  setAside('A'.repeat(400_000), /larger than 256 KiB/);
  setAside(Buffer.from('GIF89a..').toString('base64'), /PNG or WebP/);
  setAside('not base64!', /damaged/);
  setAside('abc', /damaged/);
  setAside('', /damaged/);
  setAside(12, /damaged/);
});

test('thumbnail: a complete PNG of 16 to 1024 pixels on each side (L1)', () => {
  const b64 = (bytes: Uint8Array) => Buffer.from(bytes).toString('base64');
  assert.equal(validateUpload(uploadBody({ thumbnail_png_base64: b64(pngHeader(1024, 1024)) })).thumbnail.image?.bytes.length, pngHeader(1024, 1024).length);
  assert.ok(validateUpload(uploadBody({ thumbnail_png_base64: b64(pngHeader(16, 16)) })).thumbnail.image);
  for (const [w, h] of [[1025, 20], [20, 1025], [60000, 60000], [0xffffffff, 20], [1, 1], [15, 20]]) {
    setAside(b64(pngHeader(w, h)), /16 to 1024 pixels/);
  }
  for (const [w, h] of [[0, 10], [10, 0]]) setAside(b64(pngHeader(w, h)), /damaged/);
  // The signature alone, a truncated IHDR, another first chunk, or a wrong IHDR length.
  setAside(b64(PNG_BYTES.subarray(0, 8)), /damaged/);
  setAside(b64(PNG_BYTES.subarray(0, 32)), /damaged/);
  const other = pngHeader(20, 20);
  other.set([0x74, 0x45, 0x58, 0x74], 12); // tEXt
  setAside(b64(other), /damaged/);
  const badLength = pngHeader(20, 20);
  badLength[11] = 14;
  setAside(b64(badLength), /damaged/);
});

test('display name and report reason', () => {
  assert.equal(validateDisplayName('  Ada  '), 'Ada');
  refusal(() => validateDisplayName('A'), 'invalid', /2 to 40/);
  validateDisplayName('x'.repeat(40));
  refusal(() => validateDisplayName('x'.repeat(41)), 'invalid');
  validateDisplayName('\u{1F600}'.repeat(40));
  refusal(() => validateDisplayName('Ada\nLovelace'), 'invalid', /control/);
  refusal(() => validateDisplayName(undefined), 'invalid');
  assert.equal(validateReportReason(' spam\nlink '), 'spam\nlink');
  refusal(() => validateReportReason(''), 'invalid');
  refusal(() => validateReportReason('x'.repeat(501)), 'invalid');
});

test('identifiers follow section 9', () => {
  for (let i = 0; i < 200; i += 1) {
    const id = newItemId();
    assert.match(id, ITEM_ID_PATTERN);
    assert.ok(isItemId(id));
    assert.match(newTicket(), /^[0-9a-f]{32}$/);
  }
  assert.ok(!isItemId('ABCDEFGHJK'));
  assert.ok(!isItemId('abcdefghil'));
  assert.ok(!isItemId('abcdefghj'));
  assert.ok(!isTicket('A'.repeat(32)));
  assert.ok(isTicket('0'.repeat(32)));
  // Every random byte is used, in order (a fill of 0..n-1 gives one exact output).
  const counting = (bytes: Uint8Array<ArrayBuffer>) => {
    for (let i = 0; i < bytes.length; i += 1) bytes[i] = i;
    return bytes;
  };
  assert.equal(newTicket(counting), '000102030405060708090a0b0c0d0e0f');
  assert.equal(newItemId(counting), '0123456789');
  const high = (bytes: Uint8Array<ArrayBuffer>) => {
    for (let i = 0; i < bytes.length; i += 1) bytes[i] = 22 + i;
    return bytes;
  };
  assert.equal(newItemId(high), 'pqrstvwxyz');
});

test('list query parsing and cursor tampering', () => {
  const q = (s: string) => parseListQuery(new URLSearchParams(s));
  assert.deepEqual(q(''), {
    kind: null, kinds: [], tag: null, license: null, owner: null, official: false, featured: false, sinceDays: null,
    q: null, sort: 'new', limit: 24, cursor: null,
  });
  assert.equal(q('limit=48').limit, 48);
  assert.equal(q('limit=1').limit, 1);
  for (const bad of ['limit=0', 'limit=49', 'limit=-1', 'limit=1e1', 'limit=2.5', 'limit=abc', 'limit=0x10', 'limit=100']) {
    refusal(() => q(bad), 'invalid');
  }
  refusal(() => q('sort=old'), 'invalid');
  refusal(() => q('kind=antenna'), 'invalid');
  refusal(() => q(`q=${'x'.repeat(101)}`), 'invalid');
  assert.equal(q(`q=${'x'.repeat(100)}`).q, 'x'.repeat(100));
  assert.equal(q('q=%20%20').q, null);
  assert.deepEqual(parseCursor('n.1764669600000.s000000001', 'new'), { sort: 'new', createdAt: 1764669600000, id: 's000000001' });
  for (const bad of ['n.1.s000000001\' OR 1=1', 'n.-1.s000000001', 'p.1.2.s000000001', 'n.1.S000000001', 'n.1e3.s000000001', 'x']) {
    refusal(() => parseCursor(bad, 'new'), 'invalid');
  }
  refusal(() => parseCursor('n.1.s000000001', 'popular'), 'invalid');
});

test('download file names cannot carry header or path characters', () => {
  assert.equal(safeFilename('Square ring\r\nSet-Cookie: x="y"; ../..', 'abcdefghjk', 'json'), 'square-ring-set-cookie-x-y-abcdefghjk.json');
  assert.equal(safeFilename('***', 'abcdefghjk', 'json'), 'mcitem-abcdefghjk.json');
  assert.match(safeFilename('x'.repeat(200), 'abcdefghjk', 'json'), /^x{60}-abcdefghjk\.json$/);
});
