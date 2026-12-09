// Package s3-discussion: pictures of makes (DESIGN-SOCIAL 3.4). Pure, no harness.

import assert from 'node:assert/strict';
import { test } from 'node:test';
import { ApiError } from '../src/http.ts';
import { checkMakeImage, decodeImageBase64, stripJpegMetadata, stripPngMetadata, stripWebpMetadata } from '../src/social/image.ts';

const enc = (s: string): Uint8Array => new TextEncoder().encode(s);

function cat(...parts: Uint8Array[]): Uint8Array {
  const out = new Uint8Array(parts.reduce((n, p) => n + p.length, 0));
  let at = 0;
  for (const p of parts) {
    out.set(p, at);
    at += p.length;
  }
  return out;
}

function be32(n: number): Uint8Array {
  return new Uint8Array([(n >>> 24) & 255, (n >>> 16) & 255, (n >>> 8) & 255, n & 255]);
}

function le32(n: number): Uint8Array {
  return new Uint8Array([n & 255, (n >>> 8) & 255, (n >>> 16) & 255, (n >>> 24) & 255]);
}

function has(bytes: Uint8Array, text: string): boolean {
  return Buffer.from(bytes).includes(Buffer.from(text, 'latin1'));
}

// ---------------------------------------------------------------- builders

function pngChunk(type: string, data: Uint8Array): Uint8Array {
  return cat(be32(data.length), enc(type), data, new Uint8Array(4));
}

function png(w: number, h: number, extra: Uint8Array[] = [], after: Uint8Array[] = []): Uint8Array {
  const ihdr = cat(be32(w), be32(h), new Uint8Array([8, 2, 0, 0, 0]));
  return cat(
    new Uint8Array([0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a]),
    pngChunk('IHDR', ihdr),
    ...extra,
    pngChunk('IDAT', new Uint8Array([1, 2, 3, 4, 5])),
    ...after,
    pngChunk('IEND', new Uint8Array(0)),
  );
}

function seg(marker: number, data: Uint8Array): Uint8Array {
  const n = data.length + 2;
  return cat(new Uint8Array([0xff, marker, n >> 8, n & 255]), data);
}

function jpeg(w: number, h: number, extra: Uint8Array[] = []): Uint8Array {
  const sof = new Uint8Array([8, h >> 8, h & 255, w >> 8, w & 255, 1, 1, 0x11, 0]);
  const sos = new Uint8Array([1, 1, 0, 0, 63, 0]);
  return cat(
    new Uint8Array([0xff, 0xd8]),
    seg(0xe0, cat(enc('JFIF\0'), new Uint8Array([1, 1, 0, 0, 1, 0, 1, 0, 0]))),
    ...extra,
    seg(0xc0, sof),
    seg(0xda, sos),
    new Uint8Array([0x12, 0xff, 0x00, 0x34, 0xff, 0xd0, 0x56]),
    new Uint8Array([0xff, 0xd9]),
  );
}

function riffChunk(type: string, data: Uint8Array): Uint8Array {
  return cat(enc(type), le32(data.length), data, data.length % 2 ? new Uint8Array(1) : new Uint8Array(0));
}

function webp(chunks: Uint8Array[]): Uint8Array {
  const body = cat(enc('WEBP'), ...chunks);
  return cat(enc('RIFF'), le32(body.length), body);
}

function vp8l(w: number, h: number): Uint8Array {
  const bits = ((w - 1) | ((h - 1) << 14)) >>> 0;
  return riffChunk('VP8L', cat(new Uint8Array([0x2f]), le32(bits), new Uint8Array([0, 0, 0])));
}

function vp8(w: number, h: number): Uint8Array {
  return riffChunk('VP8 ', new Uint8Array([0, 0, 0, 0x9d, 0x01, 0x2a, w & 255, w >> 8, h & 255, h >> 8, 0, 0]));
}

function vp8x(flags: number, w: number, h: number): Uint8Array {
  const cw = w - 1;
  const ch = h - 1;
  return riffChunk('VP8X', new Uint8Array([flags, 0, 0, 0, cw & 255, (cw >> 8) & 255, cw >> 16, ch & 255, (ch >> 8) & 255, ch >> 16]));
}

function refused(fn: () => unknown, status: number, message?: RegExp): void {
  assert.throws(fn, (error: unknown) => {
    assert.ok(error instanceof ApiError, String(error));
    assert.equal(error.status, status, error.message);
    if (message) assert.match(error.message, message);
    return true;
  });
}

// ---------------------------------------------------------------- tests

test('PNG, JPEG and WebP are recognised by their bytes, not by a declared type', () => {
  const p = checkMakeImage(png(64, 32));
  assert.deepEqual([p.type, p.width, p.height], ['png', 64, 32]);
  const j = checkMakeImage(jpeg(100, 50));
  assert.deepEqual([j.type, j.width, j.height], ['jpeg', 100, 50]);
  const lossless = checkMakeImage(webp([vp8l(300, 200)]));
  assert.deepEqual([lossless.type, lossless.width, lossless.height], ['webp', 300, 200]);
  const lossy = checkMakeImage(webp([vp8(40, 20)]));
  assert.deepEqual([lossy.type, lossy.width, lossy.height], ['webp', 40, 20]);
  const extended = checkMakeImage(webp([vp8x(0, 500, 400), vp8l(500, 400)]));
  assert.deepEqual([extended.type, extended.width, extended.height], ['webp', 500, 400]);
  // A GIF, an SVG and text are refused whatever they are called.
  refused(() => checkMakeImage(cat(enc('GIF89a'), new Uint8Array(40))), 400, /PNG, JPEG or WebP/);
  refused(() => checkMakeImage(enc('<svg xmlns="http://www.w3.org/2000/svg"></svg>')), 400, /PNG, JPEG or WebP/);
  refused(() => checkMakeImage(new Uint8Array(0)), 400);
  // Base64: absent is null, bad text is refused.
  assert.equal(decodeImageBase64(undefined), null);
  assert.equal(decodeImageBase64(null), null);
  assert.deepEqual([...(decodeImageBase64(Buffer.from(png(16, 16)).toString('base64')) ?? [])], [...png(16, 16)]);
  refused(() => decodeImageBase64('not base64!'), 400);
  refused(() => decodeImageBase64(42), 400);
});

test('animated PNG and animated WebP are refused', () => {
  refused(() => checkMakeImage(png(64, 64, [pngChunk('acTL', new Uint8Array(8))])), 400, /^Use a still picture\.$/);
  refused(() => checkMakeImage(webp([vp8x(0x02, 64, 64), riffChunk('ANIM', new Uint8Array(6)), riffChunk('ANMF', cat(new Uint8Array(16), vp8l(64, 64)))])), 400, /^Use a still picture\.$/);
  // An ANIM chunk without the flag is still an animation.
  refused(() => checkMakeImage(webp([vp8x(0, 64, 64), riffChunk('ANIM', new Uint8Array(6)), vp8l(64, 64)])), 400, /still/);
});

test('sizes over 2 MiB and sides outside 16 to 4096 are refused', () => {
  const big = png(64, 64, [pngChunk('zzZz', new Uint8Array(2 * 1024 * 1024))]);
  refused(() => checkMakeImage(big), 413, /^The picture is larger than 2 MiB\.$/);
  refused(() => decodeImageBase64(Buffer.from(new Uint8Array(2 * 1024 * 1024 + 3)).toString('base64')), 413);
  const side = /^The picture must be 16 to 4096 pixels on each side\.$/;
  refused(() => checkMakeImage(png(15, 64)), 400, side);
  refused(() => checkMakeImage(png(64, 4097)), 400, side);
  refused(() => checkMakeImage(jpeg(8, 100)), 400, side);
  refused(() => checkMakeImage(webp([vp8l(5000, 100)])), 400, side);
  refused(() => checkMakeImage(webp([vp8x(0, 4097, 100), vp8l(16, 16)])), 400, side);
  assert.equal(checkMakeImage(png(16, 4096)).height, 4096);
  assert.equal(checkMakeImage(webp([vp8l(4096, 16)])).width, 4096);
});

test('JPEG APP1 and COM segments are removed and ICC is kept', () => {
  const exif = seg(0xe1, cat(enc('Exif\0\0'), enc('GPSLatitude 51.5')));
  const xmp = seg(0xe1, enc('http://ns.adobe.com/xap/1.0/\0<x:xmpmeta>secret</x:xmpmeta>'));
  const icc = seg(0xe2, cat(enc('ICC_PROFILE\0'), new Uint8Array([1, 1, 9, 9])));
  const adobe = seg(0xee, enc('Adobe\0d'));
  const app13 = seg(0xed, enc('Photoshop 3.0\0IPTC author'));
  const comment = seg(0xfe, enc('taken at home'));
  const input = jpeg(64, 48, [exif, xmp, icc, adobe, app13, comment]);
  const out = stripJpegMetadata(input);
  assert.ok(!has(out, 'GPSLatitude') && !has(out, 'xmpmeta') && !has(out, 'IPTC') && !has(out, 'taken at home'));
  assert.ok(has(out, 'ICC_PROFILE') && has(out, 'Adobe') && has(out, 'JFIF'));
  assert.equal(out.length, input.length - exif.length - xmp.length - app13.length - comment.length);
  // The entropy-coded data, its stuffed zero and restart marker are copied unchanged.
  assert.ok(Buffer.from(out).includes(Buffer.from([0x12, 0xff, 0x00, 0x34, 0xff, 0xd0, 0x56, 0xff, 0xd9])));
  const checked = checkMakeImage(input);
  assert.deepEqual([...checked.bytes], [...out]);
  // A clean JPEG is unchanged.
  const clean = jpeg(64, 48);
  assert.deepEqual([...stripJpegMetadata(clean)], [...clean]);
});

test('PNG text and eXIf chunks are removed', () => {
  const dropped = [
    pngChunk('tEXt', enc('Author\0Someone')),
    pngChunk('zTXt', enc('Comment\0\0xx')),
    pngChunk('iTXt', enc('XML:com.adobe.xmp\0\0\0\0\0<x:xmpmeta/>')),
    pngChunk('eXIf', enc('MM\0*GPS')),
    pngChunk('tIME', new Uint8Array(7)),
  ];
  const kept = [pngChunk('iCCP', enc('icc\0\0abc')), pngChunk('pHYs', new Uint8Array(9))];
  const input = png(32, 32, [...kept, ...dropped], [pngChunk('tEXt', enc('late\0text'))]);
  const out = stripPngMetadata(input);
  for (const type of ['tEXt', 'zTXt', 'iTXt', 'eXIf', 'tIME']) assert.ok(!has(out, type), type);
  assert.ok(has(out, 'iCCP') && has(out, 'pHYs') && has(out, 'IDAT') && has(out, 'IEND'));
  assert.deepEqual([...out], [...png(32, 32, kept)]);
  assert.deepEqual([...checkMakeImage(input).bytes], [...out]);
});

test('WebP EXIF and XMP chunks are removed and the VP8X flags and RIFF size are rewritten', () => {
  const input = webp([
    vp8x(0x08 | 0x04 | 0x20, 64, 64),
    riffChunk('ICCP', enc('icc!')),
    vp8l(64, 64),
    riffChunk('EXIF', enc('MM\0*GPS position')),
    riffChunk('XMP ', enc('<x:xmpmeta>who</x:xmpmeta>')),
  ]);
  const out = stripWebpMetadata(input);
  assert.ok(!has(out, 'EXIF') && !has(out, 'XMP ') && !has(out, 'GPS position'));
  assert.ok(has(out, 'ICCP') && has(out, 'VP8L'));
  // Flags: EXIF (0x08) and XMP (0x04) cleared, ICC (0x20) kept.
  assert.equal(out[20], 0x20);
  // RIFF size = file length - 8.
  assert.equal(Buffer.from(out).readUInt32LE(4), out.length - 8);
  assert.deepEqual([...out], [...webp([vp8x(0x20, 64, 64), riffChunk('ICCP', enc('icc!')), vp8l(64, 64)])]);
  assert.deepEqual([...checkMakeImage(input).bytes], [...out]);
});

test('truncated or inconsistent headers are refused', () => {
  const p = png(32, 32);
  refused(() => checkMakeImage(p.subarray(0, p.length - 6)), 400);
  refused(() => checkMakeImage(p.subarray(0, 20)), 400);
  // IHDR not first.
  refused(() => checkMakeImage(cat(p.subarray(0, 8), pngChunk('IDAT', new Uint8Array(2)), p.subarray(8))), 400);
  // A chunk length past the end.
  const lying = new Uint8Array(p);
  lying.set(be32(9999), 33);
  refused(() => checkMakeImage(lying), 400);
  const j = jpeg(32, 32);
  refused(() => checkMakeImage(j.subarray(0, j.length - 2)), 400);
  refused(() => checkMakeImage(j.subarray(0, 10)), 400);
  // SOS before any SOF.
  refused(() => checkMakeImage(cat(new Uint8Array([0xff, 0xd8]), seg(0xda, new Uint8Array(6)), new Uint8Array([1, 0xff, 0xd9]))), 400);
  const w = webp([vp8l(32, 32)]);
  const badSize = new Uint8Array(w);
  badSize.set(le32(9999), 4);
  refused(() => checkMakeImage(badSize), 400);
  refused(() => checkMakeImage(w.subarray(0, w.length - 2)), 400);
  // A WebP whose first chunk is not an image header.
  refused(() => checkMakeImage(webp([riffChunk('EXIF', enc('x')), vp8l(32, 32)])), 400);
  // A lossy frame without its start code.
  refused(() => checkMakeImage(webp([riffChunk('VP8 ', new Uint8Array(12))])), 400);
});
