// DESIGN-THUMBS 1.4 and 5: the structural checks of a client PNG or WebP and the upload field reader.
import assert from 'node:assert/strict';
import { test } from 'node:test';
import { readClientThumbnail } from '../src/thumbs/client-image.ts';
import { RASTER_SENTENCES, inspectRaster } from '../src/thumbs/raster-check.ts';
import {
  IDAT, base64, concat, pngChunk, pngFile, riffChunk, text, vp8Data, vp8lData, vp8xData, webpFile, webpVp8, webpVp8l, webpVp8xAlpha,
} from './helpers/thumb-fixtures.ts';

function accepted(result: ReturnType<typeof inspectRaster>) {
  assert.ok(!('refused' in result), 'refused' in result ? result.refused : '');
  return result as Exclude<typeof result, { refused: string }>;
}

function refusedWith(result: ReturnType<typeof inspectRaster>, sentence: string) {
  assert.ok('refused' in result, 'expected a refusal');
  assert.equal(result.refused, sentence);
}

test('valid PNGs (palette, RGBA, interlaced) and WebPs (VP8, VP8L, VP8X with alpha) are accepted with their sizes', () => {
  const palette = pngFile({ width: 40, height: 30, colourType: 3, depth: 4, chunks: [{ type: 'PLTE', data: Uint8Array.from([0, 0, 0, 255, 255, 255]) }, IDAT] });
  const rgba = pngFile({ width: 800, height: 600 });
  const interlaced = pngFile({ width: 16, height: 1024, interlace: 1 });
  for (const [bytes, w, h] of [[palette, 40, 30], [rgba, 800, 600], [interlaced, 16, 1024]] as const) {
    const facts = accepted(inspectRaster(bytes, 'png', 'thumbnail'));
    assert.equal(facts.type, 'png');
    assert.deepEqual([facts.width, facts.height], [w, h]);
    assert.deepEqual(facts.bytes, bytes);
  }
  for (const [bytes, w, h] of [[webpVp8(800, 600), 800, 600], [webpVp8l(321, 77), 321, 77], [webpVp8xAlpha(100, 75), 100, 75]] as const) {
    const facts = accepted(inspectRaster(bytes, 'webp', 'thumbnail'));
    assert.equal(facts.type, 'webp');
    assert.deepEqual([facts.width, facts.height], [w, h]);
    assert.deepEqual(facts.bytes, bytes);
  }
});

test('the declared type must equal the detected type; other formats and empty bytes are not accepted', () => {
  refusedWith(inspectRaster(pngFile(), 'webp', 'thumbnail'), RASTER_SENTENCES.type);
  refusedWith(inspectRaster(webpVp8(), 'png', 'thumbnail'), RASTER_SENTENCES.type);
  const jpeg = Uint8Array.from([0xff, 0xd8, 0xff, 0xe0, 0, 16, 74, 70, 73, 70, 0, 1, 1, 0, 0, 1]);
  const gif = text('GIF89a\x01\x00\x01\x00\x00\x00\x00;');
  const svg = text('<svg xmlns="http://www.w3.org/2000/svg"><script>alert(1)</script></svg>');
  const html = text('<!doctype html><script>alert(1)</script>');
  for (const bytes of [jpeg, gif, svg, html, new Uint8Array(0)]) {
    refusedWith(inspectRaster(bytes, 'png', 'thumbnail'), RASTER_SENTENCES.type);
    refusedWith(inspectRaster(bytes, 'webp', 'thumbnail'), RASTER_SENTENCES.type);
  }
});

test('damaged and hostile PNG framing is set aside with its sentence', () => {
  const good = pngFile();
  const truncated = good.slice(0, good.length - 6);
  const pastEnd = pngFile();
  new DataView(pastEnd.buffer).setUint32(33, 1_000_000); // the IDAT length
  const polyglot = pngFile({ tail: text('<html><script>alert(1)</script></html>') });
  const noIdat = pngFile({ chunks: [] });
  const split = pngFile({ chunks: [IDAT, { type: 'tEXt', data: text('a\0b') }, IDAT] });
  const unknownCritical = pngFile({ chunks: [{ type: 'ABCD', data: new Uint8Array(1) }, IDAT] });
  const badDepth = pngFile({ colourType: 2, depth: 4 });
  const noIend = pngFile({ noIend: true });
  const badType = concat([good.slice(0, 33), pngChunk('ID1T', new Uint8Array(1)), good.slice(33)]);
  for (const bytes of [truncated, pastEnd, polyglot, noIdat, split, unknownCritical, badDepth, noIend, badType]) {
    refusedWith(inspectRaster(bytes, 'png', 'thumbnail'), RASTER_SENTENCES.damaged);
  }
  const animated = pngFile({ chunks: [{ type: 'acTL', data: new Uint8Array(8) }, IDAT] });
  refusedWith(inspectRaster(animated, 'png', 'thumbnail'), RASTER_SENTENCES.still);
});

test('damaged, animated and metadata-carrying WebP framing is set aside with its sentence', () => {
  const animFlag = webpFile([riffChunk('VP8X', vp8xData(64, 48, 0x02)), riffChunk('VP8 ', vp8Data(64, 48))]);
  const exifFlag = webpFile([riffChunk('VP8X', vp8xData(64, 48, 0x08)), riffChunk('VP8 ', vp8Data(64, 48))]);
  const xmpFlag = webpFile([riffChunk('VP8X', vp8xData(64, 48, 0x04)), riffChunk('VP8 ', vp8Data(64, 48))]);
  const anim = webpFile([riffChunk('VP8X', vp8xData(64, 48, 0)), riffChunk('ANIM', new Uint8Array(6))]);
  const exifChunk = webpFile([riffChunk('VP8X', vp8xData(64, 48, 0)), riffChunk('EXIF', new Uint8Array(4)), riffChunk('VP8 ', vp8Data(64, 48))]);
  const sizeMismatch = webpFile(riffChunk('VP8 ', vp8Data(64, 48)), 2);
  const oddNoPad = webpFile(riffChunk('VP8L', Uint8Array.from([...vp8lData(64, 48), 0]), true));
  const interFrame = webpFile(riffChunk('VP8 ', vp8Data(64, 48, 1)));
  const twoImages = webpFile([riffChunk('VP8 ', vp8Data(64, 48)), riffChunk('VP8 ', vp8Data(64, 48))]);
  refusedWith(inspectRaster(animFlag, 'webp', 'thumbnail'), RASTER_SENTENCES.still);
  refusedWith(inspectRaster(anim, 'webp', 'thumbnail'), RASTER_SENTENCES.still);
  for (const bytes of [exifFlag, xmpFlag, exifChunk, sizeMismatch, oddNoPad, interFrame, twoImages]) {
    refusedWith(inspectRaster(bytes, 'webp', 'thumbnail'), RASTER_SENTENCES.damaged);
  }
});

test('sizes: 16..1024 per side for the automatic image; covers 4:3 inside 320x240..1600x1200; byte bounds', () => {
  refusedWith(inspectRaster(pngFile({ width: 15, height: 600 }), 'png', 'thumbnail'), RASTER_SENTENCES.thumbnailSides);
  refusedWith(inspectRaster(pngFile({ width: 1025, height: 600 }), 'png', 'thumbnail'), RASTER_SENTENCES.thumbnailSides);
  accepted(inspectRaster(pngFile({ width: 16, height: 1024 }), 'png', 'thumbnail'));
  accepted(inspectRaster(pngFile({ width: 1024, height: 768 }), 'png', 'thumbnail'));
  accepted(inspectRaster(webpVp8(1600, 1200), 'webp', 'cover'));
  refusedWith(inspectRaster(webpVp8(800, 800), 'webp', 'cover'), RASTER_SENTENCES.coverAspect);
  refusedWith(inspectRaster(webpVp8(1700, 1275), 'webp', 'cover'), RASTER_SENTENCES.coverSides);
  refusedWith(inspectRaster(webpVp8(300, 225), 'webp', 'cover'), RASTER_SENTENCES.coverSides);
  // A VP8X canvas (24-bit sizes) larger than the bound is refused even when the frame inside disagrees.
  refusedWith(inspectRaster(webpFile([riffChunk('VP8X', vp8xData(20000, 15000, 0)), riffChunk('VP8L', vp8lData(16000, 12000))]), 'webp', 'cover'), RASTER_SENTENCES.damaged);
  const big = pngFile({ chunks: [{ type: 'IDAT', data: new Uint8Array(256 * 1024) }] });
  refusedWith(inspectRaster(big, 'png', 'thumbnail'), RASTER_SENTENCES.thumbnailBytes);
  const bigCover = webpFile([riffChunk('VP8X', vp8xData(800, 600, 0)), riffChunk('VP8 ', concat([vp8Data(800, 600), new Uint8Array(512 * 1024)]))]);
  refusedWith(inspectRaster(bigCover, 'webp', 'cover'), RASTER_SENTENCES.coverBytes);
});

test('tEXt, eXIf and tIME chunks are dropped and the kept chunks are byte-identical', () => {
  const plain = pngFile({ chunks: [{ type: 'gAMA', data: Uint8Array.from([0, 0, 177, 143]) }, IDAT] });
  const tagged = pngFile({
    chunks: [
      { type: 'tEXt', data: text('Comment\0<script>alert(1)</script>') },
      { type: 'gAMA', data: Uint8Array.from([0, 0, 177, 143]) },
      { type: 'eXIf', data: text('MM\0*GPS') },
      IDAT,
      { type: 'tIME', data: new Uint8Array(7) },
      { type: 'zzZz', data: new Uint8Array(3) },
    ],
  });
  const facts = accepted(inspectRaster(tagged, 'png', 'thumbnail'));
  assert.deepEqual(facts.bytes, plain);
  assert.ok(facts.bytes.byteLength < tagged.byteLength);
});

test('readClientThumbnail: new and legacy fields, base64 errors and non-string values are set aside, never thrown', () => {
  const webp = webpVp8(800, 600);
  const viaNew = readClientThumbnail({ thumbnail_base64: base64(webp), thumbnail_type: 'image/webp' });
  assert.deepEqual(viaNew.image?.bytes, webp);
  assert.equal(viaNew.image?.type, 'webp');
  assert.equal(viaNew.setAside, null);
  const png = pngFile();
  const viaLegacy = readClientThumbnail({ thumbnail_png_base64: base64(png) });
  assert.deepEqual(viaLegacy.image?.bytes, png);
  assert.deepEqual(readClientThumbnail({}), { image: null, setAside: null });
  assert.deepEqual(readClientThumbnail({ thumbnail_png_base64: null }), { image: null, setAside: null });
  const cases: [Record<string, unknown>, string][] = [
    [{ thumbnail_base64: base64(webp), thumbnail_type: 'image/svg+xml' }, RASTER_SENTENCES.type],
    [{ thumbnail_base64: base64(webp) }, RASTER_SENTENCES.type],
    [{ thumbnail_base64: base64(text('<svg/>')), thumbnail_type: 'image/png' }, RASTER_SENTENCES.type],
    [{ thumbnail_base64: 'not base64!', thumbnail_type: 'image/png' }, RASTER_SENTENCES.damaged],
    [{ thumbnail_base64: 'abc', thumbnail_type: 'image/png' }, RASTER_SENTENCES.damaged],
    [{ thumbnail_base64: '', thumbnail_type: 'image/png' }, RASTER_SENTENCES.damaged],
    [{ thumbnail_png_base64: 42 }, RASTER_SENTENCES.damaged],
    [{ thumbnail_png_base64: { evil: true } }, RASTER_SENTENCES.damaged],
    [{ thumbnail_png_base64: 'A'.repeat(Math.ceil((256 * 1024) / 3) * 4 + 4) }, RASTER_SENTENCES.thumbnailBytes],
    [{ thumbnail_png_base64: base64(pngFile({ tail: text('<html>') })) }, RASTER_SENTENCES.damaged],
    [{ thumbnail_png_base64: base64(pngFile({ width: 2000 })) }, RASTER_SENTENCES.thumbnailSides],
  ];
  for (const [body, sentence] of cases) {
    const out = readClientThumbnail(body);
    assert.equal(out.image, null);
    assert.equal(out.setAside, sentence, JSON.stringify(Object.keys(body)));
  }
});
