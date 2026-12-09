// Structural checks of a client PNG or WebP (DESIGN-THUMBS 1.4). A Worker cannot decode or re-encode,
// so the check is strict about framing: types by magic bytes, every chunk inside the buffer, one still
// image, no bytes after the end, sizes inside the limits. PNG metadata chunks are dropped by copying the
// kept chunks verbatim (no chunk is rewritten). Chunk CRC fields are not read; decoding is the browser's job.

import { COVER_LIMITS, THUMB_LIMITS } from '../../../../demos/metaRayBan_antenna/site/lib/mcworld/thumbs/shared.ts';
import type { RasterType } from '../../../../demos/metaRayBan_antenna/site/lib/mcworld/thumbs/shared.ts';

export type RasterFacts = { type: RasterType; width: number; height: number; bytes: Uint8Array<ArrayBuffer> };
export type RasterLimits = 'thumbnail' | 'cover';

export const RASTER_SENTENCES = Object.freeze({
  type: 'The picture must be a PNG or WebP image.',
  thumbnailBytes: 'The picture is larger than 256 KiB.',
  thumbnailSides: 'The picture must be 16 to 1024 pixels on each side.',
  still: 'Use a still picture.',
  damaged: 'The picture file is damaged.',
  coverBytes: 'The cover is larger than 512 KiB.',
  coverSides: 'The cover must be 320 to 1600 pixels wide and 240 to 1200 pixels high.',
  coverAspect: 'The cover must have a 4:3 shape.',
});

const PNG_SIGNATURE = [0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a];
const MAX_PNG_CHUNKS = 10_000;
const KEPT_ANCILLARY = new Set(['tRNS', 'sRGB', 'gAMA', 'cHRM', 'iCCP', 'pHYs', 'sBIT', 'bKGD']);
const CRITICAL = new Set(['IHDR', 'PLTE', 'IDAT', 'IEND']);
const ANIMATION = new Set(['acTL', 'fcTL', 'fdAT']);
/** Valid bit depths per PNG colour type. */
const BIT_DEPTHS: Readonly<Record<number, readonly number[]>> = { 0: [1, 2, 4, 8, 16], 2: [8, 16], 3: [1, 2, 4, 8], 4: [8, 16], 6: [8, 16] };

class Refusal extends Error {}
const refuse = (sentence: string): never => {
  throw new Refusal(sentence);
};

function u32be(b: Uint8Array, o: number): number {
  return ((b[o] << 24) | (b[o + 1] << 16) | (b[o + 2] << 8) | b[o + 3]) >>> 0;
}
function u32le(b: Uint8Array, o: number): number {
  return (b[o] | (b[o + 1] << 8) | (b[o + 2] << 16) | (b[o + 3] << 24)) >>> 0;
}
function u24le(b: Uint8Array, o: number): number {
  return b[o] | (b[o + 1] << 8) | (b[o + 2] << 16);
}
function u16le(b: Uint8Array, o: number): number {
  return b[o] | (b[o + 1] << 8);
}
function fourcc(b: Uint8Array, o: number): string {
  return String.fromCharCode(b[o], b[o + 1], b[o + 2], b[o + 3]);
}
const isLetters = (b: Uint8Array, o: number) => {
  for (let i = 0; i < 4; i += 1) {
    const c = b[o + i];
    if (!((c >= 65 && c <= 90) || (c >= 97 && c <= 122))) return false;
  }
  return true;
};

/** The type by magic bytes, or null. */
export function detectRasterType(bytes: Uint8Array): RasterType | null {
  if (bytes.length >= 8 && PNG_SIGNATURE.every((v, i) => bytes[i] === v)) return 'png';
  if (bytes.length >= 12 && fourcc(bytes, 0) === 'RIFF' && fourcc(bytes, 8) === 'WEBP') return 'webp';
  return null;
}

function inspectPng(bytes: Uint8Array): { width: number; height: number; kept: Uint8Array<ArrayBuffer> } {
  const keep: [number, number][] = [[0, 8]];
  let offset = 8;
  let chunks = 0;
  let width = 0;
  let height = 0;
  let colourType = -1;
  let sawPlte = false;
  let idat: 'none' | 'open' | 'closed' = 'none';
  let ended = false;
  while (offset < bytes.length) {
    if (ended) refuse(RASTER_SENTENCES.damaged); // bytes after IEND (a polyglot tail)
    chunks += 1;
    if (chunks > MAX_PNG_CHUNKS) refuse(RASTER_SENTENCES.damaged);
    if (offset + 12 > bytes.length) refuse(RASTER_SENTENCES.damaged);
    const length = u32be(bytes, offset);
    if (!isLetters(bytes, offset + 4)) refuse(RASTER_SENTENCES.damaged);
    const type = fourcc(bytes, offset + 4);
    const end = offset + 12 + length;
    if (length > 0x7fffffff || end > bytes.length) refuse(RASTER_SENTENCES.damaged);
    const data = offset + 8;
    if (chunks === 1) {
      if (type !== 'IHDR' || length !== 13) refuse(RASTER_SENTENCES.damaged);
      width = u32be(bytes, data);
      height = u32be(bytes, data + 4);
      const depth = bytes[data + 8];
      colourType = bytes[data + 9];
      if (!(BIT_DEPTHS[colourType] ?? []).includes(depth)) refuse(RASTER_SENTENCES.damaged);
      if (bytes[data + 10] !== 0 || bytes[data + 11] !== 0 || bytes[data + 12] > 1) refuse(RASTER_SENTENCES.damaged);
      if (width === 0 || height === 0) refuse(RASTER_SENTENCES.damaged);
    } else if (type === 'IHDR') {
      refuse(RASTER_SENTENCES.damaged);
    }
    if (ANIMATION.has(type)) refuse(RASTER_SENTENCES.still);
    const critical = (bytes[offset + 4] & 0x20) === 0;
    if (critical && !CRITICAL.has(type)) refuse(RASTER_SENTENCES.damaged);
    if (type === 'IDAT') {
      if (idat === 'closed') refuse(RASTER_SENTENCES.damaged);
      idat = 'open';
    } else if (idat === 'open') {
      idat = 'closed';
    }
    if (type === 'PLTE') {
      if (idat !== 'none' || sawPlte) refuse(RASTER_SENTENCES.damaged);
      sawPlte = true;
    }
    if (type === 'IEND') {
      if (length !== 0) refuse(RASTER_SENTENCES.damaged);
      ended = true;
    }
    if (critical || KEPT_ANCILLARY.has(type)) {
      const last = keep[keep.length - 1];
      if (last[1] === offset) last[1] = end;
      else keep.push([offset, end]);
    }
    offset = end;
  }
  if (!ended || idat === 'none') refuse(RASTER_SENTENCES.damaged);
  if (colourType === 3 && !sawPlte) refuse(RASTER_SENTENCES.damaged);
  const total = keep.reduce((sum, [a, b]) => sum + (b - a), 0);
  const kept = new Uint8Array(new ArrayBuffer(total));
  let at = 0;
  for (const [a, b] of keep) {
    kept.set(bytes.subarray(a, b), at);
    at += b - a;
  }
  return { width, height, kept };
}

function vp8Size(bytes: Uint8Array, data: number, length: number): { width: number; height: number } {
  if (length < 10) refuse(RASTER_SENTENCES.damaged);
  if ((bytes[data] & 0x01) !== 0) refuse(RASTER_SENTENCES.damaged); // key frame bit must be clear
  if (bytes[data + 3] !== 0x9d || bytes[data + 4] !== 0x01 || bytes[data + 5] !== 0x2a) refuse(RASTER_SENTENCES.damaged);
  return { width: u16le(bytes, data + 6) & 0x3fff, height: u16le(bytes, data + 8) & 0x3fff };
}

function vp8lSize(bytes: Uint8Array, data: number, length: number): { width: number; height: number } {
  if (length < 5 || bytes[data] !== 0x2f) refuse(RASTER_SENTENCES.damaged);
  const bits = u32le(bytes, data + 1);
  if (bits >>> 29 !== 0) refuse(RASTER_SENTENCES.damaged); // version 0 only
  return { width: (bits & 0x3fff) + 1, height: ((bits >>> 14) & 0x3fff) + 1 };
}

function inspectWebp(bytes: Uint8Array): { width: number; height: number } {
  if (bytes.length < 20) refuse(RASTER_SENTENCES.damaged);
  if (u32le(bytes, 4) !== bytes.length - 8) refuse(RASTER_SENTENCES.damaged);
  const chunks: { type: string; data: number; length: number }[] = [];
  let offset = 12;
  while (offset < bytes.length) {
    if (offset + 8 > bytes.length || chunks.length >= 64) refuse(RASTER_SENTENCES.damaged);
    const type = fourcc(bytes, offset);
    const length = u32le(bytes, offset + 4);
    const padded = length + (length & 1);
    if (offset + 8 + padded > bytes.length) refuse(RASTER_SENTENCES.damaged);
    chunks.push({ type, data: offset + 8, length });
    offset += 8 + padded;
  }
  if (chunks.length === 0) refuse(RASTER_SENTENCES.damaged);
  const first = chunks[0];
  if (first.type === 'VP8 ' || first.type === 'VP8L') {
    if (chunks.length !== 1) refuse(chunks.some((c) => c.type === 'ANIM' || c.type === 'ANMF') ? RASTER_SENTENCES.still : RASTER_SENTENCES.damaged);
    return first.type === 'VP8 ' ? vp8Size(bytes, first.data, first.length) : vp8lSize(bytes, first.data, first.length);
  }
  if (first.type !== 'VP8X' || first.length !== 10) refuse(RASTER_SENTENCES.damaged);
  const flags = bytes[first.data];
  if (flags & 0x02) refuse(RASTER_SENTENCES.still); // animation
  if (flags & 0x0c) refuse(RASTER_SENTENCES.damaged); // EXIF or XMP metadata
  const width = u24le(bytes, first.data + 4) + 1;
  const height = u24le(bytes, first.data + 7) + 1;
  let image: { width: number; height: number } | null = null;
  let sawAlpha = false;
  let sawIcc = false;
  for (const chunk of chunks.slice(1)) {
    if (image) refuse(RASTER_SENTENCES.damaged); // nothing after the image chunk
    switch (chunk.type) {
      case 'ICCP':
        if (sawIcc || sawAlpha) refuse(RASTER_SENTENCES.damaged);
        sawIcc = true;
        break;
      case 'ALPH':
        if (sawAlpha) refuse(RASTER_SENTENCES.damaged);
        sawAlpha = true;
        break;
      case 'VP8 ':
        image = vp8Size(bytes, chunk.data, chunk.length);
        break;
      case 'VP8L':
        image = vp8lSize(bytes, chunk.data, chunk.length);
        break;
      case 'ANIM':
      case 'ANMF':
        refuse(RASTER_SENTENCES.still);
        break;
      default:
        refuse(RASTER_SENTENCES.damaged);
    }
  }
  if (!image) refuse(RASTER_SENTENCES.damaged);
  if (image!.width !== width || image!.height !== height) refuse(RASTER_SENTENCES.damaged);
  return { width, height };
}

function checkSize(width: number, height: number, limits: RasterLimits): void {
  if (limits === 'thumbnail') {
    if (width < THUMB_LIMITS.minSide || height < THUMB_LIMITS.minSide || width > THUMB_LIMITS.maxSide || height > THUMB_LIMITS.maxSide) {
      refuse(RASTER_SENTENCES.thumbnailSides);
    }
    if (width * height > THUMB_LIMITS.maxPixels) refuse(RASTER_SENTENCES.thumbnailSides);
    return;
  }
  if (width < COVER_LIMITS.minWidth || height < COVER_LIMITS.minHeight || width > COVER_LIMITS.maxWidth || height > COVER_LIMITS.maxHeight) {
    refuse(RASTER_SENTENCES.coverSides);
  }
  if (width * height > COVER_LIMITS.maxPixels) refuse(RASTER_SENTENCES.coverSides);
  if (Math.abs(width / height - COVER_LIMITS.aspect) > COVER_LIMITS.aspect * COVER_LIMITS.aspectTolerance) refuse(RASTER_SENTENCES.coverAspect);
}

/**
 * Checks a client image; `declared` is the type the client named (a field or the request's Content-Type),
 * which must equal the type found by magic bytes. Returns the facts with the bytes to store (PNG metadata
 * chunks dropped), or `{ refused }` with one sentence. Never throws.
 */
export function inspectRaster(bytes: Uint8Array, declared: RasterType, limits: RasterLimits): RasterFacts | { refused: string } {
  try {
    if (!(bytes instanceof Uint8Array)) refuse(RASTER_SENTENCES.type);
    const maxBytes = limits === 'cover' ? COVER_LIMITS.maxBytes : THUMB_LIMITS.maxBytes;
    if (bytes.byteLength > maxBytes) refuse(limits === 'cover' ? RASTER_SENTENCES.coverBytes : RASTER_SENTENCES.thumbnailBytes);
    const detected = detectRasterType(bytes);
    if (!detected || detected !== declared) refuse(RASTER_SENTENCES.type);
    if (detected === 'png') {
      const png = inspectPng(bytes);
      checkSize(png.width, png.height, limits);
      return { type: 'png', width: png.width, height: png.height, bytes: png.kept };
    }
    const webp = inspectWebp(bytes);
    checkSize(webp.width, webp.height, limits);
    const copy = new Uint8Array(new ArrayBuffer(bytes.byteLength));
    copy.set(bytes);
    return { type: 'webp', width: webp.width, height: webp.height, bytes: copy };
  } catch (error) {
    return { refused: error instanceof Refusal ? error.message : RASTER_SENTENCES.damaged };
  }
}

/** The raster type for a Content-Type or field value (`image/png`, `image/webp`, parameters ignored), else null. */
export function rasterTypeOf(contentType: unknown): RasterType | null {
  if (typeof contentType !== 'string') return null;
  const base = contentType.split(';')[0].trim().toLowerCase();
  return base === 'image/png' ? 'png' : base === 'image/webp' ? 'webp' : null;
}
