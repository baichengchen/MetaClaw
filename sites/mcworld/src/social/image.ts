// Pictures of makes (DESIGN-SOCIAL 3.4): the type is read from the bytes, animated pictures are
// refused, the size and the sides are checked, and metadata (EXIF, XMP, text, comments, time) is
// dropped before storage. Nothing is decoded or re-encoded: kept segments and chunks are copied
// byte for byte. Pure.

import { ApiError } from '../http.ts';
import { CAPS } from './limits.ts';

export type MakeImage = { bytes: Uint8Array<ArrayBuffer>; type: 'png' | 'jpeg' | 'webp'; width: number; height: number };

const TYPE_MESSAGE = 'The picture must be a PNG, JPEG or WebP image.';
const STILL_MESSAGE = 'Use a still picture.';
const SIZE_MESSAGE = 'The picture is larger than 2 MiB.';
const SIDE_MESSAGE = 'The picture must be 16 to 4096 pixels on each side.';

function badType(): ApiError {
  return new ApiError('invalid', TYPE_MESSAGE);
}

function tooLarge(): ApiError {
  return new ApiError('too_large', SIZE_MESSAGE);
}

/** Base64 text of the picture; null when the field is absent or null. */
export function decodeImageBase64(value: unknown): Uint8Array<ArrayBuffer> | null {
  if (value === undefined || value === null) return null;
  if (typeof value !== 'string') throw new ApiError('invalid', 'The picture must be base64 text.');
  const maxChars = Math.ceil(CAPS.makeImageBytes / 3) * 4;
  if (value.length > maxChars) throw tooLarge();
  if (value.length === 0 || value.length % 4 !== 0 || !/^[A-Za-z0-9+/]*={0,2}$/.test(value)) {
    throw new ApiError('invalid', 'The picture is not valid base64.');
  }
  let binary: string;
  try {
    binary = atob(value);
  } catch {
    throw new ApiError('invalid', 'The picture is not valid base64.');
  }
  if (binary.length > CAPS.makeImageBytes) throw tooLarge();
  const bytes = new Uint8Array(binary.length);
  for (let i = 0; i < binary.length; i += 1) bytes[i] = binary.charCodeAt(i);
  return bytes;
}

// ---------------------------------------------------------------- byte helpers

function u32be(b: Uint8Array, at: number): number {
  return ((b[at] << 24) >>> 0) + (b[at + 1] << 16) + (b[at + 2] << 8) + b[at + 3];
}

function u16be(b: Uint8Array, at: number): number {
  return (b[at] << 8) | b[at + 1];
}

function u32le(b: Uint8Array, at: number): number {
  return (b[at] | (b[at + 1] << 8) | (b[at + 2] << 16)) + ((b[at + 3] << 24) >>> 0);
}

function u24le(b: Uint8Array, at: number): number {
  return b[at] | (b[at + 1] << 8) | (b[at + 2] << 16);
}

function ascii(b: Uint8Array, at: number, n: number): string {
  let out = '';
  for (let i = 0; i < n; i += 1) out += String.fromCharCode(b[at + i]);
  return out;
}

function concat(parts: readonly Uint8Array[]): Uint8Array<ArrayBuffer> {
  let total = 0;
  for (const p of parts) total += p.length;
  const out = new Uint8Array(total);
  let at = 0;
  for (const p of parts) {
    out.set(p, at);
    at += p.length;
  }
  return out;
}

type Parsed = { bytes: Uint8Array<ArrayBuffer>; width: number; height: number; animated: boolean };

// ---------------------------------------------------------------- PNG

const PNG_SIGNATURE = [0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a];
const PNG_DROPPED = new Set(['tEXt', 'zTXt', 'iTXt', 'eXIf', 'tIME']);

function isPng(b: Uint8Array): boolean {
  return b.length >= 8 && PNG_SIGNATURE.every((v, i) => b[i] === v);
}

function parsePng(b: Uint8Array): Parsed {
  if (!isPng(b)) throw badType();
  const parts: Uint8Array[] = [b.subarray(0, 8)];
  let at = 8;
  let width = 0;
  let height = 0;
  let animated = false;
  let first = true;
  let sawData = false;
  let ended = false;
  while (at < b.length) {
    if (at + 12 > b.length) throw badType();
    const length = u32be(b, at);
    const type = ascii(b, at + 4, 4);
    if (!/^[A-Za-z]{4}$/.test(type)) throw badType();
    const end = at + 12 + length;
    if (length > 0x7fffffff || end > b.length) throw badType();
    if (first) {
      if (type !== 'IHDR' || length !== 13) throw badType();
      width = u32be(b, at + 8);
      height = u32be(b, at + 12);
      first = false;
    } else if (type === 'IHDR') {
      throw badType();
    }
    if (type === 'acTL' || type === 'fcTL' || type === 'fdAT') animated = true;
    if (type === 'IDAT') sawData = true;
    if (!PNG_DROPPED.has(type)) parts.push(b.subarray(at, end));
    at = end;
    if (type === 'IEND') {
      ended = true;
      break;
    }
  }
  if (first || !sawData || !ended) throw badType();
  return { bytes: concat(parts), width, height, animated };
}

export function stripPngMetadata(bytes: Uint8Array): Uint8Array<ArrayBuffer> {
  return parsePng(bytes).bytes;
}

// ---------------------------------------------------------------- JPEG

function isJpeg(b: Uint8Array): boolean {
  return b.length >= 3 && b[0] === 0xff && b[1] === 0xd8 && b[2] === 0xff;
}

/** APP1..APP15 except APP2 (ICC) and APP14 (Adobe), and COM, are dropped. */
function jpegDropped(marker: number): boolean {
  if (marker === 0xfe) return true;
  return marker >= 0xe1 && marker <= 0xef && marker !== 0xe2 && marker !== 0xee;
}

function isSof(marker: number): boolean {
  return marker >= 0xc0 && marker <= 0xcf && marker !== 0xc4 && marker !== 0xc8 && marker !== 0xcc;
}

function parseJpeg(b: Uint8Array): Parsed {
  if (!isJpeg(b)) throw badType();
  const parts: Uint8Array[] = [b.subarray(0, 2)];
  let at = 2;
  let width = -1;
  let height = -1;
  let ended = false;
  while (at < b.length) {
    if (b[at] !== 0xff) throw badType();
    // Fill bytes before a marker.
    let m = at + 1;
    while (m < b.length && b[m] === 0xff) m += 1;
    if (m >= b.length) throw badType();
    const marker = b[m];
    if (marker === 0x00) throw badType();
    if (marker === 0xd9) {
      parts.push(new Uint8Array([0xff, 0xd9]));
      ended = true;
      break;
    }
    if (marker === 0xd8) throw badType();
    if ((marker >= 0xd0 && marker <= 0xd7) || marker === 0x01) {
      parts.push(new Uint8Array([0xff, marker]));
      at = m + 1;
      continue;
    }
    if (m + 3 > b.length) throw badType();
    const length = u16be(b, m + 1);
    if (length < 2) throw badType();
    const end = m + 1 + length;
    if (end > b.length) throw badType();
    if (isSof(marker)) {
      if (length < 8 || width !== -1) throw badType();
      height = u16be(b, m + 4);
      width = u16be(b, m + 6);
    }
    if (!jpegDropped(marker)) parts.push(new Uint8Array([0xff, marker]), b.subarray(m + 1, end));
    at = end;
    if (marker === 0xda) {
      if (width === -1) throw badType();
      // Entropy-coded data runs to the next marker that is not a stuffed zero or a restart.
      let s = at;
      while (s < b.length) {
        if (b[s] === 0xff && s + 1 < b.length) {
          const next = b[s + 1];
          if (next !== 0x00 && !(next >= 0xd0 && next <= 0xd7) && next !== 0xff) break;
          if (next === 0xff) {
            s += 1;
            continue;
          }
          s += 2;
          continue;
        }
        s += 1;
      }
      if (s >= b.length) throw badType();
      parts.push(b.subarray(at, s));
      at = s;
      // A run of fill bytes before the marker is kept as one 0xFF by the marker step.
      while (at + 1 < b.length && b[at] === 0xff && b[at + 1] === 0xff) at += 1;
    }
  }
  if (!ended || width === -1) throw badType();
  return { bytes: concat(parts), width, height, animated: false };
}

export function stripJpegMetadata(bytes: Uint8Array): Uint8Array<ArrayBuffer> {
  return parseJpeg(bytes).bytes;
}

// ---------------------------------------------------------------- WebP

const VP8X_ANIMATION = 0x02;
const VP8X_XMP = 0x04;
const VP8X_EXIF = 0x08;

function isWebp(b: Uint8Array): boolean {
  return b.length >= 12 && ascii(b, 0, 4) === 'RIFF' && ascii(b, 8, 4) === 'WEBP';
}

function parseWebp(b: Uint8Array): Parsed {
  if (!isWebp(b)) throw badType();
  const riffSize = u32le(b, 4);
  if (riffSize + 8 !== b.length || riffSize < 4) throw badType();
  const chunks: Uint8Array[] = [];
  let at = 12;
  let width = 0;
  let height = 0;
  let animated = false;
  let firstType = '';
  let vp8xIndex = -1;
  let sawImage = false;
  while (at < b.length) {
    if (at + 8 > b.length) throw badType();
    const type = ascii(b, at, 4);
    const size = u32le(b, at + 4);
    const dataAt = at + 8;
    const end = dataAt + size + (size & 1);
    if (dataAt + size > b.length || end > b.length) throw badType();
    if (firstType === '') {
      firstType = type;
      if (type === 'VP8X') {
        if (size < 10) throw badType();
        if (b[dataAt] & VP8X_ANIMATION) animated = true;
        width = u24le(b, dataAt + 4) + 1;
        height = u24le(b, dataAt + 7) + 1;
      } else if (type === 'VP8 ') {
        if (size < 10 || b[dataAt + 3] !== 0x9d || b[dataAt + 4] !== 0x01 || b[dataAt + 5] !== 0x2a) throw badType();
        width = (b[dataAt + 6] | (b[dataAt + 7] << 8)) & 0x3fff;
        height = (b[dataAt + 8] | (b[dataAt + 9] << 8)) & 0x3fff;
      } else if (type === 'VP8L') {
        if (size < 5 || b[dataAt] !== 0x2f) throw badType();
        const bits = u32le(b, dataAt + 1);
        width = (bits & 0x3fff) + 1;
        height = ((bits >>> 14) & 0x3fff) + 1;
      } else {
        throw badType();
      }
    } else if (type === 'VP8X') {
      throw badType();
    }
    if (type === 'ANIM' || type === 'ANMF') animated = true;
    if (type === 'VP8 ' || type === 'VP8L') sawImage = true;
    if (type !== 'EXIF' && type !== 'XMP ') {
      if (type === 'VP8X') vp8xIndex = chunks.length;
      chunks.push(b.subarray(at, end));
    }
    at = end;
  }
  if (!sawImage && !animated) throw badType();
  if (vp8xIndex >= 0) {
    const copy = new Uint8Array(chunks[vp8xIndex]);
    copy[8] = copy[8] & ~(VP8X_EXIF | VP8X_XMP);
    chunks[vp8xIndex] = copy;
  }
  const body = concat(chunks);
  const out = new Uint8Array(12 + body.length);
  out.set(b.subarray(0, 12), 0);
  out.set(body, 12);
  const size = 4 + body.length;
  out[4] = size & 0xff;
  out[5] = (size >>> 8) & 0xff;
  out[6] = (size >>> 16) & 0xff;
  out[7] = (size >>> 24) & 0xff;
  return { bytes: out, width, height, animated };
}

export function stripWebpMetadata(bytes: Uint8Array): Uint8Array<ArrayBuffer> {
  return parseWebp(bytes).bytes;
}

// ---------------------------------------------------------------- the check

/** The type from the bytes, a still picture, at most 2 MiB, sides 16..4096, metadata stripped. */
export function checkMakeImage(bytes: Uint8Array): MakeImage {
  if (bytes.length > CAPS.makeImageBytes) throw tooLarge();
  let type: MakeImage['type'];
  let parsed: Parsed;
  if (isPng(bytes)) {
    type = 'png';
    parsed = parsePng(bytes);
  } else if (isJpeg(bytes)) {
    type = 'jpeg';
    parsed = parseJpeg(bytes);
  } else if (isWebp(bytes)) {
    type = 'webp';
    parsed = parseWebp(bytes);
  } else {
    throw badType();
  }
  if (parsed.animated) throw new ApiError('invalid', STILL_MESSAGE);
  const { width, height } = parsed;
  const min = CAPS.makeImageMinSide;
  const max = CAPS.makeImageSide;
  if (width < min || height < min || width > max || height > max) throw new ApiError('invalid', SIDE_MESSAGE);
  return { bytes: parsed.bytes, type, width, height };
}
