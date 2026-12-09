// The upload's own image fields to a checked image or the sentence saying why it was set aside
// (DESIGN-THUMBS 1.3 step 1). Never throws: a thumbnail never decides whether an upload is accepted.

import { THUMB_LIMITS } from '../../../../demos/metaRayBan_antenna/site/lib/mcworld/thumbs/shared.ts';
import type { RasterType } from '../../../../demos/metaRayBan_antenna/site/lib/mcworld/thumbs/shared.ts';
import { RASTER_SENTENCES, inspectRaster, rasterTypeOf } from './raster-check.ts';

export type ClientImage = { bytes: Uint8Array<ArrayBuffer>; type: RasterType };
export type ClientThumbnail = { image: ClientImage | null; setAside: string | null };

const BASE64 = /^[A-Za-z0-9+/]*={0,2}$/;

function decodeBase64(value: unknown): Uint8Array<ArrayBuffer> | { refused: string } {
  if (typeof value !== 'string') return { refused: RASTER_SENTENCES.damaged };
  const maxChars = Math.ceil(THUMB_LIMITS.maxBytes / 3) * 4;
  if (value.length > maxChars) return { refused: RASTER_SENTENCES.thumbnailBytes };
  if (value.length === 0 || value.length % 4 !== 0 || !BASE64.test(value)) return { refused: RASTER_SENTENCES.damaged };
  let binary: string;
  try {
    binary = atob(value);
  } catch {
    return { refused: RASTER_SENTENCES.damaged };
  }
  if (binary.length > THUMB_LIMITS.maxBytes) return { refused: RASTER_SENTENCES.thumbnailBytes };
  const bytes = new Uint8Array(new ArrayBuffer(binary.length));
  for (let i = 0; i < binary.length; i += 1) bytes[i] = binary.charCodeAt(i);
  return bytes;
}

function present(value: unknown): boolean {
  return value !== undefined && value !== null;
}

/**
 * `thumbnail_base64` with `thumbnail_type` (`image/webp` or `image/png`), else the legacy
 * `thumbnail_png_base64`. Nothing supplied: `{ image: null, setAside: null }`.
 */
export function readClientThumbnail(body: Record<string, unknown>): ClientThumbnail {
  try {
    if (!body || typeof body !== 'object') return { image: null, setAside: null };
    let declared: RasterType | null;
    let value: unknown;
    if (present(body.thumbnail_base64)) {
      declared = rasterTypeOf(body.thumbnail_type);
      value = body.thumbnail_base64;
      if (!declared) return { image: null, setAside: RASTER_SENTENCES.type };
    } else if (present(body.thumbnail_png_base64)) {
      declared = 'png';
      value = body.thumbnail_png_base64;
    } else {
      return { image: null, setAside: null };
    }
    const decoded = decodeBase64(value);
    if (!(decoded instanceof Uint8Array)) return { image: null, setAside: decoded.refused };
    const facts = inspectRaster(decoded, declared, 'thumbnail');
    if ('refused' in facts) return { image: null, setAside: facts.refused };
    return { image: { bytes: facts.bytes, type: facts.type }, setAside: null };
  } catch {
    return { image: null, setAside: RASTER_SENTENCES.damaged };
  }
}
