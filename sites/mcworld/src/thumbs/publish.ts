// The image an upload stores (DESIGN-THUMBS 1.3 step 2): the client's checked image when one passed,
// otherwise the generated image from the kind, the facts and the very file being uploaded. Never throws.

import { GENERATOR_VERSION } from '../../../../demos/metaRayBan_antenna/site/lib/mcworld/thumbs/shared.ts';
import type { UploadInput } from '../validate.ts';
import type { ClientThumbnail } from './client-image.ts';
import { FRAME_SVG, generateThumbnail } from './generate.ts';
import { inspectRaster } from './raster-check.ts';
import type { StoredThumbnail } from './store.ts';

/**
 * The client part of the upload: `ClientThumbnail` once validate.ts reads it with readClientThumbnail;
 * a bare PNG (the pre-0007 metadata shape) is checked here so both shapes give the same result.
 */
function clientPart(raw: unknown): ClientThumbnail {
  if (raw && typeof raw === 'object' && 'image' in raw && 'setAside' in raw) return raw as ClientThumbnail;
  if (raw instanceof Uint8Array) {
    const facts = inspectRaster(raw, 'png', 'thumbnail');
    return 'refused' in facts ? { image: null, setAside: facts.refused } : { image: { bytes: facts.bytes, type: facts.type }, setAside: null };
  }
  return { image: null, setAside: null };
}

export function resolveUploadThumbnail(args: { id: string; input: UploadInput }): StoredThumbnail {
  let setAside: string | null = null;
  try {
    const client = clientPart((args.input as { thumbnail?: unknown }).thumbnail);
    if (client.image) {
      return { bytes: client.image.bytes, type: client.image.type, source: 'client', generator: null, notice: { source: 'client' } };
    }
    setAside = client.setAside;
  } catch {
    setAside = null;
  }
  let bytes: Uint8Array<ArrayBuffer>;
  try {
    const input = args.input;
    const payload = input.payload;
    const file = typeof payload === 'string' ? payload : payload && payload.bytes instanceof Uint8Array ? payload.bytes : null;
    const fileName = typeof payload === 'string' ? null : (payload?.fileName ?? null);
    bytes = generateThumbnail({
      id: args.id,
      kind: input.kind,
      summary: input.summary,
      payloadBytes: input.payloadBytes,
      file,
      fileName,
      format: input.format,
    });
  } catch {
    bytes = FRAME_SVG.slice();
  }
  return {
    bytes,
    type: 'svg',
    source: 'generated',
    generator: GENERATOR_VERSION,
    notice: setAside ? { source: 'generated', set_aside: setAside } : { source: 'generated' },
  };
}
