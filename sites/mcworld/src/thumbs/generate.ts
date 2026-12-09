// The Worker's generated image (DESIGN-THUMBS 1.5): G1 design drawings from the file for the kinds that
// have one, else the G0 glyph from the kind and summary facts; serialized by sceneToSvg and re-checked by
// assertSafeSvg. Deterministic (no clock, no random source; the variation comes from the id only) and
// never throws: a failing drawing falls back to G0, a failing G0 to the constant frame scene.

import {
  GENERATED_SVG_MAX_BYTES,
  THUMB_HEIGHT,
  THUMB_WIDTH,
  assertSafeSvg,
  sceneToSvg,
} from '../../../../demos/metaRayBan_antenna/site/lib/mcworld/thumbs/shared.ts';
import type { ThumbScene } from '../../../../demos/metaRayBan_antenna/site/lib/mcworld/thumbs/shared.ts';
import { glyphScene } from './glyphs.ts';
import { G1_KINDS, MAX_G1_FILE_BYTES, csvPatternScene, filterMaskScene, touchstoneScene } from './plots.ts';

export { GENERATOR_VERSION } from '../../../../demos/metaRayBan_antenna/site/lib/mcworld/thumbs/shared.ts';

export type GenerateArgs = {
  id: string;
  kind: string;
  summary: Record<string, string | number>;
  payloadBytes: number;
  file: Uint8Array | string | null;
  fileName: string | null;
  /** How the file is stored ('json', 'toml', 'binary'); only the filter mask needs it. */
  format?: string | null;
};

/** The constant kind-less frame: a panel inside the background, with no item data at all. */
export const FRAME_SCENE: ThumbScene = Object.freeze({
  width: THUMB_WIDTH,
  height: THUMB_HEIGHT,
  background: 'background',
  shapes: Object.freeze([
    { type: 'rect', x: 200, y: 150, w: 400, h: 300, rx: 16, role: 'muted' },
    { type: 'rect', x: 260, y: 210, w: 280, h: 180, rx: 10, role: 'frame' },
  ]),
}) as ThumbScene;

const encoder = new TextEncoder();

function encode(svg: string): Uint8Array<ArrayBuffer> {
  const bytes = encoder.encode(svg);
  const out = new Uint8Array(new ArrayBuffer(bytes.byteLength));
  out.set(bytes);
  return out;
}

/** The scene's SVG after the re-check and size bound; throws when either fails. */
export function checkedSvg(scene: ThumbScene): Uint8Array<ArrayBuffer> {
  const svg = sceneToSvg(scene);
  assertSafeSvg(svg);
  const bytes = encode(svg);
  if (bytes.byteLength > GENERATED_SVG_MAX_BYTES) throw new Error('The image is larger than 64 KiB.');
  return bytes;
}

/** The frame scene's SVG (asserted in a test). */
export const FRAME_SVG: Uint8Array<ArrayBuffer> = checkedSvg(FRAME_SCENE);

function fileSize(file: Uint8Array | string): number {
  return typeof file === 'string' ? file.length : file.byteLength;
}

/** The G1 scene for kinds with a design drawing, or null (no file, too large, other kind). Throws on a bad file. */
export function designScene(args: GenerateArgs): ThumbScene | null {
  if (!G1_KINDS.has(args.kind) || args.file === null || args.file === undefined) return null;
  if (fileSize(args.file) > MAX_G1_FILE_BYTES) return null;
  switch (args.kind) {
    case 'foreign-touchstone': return touchstoneScene(args.file, args.fileName);
    case 'foreign-csv-pattern': return csvPatternScene(args.file);
    case 'filter-draft': return filterMaskScene(args.file, args.format ?? (typeof args.file === 'string' ? 'json' : 'toml'));
    default: return null;
  }
}

function safeSummary(summary: unknown): Record<string, string | number> {
  return summary && typeof summary === 'object' && !Array.isArray(summary) ? (summary as Record<string, string | number>) : {};
}

/** UTF-8 SVG bytes of at most 64 KiB, deterministic for its inputs. Never throws. */
export function generateThumbnail(args: GenerateArgs): Uint8Array<ArrayBuffer> {
  try {
    const scene = designScene(args);
    if (scene) return checkedSvg(scene);
  } catch {
    // An unreadable or undrawable file: the glyph below.
  }
  try {
    const payloadBytes = Number.isFinite(Number(args?.payloadBytes)) ? Number(args.payloadBytes) : 0;
    return checkedSvg(glyphScene(String(args?.kind ?? ''), safeSummary(args?.summary), String(args?.id ?? ''), payloadBytes));
  } catch {
    return FRAME_SVG.slice();
  }
}
