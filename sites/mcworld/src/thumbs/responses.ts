// Image responses (DESIGN-THUMBS 1.5 item 6, 1.6). The router answers HEAD with the GET handler's
// status and headers and drops the body (worker.ts fetch), so these build GET answers only.

import type { ThumbType } from '../../../../demos/metaRayBan_antenna/site/lib/mcworld/thumbs/shared.ts';
import { thumbnailContentType } from './store.ts';

export const CACHE_CURRENT = 'public, max-age=86400';
export const CACHE_OTHER = 'public, max-age=300';
export const CACHE_FALLBACK = 'public, max-age=60';
export const RASTER_CSP = "default-src 'none'";
export const SVG_CSP = "default-src 'none'; style-src 'none'; img-src 'none'; sandbox";

/** The Cache-Control for a stored image: long when the request names the current revision. */
export function imageCache(url: URL, rev: number): string {
  return url.searchParams.get('v') === String(rev) ? CACHE_CURRENT : CACHE_OTHER;
}

/** A stored or generated image with its type's headers. */
export function imageResponse(bytes: ArrayBuffer | Uint8Array<ArrayBuffer>, type: ThumbType, cacheControl: string, name = 'thumbnail'): Response {
  const headers: Record<string, string> = {
    'Content-Type': thumbnailContentType(type),
    'X-Content-Type-Options': 'nosniff',
    'Referrer-Policy': 'no-referrer',
    'Cache-Control': cacheControl,
    'Content-Security-Policy': type === 'svg' ? SVG_CSP : RASTER_CSP,
  };
  if (type === 'svg') headers['Content-Disposition'] = `inline; filename="${name}.svg"`;
  return new Response(bytes, { status: 200, headers });
}
