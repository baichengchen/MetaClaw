// What the image routes need of the Worker, and how worker.ts mounts them into its ROUTES table
// (MOUNT-THUMBS.patch: `...mountThumbs<Context>(THUMB_ROUTES, thumbHost)`).

import type { Bucket, Db } from '../store.ts';
import type { RevisionImage } from '../edge-cache.ts';

export { THUMB_ROUTES } from './routes.ts';

/** Sign-in and administrators exactly as worker.ts decides them. */
export type ThumbHost = { signedInUid(): Promise<string>; isAdmin(uid: string): boolean };
export type ThumbContext = { request: Request; url: URL; db: Db; bucket: Bucket; params: string[]; now: number; revisionImage?: RevisionImage };
export type ThumbHandler = (c: ThumbContext, host: ThumbHost) => Promise<Response>;
export type ThumbRoute = { pattern: RegExp; methods: Readonly<Record<string, ThumbHandler>> };

/** The routes as the Worker's router expects them; HEAD is added by the router wherever GET is listed. */
export function mountThumbs<C extends ThumbContext>(
  routes: readonly ThumbRoute[],
  host: (c: C) => ThumbHost,
): { pattern: RegExp; methods: Readonly<Record<string, (c: C) => Promise<Response>>> }[] {
  return routes.map((route) => {
    const methods: Record<string, (c: C) => Promise<Response>> = {};
    for (const [method, handler] of Object.entries(route.methods)) methods[method] = (c: C) => handler(c, host(c));
    return { pattern: route.pattern, methods: Object.freeze(methods) };
  });
}
