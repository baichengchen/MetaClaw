// How the parts routes are mounted on a router (the Worker's ROUTES after MOUNT-PARTS.patch, or a
// test router before it): each handler gets the base context plus the host the router supplies.

import type { PartsBase, PartsHost, PartsRoute } from './types.ts';

export function mountParts<C extends PartsBase>(
  routes: readonly PartsRoute[],
  host: (c: C) => PartsHost,
): { pattern: RegExp; methods: Readonly<Record<string, (c: C) => Promise<Response>>> }[] {
  return routes.map((route) => {
    const methods: Record<string, (c: C) => Promise<Response>> = {};
    for (const [method, handler] of Object.entries(route.methods)) {
      methods[method] = (c: C) =>
        handler({ request: c.request, url: c.url, db: c.db, bucket: c.bucket, params: c.params, now: c.now, host: host(c) });
    }
    return { pattern: route.pattern, methods };
  });
}
