import { IMMUTABLE_CACHE } from './http.ts';

export type EdgeCache = Pick<Cache, 'match' | 'put'>;
export type CacheContext = { waitUntil(promise: Promise<unknown>): void };

export function carriesCredentials(request: Request): boolean {
  return ['Authorization', 'Cookie', 'Proxy-Authorization'].some((name) => request.headers.has(name))
    || new URL(request.url).searchParams.has('ticket');
}

function changeHeaders(response: Response, apply: (headers: Headers) => void): Response {
  const headers = new Headers(response.headers);
  apply(headers);
  return new Response(response.body, { status: response.status, statusText: response.statusText, headers });
}

export function privateResponse(response: Response): Response {
  return changeHeaders(response, (headers) => headers.set('Cache-Control', 'private, no-store'));
}

/** Browser validation on every use preserves the complete edge freshness bound. */
export function publicResponse(response: Response, seconds: number): Response {
  return changeHeaders(response, (headers) => {
    headers.set('Cache-Control', `public, max-age=0, s-maxage=${seconds}, must-revalidate`);
  });
}

function cacheKey(url: URL, namespace: 'answer' | 'image', variant?: string): Request {
  const key = new URL(url);
  key.pathname = `/__mcworld_cache/v1/${namespace}${url.pathname}`;
  if (variant !== undefined) key.search = new URLSearchParams({ rev: variant }).toString();
  else key.searchParams.sort();
  return new Request(key);
}

async function lookup(cache: EdgeCache, key: Request): Promise<Response | undefined> {
  try {
    return await cache.match(key);
  } catch (error) {
    console.warn('mcworld: edge cache lookup failed', error);
    return undefined;
  }
}

function save(cache: EdgeCache, key: Request, response: Response, ctx: CacheContext): void {
  ctx.waitUntil(cache.put(key, response).catch((error: unknown) => {
    console.warn('mcworld: edge cache fill failed', error);
  }));
}

export async function cachePublicAnswer(
  cache: EdgeCache, ctx: CacheContext, request: Request, url: URL, ttl: number, handler: () => Promise<Response>,
): Promise<Response> {
  const key = cacheKey(url, 'answer');
  const control = request.headers.get('Cache-Control') ?? '';
  const reload = /(?:^|,)\s*(?:no-cache|no-store|max-age=0)\s*(?:,|$)/i.test(control);
  const cached = reload ? undefined : await lookup(cache, key);
  if (cached) return cached;
  const response = await handler();
  if (response.status !== 200 || response.headers.has('Set-Cookie')) return response;
  const result = publicResponse(response, ttl);
  if (request.method === 'GET' && !/\bno-store\b/i.test(control)) save(cache, key, result.clone(), ctx);
  return result;
}

export type RevisionImage = (revision: string, load: () => Promise<Response | null>) => Promise<Response | null>;

/** The caller must first check that the item is public and the revision is current. */
export function cacheRevisionImage(cache: EdgeCache, ctx: CacheContext, url: URL): RevisionImage {
  return async (revision, load) => {
    const key = cacheKey(url, 'image', revision);
    const cached = await lookup(cache, key);
    if (cached) return cached;
    const response = await load();
    if (response?.status === 200) {
      const immutable = changeHeaders(response.clone(), (headers) => headers.set('Cache-Control', IMMUTABLE_CACHE));
      save(cache, key, immutable, ctx);
    }
    return response;
  };
}
