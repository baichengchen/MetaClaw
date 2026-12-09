// TEST-ONLY router for the social routes before MOUNT.patch (DESIGN-SOCIAL 6.2). It repeats the
// Worker's router (OPTIONS preflight, HEAD as GET without body, 405 with Allow, CORS, error
// bodies, 500 sentence) and its sign-in rules, and builds the handler context with the same
// socialContext() the Worker uses after mounting. Every other path goes to the real Worker.

import { KeyFetchError, TokenError, bearerToken } from '../../src/auth.ts';
import type { TokenVerifier, VerifiedToken } from '../../src/auth.ts';
import { ApiError, errorResponse, preflight, withCors, withoutBody } from '../../src/http.ts';
import { socialContext } from '../../src/social/mount.ts';
import type { SocialBase, SocialHost, SocialRoute } from '../../src/social/types.ts';
import { ensureUser } from '../../src/store.ts';
import type { Bucket, Db } from '../../src/store.ts';
import type { RandomFill } from '../../src/validate.ts';
import { defaultDisplayName } from '../../src/worker.ts';
import type { Env } from '../../src/worker.ts';

export type TestHostDeps = { verifier: () => TokenVerifier; adminUids: ReadonlySet<string> };

function keysUnavailable(): ApiError {
  return new ApiError('unavailable', 'Sign-in could not be checked; try again shortly.', {}, { 'Retry-After': '15' });
}

/** signedInUser / optionalUid / administrators exactly as src/worker.ts does them. */
export function testSocialHost(base: SocialBase, deps: TestHostDeps): SocialHost {
  async function requireAuth(): Promise<VerifiedToken> {
    const token = bearerToken(base.request);
    if (!token) throw new ApiError('unauthenticated', 'Sign in to continue.');
    try {
      return await deps.verifier().verify(token);
    } catch (error) {
      if (error instanceof TokenError) throw new ApiError('unauthenticated', 'Your sign-in has expired; sign in again.');
      if (error instanceof KeyFetchError) throw keysUnavailable();
      throw error;
    }
  }
  return {
    async signedInUser(access) {
      const token = await requireAuth();
      if (access === 'contribute') {
        const firebase = token.claims.firebase;
        const provider = firebase && typeof firebase === 'object' && 'sign_in_provider' in firebase
          ? (firebase as { sign_in_provider?: unknown }).sign_in_provider : undefined;
        const verifiedEmail = provider === 'password' && token.claims.email_verified === true &&
          typeof token.claims.email === 'string' && token.claims.email.trim().length > 0;
        if (provider !== 'google.com' && !verifiedEmail) {
          throw new ApiError('forbidden', 'Verify your email address or sign in with Google to download, upload or report an MCItem.');
        }
      }
      return ensureUser(base.db, token.uid, defaultDisplayName(token), base.now);
    },
    async optionalUid() {
      const token = bearerToken(base.request);
      if (!token) return null;
      try {
        return (await deps.verifier().verify(token)).uid;
      } catch (error) {
        if (error instanceof KeyFetchError) throw keysUnavailable();
        return null;
      }
    },
    isAdmin: (uid) => deps.adminUids.has(uid),
  };
}

function routeMethods(route: SocialRoute): string[] {
  const out: string[] = [];
  for (const method of Object.keys(route.methods)) {
    out.push(method);
    if (method === 'GET') out.push('HEAD');
  }
  return out;
}

export function composeSocialFetch(args: {
  base: (request: Request, env: Env) => Promise<Response>;
  routes: readonly SocialRoute[];
  deps: TestHostDeps;
  now: () => number;
  random?: RandomFill;
}): (request: Request, env: Env) => Promise<Response> {
  async function route(request: Request, url: URL, env: Env, r: SocialRoute, match: RegExpExecArray): Promise<Response> {
    const methods = routeMethods(r);
    if (request.method === 'OPTIONS') return preflight(request.headers.get('Origin'), methods);
    const method = request.method === 'HEAD' ? 'GET' : request.method;
    const handler = Object.prototype.hasOwnProperty.call(r.methods, method) ? r.methods[method] : undefined;
    if (!handler) {
      throw new ApiError('method_not_allowed', `Use ${methods.join(' or ')} for this address.`, {}, { Allow: [...methods, 'OPTIONS'].join(', ') });
    }
    const base: SocialBase = {
      request,
      url,
      db: env.DB as unknown as Db,
      bucket: env.ITEMS as unknown as Bucket,
      params: match.slice(1).map((p) => {
        try {
          return decodeURIComponent(p);
        } catch {
          return '';
        }
      }),
      now: args.now(),
      random: args.random,
    };
    return handler(socialContext(base, testSocialHost(base, args.deps)));
  }

  return async (request, env) => {
    const url = new URL(request.url);
    let found: { r: SocialRoute; match: RegExpExecArray } | null = null;
    for (const r of args.routes) {
      const match = r.pattern.exec(url.pathname);
      if (match) {
        found = { r, match };
        break;
      }
    }
    if (!found) return args.base(request, env);
    const origin = request.headers.get('Origin');
    let response: Response;
    try {
      response = withCors(await route(request, url, env, found.r, found.match), origin);
    } catch (error) {
      if (error instanceof ApiError) response = withCors(errorResponse(error), origin);
      else {
        console.error('mcworld: unexpected error', error instanceof Error ? error.message : String(error));
        response = withCors(errorResponse(new ApiError('internal', 'Something went wrong; please try again.')), origin);
      }
    }
    return request.method === 'HEAD' ? withoutBody(response) : response;
  };
}
