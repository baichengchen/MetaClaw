// How the social routes are mounted on a router (the Worker's, or the test router before
// MOUNT.patch): the handler context with sign-in, eligibility and the public id backfill.

import { ApiError } from '../http.ts';
import { accountStanding } from '../rules.ts';
import type { Db, UserRow } from '../store.ts';
import type { Access, SocialBase, SocialContext, SocialHost, SocialRoute, SocialUser } from './types.ts';

export const PARTICIPATE_MESSAGE = 'Verify your email address or sign in with Google to take part.';

const ASSIGN_PUBLIC_ID = 'UPDATE users SET public_id = lower(hex(randomblob(5))) WHERE uid = ? AND public_id IS NULL';

/** A row written by an older Worker during a rollout gets a public id; a collision is drawn once more, then left null. */
async function withPublicId(db: Db, row: UserRow): Promise<SocialUser> {
  let publicId = (row as UserRow & { public_id?: string | null }).public_id ?? null;
  if (publicId === null) {
    for (let attempt = 0; attempt < 2 && publicId === null; attempt += 1) {
      try {
        await db.prepare(ASSIGN_PUBLIC_ID).bind(row.uid).run();
      } catch {
        // A unique-index collision: try once more, then leave it null.
      }
      const read = await db.prepare('SELECT public_id FROM users WHERE uid = ?').bind(row.uid).first<{ public_id: string | null }>();
      publicId = read?.public_id ?? null;
    }
  }
  const fresh = await db
    .prepare('SELECT * FROM users WHERE uid = ?')
    .bind(row.uid)
    .first<UserRow & { public_id: string | null }>();
  const base = fresh ?? { ...row, public_id: publicId };
  return { ...base, public_id: base.public_id ?? null, level: accountStanding(Number(base.points)).level } as SocialUser;
}

export function socialContext(base: SocialBase, host: SocialHost): SocialContext {
  return {
    ...base,
    async user(access: Access = 'participate'): Promise<SocialUser> {
      let row: UserRow;
      if (access === 'participate') {
        try {
          row = await host.signedInUser('contribute');
        } catch (error) {
          if (error instanceof ApiError && error.code === 'forbidden') {
            throw new ApiError('forbidden', PARTICIPATE_MESSAGE, error.extra, error.headers);
          }
          throw error;
        }
      } else {
        row = await host.signedInUser('account');
      }
      return withPublicId(base.db, row);
    },
    viewerUid: () => host.optionalUid(),
    isAdmin: (uid: string) => host.isAdmin(uid),
  };
}

export function mountSocial<C extends SocialBase>(
  routes: readonly SocialRoute[],
  host: (c: C) => SocialHost,
): Array<{ pattern: RegExp; methods: Record<string, (c: C) => Promise<Response>> }> {
  return routes.map((route) => {
    const methods: Record<string, (c: C) => Promise<Response>> = {};
    for (const [method, handler] of Object.entries(route.methods)) {
      methods[method] = (c: C) => handler(socialContext(c, host(c)));
    }
    return { pattern: route.pattern, methods };
  });
}
