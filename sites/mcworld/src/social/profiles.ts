// Social facts of a maker (DESIGN-SOCIAL 2.7) and the likes_public switch.

import type { Db } from '../store.ts';
import type { SocialUserRow } from './types.ts';

export type MakerSocial = {
  maker: {
    id: string;
    follower_count: number;
    following_count: number;
    likes_received: number;
    make_count: number;
    likes_public: boolean;
  };
  viewer: null | { is_self: boolean; following: boolean };
};

/**
 * likes_received: the like counters of the maker's published items. make_count: the visible
 * makes the maker posted on published items. The viewer part only when a viewer is known.
 */
export async function makerSocial(db: Db, a: { target: SocialUserRow; viewerUid: string | null }): Promise<MakerSocial> {
  const { target, viewerUid } = a;
  const facts = await db
    .prepare(
      `SELECT
         COALESCE((SELECT likes FROM browse_makers WHERE uid = ?), 0) AS likes_received,
         (SELECT COUNT(*) FROM makes m CROSS JOIN items i ON i.id = m.item_id
            WHERE m.author_uid = ? AND m.status = 'visible' AND i.status = 'published') AS make_count,
         follower_count, following_count, likes_public
       FROM users WHERE uid = ?`,
    )
    .bind(target.uid, target.uid, target.uid)
    .first<{ likes_received: number; make_count: number; follower_count: number; following_count: number; likes_public: number }>();

  let viewer: MakerSocial['viewer'] = null;
  if (viewerUid !== null) {
    const isSelf = viewerUid === target.uid;
    let following = false;
    if (!isSelf) {
      const row = await db
        .prepare('SELECT 1 AS x FROM follows WHERE follower_uid = ? AND followee_uid = ?')
        .bind(viewerUid, target.uid)
        .first<{ x: number }>();
      following = row !== null;
    }
    viewer = { is_self: isSelf, following };
  }

  return {
    maker: {
      id: String(target.public_id),
      follower_count: Number(facts?.follower_count ?? target.follower_count ?? 0),
      following_count: Number(facts?.following_count ?? target.following_count ?? 0),
      likes_received: Number(facts?.likes_received ?? 0),
      make_count: Number(facts?.make_count ?? 0),
      likes_public: Number(facts?.likes_public ?? target.likes_public ?? 1) === 1,
    },
    viewer,
  };
}

export async function setLikesPublic(db: Db, uid: string, value: boolean): Promise<void> {
  await db.prepare('UPDATE users SET likes_public = ? WHERE uid = ?').bind(value ? 1 : 0, uid).run();
}
