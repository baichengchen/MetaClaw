// Routes of package s4-people (DESIGN-SOCIAL 2.7, 2.8): maker social facts, follows, follow lists,
// the likes_public switch and the feeds. GET /makers and GET /makers/:id belong to the interface.

import { ApiError, json, readJsonBody } from '../http.ts';
import { parseLimit, parseTimeCursor } from './cursor.ts';
import { followingFeed, parseFeedQuery, trendingFeed } from './feeds.ts';
import { listFollowers, listFollowing, setFollow } from './follows.ts';
import { makerSocial, setLikesPublic } from './profiles.ts';
import { userByPublicId } from './store-core.ts';
import type { SocialContext, SocialHandler, SocialRoute, SocialUserRow } from './types.ts';

const SMALL_BODY_BYTES = 8 * 1024;

async function requireMaker(c: SocialContext): Promise<SocialUserRow> {
  const target = await userByPublicId(c.db, c.params[0] ?? '');
  if (!target || target.public_id === null) throw new ApiError('not_found', 'That maker does not exist.');
  return target;
}

const getMakerSocial: SocialHandler = async (c) => {
  const target = await requireMaker(c);
  return json(await makerSocial(c.db, { target, viewerUid: await c.viewerUid() }));
};

function followHandler(following: boolean): SocialHandler {
  return async (c) => {
    const user = await c.user('participate');
    const target = await requireMaker(c);
    const result = await setFollow(c.db, { user, target, following, now: c.now });
    return json({ following: result.following, follower_count: result.followerCount });
  };
}

function followListHandler(side: 'followers' | 'following'): SocialHandler {
  return async (c) => {
    const target = await requireMaker(c);
    const limit = parseLimit(c.url.searchParams, 'list');
    const cursor = parseTimeCursor(c.url.searchParams.get('cursor'), 'item');
    const list = side === 'followers' ? listFollowers : listFollowing;
    const page = await list(c.db, { uid: target.uid, cursor, limit });
    return json({ makers: page.makers, next_cursor: page.nextCursor });
  };
}

const putMeSocial: SocialHandler = async (c) => {
  const user = await c.user('account');
  const body = await readJsonBody(c.request, SMALL_BODY_BYTES).catch((error: unknown) => {
    if (error instanceof ApiError && error.code === 'too_large') throw error;
    return null;
  });
  const value =
    body !== null && typeof body === 'object' && !Array.isArray(body) ? (body as Record<string, unknown>).likes_public : undefined;
  if (typeof value !== 'boolean') throw new ApiError('invalid', 'Use true or false for likes_public.');
  await setLikesPublic(c.db, user.uid, value);
  return json({ likes_public: value });
};

const getFeed: SocialHandler = async (c) => {
  const query = parseFeedQuery(c.url.searchParams);
  if (query.tab === 'trending') {
    const feed = await trendingFeed(c.db, { kinds: query.kinds, limit: query.limit });
    return json({ items: feed.items, next_cursor: null, computed_at: new Date(feed.computedAt).toISOString() });
  }
  const user = await c.user('account');
  const feed = await followingFeed(c.db, { uid: user.uid, kinds: query.kinds, cursor: query.cursor, limit: query.limit });
  return json({ items: feed.items, next_cursor: feed.nextCursor });
};

export const PEOPLE_ROUTES: readonly SocialRoute[] = [
  { pattern: /^\/api\/v1\/makers\/([^/]+)\/social$/, methods: { GET: getMakerSocial } },
  { pattern: /^\/api\/v1\/makers\/([^/]+)\/follow$/, methods: { PUT: followHandler(true), DELETE: followHandler(false) } },
  { pattern: /^\/api\/v1\/makers\/([^/]+)\/followers$/, methods: { GET: followListHandler('followers') } },
  { pattern: /^\/api\/v1\/makers\/([^/]+)\/following$/, methods: { GET: followListHandler('following') } },
  { pattern: /^\/api\/v1\/me\/social$/, methods: { PUT: putMeSocial } },
  { pattern: /^\/api\/v1\/feed$/, methods: { GET: getFeed } },
];
