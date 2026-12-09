// Trending ranks are built on the scheduled event. GETs only read its top IDs.

import { ApiError } from '../http.ts';
import { browseEntries, cursorFor, sortBrowse } from '../browse.ts';
import { itemsByIds } from '../store.ts';
import type { Db } from '../store.ts';
import { MAX_LIST_KINDS, encodeCursor, kindRule, parseCursor } from '../validate.ts';
import type { ListCursor } from '../validate.ts';
import { parseLimit } from './cursor.ts';
import { toSocialItem } from './items.ts';
import { TRENDING, decayFactors } from './limits.ts';
import type { SocialItem } from './types.ts';

const DAY_MS = 86_400_000;

export type FeedQuery = { tab: 'trending' | 'following'; kinds: string[]; limit: number; cursor: ListCursor | null };

export function parseFeedQuery(params: URLSearchParams): FeedQuery {
  const tabRaw = params.get('tab');
  if (tabRaw !== 'trending' && tabRaw !== 'following') throw new ApiError('invalid', 'The feed must be trending or following.');
  const tab: 'trending' | 'following' = tabRaw;
  const kinds: string[] = [];
  const kindRaw = params.get('kind');
  if (kindRaw) {
    for (const part of kindRaw.split(',')) {
      if (!kindRule(part)) throw new ApiError('invalid', 'The kind of design is not supported.');
      if (!kinds.includes(part)) kinds.push(part);
    }
    if (kinds.length > MAX_LIST_KINDS) throw new ApiError('invalid', `Choose at most ${MAX_LIST_KINDS} kinds.`);
  }
  const limit = parseLimit(params, 'items');
  const cursorRaw = params.get('cursor');
  let cursor: ListCursor | null = null;
  if (cursorRaw !== null) {
    if (tab === 'trending') throw new ApiError('invalid', 'The page cursor is not valid.');
    cursor = parseCursor(cursorRaw, 'new');
  }
  return { tab, kinds, limit, cursor };
}

/** Publishes a complete bounded snapshot in one statement. */
export async function refreshTrendingIfStale(db: Db, now: number): Promise<boolean> {
  const last = await db.prepare('SELECT computed_at FROM browse_trending WHERE key = 1').first<{ computed_at: number }>();
  if (last && last.computed_at > now - TRENDING.refreshMs) return false;

  const since = now - TRENDING.windowDays * DAY_MS;
  const w = TRENDING.weights;
  // Events of the last 14 days: likes; saves (the first entry of an account for an item, never the
  // owner's); downloads (already one per account, item and day, never the owner); visible makes not
  // by the owner. Each event weighs weight x 0.5^(d / 3), d its age in whole days, read from the
  // bound array. Only published items are scored.
  const outcome = await db
      .prepare(
        `WITH scores AS (
         SELECT e.item_id, it.kind,
                SUM(e.w * json_extract(?, '$[' || CAST((? - e.t) / ${DAY_MS} AS INTEGER) || ']')) AS score
         FROM (
           SELECT l.item_id AS item_id, l.created_at AS t, ? AS w
             FROM likes l WHERE l.created_at > ? AND l.created_at <= ?
           UNION ALL
           SELECT ci.item_id, ci.added_at, ?
             FROM collection_items ci INDEXED BY collection_items_recent CROSS JOIN items oi ON oi.id = ci.item_id
             WHERE ci.added_at > ? AND ci.added_at <= ? AND ci.owner_uid != oi.owner_uid
               AND NOT EXISTS (SELECT 1 FROM collection_items c2
                 WHERE c2.item_id = ci.item_id AND c2.owner_uid = ci.owner_uid
                   AND (c2.added_at < ci.added_at OR (c2.added_at = ci.added_at AND c2.collection_id < ci.collection_id)))
           UNION ALL
           SELECT d.item_id, d.created_at, ?
             FROM download_events d WHERE d.created_at > ? AND d.created_at <= ?
           UNION ALL
           SELECT m.item_id, m.created_at, ?
             FROM makes m INDEXED BY makes_recent CROSS JOIN items mi ON mi.id = m.item_id
             WHERE m.created_at > ? AND m.created_at <= ? AND m.status = 'visible' AND m.author_uid != mi.owner_uid
         ) e
         CROSS JOIN items it ON it.id = e.item_id AND it.status = 'published'
         GROUP BY e.item_id
         HAVING score > 0
         ), ranked AS (
           SELECT *, ROW_NUMBER() OVER (PARTITION BY kind ORDER BY score DESC, item_id DESC) AS position FROM scores
         )
         INSERT INTO browse_trending (key, computed_at, ranks)
         SELECT 1, ?, json_group_array(json_array(item_id, kind, score))
         FROM ranked WHERE position <= 96
         ON CONFLICT(key) DO UPDATE SET computed_at = excluded.computed_at, ranks = excluded.ranks
           WHERE browse_trending.computed_at <= excluded.computed_at - ${TRENDING.refreshMs}`,
      )
      .bind(
        JSON.stringify(decayFactors()),
        now,
        w.like,
        since,
        now,
        w.save,
        since,
        now,
        w.download,
        since,
        now,
        w.make,
        since,
        now,
        now,
      ).run();
  return Number(outcome.meta.changes) === 1;
}

type Rank = [id: string, kind: string, score: number];
const compareRank = ([a, , x]: Rank, [b, , y]: Rank): number => y - x || (a === b ? 0 : a < b ? 1 : -1);

export async function trendingFeed(db: Db, a: { kinds: string[]; limit: number }): Promise<{ items: SocialItem[]; computedAt: number }> {
  const snapshot = await db.prepare('SELECT computed_at, ranks FROM browse_trending WHERE key = 1')
    .first<{ computed_at: number; ranks: string }>();
  if (!snapshot) return { items: [], computedAt: 0 };
  const ranks = (JSON.parse(snapshot.ranks) as Rank[])
    .filter(([, kind]) => a.kinds.length === 0 || a.kinds.includes(kind))
    .sort(compareRank);
  const ids = ranks.slice(0, a.limit * 2).map(([id]) => id);
  const rows = await itemsByIds(db, ids);
  return { items: rows.slice(0, a.limit).map(toSocialItem), computedAt: snapshot.computed_at };
}

/** Published items of the accounts the viewer follows, newest first. */
export async function followingFeed(
  db: Db, a: { uid: string; kinds: string[]; cursor: ListCursor | null; limit: number },
): Promise<{ items: SocialItem[]; nextCursor: string | null }> {
  const row = await db.prepare('SELECT following FROM browse_follows WHERE uid = ?').bind(a.uid).first<{ following: string }>();
  if (!row) return { items: [], nextCursor: null };
  const following = JSON.parse(row.following) as Record<string, number>;
  if (Object.keys(following).length === 0) return { items: [], nextCursor: null };
  const entries = (await browseEntries(db, 'all')).filter(({ entry }) =>
    Object.hasOwn(following, entry[0]) && (a.kinds.length === 0 || a.kinds.includes(entry[1])));
  const selected = sortBrowse(entries, 'new', a.cursor).slice(0, a.limit + 1);
  const page = selected.slice(0, a.limit);
  const rows = await itemsByIds(db, page.map(({ id }) => id));
  const nextCursor = selected.length > a.limit ? encodeCursor(cursorFor(page[page.length - 1], 'new')) : null;
  return { items: rows.map(toSocialItem), nextCursor };
}
