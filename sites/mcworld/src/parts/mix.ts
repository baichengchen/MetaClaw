// The feed rule of the parts library (DESIGN-PARTS 3.4): listings exclude parts, show only parts,
// include them, or cap them at one part in every eight positions (P2).

import { ApiError } from '../http.ts';
import type { Db, Facets, ItemRow } from '../store.ts';
import { encodeCursor, parseListQuery } from '../validate.ts';
import type { ListCursor, ListFilters, ListQuery } from '../validate.ts';

export type PartsScope = 'include' | 'exclude' | 'only' | 'cap';
export type ItemScopeArg = 'all' | 'community' | 'parts';
export type ScopedListFn = (db: Db, query: ListQuery, now: number, scope: ItemScopeArg) => Promise<{ rows: ItemRow[]; nextCursor: string | null }>;
export type ScopedFacetsFn = (db: Db, query: ListFilters, now: number, scope: ItemScopeArg) => Promise<Facets>;

/** A part may take every CAP_EVERY-th position of a capped page, never another. */
export const CAP_EVERY = 8;

const SCOPES: readonly PartsScope[] = ['include', 'exclude', 'only', 'cap'];

export function parsePartsScope(params: URLSearchParams, fallback: PartsScope): PartsScope {
  const raw = params.get('parts');
  if (raw === null) return fallback;
  if (!(SCOPES as readonly string[]).includes(raw)) throw new ApiError('invalid', 'Use parts=include, exclude, only or cap.');
  return raw as PartsScope;
}

/**
 * Rule P2: position k (1-based) takes the next part only when k is a multiple of 8, a part is left
 * and positions 1..k-1 are filled; every other position takes the next community item; the page
 * ends when the community items end.
 */
export function mixCapped<T>(community: readonly T[], parts: readonly T[], limit: number): { page: T[]; usedCommunity: number; usedParts: number } {
  const page: T[] = [];
  let c = 0;
  let p = 0;
  for (let k = 1; k <= limit; k += 1) {
    if (k % CAP_EVERY === 0 && p < parts.length && page.length === k - 1) {
      page.push(parts[p]);
      p += 1;
    } else if (c < community.length) {
      page.push(community[c]);
      c += 1;
    } else {
      break;
    }
  }
  return { page, usedCommunity: c, usedParts: p };
}

function cursorOf(query: ListQuery, row: ItemRow): string | null {
  let cursor: ListCursor;
  if (query.sort === 'trending') return null;
  if (query.sort === 'popular') cursor = { sort: 'popular', downloads: Number(row.downloads), createdAt: Number(row.created_at), id: row.id };
  else if (query.sort === 'featured') cursor = { sort: 'featured', featuredAt: Number(row.featured_at), id: row.id };
  else cursor = { sort: 'new', createdAt: Number(row.created_at), id: row.id };
  return encodeCursor(cursor);
}

/** The listing query of the params with another cursor (validated by parseListQuery itself). */
function queryWithCursor(params: URLSearchParams, cursor: string | null): ListQuery {
  const copy = new URLSearchParams(params);
  if (cursor === null) copy.delete('cursor');
  else copy.set('cursor', cursor);
  return parseListQuery(copy);
}

export async function listScoped(
  db: Db,
  params: URLSearchParams,
  scope: Exclude<PartsScope, 'include'>,
  now: number,
  list: ScopedListFn,
): Promise<{ rows: ItemRow[]; nextCursor: string | null }> {
  if (scope === 'exclude') return list(db, parseListQuery(params), now, 'community');
  if (scope === 'only') return list(db, parseListQuery(params), now, 'parts');
  const raw = params.get('cursor');
  let communityCursor: string | null = null;
  let partsCursor: string | null = null;
  if (raw && raw.startsWith('x~')) {
    const m = /^x~([^~]+)~([^~]+)$/.exec(raw);
    if (!m) throw new ApiError('invalid', 'The page cursor is not valid.');
    communityCursor = m[1] === '-' ? null : m[1];
    partsCursor = m[2] === '-' ? null : m[2];
  } else if (raw) {
    communityCursor = raw;
  }
  const communityQuery = queryWithCursor(params, communityCursor);
  const partsQuery = queryWithCursor(params, partsCursor);
  const partsLimit = Math.floor(communityQuery.limit / CAP_EVERY);
  const [community, parts] = await Promise.all([
    list(db, communityQuery, now, 'community'),
    partsLimit > 0 ? list(db, { ...partsQuery, limit: partsLimit }, now, 'parts') : Promise.resolve({ rows: [] as ItemRow[], nextCursor: null }),
  ]);
  const { page, usedCommunity, usedParts } = mixCapped(community.rows, parts.rows, communityQuery.limit);
  let nextCursor: string | null = null;
  const communityLeft = usedCommunity < community.rows.length || community.nextCursor !== null;
  if (communityQuery.sort !== 'trending' && communityLeft && usedCommunity > 0) {
    const c = cursorOf(communityQuery, community.rows[usedCommunity - 1]);
    const p = usedParts > 0 ? cursorOf(partsQuery, parts.rows[usedParts - 1]) : partsCursor;
    // No part shown yet and none passed: today's plain cursor, which applies to the community stream
    // only and keeps the cursor format of a feed without parts unchanged.
    if (c) nextCursor = p === null ? c : `x~${c}~${p}`;
  }
  return { rows: page, nextCursor };
}

export async function scopedFacets(db: Db, filters: ListFilters, scope: PartsScope, now: number, facetsFn: ScopedFacetsFn): Promise<Facets> {
  const arg: ItemScopeArg = scope === 'only' ? 'parts' : scope === 'include' ? 'all' : 'community';
  return facetsFn(db, filters, now, arg);
}
