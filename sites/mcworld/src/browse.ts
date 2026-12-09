import { KIND_CATALOG } from '../../../demos/metaRayBan_antenna/site/lib/mcworld/kind-catalog.ts';
import type { Db, Facets, ItemScope } from './store.ts';
import type { ListCursor, ListFilters, ListSort } from './validate.ts';

export const DAY_MS = 86_400_000;
type Entry = [
  owner: string, kind: string, license: string, tags: string[], featured: number | null,
  created: number, downloads: number, title: string, description: string, official: number,
];
export type BrowseEntry = { id: string; entry: Entry };

export async function browseEntries(db: Db, scope: ItemScope): Promise<BrowseEntry[]> {
  const sql = 'SELECT entries FROM browse_catalog';
  const stmt = scope === 'all' ? db.prepare(sql) : db.prepare(sql + ' WHERE library = ?').bind(Number(scope === 'parts'));
  const { results } = await stmt.all<{ entries: string }>();
  return results.flatMap(({ entries }) =>
    Object.entries(JSON.parse(entries) as Record<string, Entry>).map(([id, entry]) => ({ id, entry })));
}

export const browseFiltersActive = (f: ListFilters): boolean =>
  f.kinds.length > 0 || !!(f.tag || f.license || f.owner || f.official || f.featured || f.sinceDays !== null || f.q);

export async function ownerUid(db: Db, publicId: string): Promise<string | null> {
  const row = await db.prepare('SELECT uid FROM users WHERE public_id = ?').bind(publicId).first<{ uid: string }>();
  return row?.uid ?? null;
}

function asciiLower(value: string): string {
  return value.replace(/[A-Z]/g, (char) => char.toLowerCase());
}

const kindSearchNames = new Map(Object.values(KIND_CATALOG).map(({ id, label, plural }) =>
  [id, [asciiLower(label), asciiLower(plural)]] as const));

type Dimension = 'kind' | 'license' | 'tag' | 'official' | 'featured';

function missed(entry: Entry, f: ListFilters, owner: string | null, q: string | null, since: number | null): Dimension[] | null {
  const [uid, kind, license, tags, featured, created, , title, description, official] = entry;
  if ((f.owner && uid !== owner) || (since !== null && created < since)) return null;
  if (q && !title.includes(q) && !description.includes(q) && !JSON.stringify(tags).includes(q)
    && !kind.includes(q) && !kindSearchNames.get(kind)?.some((name) => name.includes(q))) return null;
  const dimensions: Dimension[] = [];
  if (f.kinds.length && !f.kinds.includes(kind)) dimensions.push('kind');
  if (f.license && f.license !== license) dimensions.push('license');
  if (f.tag && !tags.includes(f.tag)) dimensions.push('tag');
  if (f.official && official !== 1) dimensions.push('official');
  if (f.featured && featured === null) dimensions.push('featured');
  return dimensions;
}

export async function matchingEntries(
  db: Db, filters: ListFilters, scope: ItemScope, now: number,
): Promise<BrowseEntry[]> {
  const owner = filters.owner ? await ownerUid(db, filters.owner) : null;
  if (filters.owner && owner === null) return [];
  const q = filters.q && asciiLower(filters.q);
  const since = filters.sinceDays === null ? null : now - filters.sinceDays * DAY_MS;
  return (await browseEntries(db, scope)).filter(({ entry }) => missed(entry, filters, owner, q, since)?.length === 0);
}

const byId = (a: string, b: string): number => a === b ? 0 : a < b ? 1 : -1;

export function cursorFor({ id, entry }: BrowseEntry, sort: Exclude<ListSort, 'trending'>): ListCursor {
  if (sort === 'featured') return { sort, id, featuredAt: entry[4] ?? 0 };
  if (sort === 'popular') return { sort, id, downloads: entry[6], createdAt: entry[5] };
  return { sort, id, createdAt: entry[5] };
}

function compareCursor(a: ListCursor, b: ListCursor): number {
  if (a.sort === 'featured' && b.sort === 'featured') return b.featuredAt - a.featuredAt || byId(a.id, b.id);
  if (a.sort === 'featured' || b.sort === 'featured') throw new Error('Mismatched browse cursors.');
  if (a.sort === 'popular' && b.sort === 'popular' && a.downloads !== b.downloads) return b.downloads - a.downloads;
  return b.createdAt - a.createdAt || byId(a.id, b.id);
}

export function sortBrowse(
  rows: BrowseEntry[], sort: Exclude<ListSort, 'trending'>, after: ListCursor | null,
  recent?: ReadonlyMap<string, number>,
): BrowseEntry[] {
  return rows
    .filter((row) => (sort !== 'featured' || row.entry[4] !== null) && (!after || compareCursor(cursorFor(row, sort), after) > 0))
    .sort((a, b) => {
      if (sort === 'featured') return (b.entry[4] ?? 0) - (a.entry[4] ?? 0) || byId(a.id, b.id);
      if (sort === 'popular') {
        const rank = ((recent?.get(b.id) ?? 0) - (recent?.get(a.id) ?? 0)) || b.entry[6] - a.entry[6];
        if (rank) return rank;
      }
      return b.entry[5] - a.entry[5] || byId(a.id, b.id);
    });
}

export async function recentDownloads(db: Db, since: number): Promise<Map<string, number>> {
  const day = new Date(since).toISOString().slice(0, 10);
  const { results } = await db.prepare('SELECT events FROM browse_download_days WHERE day >= ?').bind(day).all<{ events: string }>();
  const out = new Map<string, number>();
  for (const row of results) {
    for (const [id, times] of Object.entries(JSON.parse(row.events) as Record<string, number[]>)) {
      const n = times.filter((time) => time >= since).length;
      if (n > 0) out.set(id, (out.get(id) ?? 0) + n);
    }
  }
  return out;
}

type CountRow = { dimension: string; value: string; n: number };
function emptyFacets(): Facets {
  return { total: 0, kinds: Object.create(null), licenses: Object.create(null), tags: [], official: 0, featured: 0 };
}

export async function browseFacets(db: Db, f: ListFilters, now: number, scope: ItemScope): Promise<Facets> {
  const out = emptyFacets();
  if (!browseFiltersActive(f)) {
    const library = scope === 'all' ? 2 : Number(scope === 'parts');
    const [counts, tags] = await Promise.all([
      db.prepare(`SELECT dimension, value, n FROM browse_counts WHERE library = ?
        AND dimension IN ('total', 'kind', 'license', 'official', 'featured') ORDER BY dimension, value`).bind(library).all<CountRow>(),
      db.prepare(`SELECT value AS tag, n AS count FROM browse_counts INDEXED BY browse_counts_rank
        WHERE library = ? AND dimension = 'tag' AND n > 0 ORDER BY n DESC, value LIMIT 40`).bind(library).all<Facets['tags'][number]>(),
    ]);
    for (const { dimension, value, n } of counts.results) {
      if (dimension === 'kind') out.kinds[value] = n;
      else if (dimension === 'license') out.licenses[value] = n;
      else if (dimension === 'total' || dimension === 'official' || dimension === 'featured') out[dimension] = n;
    }
    out.tags = tags.results;
    return out;
  }
  const owner = f.owner ? await ownerUid(db, f.owner) : null;
  if (f.owner && owner === null) return out;
  const q = f.q && asciiLower(f.q);
  const since = f.sinceDays === null ? null : now - f.sinceDays * DAY_MS;
  const tags = new Map<string, number>();
  for (const { entry } of await browseEntries(db, scope)) {
    const failure = missed(entry, f, owner, q, since);
    if (!failure || failure.length > 1) continue;
    const [only] = failure;
    const [, kind, license, itemTags, featured, , , , , official] = entry;
    if (!only) out.total += 1;
    if (!only || only === 'kind') out.kinds[kind] = (out.kinds[kind] ?? 0) + 1;
    if (!only || only === 'license') out.licenses[license] = (out.licenses[license] ?? 0) + 1;
    if (!only || only === 'tag') for (const tag of itemTags) tags.set(tag, (tags.get(tag) ?? 0) + 1);
    if ((!only || only === 'official') && official === 1) out.official += 1;
    if ((!only || only === 'featured') && featured !== null) out.featured += 1;
  }
  out.tags = [...tags].sort(([a, n], [b, m]) => m - n || byId(b, a)).slice(0, 40).map(([tag, count]) => ({ tag, count }));
  return out;
}
