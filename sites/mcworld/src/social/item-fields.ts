// Social counters of an item row (migration 0005). Pure, with no runtime import, so store.ts can
// import it without a cycle.

export type SocialStats = { likes: number; saves: number; comments: number; makes: number; remixes: number };

export type SocialRowFields = {
  like_count?: number;
  save_count?: number;
  comment_count?: number;
  make_count?: number;
  remix_count?: number;
};

export function socialStats(row: SocialRowFields): SocialStats {
  return {
    likes: Number(row.like_count ?? 0),
    saves: Number(row.save_count ?? 0),
    comments: Number(row.comment_count ?? 0),
    makes: Number(row.make_count ?? 0),
    remixes: Number(row.remix_count ?? 0),
  };
}

/** Adds `stats` when the row was read with the social columns; returns the same object. */
export function applySocialFields<T extends object>(item: T, row: SocialRowFields): T & { stats?: SocialStats } {
  const out = item as T & { stats?: SocialStats };
  if (row.like_count !== undefined) out.stats = socialStats(row);
  return out;
}
