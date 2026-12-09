// Types shared by the social layer (docs/architecture/mcworld.md section 13). Types only.

import type { Bucket, Db, Item, UserRow } from '../store.ts';
import type { RandomFill } from '../validate.ts';
import type { SocialStats } from './item-fields.ts';
export type { SocialStats } from './item-fields.ts';

/** What the router gives every handler, before the sign-in helpers are added. */
export type SocialBase = {
  request: Request;
  url: URL;
  db: Db;
  bucket: Bucket;
  params: string[];
  now: number;
  random: RandomFill | undefined;
};

/** What the Worker (or the test router) provides: sign-in, eligibility and administrators. */
export type SocialHost = {
  signedInUser(access: 'account' | 'contribute'): Promise<UserRow>;
  optionalUid(): Promise<string | null>;
  isAdmin(uid: string): boolean;
};

export type Access = 'account' | 'participate';

export type SocialUser = UserRow & { public_id: string | null; level: number };

export type SocialContext = SocialBase & {
  /** Signs in and checks eligibility; the default is 'participate'. */
  user(access?: Access): Promise<SocialUser>;
  viewerUid(): Promise<string | null>;
  isAdmin(uid: string): boolean;
};

export type SocialHandler = (c: SocialContext) => Promise<Response>;
export type SocialRoute = { pattern: RegExp; methods: Readonly<Record<string, SocialHandler>> };

export type MakerRef = { id: string | null; display_name: string; level: number };
export type SocialItem = Item & { stats: SocialStats };
export type SocialAction = 'like' | 'save' | 'comment' | 'make' | 'follow';
export type NotificationKind = 'comment' | 'reply' | 'make' | 'remix' | 'follow';

export type SocialUserRow = {
  uid: string;
  public_id: string | null;
  display_name: string;
  points: number;
  created_at: number;
  follower_count: number;
  following_count: number;
  likes_public: number;
};
