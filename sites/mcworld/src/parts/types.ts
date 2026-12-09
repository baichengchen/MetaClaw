// Types of the parts library (lane mcwparts DESIGN-PARTS.md sections 1.6 and 3.1). Types only.

import type { Bucket, Db, Item, ItemRow, UserRow } from '../store.ts';

export type ParamSlot = 'p1' | 'p2' | 'p3' | 'p4' | 'p5' | 'p6' | 'p7' | 'p8' | 'p9' | 'p10' | 'c1';

export type ParamSpec = {
  slot: ParamSlot;
  name: string;
  label: string;
  short: string;
  unit: string;
  control: 'range' | 'choice';
  min?: number;
  max?: number;
  step?: number | null;
  values?: (number | string)[];
  value_labels?: Record<string, string>;
  main: boolean;
};

export type PartFamily = {
  id: string;
  label: string;
  plural: string;
  description: string;
  ports: number;
  frequency: { start_hz: number; stop_hz: number; points: number };
  count: number;
  cover: { item_id: string; thumbnail: boolean; thumbnail_url?: string } | null;
  params: ParamSpec[];
  categories: string[];
  archive: { bytes: number; parts: number; built_at: string } | null;
  archive_downloads: number;
};

export type PartSummary = {
  family: string;
  number: number;
  category: string;
  ports: number;
  values: Record<string, number | string>;
  return_loss_worst_db: number;
  insertion_loss_worst_db: number;
};

export type PartEntry = { item: Item; part: PartSummary };

export type PartFacts = Record<string, unknown> & { schema: 'metahz.part-facts/1' };

export type PartFileSlot = 'parameters' | 'geometry' | 'plot';

export type PartDetail = PartSummary & {
  item_id: string;
  facts: PartFacts;
  files: { slot: PartFileSlot; file_name: string; bytes: number; content_type: string }[];
};

export type PartCounts = { total: number; category: Record<string, number>; choices: Record<string, Record<string, number>> };

/** What the parts routes need of the Worker: sign-in, administrators, download counting, the account view. */
export type PartsHost = {
  signedInUser(access: 'account' | 'contribute'): Promise<UserRow>;
  isAdmin(uid: string): boolean;
  countDownload(user: UserRow, item: ItemRow): Promise<{ counted: boolean; pointsAwarded: number }>;
  accountView(uid: string): Promise<unknown>;
};

export type PartsBase = { request: Request; url: URL; db: Db; bucket: Bucket; params: string[]; now: number };
export type PartsContext = PartsBase & { host: PartsHost };
export type PartsHandler = (c: PartsContext) => Promise<Response>;
export type PartsRoute = { pattern: RegExp; methods: Readonly<Record<string, PartsHandler>> };

/** A part_families row as stored (migration 0006). */
export type PartFamilyRow = {
  family: string;
  source_key: string;
  id_code: string;
  position: number;
  label: string;
  plural: string;
  description: string;
  ports: number;
  f_start_hz: number;
  f_stop_hz: number;
  f_points: number;
  params: string;
  categories: string;
  part_count: number;
  cover_item_id: string | null;
  cover_thumbnail?: number | null;
  cover_thumbnail_rev?: number | null;
  archive_key: string | null;
  archive_bytes: number | null;
  archive_parts: number | null;
  archive_built_at: number | null;
  archive_downloads: number;
  source_version: string;
  updated_at: number;
};
