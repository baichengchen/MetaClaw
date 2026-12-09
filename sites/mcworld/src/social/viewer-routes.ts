// Routes of package s5-viewer (DESIGN-SOCIAL 2.6, 2.10): the Remixes tab, the social state of an
// item, the viewer's card states and notifications.

import { ApiError, json, readJsonBody } from '../http.ts';
import { parseLimit, parseRowCursor, parseTimeCursor } from './cursor.ts';
import { readableItem } from './items.ts';
import { listNotifications, markRead, unreadCount } from './notifications.ts';
import { listRemixes } from './remix.ts';
import type { SocialContext, SocialHandler, SocialRoute } from './types.ts';
import { itemSocial, itemStates, parseIdList } from './viewer.ts';

const READ_BODY_BYTES = 1024;
const BAD_UP_TO = 'Send up_to as a notification id.';

async function viewerOf(c: SocialContext): Promise<{ uid: string | null; admin: boolean }> {
  const uid = await c.viewerUid();
  return { uid, admin: uid !== null && c.isAdmin(uid) };
}

const getRemixes: SocialHandler = async (c) => {
  const parent = await readableItem(c.db, c.params[0] ?? '', await viewerOf(c));
  if (!parent) throw new ApiError('not_found', 'That MCItem does not exist.');
  const limit = parseLimit(c.url.searchParams, 'items');
  const cursor = parseTimeCursor(c.url.searchParams.get('cursor'), 'item');
  const page = await listRemixes(c.db, { parentId: parent.id, cursor, limit });
  return json({ items: page.items, next_cursor: page.nextCursor });
};

const getItemSocial: SocialHandler = async (c) => {
  const viewer = await viewerOf(c);
  const item = await readableItem(c.db, c.params[0] ?? '', viewer);
  if (!item) throw new ApiError('not_found', 'That MCItem does not exist.');
  return json(await itemSocial(c.db, { item, viewerUid: viewer.uid }));
};

const getItemStates: SocialHandler = async (c) => {
  const user = await c.user('account');
  const ids = parseIdList(c.url.searchParams.get('ids'));
  return json({ states: await itemStates(c.db, { uid: user.uid, ids }) });
};

const getNotifications: SocialHandler = async (c) => {
  const user = await c.user('account');
  const limit = parseLimit(c.url.searchParams, 'list');
  const cursor = parseRowCursor(c.url.searchParams.get('cursor'));
  const page = await listNotifications(c.db, { uid: user.uid, cursor, limit });
  return json({ notifications: page.notifications, unread: page.unread, next_cursor: page.nextCursor });
};

const getUnread: SocialHandler = async (c) => {
  const user = await c.user('account');
  return json({ unread: await unreadCount(c.db, user.uid) });
};

const postRead: SocialHandler = async (c) => {
  const user = await c.user('account');
  let body: unknown;
  try {
    body = await readJsonBody(c.request, READ_BODY_BYTES);
  } catch (error) {
    if (error instanceof ApiError && error.code === 'invalid') throw new ApiError('invalid', BAD_UP_TO);
    throw error;
  }
  const upTo = body !== null && typeof body === 'object' && !Array.isArray(body) ? (body as Record<string, unknown>).up_to : undefined;
  if (typeof upTo !== 'number' || !Number.isSafeInteger(upTo) || upTo < 1) throw new ApiError('invalid', BAD_UP_TO);
  const unread = await markRead(c.db, { uid: user.uid, upTo, now: c.now });
  return json({ ok: true, unread });
};

export const VIEWER_ROUTES: readonly SocialRoute[] = [
  { pattern: /^\/api\/v1\/items\/([^/]+)\/remixes$/, methods: { GET: getRemixes } },
  { pattern: /^\/api\/v1\/items\/([^/]+)\/social$/, methods: { GET: getItemSocial } },
  { pattern: /^\/api\/v1\/me\/item-states$/, methods: { GET: getItemStates } },
  { pattern: /^\/api\/v1\/me\/notifications$/, methods: { GET: getNotifications } },
  { pattern: /^\/api\/v1\/me\/notifications\/unread$/, methods: { GET: getUnread } },
  { pattern: /^\/api\/v1\/me\/notifications\/read$/, methods: { POST: postRead } },
];
