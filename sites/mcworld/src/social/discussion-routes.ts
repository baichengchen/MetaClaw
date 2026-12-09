// Routes of package s3-discussion (DESIGN-SOCIAL 2.4, 2.5, 2.11): comments, makes and their
// pictures, content reports and the administrator review of comments, makes and collections.

import { ApiError, json, readJsonBody } from '../http.ts';
import { isItemId, validateReportReason } from '../validate.ts';
import { addComment, deleteComment, getComment, listComments, listReplies, validateCommentBody } from './comments.ts';
import { isRowId, parseLimit, parseRowCursor, parseTimeCursor } from './cursor.ts';
import { readableItem, requirePublishedItem } from './items.ts';
import { CAPS } from './limits.ts';
import { NO_MAKE, addMake, deleteMake, getMake, getMakeRow, imageContentType, listMakerMakes, listMakes, validateMakeInput } from './makes.ts';
import {
  addContentReport,
  closeContentReport,
  listOpenContentReports,
  moderateCollection,
  moderateComment,
  moderateMake,
} from './moderation.ts';
import { makeImageKey, requireNewAccountWait, userByPublicId } from './store-core.ts';
import type { SocialContext, SocialHandler, SocialRoute, SocialUser } from './types.ts';

const SMALL_BODY = 16 * 1024;
const NO_ITEM = 'That MCItem does not exist.';
const NO_COMMENT = 'That comment does not exist.';
const NO_COLLECTION = 'That collection does not exist.';

function isPlainObject(value: unknown): value is Record<string, unknown> {
  return typeof value === 'object' && value !== null && !Array.isArray(value);
}

async function viewerOf(c: SocialContext): Promise<{ uid: string | null; admin: boolean }> {
  const uid = await c.viewerUid();
  return { uid, admin: uid !== null && c.isAdmin(uid) };
}

function commentIdParam(c: SocialContext): number {
  const raw = c.params[0];
  if (!isRowId(raw) || !Number.isSafeInteger(Number(raw))) throw new ApiError('not_found', NO_COMMENT);
  return Number(raw);
}

function makeIdParam(c: SocialContext): string {
  const raw = c.params[0];
  if (!isItemId(raw)) throw new ApiError('not_found', NO_MAKE);
  return raw;
}

async function readReason(c: SocialContext): Promise<string> {
  const body = await readJsonBody(c.request, SMALL_BODY);
  if (!isPlainObject(body)) throw new ApiError('invalid', 'The request body must be a JSON object.');
  return validateReportReason(body.reason);
}

async function requireAdminUser(c: SocialContext): Promise<SocialUser> {
  const user = await c.user('account');
  if (!c.isAdmin(user.uid)) throw new ApiError('forbidden', 'Only an administrator can do this.');
  return user;
}

// ---------------------------------------------------------------- comments

const getItemComments: SocialHandler = async (c) => {
  const viewer = await viewerOf(c);
  const item = await readableItem(c.db, c.params[0], viewer);
  if (!item) throw new ApiError('not_found', NO_ITEM);
  const limit = parseLimit(c.url.searchParams, 'list');
  const cursor = parseRowCursor(c.url.searchParams.get('cursor'));
  const { comments, nextCursor } = await listComments(c.db, { item, viewer, cursor, limit });
  const total = Number((item as unknown as { comment_count?: number }).comment_count ?? 0);
  return json({ comments, next_cursor: nextCursor, total });
};

const postItemComment: SocialHandler = async (c) => {
  const user = await c.user('participate');
  requireNewAccountWait(user, c.now, 'comment');
  const item = await requirePublishedItem(c.db, c.params[0]);
  const body = await readJsonBody(c.request, SMALL_BODY);
  if (!isPlainObject(body)) throw new ApiError('invalid', 'The request body must be a JSON object.');
  const text = validateCommentBody(body.body);
  let parentId: number | null = null;
  if (body.parent_id !== undefined && body.parent_id !== null) {
    const raw = body.parent_id;
    const value = typeof raw === 'number' ? raw : typeof raw === 'string' && isRowId(raw) ? Number(raw) : NaN;
    if (!Number.isSafeInteger(value) || value < 1) throw new ApiError('invalid', 'The parent comment id is not valid.');
    parentId = value;
  }
  const { comment, commentCount } = await addComment(c.db, { item, user, body: text, parentId, now: c.now });
  return json({ comment, comment_count: commentCount }, 201);
};

const deleteOneComment: SocialHandler = async (c) => {
  const user = await c.user('participate');
  const id = commentIdParam(c);
  const { commentCount } = await deleteComment(c.db, { id, user, admin: c.isAdmin(user.uid), now: c.now });
  return json({ ok: true, comment_count: commentCount });
};

const getCommentReplies: SocialHandler = async (c) => {
  const viewer = await viewerOf(c);
  const id = commentIdParam(c);
  const parent = await getComment(c.db, id);
  if (!parent || parent.parent_id !== null) throw new ApiError('not_found', NO_COMMENT);
  const item = await readableItem(c.db, parent.item_id, viewer);
  if (!item) throw new ApiError('not_found', NO_COMMENT);
  const limit = parseLimit(c.url.searchParams, 'list');
  const cursor = parseRowCursor(c.url.searchParams.get('cursor'));
  const { replies, nextCursor } = await listReplies(c.db, { parentId: id, ownerUid: item.owner_uid, viewer, cursor, limit });
  return json({ replies, next_cursor: nextCursor });
};

const postCommentReport: SocialHandler = async (c) => {
  const user = await c.user('participate');
  const id = commentIdParam(c);
  const reason = await readReason(c);
  if (!await addContentReport(c.db, { type: 'comment', targetId: String(id), uid: user.uid, reason, now: c.now })) {
    throw new ApiError('not_found', NO_COMMENT);
  }
  return json({ ok: true });
};

// ---------------------------------------------------------------- makes

const getItemMakes: SocialHandler = async (c) => {
  const viewer = await viewerOf(c);
  const item = await readableItem(c.db, c.params[0], viewer);
  if (!item) throw new ApiError('not_found', NO_ITEM);
  const limit = parseLimit(c.url.searchParams, 'list');
  const cursor = parseTimeCursor(c.url.searchParams.get('cursor'), 'item');
  const { makes, nextCursor, summary } = await listMakes(c.db, { item, viewer, cursor, limit });
  return json({ makes, next_cursor: nextCursor, summary });
};

const postItemMake: SocialHandler = async (c) => {
  const user = await c.user('participate');
  requireNewAccountWait(user, c.now, 'make');
  const item = await requirePublishedItem(c.db, c.params[0]);
  const body = await readJsonBody(c.request, CAPS.makeBodyBytes);
  const input = validateMakeInput(body);
  const { make, makeCount, pointsAwarded } = await addMake(c.db, c.bucket, { item, user, input, now: c.now, random: c.random });
  return json({ make, make_count: makeCount, points_awarded: pointsAwarded }, 201);
};

const getOneMake: SocialHandler = async (c) => {
  const viewer = await viewerOf(c);
  const make = await getMake(c.db, { id: makeIdParam(c), viewer });
  if (!make) throw new ApiError('not_found', NO_MAKE);
  return json({ make });
};

const deleteOneMake: SocialHandler = async (c) => {
  const user = await c.user('participate');
  const id = makeIdParam(c);
  const { makeCount } = await deleteMake(c.db, c.bucket, { id, user, admin: c.isAdmin(user.uid), now: c.now });
  return json({ ok: true, make_count: makeCount });
};

const getMakeImage: SocialHandler = async (c) => {
  const id = makeIdParam(c);
  const row = await getMakeRow(c.db, id);
  if (!row || row.status !== 'visible' || row.item_status !== 'published') throw new ApiError('not_found', NO_MAKE);
  const type = row.image_type;
  if (type !== 'png' && type !== 'jpeg' && type !== 'webp') throw new ApiError('not_found', 'That make has no picture.');
  const stored = await c.bucket.get(makeImageKey(id, type));
  if (!stored) throw new ApiError('not_found', 'That make has no picture.');
  const bytes = await stored.arrayBuffer();
  return new Response(bytes, {
    status: 200,
    headers: {
      'Content-Type': imageContentType(type),
      'Content-Security-Policy': "default-src 'none'; sandbox",
      'X-Content-Type-Options': 'nosniff',
      'Referrer-Policy': 'no-referrer',
      'Cache-Control': 'public, max-age=300',
      'Content-Disposition': 'inline',
    },
  });
};

const postMakeReport: SocialHandler = async (c) => {
  const user = await c.user('participate');
  const id = makeIdParam(c);
  const reason = await readReason(c);
  if (!await addContentReport(c.db, { type: 'make', targetId: id, uid: user.uid, reason, now: c.now })) {
    throw new ApiError('not_found', NO_MAKE);
  }
  return json({ ok: true });
};

const postCollectionReport: SocialHandler = async (c) => {
  const user = await c.user('participate');
  const raw = c.params[0];
  if (!isRowId(raw) || !Number.isSafeInteger(Number(raw))) throw new ApiError('not_found', NO_COLLECTION);
  const reason = await readReason(c);
  if (!await addContentReport(c.db, { type: 'collection', targetId: raw, uid: user.uid, reason, now: c.now })) {
    throw new ApiError('not_found', NO_COLLECTION);
  }
  return json({ ok: true });
};

const getMakerMakes: SocialHandler = async (c) => {
  const viewer = await viewerOf(c);
  const maker = await userByPublicId(c.db, c.params[0]);
  if (!maker) throw new ApiError('not_found', 'That maker does not exist.');
  const limit = parseLimit(c.url.searchParams, 'list');
  const cursor = parseTimeCursor(c.url.searchParams.get('cursor'), 'item');
  const { makes, nextCursor } = await listMakerMakes(c.db, { uid: maker.uid, viewer, cursor, limit });
  return json({ makes, next_cursor: nextCursor });
};

// ---------------------------------------------------------------- administrators

const REPORT_ID = /^[1-9][0-9]{0,15}$/;

const getContentReports: SocialHandler = async (c) => {
  await requireAdminUser(c);
  const limitRaw = c.url.searchParams.get('limit');
  const limit = limitRaw === null ? 50 : Number(limitRaw);
  if ((limitRaw !== null && !/^\d+$/.test(limitRaw)) || limit < 1 || limit > 100) {
    throw new ApiError('invalid', 'Use a limit from 1 to 100.');
  }
  const cursorRaw = c.url.searchParams.get('cursor');
  if (cursorRaw !== null && !REPORT_ID.test(cursorRaw)) throw new ApiError('invalid', 'That page address is not valid.');
  const { reports, nextCursor } = await listOpenContentReports(c.db, { cursor: cursorRaw === null ? null : Number(cursorRaw), limit });
  return json({ reports, next_cursor: nextCursor });
};

const postContentReport: SocialHandler = async (c) => {
  const admin = await requireAdminUser(c);
  const [rid, action] = c.params;
  const resolution = action === 'resolve' ? 'resolved' : 'dismissed';
  if (!REPORT_ID.test(rid) || !(await closeContentReport(c.db, { id: Number(rid), resolution, by: admin.uid, now: c.now }))) {
    throw new ApiError('not_found', 'That report is not open.');
  }
  return json({ ok: true, resolution });
};

const postAdminComment: SocialHandler = async (c) => {
  const admin = await requireAdminUser(c);
  const id = commentIdParam(c);
  const action = c.params[1] as 'hide' | 'restore' | 'remove';
  const status = await moderateComment(c.db, { id, action, by: admin.uid, now: c.now });
  return json({ ok: true, status });
};

const postAdminMake: SocialHandler = async (c) => {
  const admin = await requireAdminUser(c);
  const id = makeIdParam(c);
  const action = c.params[1] as 'hide' | 'restore' | 'remove';
  const status = await moderateMake(c.db, c.bucket, { id, action, by: admin.uid, now: c.now });
  return json({ ok: true, status });
};

const postAdminCollection: SocialHandler = async (c) => {
  const admin = await requireAdminUser(c);
  const raw = c.params[0];
  if (!isRowId(raw) || !Number.isSafeInteger(Number(raw))) throw new ApiError('not_found', NO_COLLECTION);
  const action = c.params[1] as 'hide' | 'restore';
  const status = await moderateCollection(c.db, { id: Number(raw), action, by: admin.uid, now: c.now });
  return json({ ok: true, status });
};

export const DISCUSSION_ROUTES: readonly SocialRoute[] = [
  { pattern: /^\/api\/v1\/items\/([^/]+)\/comments$/, methods: { GET: getItemComments, POST: postItemComment } },
  { pattern: /^\/api\/v1\/comments\/([^/]+)$/, methods: { DELETE: deleteOneComment } },
  { pattern: /^\/api\/v1\/comments\/([^/]+)\/replies$/, methods: { GET: getCommentReplies } },
  { pattern: /^\/api\/v1\/comments\/([^/]+)\/report$/, methods: { POST: postCommentReport } },
  { pattern: /^\/api\/v1\/items\/([^/]+)\/makes$/, methods: { GET: getItemMakes, POST: postItemMake } },
  { pattern: /^\/api\/v1\/makes\/([^/]+)$/, methods: { GET: getOneMake, DELETE: deleteOneMake } },
  { pattern: /^\/api\/v1\/makes\/([^/]+)\/image$/, methods: { GET: getMakeImage } },
  { pattern: /^\/api\/v1\/makes\/([^/]+)\/report$/, methods: { POST: postMakeReport } },
  { pattern: /^\/api\/v1\/collections\/([^/]+)\/report$/, methods: { POST: postCollectionReport } },
  { pattern: /^\/api\/v1\/makers\/([^/]+)\/makes$/, methods: { GET: getMakerMakes } },
  { pattern: /^\/api\/v1\/admin\/content-reports$/, methods: { GET: getContentReports } },
  { pattern: /^\/api\/v1\/admin\/content-reports\/([^/]+)\/(resolve|dismiss)$/, methods: { POST: postContentReport } },
  { pattern: /^\/api\/v1\/admin\/comments\/([^/]+)\/(hide|restore|remove)$/, methods: { POST: postAdminComment } },
  { pattern: /^\/api\/v1\/admin\/makes\/([^/]+)\/(hide|restore|remove)$/, methods: { POST: postAdminMake } },
  { pattern: /^\/api\/v1\/admin\/collections\/([^/]+)\/(hide|restore)$/, methods: { POST: postAdminCollection } },
];
