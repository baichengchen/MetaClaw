// Routes of likes, saves and collections (DESIGN-SOCIAL 2.2, 2.3): COLLECTION_ROUTES.

import { ApiError, json, readJsonBody } from '../http.ts';
import { blockText, isItemId, lineText } from '../validate.ts';
import {
  addToCollection,
  collectionNotFound,
  collectionView,
  createCollection,
  deleteCollection,
  listCollectionItems,
  listLikedItems,
  listMyCollections,
  listPublicCollections,
  readCollection,
  removeFromCollection,
  updateCollection,
} from './collections.ts';
import type { CollectionRow } from './collections.ts';
import { isRowId, parseLimit, parseTimeCursor } from './cursor.ts';
import { setLike, setSave } from './likes.ts';
import { TEXT_LIMITS } from './limits.ts';
import { userByPublicId } from './store-core.ts';
import type { SocialContext, SocialHandler, SocialRoute, SocialUser } from './types.ts';

const BODY_BYTES = 8 * 1024;
const FORBIDDEN_KEYS = new Set(['__proto__', 'constructor', 'prototype']);

function itemNotFound(): ApiError {
  return new ApiError('not_found', 'That MCItem does not exist.');
}

function itemParam(c: SocialContext, index: number): string {
  const id = c.params[index] ?? '';
  if (!isItemId(id)) throw itemNotFound();
  return id;
}

function collectionParam(c: SocialContext, index: number): number {
  const raw = c.params[index] ?? '';
  if (!isRowId(raw)) throw collectionNotFound();
  const id = Number(raw);
  if (!Number.isSafeInteger(id)) throw collectionNotFound();
  return id;
}

/** A JSON object body with none of the prototype keys. */
async function objectBody(c: SocialContext): Promise<Record<string, unknown>> {
  const body = await readJsonBody(c.request, BODY_BYTES);
  if (body === null || typeof body !== 'object' || Array.isArray(body)) {
    throw new ApiError('invalid', 'The request body must be a JSON object.');
  }
  for (const key of Object.keys(body)) {
    if (FORBIDDEN_KEYS.has(key)) throw new ApiError('invalid', `The key "${key}" is not allowed.`);
  }
  return body as Record<string, unknown>;
}

function has(body: Record<string, unknown>, key: string): boolean {
  return Object.prototype.hasOwnProperty.call(body, key);
}

function nameOf(value: unknown): string {
  return lineText(value, 'name', 1, TEXT_LIMITS.collectionName);
}

function descriptionOf(value: unknown): string {
  return blockText(value, 'description', 0, TEXT_LIMITS.collectionDescription);
}

function publicOf(value: unknown): boolean {
  if (typeof value !== 'boolean') throw new ApiError('invalid', 'Use true or false for is_public.');
  return value;
}

/** The collection for a change by its owner: private ones of others are unknown, public ones forbidden. */
async function ownedCollection(c: SocialContext, user: SocialUser, id: number): Promise<CollectionRow> {
  const row = await readCollection(c.db, id, user.uid);
  if (!row) throw collectionNotFound();
  if (row.owner_uid !== user.uid) throw new ApiError('forbidden', 'Only the owner can change this collection.');
  return row;
}

async function makerParam(c: SocialContext) {
  const maker = await userByPublicId(c.db, c.params[0] ?? '');
  if (!maker) throw new ApiError('not_found', 'That maker does not exist.');
  return maker;
}

// ---------------------------------------------------------------- likes and saves

const putLike: SocialHandler = async (c) => {
  const user = await c.user();
  const itemId = itemParam(c, 0);
  return json(await setLike(c.db, { user, itemId, now: c.now, liked: true }));
};

const deleteLike: SocialHandler = async (c) => {
  const user = await c.user();
  const itemId = itemParam(c, 0);
  return json(await setLike(c.db, { user, itemId, now: c.now, liked: false }));
};

async function saveAnswer(c: SocialContext, saved: boolean): Promise<Response> {
  const user = await c.user();
  const itemId = itemParam(c, 0);
  const out = await setSave(c.db, { user, itemId, now: c.now, saved });
  return json({ saved: out.saved, saves: out.saves, collection_ids: out.collectionIds });
}

const putSave: SocialHandler = (c) => saveAnswer(c, true);
const deleteSave: SocialHandler = (c) => saveAnswer(c, false);

// ---------------------------------------------------------------- the viewer's collections

const getMyCollections: SocialHandler = async (c) => {
  const user = await c.user('account');
  const item = c.url.searchParams.get('item');
  if (item !== null && !isItemId(item)) throw itemNotFound();
  return json({ collections: await listMyCollections(c.db, user.uid, item) });
};

const postMyCollection: SocialHandler = async (c) => {
  const user = await c.user();
  const body = await objectBody(c);
  const name = nameOf(body.name);
  const description = has(body, 'description') ? descriptionOf(body.description) : '';
  const isPublic = has(body, 'is_public') ? publicOf(body.is_public) : false;
  const collection = await createCollection(c.db, { user, name, description, isPublic, now: c.now });
  return json({ collection }, 201);
};

// ---------------------------------------------------------------- one collection

const getCollection: SocialHandler = async (c) => {
  const id = collectionParam(c, 0);
  const cursor = parseTimeCursor(c.url.searchParams.get('cursor'), 'item');
  const limit = parseLimit(c.url.searchParams, 'items');
  const viewer = await c.viewerUid();
  const row = await readCollection(c.db, id, viewer);
  if (!row) throw collectionNotFound();
  const page = await listCollectionItems(c.db, id, cursor, limit);
  return json({ collection: await collectionView(c.db, row, viewer), items: page.items, next_cursor: page.nextCursor });
};

const patchCollection: SocialHandler = async (c) => {
  const user = await c.user();
  const id = collectionParam(c, 0);
  const row = await ownedCollection(c, user, id);
  const body = await objectBody(c);
  const change: { name?: string; description?: string; isPublic?: boolean } = {};
  if (has(body, 'name')) change.name = nameOf(body.name);
  if (has(body, 'description')) change.description = descriptionOf(body.description);
  if (has(body, 'is_public')) change.isPublic = publicOf(body.is_public);
  if (change.name === undefined && change.description === undefined && change.isPublic === undefined) {
    throw new ApiError('invalid', 'Send a name, a description or is_public.');
  }
  return json({ collection: await updateCollection(c.db, { row, ...change, now: c.now }) });
};

const removeCollection: SocialHandler = async (c) => {
  const user = await c.user();
  const id = collectionParam(c, 0);
  const row = await ownedCollection(c, user, id);
  await deleteCollection(c.db, row);
  return json({ ok: true });
};

const putCollectionItem: SocialHandler = async (c) => {
  const user = await c.user();
  const id = collectionParam(c, 0);
  const row = await ownedCollection(c, user, id);
  const itemId = itemParam(c, 1);
  const { saves } = await addToCollection(c.db, { row, user, itemId, now: c.now });
  return json({ collection_id: id, item_id: itemId, saved: true, saves });
};

const deleteCollectionItem: SocialHandler = async (c) => {
  const user = await c.user();
  const id = collectionParam(c, 0);
  const row = await ownedCollection(c, user, id);
  const itemId = itemParam(c, 1);
  const out = await removeFromCollection(c.db, { row, itemId, now: c.now });
  return json({ collection_id: id, item_id: itemId, saved: out.stillSaved, saves: out.saves });
};

// ---------------------------------------------------------------- maker tabs

const getMakerCollections: SocialHandler = async (c) => {
  const maker = await makerParam(c);
  const cursor = parseTimeCursor(c.url.searchParams.get('cursor'), 'row');
  const limit = parseLimit(c.url.searchParams, 'list');
  const page = await listPublicCollections(c.db, maker.uid, cursor, limit);
  return json({ collections: page.collections, next_cursor: page.nextCursor });
};

const getMakerLikes: SocialHandler = async (c) => {
  const maker = await makerParam(c);
  const cursor = parseTimeCursor(c.url.searchParams.get('cursor'), 'item');
  const limit = parseLimit(c.url.searchParams, 'items');
  if (Number(maker.likes_public) === 0 && (await c.viewerUid()) !== maker.uid) {
    throw new ApiError('forbidden', 'This maker keeps their likes private.');
  }
  const page = await listLikedItems(c.db, maker.uid, cursor, limit);
  return json({ items: page.items, next_cursor: page.nextCursor });
};

export const COLLECTION_ROUTES: readonly SocialRoute[] = [
  { pattern: /^\/api\/v1\/items\/([^/]+)\/like$/, methods: { PUT: putLike, DELETE: deleteLike } },
  { pattern: /^\/api\/v1\/items\/([^/]+)\/save$/, methods: { PUT: putSave, DELETE: deleteSave } },
  { pattern: /^\/api\/v1\/me\/collections$/, methods: { GET: getMyCollections, POST: postMyCollection } },
  { pattern: /^\/api\/v1\/collections\/([^/]+)$/, methods: { GET: getCollection, PATCH: patchCollection, DELETE: removeCollection } },
  { pattern: /^\/api\/v1\/collections\/([^/]+)\/items\/([^/]+)$/, methods: { PUT: putCollectionItem, DELETE: deleteCollectionItem } },
  { pattern: /^\/api\/v1\/makers\/([^/]+)\/collections$/, methods: { GET: getMakerCollections } },
  { pattern: /^\/api\/v1\/makers\/([^/]+)\/likes$/, methods: { GET: getMakerLikes } },
];
