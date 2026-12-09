// Makes: a result someone obtained from a shared design (DESIGN-SOCIAL 2.5, 3.4, 3.6, 4).

import { ApiError } from '../http.ts';
import type { Bucket, Db, DbStatement, ItemRow } from '../store.ts';
import { blockText, lineText, newItemId } from '../validate.ts';
import type { RandomFill } from '../validate.ts';
import { checkMakeImage, decodeImageBase64 } from './image.ts';
import type { MakeImage } from './image.ts';
import { CAPS, TEXT_LIMITS } from './limits.ts';
import { RECOMPUTE_POINTS, makeImageKey, makerRefs, notifyStatements, quotaGuard, recountMakes, refusal } from './store-core.ts';
import type { MakerRef, SocialUser } from './types.ts';

export const MAKE_QUANTITIES = ['s11_db', 's21_db', 'gain_dbi', 'efficiency_pct', 'resonance_hz', 'bandwidth_hz', 'phase_deg', 'other'] as const;
export type MakeQuantity = (typeof MAKE_QUANTITIES)[number];

export type MakeResult = { quantity: MakeQuantity; label?: string; unit?: string; frequency_hz: number | null; value: number };

export type MakeInput = {
  method: 'simulation' | 'fabrication' | 'measurement';
  agreement: 'matches' | 'partial' | 'differs' | null;
  tool: string;
  note: string;
  results: MakeResult[];
  image: MakeImage | null;
};

export type Make = {
  id: string;
  item: { id: string; title: string };
  author: MakerRef | null;
  by_owner: boolean;
  method: MakeInput['method'];
  agreement: MakeInput['agreement'];
  tool: string;
  note: string;
  results: MakeResult[];
  image: { url: string; type: 'png' | 'jpeg' | 'webp'; width: number; height: number } | null;
  created_at: string;
  can_delete?: boolean;
};

export type MakeRow = {
  id: string;
  item_id: string;
  author_uid: string;
  method: string;
  agreement: string | null;
  tool: string;
  note: string;
  results: string;
  image_type: string | null;
  image_bytes: number;
  image_width: number | null;
  image_height: number | null;
  status: string;
  created_at: number;
  deleted_at: number | null;
};

type JoinedMakeRow = MakeRow & { item_title: string; item_owner: string; item_status: string };
type Viewer = { uid: string | null; admin: boolean };

export const NO_MAKE = 'That make does not exist.';
const RESULT_MESSAGE = 'Each result needs a known quantity, a value and an optional frequency.';
const METHODS = ['simulation', 'fabrication', 'measurement'] as const;
const AGREEMENTS = ['matches', 'partial', 'differs'] as const;
const MAX_MAGNITUDE = 1e13;
const CONTENT_TYPES: Readonly<Record<'png' | 'jpeg' | 'webp', string>> = { png: 'image/png', jpeg: 'image/jpeg', webp: 'image/webp' };

export function imageContentType(type: 'png' | 'jpeg' | 'webp'): string {
  return CONTENT_TYPES[type];
}

function isPlainObject(value: unknown): value is Record<string, unknown> {
  return typeof value === 'object' && value !== null && !Array.isArray(value);
}

/** Single-line text that may be empty. */
function optionalLine(value: unknown, field: string, max: number): string {
  if (typeof value === 'string' && value.trim() === '') return '';
  return lineText(value, field, 1, max);
}

function validateResult(value: unknown): MakeResult {
  const bad = (): ApiError => new ApiError('invalid', RESULT_MESSAGE);
  if (!isPlainObject(value)) throw bad();
  for (const key of Object.keys(value)) {
    if (!['quantity', 'label', 'unit', 'frequency_hz', 'value'].includes(key)) throw bad();
  }
  const quantity = value.quantity;
  if (typeof quantity !== 'string' || !(MAKE_QUANTITIES as readonly string[]).includes(quantity)) throw bad();
  const v = value.value;
  if (typeof v !== 'number' || !Number.isFinite(v) || Math.abs(v) > MAX_MAGNITUDE) throw bad();
  let frequency: number | null = null;
  if (value.frequency_hz !== undefined && value.frequency_hz !== null) {
    const f = value.frequency_hz;
    if (typeof f !== 'number' || !Number.isFinite(f) || f < 1 || f > MAX_MAGNITUDE) throw bad();
    frequency = f;
  }
  const result: MakeResult = { quantity: quantity as MakeQuantity, frequency_hz: frequency, value: v };
  if (quantity === 'other') {
    if (value.label === undefined) throw bad();
    result.label = lineText(value.label, 'result label', 1, TEXT_LIMITS.resultLabel);
    if (value.unit !== undefined && value.unit !== null) result.unit = optionalLine(value.unit, 'result unit', TEXT_LIMITS.resultUnit);
  } else if (value.label !== undefined || value.unit !== undefined) {
    throw bad();
  }
  return result;
}

export function validateMakeInput(body: unknown): MakeInput {
  if (!isPlainObject(body)) throw new ApiError('invalid', 'The request body must be a JSON object.');
  const method = body.method;
  if (typeof method !== 'string' || !(METHODS as readonly string[]).includes(method)) {
    throw new ApiError('invalid', 'The method must be simulation, fabrication or measurement.');
  }
  let agreement: MakeInput['agreement'] = null;
  if (body.agreement !== undefined && body.agreement !== null) {
    if (typeof body.agreement !== 'string' || !(AGREEMENTS as readonly string[]).includes(body.agreement)) {
      throw new ApiError('invalid', 'The agreement must be matches, partial or differs.');
    }
    agreement = body.agreement as MakeInput['agreement'];
  }
  const tool = body.tool === undefined || body.tool === null ? '' : optionalLine(body.tool, 'tool', TEXT_LIMITS.makeTool);
  const note = blockText(body.note, 'note', 1, TEXT_LIMITS.makeNote);
  let results: MakeResult[] = [];
  if (body.results !== undefined && body.results !== null) {
    if (!Array.isArray(body.results)) throw new ApiError('invalid', 'The results must be a list.');
    if (body.results.length > CAPS.makeResults) throw new ApiError('invalid', `A make may list at most ${CAPS.makeResults} results.`);
    results = body.results.map(validateResult);
  }
  const raw = decodeImageBase64(body.image_base64);
  const image = raw === null ? null : checkMakeImage(raw);
  return { method: method as MakeInput['method'], agreement, tool, note, results, image };
}

// ---------------------------------------------------------------- reading

const MAKE_SELECT = `SELECT m.*, i.title AS item_title, i.owner_uid AS item_owner, i.status AS item_status
  FROM makes m JOIN items i ON i.id = m.item_id`;

function parseResults(text: string): MakeResult[] {
  try {
    const parsed = JSON.parse(text) as unknown;
    return Array.isArray(parsed) ? (parsed as MakeResult[]) : [];
  } catch {
    return [];
  }
}

function toMake(row: JoinedMakeRow, authors: Map<string, MakerRef>, viewer: Viewer): Make {
  const type = row.image_type === 'png' || row.image_type === 'jpeg' || row.image_type === 'webp' ? row.image_type : null;
  const make: Make = {
    id: row.id,
    item: { id: row.item_id, title: row.item_title },
    author: authors.get(row.author_uid) ?? null,
    by_owner: row.author_uid === row.item_owner,
    method: row.method as Make['method'],
    agreement: (row.agreement ?? null) as Make['agreement'],
    tool: row.tool,
    note: row.note,
    results: parseResults(row.results),
    image:
      type === null
        ? null
        : { url: `/api/v1/makes/${row.id}/image`, type, width: Number(row.image_width), height: Number(row.image_height) },
    created_at: new Date(Number(row.created_at)).toISOString(),
  };
  if (viewer.uid !== null) make.can_delete = row.status === 'visible' && (viewer.admin || viewer.uid === row.author_uid);
  return make;
}

export async function getMakeRow(db: Db, id: string): Promise<JoinedMakeRow | null> {
  return db.prepare(`${MAKE_SELECT} WHERE m.id = ?`).bind(id).first<JoinedMakeRow>();
}

/** A visible make on a published item; null otherwise. */
export async function getMake(db: Db, a: { id: string; viewer: Viewer }): Promise<Make | null> {
  const row = await getMakeRow(db, a.id);
  if (!row || row.status !== 'visible' || row.item_status !== 'published') return null;
  return toMake(row, await makerRefs(db, [row.author_uid]), a.viewer);
}

type TimeCursor = { ms: number; id: string } | null;

function cursorSql(cursor: TimeCursor): { sql: string; binds: unknown[] } {
  if (cursor === null) return { sql: '', binds: [] };
  return { sql: 'AND (m.created_at < ? OR (m.created_at = ? AND m.id < ?))', binds: [cursor.ms, cursor.ms, cursor.id] };
}

async function page(
  db: Db,
  where: string,
  binds: unknown[],
  cursor: TimeCursor,
  limit: number,
  viewer: Viewer,
): Promise<{ makes: Make[]; nextCursor: string | null }> {
  const c = cursorSql(cursor);
  const { results } = await db
    .prepare(`${MAKE_SELECT} WHERE ${where} ${c.sql} ORDER BY m.created_at DESC, m.id DESC LIMIT ?`)
    .bind(...binds, ...c.binds, limit + 1)
    .all<JoinedMakeRow>();
  const rows = results.slice(0, limit);
  const last = rows[rows.length - 1];
  const nextCursor = results.length > limit ? `${Number(last.created_at)}.${last.id}` : null;
  const authors = await makerRefs(db, rows.map((r) => r.author_uid));
  return { makes: rows.map((row) => toMake(row, authors, viewer)), nextCursor };
}

export async function listMakes(
  db: Db,
  a: { item: ItemRow; viewer: Viewer; cursor: TimeCursor; limit: number },
): Promise<{ makes: Make[]; nextCursor: string | null; summary: { total: number; matches: number; partial: number; differs: number } }> {
  const listed = await page(db, `m.item_id = ? AND m.status = 'visible'`, [a.item.id], a.cursor, a.limit, a.viewer);
  const s = await db
    .prepare(
      `SELECT COALESCE(SUM(n), 0) AS total,
         COALESCE(SUM(CASE WHEN agreement = 'matches' THEN n END), 0) AS matches,
         COALESCE(SUM(CASE WHEN agreement = 'partial' THEN n END), 0) AS partial,
         COALESCE(SUM(CASE WHEN agreement = 'differs' THEN n END), 0) AS differs
       FROM browse_makes WHERE item_id = ?`,
    )
    .bind(a.item.id)
    .first<{ total: number; matches: number; partial: number; differs: number }>();
  return {
    ...listed,
    summary: {
      total: Number(s?.total ?? 0),
      matches: Number(s?.matches ?? 0),
      partial: Number(s?.partial ?? 0),
      differs: Number(s?.differs ?? 0),
    },
  };
}

/** A maker's visible makes on published items, newest first. */
export async function listMakerMakes(
  db: Db,
  a: { uid: string; viewer: Viewer; cursor: TimeCursor; limit: number },
): Promise<{ makes: Make[]; nextCursor: string | null }> {
  return page(db, `m.author_uid = ? AND m.status = 'visible' AND i.status = 'published'`, [a.uid], a.cursor, a.limit, a.viewer);
}

// ---------------------------------------------------------------- writing

async function makeCount(db: Db, itemId: string): Promise<number> {
  const row = await db.prepare('SELECT make_count FROM items WHERE id = ?').bind(itemId).first<{ make_count: number }>();
  return Number(row?.make_count ?? 0);
}

/**
 * Validate (done by the caller), read the quota, put the image, then one batch: the conditional
 * insert, the make_count recount, the make point and the points recompute, and the notification.
 * A refused insert deletes the image and leaves the notification untouched.
 */
export async function addMake(
  db: Db,
  bucket: Bucket,
  a: { item: ItemRow; user: SocialUser; input: MakeInput; now: number; random?: RandomFill },
): Promise<{ make: Make; makeCount: number; pointsAwarded: number }> {
  const { item, user, input, now } = a;
  const points = Number(user.points);
  const guard = quotaGuard('make', user.uid, points, now);
  const open = await db.prepare(`SELECT 1 AS ok WHERE ${guard.sql}`).bind(...guard.binds).first<{ ok: number }>();
  if (!open) throw await refusal(db, 'make', user.uid, points, now);

  const id = newItemId(a.random);
  const image = input.image;
  let key: string | null = null;
  if (image) {
    key = makeImageKey(id, image.type);
    await bucket.put(key, image.bytes, { httpMetadata: { contentType: imageContentType(image.type) } });
  }
  let results;
  try {
    results = await db.batch([
      db
        .prepare(
          `INSERT INTO makes (id, item_id, author_uid, method, agreement, tool, note, results, image_type, image_bytes,
             image_width, image_height, status, created_at)
           SELECT ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'visible', ?
           WHERE EXISTS (SELECT 1 FROM items WHERE id = ? AND status = 'published') AND ${guard.sql} RETURNING id`,
        )
        .bind(
          id,
          item.id,
          user.uid,
          input.method,
          input.agreement,
          input.tool,
          input.note,
          JSON.stringify(input.results),
          image ? image.type : null,
          image ? image.bytes.length : 0,
          image ? image.width : null,
          image ? image.height : null,
          now,
          item.id,
          ...guard.binds,
        ),
      recountMakes(db, item.id),
      db
        .prepare(
          `INSERT OR IGNORE INTO points_ledger (uid, delta, reason, item_id, created_at)
           SELECT ?, 1, 'make', ?, ? WHERE ? != ? AND EXISTS (SELECT 1 FROM makes WHERE id = ?)`,
        )
        .bind(user.uid, item.id, now, user.uid, item.owner_uid, id),
      db.prepare(RECOMPUTE_POINTS).bind(user.uid, user.uid),
      ...notifyStatements(db, {
        recipientUid: item.owner_uid, kind: 'make', actorUid: user.uid, itemId: item.id, ref: id, now,
      }, { sql: 'EXISTS (SELECT 1 FROM makes WHERE id = ?)', binds: [id] }),
    ]);
  } catch (error) {
    if (key) await bucket.delete(key).catch(() => undefined);
    throw error;
  }
  if (!(results[0].results?.length)) {
    if (key) await bucket.delete(key).catch(() => undefined);
    const live = await db.prepare('SELECT status FROM items WHERE id = ?').bind(item.id).first<{ status: string }>();
    if (!live || live.status !== 'published') throw new ApiError('not_found', 'That MCItem does not exist.');
    throw await refusal(db, 'make', user.uid, points, now);
  }
  const pointsAwarded = results[2].meta.changes === 1 ? 1 : 0;
  const row = await getMakeRow(db, id);
  if (!row) throw new ApiError('internal', 'Something went wrong; please try again.');
  const make = toMake(row, await makerRefs(db, [user.uid]), { uid: user.uid, admin: false });
  return { make, makeCount: await makeCount(db, item.id), pointsAwarded };
}

/** The author (or an administrator) deletes a make; the image goes, the make point stays. */
export async function deleteMake(
  db: Db,
  bucket: Bucket,
  a: { id: string; user: SocialUser; admin: boolean; now: number },
): Promise<{ makeCount: number }> {
  const row = await getMakeRow(db, a.id);
  if (!row || (row.status !== 'visible' && row.status !== 'deleted') || row.item_status === 'removed') {
    throw new ApiError('not_found', NO_MAKE);
  }
  if (row.author_uid !== a.user.uid && !a.admin) throw new ApiError('forbidden', 'Only the author can delete this make.');
  if (row.status === 'visible') {
    const statements: DbStatement[] = [
      db.prepare(`UPDATE makes SET status = 'deleted', deleted_at = ? WHERE id = ? AND status = 'visible'`).bind(a.now, a.id),
      recountMakes(db, row.item_id),
    ];
    await db.batch(statements);
  }
  if (row.image_type === 'png' || row.image_type === 'jpeg' || row.image_type === 'webp') {
    await bucket.delete(makeImageKey(row.id, row.image_type)).catch(() => undefined);
  }
  return { makeCount: await makeCount(db, row.item_id) };
}
