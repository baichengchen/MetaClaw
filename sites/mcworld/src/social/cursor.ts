// Paging parameters of the social lists (DESIGN section 2): limit and opaque cursors.

import { ApiError } from '../http.ts';
import { isItemId } from '../validate.ts';

export const ROW_ID_PATTERN = /^[1-9][0-9]{0,15}$/;
const MAX_CURSOR_CHARS = 64;

export function isRowId(value: unknown): value is string {
  return typeof value === 'string' && ROW_ID_PATTERN.test(value);
}

/** Item lists: 1..48, default 24. Other lists: 1..50, default 20. */
export function parseLimit(params: URLSearchParams, kind: 'items' | 'list'): number {
  const max = kind === 'items' ? 48 : 50;
  const fallback = kind === 'items' ? 24 : 20;
  const raw = params.get('limit');
  if (raw === null) return fallback;
  const limit = Number(raw);
  if (!/^\d{1,2}$/.test(raw) || limit < 1 || limit > max) throw new ApiError('invalid', `The limit must be 1 to ${max}.`);
  return limit;
}

function badCursor(): ApiError {
  return new ApiError('invalid', 'The page cursor is not valid.');
}

export function encodeTimeCursor(ms: number, id: string | number): string {
  return `${ms}.${id}`;
}

/** `<ms>.<id>`, where the id is an item id or a row id; null when no cursor was sent. */
export function parseTimeCursor(raw: string | null, idKind: 'item' | 'row'): { ms: number; id: string } | null {
  if (raw === null) return null;
  if (raw.length > MAX_CURSOR_CHARS) throw badCursor();
  const match = /^(0|[1-9][0-9]{0,15})\.(.+)$/.exec(raw);
  if (!match) throw badCursor();
  const ms = Number(match[1]);
  const id = match[2];
  if (!Number.isSafeInteger(ms)) throw badCursor();
  if (idKind === 'item' ? !isItemId(id) : !isRowId(id)) throw badCursor();
  return { ms, id };
}

/** An integer row id; null when no cursor was sent. */
export function parseRowCursor(raw: string | null): number | null {
  if (raw === null) return null;
  if (raw.length > MAX_CURSOR_CHARS || !isRowId(raw)) throw badCursor();
  const id = Number(raw);
  if (!Number.isSafeInteger(id)) throw badCursor();
  return id;
}
