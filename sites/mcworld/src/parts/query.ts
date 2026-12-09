// The parts list query: filters, category, sort, keyset cursor, limit (DESIGN-PARTS 3.1 "List query rules").
// Every column name comes from the family's specs, never from the query text.

import { ApiError } from '../http.ts';
import { PART_ID_PATTERN } from './specs.ts';
import type { ParamSlot, ParamSpec, PartFamily } from './types.ts';

export type PartSort = { key: 'number' | 'param' | 'return_loss' | 'insertion_loss'; column: ParamSlot | 'sample' | 'rl_min_db' | 'il_max_db'; name: string; desc: boolean };
export type PartFilter = { spec: ParamSpec; min: number | null; max: number | null; values: (number | string)[] | null };
export type PartListQuery = {
  family: string;
  /** The family's specs in slot order (what a list entry's `values` are read with). */
  specs: ParamSpec[];
  filters: PartFilter[];
  categories: string[];
  sort: PartSort;
  limit: number;
  cursor: { value: number | string; id: string } | null;
  counts: boolean;
};

export const PART_LIST_LIMIT_DEFAULT = 48;
export const PART_LIST_LIMIT_MAX = 96;
export const MAX_PART_FILTERS = 12;
export const MAX_FILTER_CHOICES = 16;
export const MAX_CATEGORIES = 8;
const MAX_RANGE_SIDE_CHARS = 32;
const MAX_CURSOR_CHARS = 120;

/** A decimal number as String(n) prints it or a person types it; Number() alone would accept '' and ' 1'. */
const NUMBER_TEXT = /^[+-]?(\d+\.?\d*|\.\d+)([eE][+-]?\d+)?$/;

export function parseNumberText(text: string): number | null {
  if (!NUMBER_TEXT.test(text)) return null;
  const n = Number(text);
  return Number.isFinite(n) ? n : null;
}

const invalid = (message: string) => new ApiError('invalid', message);
const badCursor = () => invalid('The page cursor is not valid.');

function parseRange(raw: string): { min: number | null; max: number | null } {
  const bad = () => invalid('Use a range like 0.2~0.8.');
  const parts = raw.split('~');
  if (parts.length !== 2) throw bad();
  const [lo, hi] = parts;
  if (lo.length > MAX_RANGE_SIDE_CHARS || hi.length > MAX_RANGE_SIDE_CHARS) throw bad();
  if (lo === '' && hi === '') throw bad();
  const min = lo === '' ? null : parseNumberText(lo);
  const max = hi === '' ? null : parseNumberText(hi);
  if ((lo !== '' && min === null) || (hi !== '' && max === null)) throw bad();
  if (min !== null && max !== null && min > max) throw bad();
  return { min, max };
}

/** A choice value of the spec, matched by number for a numeric choice and by text for c1. */
function choiceValue(spec: ParamSpec, raw: string): number | string | null {
  const values = spec.values ?? [];
  if (spec.slot === 'c1') return values.includes(raw) ? raw : null;
  const n = parseNumberText(raw);
  if (n === null) return null;
  return values.some((v) => v === n) ? n : null;
}

function parseChoices(spec: ParamSpec, raw: string): (number | string)[] {
  const bad = () => invalid('That value is not one of the choices.');
  const parts = raw.split(',');
  if (raw === '' || parts.length > MAX_FILTER_CHOICES) throw bad();
  const out: (number | string)[] = [];
  for (const part of parts) {
    const v = choiceValue(spec, part);
    if (v === null) throw bad();
    if (!out.includes(v)) out.push(v);
  }
  return out;
}

function parseSort(params: URLSearchParams, specs: readonly ParamSpec[]): PartSort {
  const raw = params.get('sort');
  const orderRaw = params.get('order');
  if (orderRaw !== null && orderRaw !== 'asc' && orderRaw !== 'desc') throw invalid('The order must be asc or desc.');
  const desc = orderRaw === 'desc';
  if (raw === null || raw === '' || raw === 'number') return { key: 'number', column: 'sample', name: 'number', desc };
  if (raw === 'return_loss') return { key: 'return_loss', column: 'rl_min_db', name: 'return_loss', desc };
  if (raw === 'insertion_loss') return { key: 'insertion_loss', column: 'il_max_db', name: 'insertion_loss', desc };
  const spec = specs.find((s) => s.name === raw);
  if (!spec) throw invalid('Sort by number, return_loss, insertion_loss or a parameter of this family.');
  return { key: 'param', column: spec.slot, name: spec.name, desc };
}

function parseCursorText(raw: string, sort: PartSort, specs: readonly ParamSpec[]): { value: number | string; id: string } {
  if (raw.length > MAX_CURSOR_CHARS) throw badCursor();
  const m = /^([nv])~(.*)~([^~]*)$/.exec(raw);
  if (!m || !PART_ID_PATTERN.test(m[3])) throw badCursor();
  const [, tag, valueText, id] = m;
  if (sort.key === 'number') {
    if (tag !== 'n' || !/^\d{1,8}$/.test(valueText)) throw badCursor();
    return { value: Number(valueText), id };
  }
  if (tag !== 'v') throw badCursor();
  if (sort.column === 'c1') {
    const spec = specs.find((s) => s.slot === 'c1');
    if (!spec || !(spec.values ?? []).includes(valueText)) throw badCursor();
    return { value: valueText, id };
  }
  const n = parseNumberText(valueText);
  if (n === null) throw badCursor();
  return { value: n, id };
}

export function encodePartCursor(sort: PartSort, value: number | string, id: string): string {
  return sort.key === 'number' ? `n~${String(value)}~${id}` : `v~${String(value)}~${id}`;
}

export function parsePartListQuery(params: URLSearchParams, family: PartFamily): PartListQuery {
  const specs = family.params;
  const filters: PartFilter[] = [];
  const seen = new Set<string>();
  for (const [key, raw] of params) {
    if (!key.startsWith('f.')) continue;
    const name = key.slice(2);
    const spec = specs.find((s) => s.name === name);
    if (!spec) throw invalid('That filter is not a parameter of this family.');
    if (seen.has(name)) throw invalid('Use each parameter filter once.');
    seen.add(name);
    if (filters.length >= MAX_PART_FILTERS) throw invalid(`Use at most ${MAX_PART_FILTERS} parameter filters.`);
    if (spec.control === 'range') {
      const { min, max } = parseRange(raw);
      filters.push({ spec, min, max, values: null });
    } else {
      filters.push({ spec, min: null, max: null, values: parseChoices(spec, raw) });
    }
  }
  const categories: string[] = [];
  const categoryRaw = params.get('category');
  if (categoryRaw !== null) {
    const parts = categoryRaw.split(',');
    if (categoryRaw === '' || parts.length > MAX_CATEGORIES) throw invalid("That category is not one of this family's categories.");
    for (const part of parts) {
      if (!family.categories.includes(part)) throw invalid("That category is not one of this family's categories.");
      if (!categories.includes(part)) categories.push(part);
    }
  }
  const sort = parseSort(params, specs);
  let limit = PART_LIST_LIMIT_DEFAULT;
  const limitRaw = params.get('limit');
  if (limitRaw !== null) {
    const n = /^\d{1,3}$/.test(limitRaw) ? Number(limitRaw) : 0;
    if (n < 1 || n > PART_LIST_LIMIT_MAX) throw invalid(`The limit must be 1 to ${PART_LIST_LIMIT_MAX}.`);
    limit = n;
  }
  const cursorRaw = params.get('cursor');
  const cursor = cursorRaw ? parseCursorText(cursorRaw, sort, specs) : null;
  const countsRaw = params.get('counts');
  if (countsRaw !== null && countsRaw !== '1') throw invalid('Use counts=1.');
  return { family: family.id, specs: [...specs], filters, categories, sort, limit, cursor, counts: countsRaw === '1' };
}
