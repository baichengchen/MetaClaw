// Parameter specs and family rows of the parts library (DESIGN-PARTS 1.2, 1.6, 3.1).

import { ApiError } from '../http.ts';
import { thumbFields } from '../thumbs/item-fields.ts';
import type { ParamSlot, ParamSpec, PartFamily, PartFamilyRow } from './types.ts';

export const FAMILY_ID_PATTERN = /^[a-z0-9-]{1,40}$/;
/** 'p' + family code + 8-digit part number, inside the item id alphabet. */
export const PART_ID_PATTERN = /^p[vbstmg]\d{8}$/;

export const PARAM_SLOTS: readonly ParamSlot[] = ['p1', 'p2', 'p3', 'p4', 'p5', 'p6', 'p7', 'p8', 'p9', 'p10', 'c1'];
const NAME_PATTERN = /^[a-z][a-z0-9_]{0,39}$/;

export function partItemId(idCode: string, number: number): string {
  if (!/^[vbstmg]$/.test(idCode) || !Number.isInteger(number) || number < 0 || number > 99_999_999) {
    throw new Error('A part id needs a family code and a part number from 0 to 99999999.');
  }
  return `p${idCode}${String(number).padStart(8, '0')}`;
}

function broken(): ApiError {
  return new ApiError('internal', 'Something went wrong; please try again.');
}

const isText = (v: unknown): v is string => typeof v === 'string';
const isFiniteNumber = (v: unknown): v is number => typeof v === 'number' && Number.isFinite(v);

/** The stored ParamSpec list of a family; a malformed stored spec is an internal error, never a guess. */
export function parseParamSpecs(json: string): ParamSpec[] {
  let raw: unknown;
  try {
    raw = JSON.parse(json);
  } catch {
    throw broken();
  }
  if (!Array.isArray(raw) || raw.length > PARAM_SLOTS.length) throw broken();
  const slots = new Set<string>();
  const names = new Set<string>();
  const out: ParamSpec[] = [];
  for (const entry of raw) {
    if (!entry || typeof entry !== 'object' || Array.isArray(entry)) throw broken();
    const s = entry as Record<string, unknown>;
    if (!isText(s.slot) || !(PARAM_SLOTS as readonly string[]).includes(s.slot) || slots.has(s.slot)) throw broken();
    if (!isText(s.name) || !NAME_PATTERN.test(s.name) || names.has(s.name)) throw broken();
    if (!isText(s.label) || !isText(s.short) || !isText(s.unit) || typeof s.main !== 'boolean') throw broken();
    if (s.control !== 'range' && s.control !== 'choice') throw broken();
    const slot = s.slot as ParamSlot;
    const spec: ParamSpec = { slot, name: s.name, label: s.label, short: s.short, unit: s.unit, control: s.control, main: s.main };
    if (s.control === 'range') {
      if (slot === 'c1') throw broken();
      if (s.min !== undefined) {
        if (!isFiniteNumber(s.min)) throw broken();
        spec.min = s.min;
      }
      if (s.max !== undefined) {
        if (!isFiniteNumber(s.max)) throw broken();
        spec.max = s.max;
      }
      if (s.step !== undefined) {
        if (s.step !== null && !(isFiniteNumber(s.step) && s.step > 0)) throw broken();
        spec.step = s.step;
      }
    } else {
      if (!Array.isArray(s.values) || s.values.length === 0) throw broken();
      const text = slot === 'c1';
      for (const v of s.values) {
        if (text ? !isText(v) : !isFiniteNumber(v)) throw broken();
      }
      spec.values = [...(s.values as (number | string)[])];
      if (s.value_labels !== undefined) {
        if (!s.value_labels || typeof s.value_labels !== 'object' || Array.isArray(s.value_labels)) throw broken();
        const labels: Record<string, string> = {};
        for (const [k, v] of Object.entries(s.value_labels as Record<string, unknown>)) {
          if (!isText(v)) throw broken();
          labels[k] = v;
        }
        spec.value_labels = labels;
      }
    }
    slots.add(slot);
    names.add(s.name);
    out.push(spec);
  }
  return out;
}

function parseCategories(json: string): string[] {
  let raw: unknown;
  try {
    raw = JSON.parse(json);
  } catch {
    throw broken();
  }
  if (!Array.isArray(raw) || !raw.every(isText)) throw broken();
  return raw;
}

/** The public family shape; `cover_thumbnail` is the cover item's has_thumbnail when the query joined it. */
export function toPartFamily(row: PartFamilyRow): PartFamily {
  const archive =
    row.archive_key && row.archive_bytes !== null && row.archive_parts !== null && row.archive_built_at !== null
      ? { bytes: Number(row.archive_bytes), parts: Number(row.archive_parts), built_at: new Date(Number(row.archive_built_at)).toISOString() }
      : null;
  const thumbnail = Number(row.cover_thumbnail ?? 0) === 1;
  const cover = row.cover_item_id ? {
    item_id: row.cover_item_id,
    thumbnail,
    ...(thumbnail && { thumbnail_url: thumbFields({ id: row.cover_item_id, thumbnail_rev: row.cover_thumbnail_rev ?? 0 }).thumbnail_url }),
  } : null;
  return {
    id: row.family,
    label: row.label,
    plural: row.plural,
    description: row.description,
    ports: Number(row.ports),
    frequency: { start_hz: Number(row.f_start_hz), stop_hz: Number(row.f_stop_hz), points: Number(row.f_points) },
    count: Number(row.part_count),
    cover,
    params: parseParamSpecs(row.params),
    categories: parseCategories(row.categories),
    archive,
    archive_downloads: Number(row.archive_downloads),
  };
}
