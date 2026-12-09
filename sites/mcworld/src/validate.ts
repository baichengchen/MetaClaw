// Request and payload validation (contract sections 2 D8, 6 "Upload body", 9). Pure.

import { validateSharedFilterDraft } from '../../../demos/metaRayBan_antenna/site/lib/filter-studio/shared-draft.ts';
import { ANTENNA_FILE_NULLABLE, ANTENNA_PROJECT_MAX_BYTES, ANTENNA_PROJECT_SCHEMA, parseNumericalAntennaProject } from '../../../demos/metaRayBan_antenna/site/lib/mcworld/antenna-file-format.ts';
import { FOREIGN_KINDS, KIND_CATALOG } from '../../../demos/metaRayBan_antenna/site/lib/mcworld/kind-catalog.ts';
import { LENS_DRAFT_MAX_BYTES, LENS_DRAFT_SCHEMA, validateLensFile } from '../../../demos/metaRayBan_antenna/site/lib/mcworld/lens-draft.ts';
import { COMPONENT_CATALOG, type RficComponentFileSpec } from '../../../demos/metaRayBan_antenna/site/lib/mcworld/rfic-component-catalog.mjs';
import { RFIC_FILE_SCHEMA, RFIC_SHARE_MAX_BYTES, restoreRficProjectFile, rficProjectValue } from '../../../demos/metaRayBan_antenna/site/lib/mcworld/rfic-project-file.ts';
import { parseSharedMetasurfaceScene } from '../../../demos/metaRayBan_antenna/site/lib/metasurface-scene/model.ts';
import { parseToml, restoreNullable, TomlError } from '../../../demos/metaRayBan_antenna/site/lib/toml-codec.ts';
import { ApiError } from './http.ts';
import { readClientThumbnail } from './thumbs/client-image.ts';
import type { ClientThumbnail } from './thumbs/client-image.ts';

export const MAX_REQUEST_BYTES = 1024 * 1024;
export const MAX_THUMBNAIL_BYTES = 256 * 1024;
export const MAX_SUMMARY_BYTES = 2048;
export const MAX_SUMMARY_KEYS = 16;
export const MAX_SUMMARY_KEY_CHARS = 40;
export const MAX_SUMMARY_VALUE_CHARS = 80;
/** A thumbnail is at most this many pixels on each side (IHDR width and height). */
export const MAX_THUMBNAIL_SIDE = 1024;
export const MAX_PAYLOAD_DEPTH = 32;
export const MAX_PAYLOAD_NODES = 200_000;
export const LIST_LIMIT_DEFAULT = 24;
export const LIST_LIMIT_MAX = 48;
export const MAX_QUERY_LENGTH = 100;

export const LICENSES = ['CC-BY-4.0', 'CC-BY-SA-4.0', 'CC-BY-NC-4.0', 'CC0-1.0', 'MetaHz-Community'] as const;
export type License = (typeof LICENSES)[number];

/** How an item's design is stored: JSON text (JSON route), a TOML design file, or opaque file bytes. */
export type StoredFormat = 'json' | 'toml' | 'binary';

export type KindRule = {
  id: string;
  schema: string;
  maxBytes: number;
  studioPath: string | null;
  /** Formats a new upload of this kind may use: 'json' is JSON text on POST /items; 'toml' and 'binary' use the file envelope. */
  formats: readonly StoredFormat[];
  /** File uploads: admitted file-name extensions, lower case, without the dot. */
  extensions?: readonly string[];
  /** TOML kinds: paths where a written file leaves a null out; restored before validateDesign. */
  nullable?: readonly string[];
  validateDesign?: (value: unknown) => unknown;
};

const MIB = 1024 * 1024;
const FOREIGN_FORMATS = Object.freeze(['binary'] as const);
const TOML_FORMATS = Object.freeze(['toml'] as const);
const LENS_RULE = Object.freeze({
  schema: LENS_DRAFT_SCHEMA,
  maxBytes: LENS_DRAFT_MAX_BYTES,
  studioPath: KIND_CATALOG['lens-draft'].studioPath,
  formats: TOML_FORMATS,
  extensions: TOML_FORMATS,
  validateDesign: validateLensFile,
});

/** MCItem kinds the Worker admits (D9, MCW-006). */
export const KINDS: Readonly<Record<string, KindRule>> = Object.freeze({
  'unit-cell': Object.freeze({
    id: 'unit-cell',
    schema: 'metahz.unit-cell-project/1',
    maxBytes: 256 * 1024,
    studioPath: 'unitcell',
    formats: Object.freeze(['json', 'toml'] as const),
    extensions: Object.freeze(['toml']),
  }),
  'metasurface-scene': Object.freeze({
    id: 'metasurface-scene',
    schema: 'metahz.metasurface-scene/1',
    maxBytes: 256 * 1024,
    studioPath: 'metasurface/designer',
    formats: Object.freeze(['json', 'toml'] as const),
    extensions: Object.freeze(['toml']),
    nullable: Object.freeze([]),
    validateDesign: parseSharedMetasurfaceScene,
  }),
  'aedt-project': Object.freeze({
    id: 'aedt-project',
    schema: 'metahz.aedt-project/1',
    maxBytes: 32 * MIB,
    studioPath: null,
    formats: Object.freeze(['binary'] as const),
    extensions: Object.freeze(['aedt']),
  }),
  'filter-draft': Object.freeze({
    id: 'filter-draft',
    schema: 'metahz.filter-studio.draft/1',
    maxBytes: 128 * 1024,
    studioPath: 'filter',
    formats: Object.freeze(['json', 'toml'] as const),
    extensions: Object.freeze(['toml']),
    nullable: Object.freeze(['spec.topology.divider.split_percent', 'spec.topology.phase.deg']),
    validateDesign: validateSharedFilterDraft,
  }),
  'rfic-project': Object.freeze({
    id: 'rfic-project',
    schema: RFIC_FILE_SCHEMA,
    maxBytes: RFIC_SHARE_MAX_BYTES,
    studioPath: KIND_CATALOG['rfic-project'].studioPath,
    formats: TOML_FORMATS,
    extensions: TOML_FORMATS,
    validateDesign: validateRficProjectFile,
  }),
  'antenna-project': Object.freeze({
    id: 'antenna-project',
    schema: ANTENNA_PROJECT_SCHEMA,
    maxBytes: ANTENNA_PROJECT_MAX_BYTES,
    studioPath: KIND_CATALOG['antenna-project'].studioPath,
    formats: TOML_FORMATS,
    extensions: TOML_FORMATS,
    validateDesign: validateAntennaProjectFile,
  }),
  'lens-draft': Object.freeze({ id: 'lens-draft', ...LENS_RULE }),
  // Keep the original wire kind for existing items and older publishing clients.
  'lens-form': Object.freeze({ id: 'lens-form', ...LENS_RULE }),
  // Download-only until a Studio route reads tickets for the format (MCW-006 P7).
  ...Object.fromEntries(FOREIGN_KINDS.map(({ id, schema, maxBytes, studioPath, extensions }) =>
    [id, Object.freeze({ id, schema, maxBytes, studioPath, extensions, formats: FOREIGN_FORMATS })])),
});

/** The largest file a file upload of any kind may carry. */
export const MAX_FILE_BYTES = Math.max(...Object.values(KINDS).filter((rule) => rule.formats.some((f) => f !== 'json')).map((rule) => rule.maxBytes));

export function kindRule(kind: unknown): KindRule | null {
  return typeof kind === 'string' && Object.prototype.hasOwnProperty.call(KINDS, kind) ? KINDS[kind] : null;
}

const FORBIDDEN_KEYS = new Set(['__proto__', 'constructor', 'prototype']);

// ---------------------------------------------------------------- identifiers (section 9)

export const ITEM_ID_PATTERN = /^[0-9a-hjkmnp-tv-z]{10}$/;
export const TICKET_PATTERN = /^[0-9a-f]{32}$/;
const CROCKFORD = '0123456789abcdefghjkmnpqrstvwxyz';

export type RandomFill = (bytes: Uint8Array<ArrayBuffer>) => Uint8Array<ArrayBuffer>;
const defaultFill: RandomFill = (bytes) => crypto.getRandomValues(bytes);

export function newItemId(fill: RandomFill = defaultFill): string {
  const bytes = fill(new Uint8Array(10));
  let out = '';
  for (const b of bytes) out += CROCKFORD[b & 31];
  return out;
}

export function newTicket(fill: RandomFill = defaultFill): string {
  const bytes = fill(new Uint8Array(16));
  let out = '';
  for (const b of bytes) out += b.toString(16).padStart(2, '0');
  return out;
}

export function isItemId(value: unknown): value is string {
  return typeof value === 'string' && ITEM_ID_PATTERN.test(value);
}

export function isTicket(value: unknown): value is string {
  return typeof value === 'string' && TICKET_PATTERN.test(value);
}

// ---------------------------------------------------------------- text fields

const CONTROL = /\p{Cc}/u;
const CONTROL_EXCEPT_NEWLINE_TAB = /[\u0000-\u0008\u000B-\u001F\u007F-\u009F]/;
const BIDI_CONTROL = /[\u202A-\u202E\u2066-\u2069]/;
/**
 * Invisible in a single line: format characters other than the joiners U+200C and U+200D
 * (emoji sequences and some scripts need them), the line and paragraph separators, and the
 * blank filler letters U+115F, U+1160, U+2800, U+3164 and U+FFA0.
 */
const INVISIBLE = /[\u2028\u2029\u115F\u1160\u2800\u3164\uFFA0]|(?![\u200C\u200D])\p{Cf}/u;
/**
 * A character a reader can see: a letter, digit, punctuation or symbol, or a combining mark
 * (vowel signs of Devanagari, Thai and similar scripts are marks and are part of the word).
 */
const VISIBLE = /[\p{L}\p{N}\p{P}\p{S}\p{M}]/gu;
/** A visible character that stands on its own; marks alone show nothing. */
const BASE_VISIBLE = /[\p{L}\p{N}\p{P}\p{S}]/u;

function charCount(text: string): number {
  return [...text].length;
}

function requireWellFormed(text: string, field: string): void {
  if (!text.isWellFormed()) throw new ApiError('invalid', `The ${field} contains invalid characters.`);
}

function visibleCount(text: string): number {
  return text.match(VISIBLE)?.length ?? 0;
}

/**
 * Single-line text: trimmed, length in characters, no control, bidi override or invisible
 * characters, and at least `min` visible characters (letters, digits, punctuation, symbols).
 */
export function lineText(value: unknown, field: string, min: number, max: number): string {
  if (typeof value !== 'string') throw new ApiError('invalid', `The ${field} must be text.`);
  requireWellFormed(value, field);
  const text = value.trim();
  if (CONTROL.test(text) || BIDI_CONTROL.test(text)) {
    throw new ApiError('invalid', `The ${field} must not contain control characters.`);
  }
  if (INVISIBLE.test(text)) throw new ApiError('invalid', `The ${field} must not contain invisible characters.`);
  const n = charCount(text);
  if (n < min || n > max) throw new ApiError('invalid', `The ${field} must be ${min} to ${max} characters long.`);
  if (visibleCount(text) < min || !BASE_VISIBLE.test(text)) {
    throw new ApiError('invalid', `The ${field} must have at least ${min} visible characters.`);
  }
  return text;
}

/** Multi-line text: newlines and tabs allowed, other control characters refused. */
export function blockText(value: unknown, field: string, min: number, max: number): string {
  if (typeof value !== 'string') throw new ApiError('invalid', `The ${field} must be text.`);
  requireWellFormed(value, field);
  const text = value.replace(/\r\n?/g, '\n').trim();
  if (CONTROL_EXCEPT_NEWLINE_TAB.test(text) || BIDI_CONTROL.test(text)) {
    throw new ApiError('invalid', `The ${field} must not contain control characters.`);
  }
  const n = charCount(text);
  if (n < min || n > max) throw new ApiError('invalid', `The ${field} must be ${min} to ${max} characters long.`);
  return text;
}

export function validateDisplayName(value: unknown): string {
  return lineText(value, 'display name', 2, 40);
}

export function validateReportReason(value: unknown): string {
  return blockText(value, 'reason', 1, 500);
}

// ---------------------------------------------------------------- upload body

export type UploadMetadata = {
  kind: string;
  schema: string;
  title: string;
  description: string;
  tags: string[];
  license: License;
  summary: Record<string, string | number>;
  /** The client's image after the structural checks, or the reason it was set aside (never a refusal). */
  thumbnail: ClientThumbnail;
  remixOf: string | null;
};

export type UploadInput = UploadMetadata & {
  format: StoredFormat;
  payload: string | { bytes: Uint8Array<ArrayBuffer>; fileName: string };
  payloadBytes: number;
};

function isPlainObject(value: unknown): value is Record<string, unknown> {
  return !!value && typeof value === 'object' && !Array.isArray(value);
}

export function utf8Length(text: string): number {
  return new TextEncoder().encode(text).byteLength;
}

export function validateUpload(body: unknown): UploadInput {
  if (!isPlainObject(body)) throw new ApiError('invalid', 'The upload must be a JSON object.');
  const rule = kindRule(body.kind);
  if (!rule || !rule.formats.includes('json')) throw new ApiError('invalid', 'The kind of design is not supported for a JSON upload.');
  const metadata = validateUploadMetadata(body, rule);
  return { ...metadata, format: 'json', ...validatePayload(body.payload, rule) };
}

export function validateUploadMetadata(body: unknown, rule: KindRule): UploadMetadata {
  if (!isPlainObject(body)) throw new ApiError('invalid', 'The upload must be a JSON object.');
  for (const key of Object.keys(body)) {
    if (FORBIDDEN_KEYS.has(key)) throw new ApiError('invalid', `The key "${key}" is not allowed.`);
  }
  const title = lineText(body.title, 'title', 3, 80);
  const description = blockText(body.description ?? '', 'description', 0, 2000);
  const tags = validateTags(body.tags ?? []);
  if (typeof body.license !== 'string' || !(LICENSES as readonly string[]).includes(body.license)) {
    throw new ApiError('invalid', `The licence must be one of ${LICENSES.join(', ')}.`);
  }
  const summary = validateSummary(body.summary ?? {});
  const thumbnail = readClientThumbnail(body);
  if (body.require_thumbnail === true && !thumbnail.image) {
    throw new ApiError('invalid', thumbnail.setAside ?? 'A Studio snapshot is required to publish this design.');
  }
  let remixOf: string | null = null;
  if (body.remix_of !== undefined && body.remix_of !== null) {
    if (!isItemId(body.remix_of)) throw new ApiError('invalid', 'The remixed item id is not valid.');
    remixOf = body.remix_of;
  }
  return {
    kind: rule.id,
    schema: rule.schema,
    title,
    description,
    tags,
    license: body.license as License,
    summary,
    thumbnail,
    remixOf,
  };
}

export function validateTags(value: unknown): string[] {
  if (!Array.isArray(value)) throw new ApiError('invalid', 'The tags must be a list.');
  if (value.length > 8) throw new ApiError('invalid', 'At most 8 tags are allowed.');
  const seen = new Set<string>();
  for (const tag of value) {
    if (typeof tag !== 'string' || !/^[a-z0-9-]{1,24}$/.test(tag)) {
      throw new ApiError('invalid', 'Each tag must be 1 to 24 lower-case letters, digits or hyphens.');
    }
    if (seen.has(tag)) throw new ApiError('invalid', `The tag "${tag}" is listed twice.`);
    seen.add(tag);
  }
  return [...seen];
}

export function validateSummary(value: unknown): Record<string, string | number> {
  if (!isPlainObject(value)) throw new ApiError('invalid', 'The summary must be a flat JSON object.');
  const keys = Object.keys(value);
  if (keys.length > MAX_SUMMARY_KEYS) throw new ApiError('invalid', `The summary may have at most ${MAX_SUMMARY_KEYS} facts.`);
  const out: Record<string, string | number> = {};
  for (const key of keys) {
    if (FORBIDDEN_KEYS.has(key)) throw new ApiError('invalid', `The key "${key}" is not allowed.`);
    if (!key.isWellFormed() || CONTROL.test(key) || BIDI_CONTROL.test(key) || INVISIBLE.test(key)) {
      throw new ApiError('invalid', 'The summary contains invalid characters.');
    }
    const keyChars = charCount(key);
    if (keyChars === 0 || keyChars > MAX_SUMMARY_KEY_CHARS) {
      throw new ApiError('invalid', `Each summary name must be 1 to ${MAX_SUMMARY_KEY_CHARS} characters.`);
    }
    // A name of spaces only would show as a blank fact label.
    if (!BASE_VISIBLE.test(key)) throw new ApiError('invalid', 'The summary contains invalid characters.');
    const v = value[key];
    if (typeof v === 'string') {
      if (!v.isWellFormed() || CONTROL.test(v) || BIDI_CONTROL.test(v) || INVISIBLE.test(v)) {
        throw new ApiError('invalid', 'The summary contains invalid characters.');
      }
      if (charCount(v) > MAX_SUMMARY_VALUE_CHARS) {
        throw new ApiError('invalid', `Each summary text must be at most ${MAX_SUMMARY_VALUE_CHARS} characters.`);
      }
      out[key] = v;
    } else if (typeof v === 'number' && Number.isFinite(v)) {
      out[key] = v;
    } else {
      throw new ApiError('invalid', 'Each summary value must be text or a finite number.');
    }
  }
  if (utf8Length(JSON.stringify(out)) > MAX_SUMMARY_BYTES) {
    throw new ApiError('invalid', `The summary must be at most ${MAX_SUMMARY_BYTES} bytes as JSON.`);
  }
  return out;
}

export function validatePayload(value: unknown, rule: KindRule): { payload: string; payloadBytes: number } {
  if (typeof value !== 'string') throw new ApiError('invalid', 'The design must be sent as JSON text.');
  // A JS string holds at least one byte per UTF-16 unit, so this bounds the work before encoding.
  if (value.length > rule.maxBytes) throw new ApiError('too_large', `The design is larger than ${rule.maxBytes} bytes.`);
  if (!value.isWellFormed()) throw new ApiError('invalid', 'The design is not valid UTF-8 text.');
  const payloadBytes = utf8Length(value);
  if (payloadBytes > rule.maxBytes) throw new ApiError('too_large', `The design is larger than ${rule.maxBytes} bytes.`);
  let parsed: unknown;
  try {
    parsed = JSON.parse(value);
  } catch {
    throw new ApiError('invalid', 'The design is not valid JSON.');
  }
  checkTree(parsed);
  if (!isPlainObject(parsed) || parsed.schema !== rule.schema) {
    throw new ApiError('invalid', `The design's schema must be ${rule.schema}.`);
  }
  try { rule.validateDesign?.(parsed); }
  catch (error) {
    throw new ApiError('invalid', error instanceof Error ? error.message : 'The design is not valid.');
  }
  return { payload: value, payloadBytes };
}

/** Depth, node count and forbidden keys, iteratively so hostile input cannot exhaust the stack. */
export function checkTree(root: unknown): void {
  const stack: Array<{ value: unknown; depth: number }> = [{ value: root, depth: 1 }];
  let nodes = 0;
  while (stack.length > 0) {
    const { value, depth } = stack.pop()!;
    nodes += 1;
    if (nodes > MAX_PAYLOAD_NODES) throw new ApiError('invalid', `The design has more than ${MAX_PAYLOAD_NODES} values.`);
    if (depth > MAX_PAYLOAD_DEPTH) throw new ApiError('invalid', `The design is nested deeper than ${MAX_PAYLOAD_DEPTH} levels.`);
    if (Array.isArray(value)) {
      for (const child of value) stack.push({ value: child, depth: depth + 1 });
    } else if (value && typeof value === 'object') {
      for (const key of Object.keys(value)) {
        if (FORBIDDEN_KEYS.has(key)) throw new ApiError('invalid', `The design contains the forbidden key "${key}".`);
        stack.push({ value: (value as Record<string, unknown>)[key], depth: depth + 1 });
      }
    }
  }
}

// ---------------------------------------------------------------- file uploads (MCW-006)

/** Lower-case text after the last dot of the basename, '' when there is none. */
export function fileExtension(fileName: string): string {
  const base = fileName.slice(Math.max(fileName.lastIndexOf('/'), fileName.lastIndexOf('\\')) + 1);
  const dot = base.lastIndexOf('.');
  return dot < 0 ? '' : base.slice(dot + 1).toLowerCase();
}

function fileNameMessage(rule: KindRule): string {
  if (rule.id === 'aedt-project') return 'Use an AEDT project filename ending in .aedt.';
  if (rule.id === 'foreign-touchstone') return 'Use a Touchstone file name ending in .s1p to .s16p or .ts.';
  return `Use a file name ending in ${(rule.extensions ?? []).map((e) => '.' + e).join(' or ')}.`;
}

/**
 * A file name as uploaded: trimmed, well-formed, at most 255 UTF-8 bytes, no path separator,
 * reserved character or reserved Windows device name, a name before the extension, and an
 * extension the kind admits.
 */
export function validateFileName(value: unknown, rule: KindRule): string {
  const refuse = () => new ApiError('invalid', fileNameMessage(rule));
  if (typeof value !== 'string' || value !== value.trim() || !value.isWellFormed()
    || new TextEncoder().encode(value).byteLength > 255
    || /[<>:"/\\|?*\p{Cc}\p{Cf}\u2028\u2029]/u.test(value)
    || /^(con|prn|aux|nul|com[1-9¹²³]|lpt[1-9¹²³])\./i.test(value)) {
    throw refuse();
  }
  const extension = fileExtension(value);
  if (value.length <= extension.length + 1 || !(rule.extensions ?? []).includes(extension)) throw refuse();
  return value;
}

/** TOML design bytes: decode and bound with the owned codec, then tree, schema, nulls and the kind's own check. Never re-serializes. */
export function validateTomlDesign(bytes: Uint8Array, rule: KindRule): void {
  if (bytes.byteLength > rule.maxBytes) throw new ApiError('too_large', `The design is larger than ${rule.maxBytes} bytes.`);
  let value: Record<string, unknown>;
  try {
    value = parseToml(bytes, rule.maxBytes);
  } catch (error) {
    if (error instanceof TomlError) {
      throw new ApiError('invalid', `The design is not valid TOML: ${error.message.replace(/\.$/, '')}.`);
    }
    throw error;
  }
  checkTree(value);
  if (value.schema !== rule.schema) throw new ApiError('invalid', `The design's schema must be ${rule.schema}.`);
  restoreNullable(value, rule.nullable ?? []);
  try { rule.validateDesign?.(value); }
  catch (error) {
    throw new ApiError('invalid', error instanceof Error ? error.message : 'The design is not valid.');
  }
}

function sortedKeys(value: Record<string, unknown>): string {
  return Object.keys(value).sort().join(',');
}

function hasShape(value: unknown, required: readonly string[], optional: readonly string[] = []): value is Record<string, unknown> {
  return isPlainObject(value) && required.every(key => Object.hasOwn(value, key))
    && Object.keys(value).every(key => required.includes(key) || optional.includes(key));
}

function boundedText(value: unknown, max: number): value is string {
  return typeof value === 'string' && value.trim().length > 0 && value.length <= max;
}

function finiteIn(value: unknown, min = -Number.MAX_VALUE, max = Number.MAX_VALUE): value is number {
  return typeof value === 'number' && Number.isFinite(value) && value >= min && value <= max;
}

function integerIn(value: unknown, min: number, max: number): value is number {
  return finiteIn(value, min, max) && Number.isSafeInteger(value);
}

function boundedList(value: unknown, max: number): value is unknown[] {
  return Array.isArray(value) && value.length <= max;
}

const rficId = (value: unknown): value is string => typeof value === 'string' && /^(?:[A-Za-z][A-Za-z0-9_-]{0,63}|0)$/.test(value);
const rficTitle = (value: unknown): value is string => boundedText(value, 120) && !/[\u0000-\u001f\u007f]/.test(value);
const RFIC_CORE = ['schema', 'id', 'name', 'revision', 'nets', 'components', 'ports', 'analysis'];
const RFIC_TABLES = ['layout', 'em', 'advancedSetup', 'ads'];
const RFIC_LISTS = ['sampledNetworks', 'externalNetworks', 'retainedAnalysisSetups'];

/** Validate the bounded circuit and its electrical references without loading ADS or layout YAML. */
export function validateRficProjectFile(value: unknown): void {
  if (!isPlainObject(value)) throw new Error('Expected an RFIC project file.');
  const project = rficProjectValue(value);
  restoreRficProjectFile(value);
  if (!hasShape(project, RFIC_CORE, [...RFIC_TABLES, ...RFIC_LISTS]) || !rficId(project.id)
    || !rficTitle(project.name) || !integerIn(project.revision, 0, Number.MAX_SAFE_INTEGER)) {
    throw new Error('The RFIC project has missing or invalid identity or fields.');
  }
  if (!boundedList(project.nets, 65) || !boundedList(project.components, 256) || !boundedList(project.ports, 32)) {
    throw new Error('The RFIC project needs bounded lists of nets, components and ports.');
  }
  const netIds = new Set<unknown>();
  for (const net of project.nets) {
    if (!hasShape(net, ['id', 'name', 'initial_v']) || !rficId(net.id) || netIds.has(net.id)
      || !rficTitle(net.name) || !finiteIn(net.initial_v, -1e6, 1e6) || (net.id === '0' && net.initial_v !== 0)) {
      throw new Error('RFIC nets need unique identities and valid initial voltages.');
    }
    netIds.add(net.id);
  }
  if (!netIds.has('0')) throw new Error('RFIC ground net 0 is required.');
  const componentIds = new Set<unknown>();
  for (const component of project.components) {
    if (!hasShape(component, ['id', 'name', 'kind', 'terminals', 'parameters', 'placement', 'model'])
      || !rficId(component.id) || componentIds.has(component.id) || !rficTitle(component.name)
      || typeof component.kind !== 'string' || !Object.hasOwn(COMPONENT_CATALOG, component.kind)) {
      throw new Error('RFIC components need unique identities and supported kinds.');
    }
    componentIds.add(component.id);
    validateRficComponent(component, COMPONENT_CATALOG[component.kind], netIds);
  }
  const portIds = new Set<unknown>();
  for (const port of project.ports) {
    if (!hasShape(port, ['id', 'name', 'positive', 'negative', 'reference_ohms']) || !rficId(port.id) || portIds.has(port.id)
      || !rficTitle(port.name) || !netIds.has(port.positive) || !netIds.has(port.negative) || port.positive === port.negative
      || !finiteIn(port.reference_ohms, 1e-9, 1e12)) throw new Error('RFIC ports need unique identities, two distinct nets and a valid impedance.');
    portIds.add(port.id);
  }
  validateRficAnalysis(project.analysis);
  if (RFIC_TABLES.some(key => Object.hasOwn(project, key) && !isPlainObject(project[key]))
    || RFIC_LISTS.some(key => {
      const entries = project[key];
      return entries !== undefined && (!Array.isArray(entries) || !entries.every(isPlainObject));
    })) throw new Error('The RFIC project has an invalid attachment.');
}

function validateRficComponent(component: Record<string, unknown>, spec: RficComponentFileSpec, netIds: Set<unknown>): void {
  const { terminals, parameters, placement, model } = component;
  if (!hasShape(terminals, spec.terminals) || Object.values(terminals).some(net => net !== null && !netIds.has(net))) {
    throw new Error('An RFIC component has invalid terminals.');
  }
  if (!hasShape(parameters, Object.keys(spec.parameters)) || Object.entries(spec.parameters).some(([key, spec]) =>
    !finiteIn(parameters[key], spec.minimum, spec.maximum) || (spec.integer && !Number.isInteger(parameters[key])))) {
    throw new Error('An RFIC component has invalid parameters.');
  }
  if (component.kind === 'diode' && (parameters.minimum_voltage_v as number) >= (parameters.maximum_voltage_v as number)) {
    throw new Error('The RFIC diode voltage interval must be increasing.');
  }
  if (!hasShape(placement, ['x_mm', 'y_mm', 'rotation_deg'])
    || !finiteIn(placement.x_mm, -1e4, 1e4) || !finiteIn(placement.y_mm, -1e4, 1e4)
    || ![0, 90, 180, 270].some(rotation => rotation === placement.rotation_deg)) {
    throw new Error('An RFIC component has invalid placement.');
  }
  if (model === null) return;
  if (!spec.imported_model || !hasShape(model, ['parameters', 'state_scales', 'equation_scales', 'initial', 'source'])
    || !isPlainObject(model.parameters) || !Object.keys(model.parameters).length || !rficTitle(model.source)
    || ![model.state_scales, model.equation_scales, model.initial].every((values, index) =>
      Array.isArray(values) && values.length === spec.internal_states && values.every(value => finiteIn(value) && (index === 2 || value > 0)))) {
    throw new Error('An RFIC component has an invalid imported model.');
  }
}

function validateRficAnalysis(value: unknown): void {
  if (!hasShape(value, ['kind'], ['frequencies_hz', 'fundamentals_hz', 'orders', 'oversample'])
    || typeof value.kind !== 'string' || !['dc', 'ac', 'hb', 'scattering'].includes(value.kind)) {
    throw new Error('The RFIC project has an invalid analysis type.');
  }
  const frequencies = value.frequencies_hz ?? (value.kind === 'ac' || value.kind === 'scattering' ? undefined : [1e6]);
  const fundamentals = value.fundamentals_hz ?? (value.kind === 'hb' ? undefined : [10e6]);
  const orders = value.orders ?? (value.kind === 'hb' ? undefined : [7]);
  const oversample = value.oversample ?? (value.kind === 'hb' ? undefined : 4);
  if (!boundedList(frequencies, 256) || !frequencies.length || !frequencies.every((frequency, index) =>
    finiteIn(frequency, 1e-9, 1e15) && (index === 0 || frequency > (frequencies[index - 1] as number)))) {
    throw new Error('RFIC sweep frequencies must be finite, positive and strictly increasing.');
  }
  if (!boundedList(fundamentals, 3) || !fundamentals.length || !fundamentals.every(f => finiteIn(f, 1e-9, 1e15))
    || new Set(fundamentals).size !== fundamentals.length || !boundedList(orders, 3) || orders.length !== fundamentals.length
    || !orders.every(order => integerIn(order, 1, 127)) || !integerIn(oversample, 2, 16)) {
    throw new Error('The RFIC project has an invalid harmonic-balance lattice.');
  }
}

/** Admit shareable antenna authoring state. The Studio checks its physical geometry contracts. */
export function validateAntennaProjectFile(value: unknown): void {
  if (isPlainObject(value) && value.preset === 'numerical') {
    parseNumericalAntennaProject(value);
    return;
  }
  if (!isPlainObject(value) || value.schema !== ANTENNA_PROJECT_SCHEMA || (value.preset !== 'metamaterial-antenna' && value.preset !== 'metarayban')) {
    throw new Error('Only Metamaterial and MetaRayBan antenna projects can be shared.');
  }
  const metamaterial = value.preset === 'metamaterial-antenna';
  if (sortedKeys(value) !== (metamaterial ? 'draft,history,name,preset,schema' : 'draft,name,preset,schema')) {
    throw new Error('This antenna project has unexpected fields.');
  }
  const name = value.name;
  if (typeof name !== 'string' || charCount(name) < 1 || charCount(name) > 120) {
    throw new Error('The antenna project needs a name of 1 to 120 characters.');
  }
  const draft = value.draft;
  if (!isPlainObject(draft) || draft.name !== name
    || draft.schema !== (metamaterial ? 'metaclaw.surface3d-draft/4' : 'metaclaw.antenna-studio/1')) {
    throw new Error('The antenna draft does not match the project.');
  }
  restoreNullable(value, ANTENNA_FILE_NULLABLE[value.preset]);
  if (metamaterial) {
    validateMetamaterialHistory(value.history, surfaceDraftIdentity(draft));
  } else {
    validateMetaRayBanDraft(draft);
  }
}

function surfaceDraftIdentity(value: unknown): string {
  if (!isPlainObject(value)) throw new Error('The Metamaterial copper draft is invalid.');
  const { schema, name, revision, tile_ids: tiles } = value;
  const legacySolid = schema === 'metaclaw.surface3d-draft/2';
  const legacySupport = schema === 'metaclaw.surface3d-draft/3';
  const fields = ['schema', 'name', 'revision', 'tile_ids'];
  if (!legacySolid) fields.push('support');
  if (!legacySolid && !legacySupport) fields.push('feed_profile');
  if (!hasShape(value, fields) || (!legacySolid && !legacySupport && schema !== 'metaclaw.surface3d-draft/4')
    || !boundedText(name, 120) || !integerIn(revision, 0, Number.MAX_SAFE_INTEGER)
    || !boundedList(tiles, 500) || !tiles.length || new Set(tiles).size !== tiles.length
    || !tiles.every(id => typeof id === 'string' && /^(?:top|front|back|left|right):[0-9]:[0-9]$/.test(id))) {
    throw new Error('The Metamaterial copper draft is invalid.');
  }
  const support = legacySolid ? { kind: 'solid' } : value.support;
  if (!isPlainObject(support) || (support.kind === 'solid' ? !hasShape(support, ['kind'])
    : (!hasShape(support, ['kind', 'wall_thickness_mm']) || (support.kind !== 'hollow' && support.kind !== 'open_top')
      || ![0.5, 1, 1.5, 2].some(thickness => thickness === support.wall_thickness_mm)))) {
    throw new Error('The Metamaterial support is invalid.');
  }
  const feed = legacySolid || legacySupport ? 'legacy_delta_gap' : value.feed_profile;
  if (feed !== 'legacy_delta_gap' && feed !== 'finite_strip_v1') throw new Error('The Metamaterial feed profile is invalid.');
  if (support.kind === 'open_top' && tiles.some(id => (id as string).startsWith('top:'))) throw new Error('Open-top supports cannot hold top copper.');
  return JSON.stringify([name, revision, feed, support.kind, support.wall_thickness_mm, [...tiles].sort()]);
}

function validateMetamaterialHistory(history: unknown, draftIdentity: string): void {
  if (!isPlainObject(history) || history.schema !== 'metahz.surface3d-edit-history/1' || history.project_id !== 'metamaterial-antenna'
    || !boundedText(history.current_version, 160) || !boundedList(history.versions, 2000) || !history.versions.length) {
    throw new Error('The Metamaterial project needs its edit history.');
  }
  const versions = new Map<string, string>();
  const requests = new Set<string>();
  for (const version of history.versions) {
    if (!isPlainObject(version) || !boundedText(version.id, 160) || versions.has(version.id)
      || !boundedText(version.created_at, 80) || !Number.isFinite(Date.parse(version.created_at))
      || typeof version.origin !== 'string' || !['initial', 'manual', 'assistant', 'restore'].includes(version.origin)
      || !boundedText(version.summary, 1000) || !boundedList(version.changed_ids, 600)
      || version.changed_ids.some(id => !boundedText(id, 160))
      || [version.parent_id, version.restored_from].some(id => id !== null && (typeof id !== 'string' || !versions.has(id)))) {
      throw new Error('A Metamaterial edit history version is invalid.');
    }
    const request = version.request;
    if (request !== null) {
      if (!isPlainObject(request) || !boundedText(request.requestId, 160) || requests.has(request.requestId)
        || !boundedText(request.prompt, 8000) || !boundedText(request.provider, 160) || !boundedText(request.model, 240)) {
        throw new Error('Metamaterial edit history has invalid request provenance.');
      }
      requests.add(request.requestId);
    }
    versions.set(version.id, surfaceDraftIdentity(version.draft));
  }
  if (versions.get(history.current_version) !== draftIdentity) throw new Error('The Metamaterial draft does not match the current edit history version.');
}

function validateMetaRayBanDraft(draft: Record<string, unknown>): void {
  const { id, revision, asset, placement, board, feed, grid, bands, search } = draft;
  if (!boundedText(id, 200) || !integerIn(revision, 0, 1_000_000) || !isPlainObject(asset)
    || asset.preset !== 'metarayban' || asset.model_url !== '/models/rayban_meta.glb' || asset.scale_mm_per_unit !== 3.175
    || !isPlainObject(asset.material) || asset.material.assumed !== true
    || ![asset.material.epsilon_r, asset.material.loss_tangent, asset.material.wall_mm].every(v => finiteIn(v))) {
    throw new Error('A shared MetaRayBan project needs its original frame asset and a valid identity.');
  }
  if (placement !== null && (!isPlainObject(placement) || placement.mapping !== 'planar_tangent'
    || (placement.temple !== 'left' && placement.temple !== 'right') || !finiteIn(placement.start_mm, 0)
    || !finiteIn(placement.length_mm, 12, 120) || !finiteIn(placement.width_mm, 3, 24)
    || !finiteIn(placement.lateral_mm, -12, 12) || !finiteIn(placement.normal_mm, 0, 15) || !finiteIn(placement.rotation_deg, -45, 45))) {
    throw new Error('The MetaRayBan placement is invalid.');
  }
  if (board !== null && (!isPlainObject(board) || !(board.material_id === 'sf230' && board.kind === 'flexible' || board.material_id === 's1000h' && board.kind === 'rigid')
    || ![board.substrate_mm, board.copper_mm, board.epsilon_r, board.loss_tangent, board.reference_frequency_ghz].every(v => finiteIn(v))
    || typeof board.source_url !== 'string' || !board.source_url.startsWith('https://'))) {
    throw new Error('The MetaRayBan PCB material is invalid.');
  }
  if (feed !== null && (!isPlainObject(feed) || feed.type !== 'differential_lumped' || feed.ground_plane !== false
    || feed.impedance_ohm !== 50 || feed.end !== 'start' || ![feed.gap_mm, feed.pad_width_mm, feed.pad_length_mm].every(v => finiteIn(v)))) {
    throw new Error('The MetaRayBan feed is invalid.');
  }
  if (!isPlainObject(grid) || grid.pitch_mm !== 0.6 || !finiteIn(grid.min_feature_mm) || !boundedList(grid.keepouts, 64)
    || grid.keepouts.some(rect => !isPlainObject(rect) || ![rect.x_mm, rect.y_mm, rect.width_mm, rect.height_mm].every(v => finiteIn(v)))) {
    throw new Error('The MetaRayBan grid is invalid.');
  }
  if (!boundedList(bands, 3) || !bands.length || bands.some(band => !isPlainObject(band)
    || !finiteIn(band.start_ghz) || !finiteIn(band.stop_ghz) || band.stop_ghz <= band.start_ghz
    || !finiteIn(band.target_db) || !integerIn(band.samples, 2, 101))) throw new Error('The MetaRayBan target bands are invalid.');
  if (!isPlainObject(search) || search.solver !== 'witwin_maxwell' || search.method !== 'genetic'
    || ![search.population, search.batch_size, search.generations, search.max_seconds, search.seed].every(Number.isInteger)) {
    throw new Error('The MetaRayBan search settings are invalid.');
  }
  if (search.synthesis !== undefined) {
    const policy = search.synthesis, band = bands[0] as Record<string, number>;
    if (!hasShape(policy, ['policy', 'margin_db', 'min_generations']) || policy.policy !== 'expert_grid_v1'
      || !finiteIn(policy.margin_db, 0, 6) || !integerIn(policy.min_generations, 1, 50)
      || policy.min_generations > (search.generations as number)
      || bands.length !== 1 || band.start_ghz < 2.3 || band.stop_ghz > 2.6) {
      throw new Error('The MetaRayBan synthesis settings are invalid.');
    }
  }
}

/** Facts the Worker read from a file replace client facts of the same name; the merged summary obeys the usual limits. */
export function mergeSummaryFacts(
  summary: Record<string, string | number>,
  facts: Record<string, string | number>,
): Record<string, string | number> {
  return validateSummary({ ...summary, ...facts });
}

const PNG_SIGNATURE = [0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a];

function readUint32(bytes: Uint8Array, offset: number): number {
  return ((bytes[offset] << 24) | (bytes[offset + 1] << 16) | (bytes[offset + 2] << 8) | bytes[offset + 3]) >>> 0;
}

export function validateThumbnail(value: unknown): Uint8Array<ArrayBuffer> | null {
  if (value === undefined || value === null) return null;
  if (typeof value !== 'string') throw new ApiError('invalid', 'The thumbnail must be base64 text.');
  const maxChars = Math.ceil(MAX_THUMBNAIL_BYTES / 3) * 4;
  if (value.length > maxChars) throw new ApiError('too_large', `The thumbnail is larger than ${MAX_THUMBNAIL_BYTES} bytes.`);
  if (value.length === 0 || value.length % 4 !== 0 || !/^[A-Za-z0-9+/]*={0,2}$/.test(value)) {
    throw new ApiError('invalid', 'The thumbnail is not valid base64.');
  }
  let binary: string;
  try {
    binary = atob(value);
  } catch {
    throw new ApiError('invalid', 'The thumbnail is not valid base64.');
  }
  if (binary.length > MAX_THUMBNAIL_BYTES) throw new ApiError('too_large', `The thumbnail is larger than ${MAX_THUMBNAIL_BYTES} bytes.`);
  const bytes = new Uint8Array(binary.length);
  for (let i = 0; i < binary.length; i += 1) bytes[i] = binary.charCodeAt(i);
  // The signature, then the IHDR chunk (length 13, type, width, height, 5 bytes, CRC): 33 bytes.
  if (
    bytes.length < 33 ||
    PNG_SIGNATURE.some((b, i) => bytes[i] !== b) ||
    readUint32(bytes, 8) !== 13 ||
    String.fromCharCode(bytes[12], bytes[13], bytes[14], bytes[15]) !== 'IHDR'
  ) {
    throw new ApiError('invalid', 'The thumbnail must be a PNG image.');
  }
  const width = readUint32(bytes, 16);
  const height = readUint32(bytes, 20);
  if (width < 1 || height < 1 || width > MAX_THUMBNAIL_SIDE || height > MAX_THUMBNAIL_SIDE) {
    throw new ApiError('invalid', `The thumbnail must be at most ${MAX_THUMBNAIL_SIDE} by ${MAX_THUMBNAIL_SIDE} pixels.`);
  }
  return bytes;
}

// ---------------------------------------------------------------- listing query

export type ListSort = 'new' | 'popular' | 'trending' | 'featured';

export type ListCursor =
  | { sort: 'new'; createdAt: number; id: string }
  | { sort: 'popular'; downloads: number; createdAt: number; id: string }
  | { sort: 'featured'; featuredAt: number; id: string };

/** The filters shared by the listing and the facets (MCW community interface). */
export type ListFilters = {
  /** The first of `kinds`, or null; kept for older callers. */
  kind: string | null;
  kinds: string[];
  tag: string | null;
  license: string | null;
  owner: string | null;
  official: boolean;
  featured: boolean;
  sinceDays: number | null;
  q: string | null;
};

export type ListQuery = ListFilters & {
  sort: ListSort;
  limit: number;
  cursor: ListCursor | null;
};

export const MAX_LIST_KINDS = 20;
const TAG_PATTERN = /^[a-z0-9-]{1,24}$/;
/** Public maker ids share the item id alphabet (ten characters). */
export const PUBLIC_ID_PATTERN = ITEM_ID_PATTERN;

export function isPublicId(value: unknown): value is string {
  return typeof value === 'string' && PUBLIC_ID_PATTERN.test(value);
}

function flagParam(params: URLSearchParams, name: 'official' | 'featured'): boolean {
  const raw = params.get(name);
  if (raw === null) return false;
  if (raw !== '1') throw new ApiError('invalid', `Use ${name}=1.`);
  return true;
}

/** The filters of GET /items and GET /facets; sort, cursor and limit are not read here. */
export function parseListFilters(params: URLSearchParams): ListFilters {
  const kinds: string[] = [];
  const kindRaw = params.get('kind');
  if (kindRaw) {
    for (const part of kindRaw.split(',')) {
      if (!kindRule(part)) throw new ApiError('invalid', 'The kind of design is not supported.');
      if (!kinds.includes(part)) kinds.push(part);
    }
    if (kinds.length > MAX_LIST_KINDS) throw new ApiError('invalid', `Choose at most ${MAX_LIST_KINDS} kinds.`);
  }
  let q: string | null = null;
  const qRaw = params.get('q');
  if (qRaw !== null) {
    if (!qRaw.isWellFormed()) throw new ApiError('invalid', 'The search contains invalid characters.');
    const trimmed = qRaw.trim();
    if (charCount(trimmed) > MAX_QUERY_LENGTH) {
      throw new ApiError('invalid', `The search must be at most ${MAX_QUERY_LENGTH} characters.`);
    }
    if (CONTROL.test(trimmed)) throw new ApiError('invalid', 'The search must not contain control characters.');
    q = trimmed === '' ? null : trimmed;
  }
  const tagRaw = params.get('tag');
  let tag: string | null = null;
  if (tagRaw !== null) {
    if (!TAG_PATTERN.test(tagRaw)) throw new ApiError('invalid', 'The tag must be 1 to 24 lower-case letters, digits or hyphens.');
    tag = tagRaw;
  }
  const licenseRaw = params.get('license');
  let license: string | null = null;
  if (licenseRaw !== null) {
    if (!(LICENSES as readonly string[]).includes(licenseRaw)) throw new ApiError('invalid', 'The licence is not supported.');
    license = licenseRaw;
  }
  const ownerRaw = params.get('owner');
  let owner: string | null = null;
  if (ownerRaw !== null) {
    if (!isPublicId(ownerRaw)) throw new ApiError('invalid', 'That maker address is not valid.');
    owner = ownerRaw;
  }
  const official = flagParam(params, 'official');
  const featured = flagParam(params, 'featured');
  const sinceRaw = params.get('since_days');
  let sinceDays: number | null = null;
  if (sinceRaw !== null) {
    const n = /^\d{1,3}$/.test(sinceRaw) ? Number(sinceRaw) : 0;
    if (n < 1 || n > 365) throw new ApiError('invalid', 'Use since_days from 1 to 365.');
    sinceDays = n;
  }
  return { kind: kinds[0] ?? null, kinds, tag, license, owner, official, featured, sinceDays, q };
}

export function parseListQuery(params: URLSearchParams): ListQuery {
  const filters = parseListFilters(params);
  const sortRaw = params.get('sort');
  let sort: ListSort = 'new';
  if (sortRaw) {
    if (sortRaw !== 'new' && sortRaw !== 'popular' && sortRaw !== 'trending' && sortRaw !== 'featured') {
      throw new ApiError('invalid', 'The sort must be new, popular, trending or featured.');
    }
    sort = sortRaw;
  }
  let limit = LIST_LIMIT_DEFAULT;
  const limitRaw = params.get('limit');
  if (limitRaw) {
    if (!/^\d{1,2}$/.test(limitRaw)) throw new ApiError('invalid', `The limit must be 1 to ${LIST_LIMIT_MAX}.`);
    limit = Number(limitRaw);
    if (limit < 1 || limit > LIST_LIMIT_MAX) throw new ApiError('invalid', `The limit must be 1 to ${LIST_LIMIT_MAX}.`);
  }
  const cursorRaw = params.get('cursor');
  const cursor = cursorRaw ? parseCursor(cursorRaw, sort) : null;
  return { ...filters, sort, limit, cursor };
}

/** GET /facets: the listing filters; sort, cursor and limit are ignored. */
export const parseFacetQuery = parseListFilters;

/** GET /makers?q=: 2 to 40 characters after trimming, well formed, no control characters. */
export function parseMakerQuery(raw: string | null): string {
  const bad = () => new ApiError('invalid', 'Search makers with 2 to 40 characters.');
  if (raw === null || !raw.isWellFormed()) throw bad();
  const trimmed = raw.trim();
  const n = charCount(trimmed);
  if (n < 2 || n > 40 || CONTROL.test(trimmed)) throw bad();
  return trimmed;
}

export function encodeCursor(cursor: ListCursor): string {
  if (cursor.sort === 'new') return `n.${cursor.createdAt}.${cursor.id}`;
  if (cursor.sort === 'featured') return `f.${cursor.featuredAt}.${cursor.id}`;
  return `p.${cursor.downloads}.${cursor.createdAt}.${cursor.id}`;
}

export function parseCursor(raw: string, sort: ListSort): ListCursor {
  const bad = () => new ApiError('invalid', 'The page cursor is not valid.');
  if (raw.length > 64) throw bad();
  if (sort === 'trending') throw bad();
  if (sort === 'new') {
    const m = /^n\.(\d{1,15})\.([0-9a-hjkmnp-tv-z]{10})$/.exec(raw);
    if (!m) throw bad();
    return { sort, createdAt: Number(m[1]), id: m[2] };
  }
  if (sort === 'featured') {
    const m = /^f\.(\d{1,15})\.([0-9a-hjkmnp-tv-z]{10})$/.exec(raw);
    if (!m) throw bad();
    return { sort, featuredAt: Number(m[1]), id: m[2] };
  }
  const m = /^p\.(\d{1,12})\.(\d{1,15})\.([0-9a-hjkmnp-tv-z]{10})$/.exec(raw);
  if (!m) throw bad();
  return { sort, downloads: Number(m[1]), createdAt: Number(m[2]), id: m[3] };
}

/** A safe download file name: lower-case words and hyphens only, then the extension. */
export function safeFilename(title: string, id: string, extension: string): string {
  const slug = title
    .normalize('NFKD')
    .toLowerCase()
    .replace(/[^a-z0-9]+/g, '-')
    .replace(/^-+|-+$/g, '')
    .slice(0, 60)
    .replace(/-+$/g, '');
  return `${slug || 'mcitem'}-${id}.${extension}`;
}
