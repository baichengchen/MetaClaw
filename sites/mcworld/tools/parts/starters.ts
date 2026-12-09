import { existsSync, mkdirSync, readFileSync, readdirSync, rmSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';
import { checkFileUpload } from '../../src/binary-upload.ts';
import { storedContentType, storedKey } from '../../src/store.ts';
import { resolveUploadThumbnail } from '../../src/thumbs/publish.ts';
import { thumbnailContentType, thumbnailObjectKey } from '../../src/thumbs/store.ts';
import { KINDS, kindRule, mergeSummaryFacts, validateFileName, validateUpload } from '../../src/validate.ts';
import type { UploadInput } from '../../src/validate.ts';
import { describeAedtHit, readAedtForPrivacy, scanAedtPrivacy } from './aedt-privacy.ts';
import { AEDT_STARTER_IDS, STARTER_IDS, STARTER_RASTER_TYPES, captureStarterThumbnails, readStudioThumbnail } from './starter-thumbs.ts';
import type { BulkEntry } from './objects.ts';
import { PLAN_OUTPUT_LOCATION, UsageError, isPlanOutputAllowed, resolvedPath, within } from './plan-paths.ts';
import { measureWriteBudget, validateDailyWriteBudget, writeBudgetOrder } from './write-budget.ts';
import type { ImportReplacement, WriteBatch } from './write-budget.ts';
import { OFFICIAL_NAME, OFFICIAL_PUBLIC_ID, OFFICIAL_UID, accountSql, epochMs, ledgerSql, sqlLiteral, starterItemSql } from './sql.ts';
import type { SqlValue } from './sql.ts';
import { readJsonl } from './verify.ts';
import type { Row } from './verify.ts';

export const STARTER_OBJECT_TYPES = ['json', 'toml', 'aedt', 'svg', ...STARTER_RASTER_TYPES] as const;
export const STARTER_CONTENT_TYPES = {
  json: 'application/json', toml: storedContentType('toml'), aedt: storedContentType('binary'),
  svg: thumbnailContentType('svg'), png: thumbnailContentType('png'), webp: thumbnailContentType('webp'),
};
const STARTER_TABLES = ['users', 'items', 'part_imports'] as const;
const PLAN_ENTRIES = ['plan.json', 'dry-run.txt', 'state.json', 'sql', 'objects', 'expected'];

export type StarterOptions = {
  seed: string;
  thumbnails?: string;
  thumbnailView?: string;
  allowPlaceholderThumbs?: boolean;
  out: string;
  publishedAt: string;
  feature?: string[];
  batchItems?: number;
  dailyWriteBudget?: number;
  force?: boolean;
};

function readUtf8(path: string): string {
  return new TextDecoder('utf-8', { fatal: true, ignoreBOM: true }).decode(readFileSync(path));
}

function isRecord(value: unknown): value is Record<string, unknown> {
  return value !== null && typeof value === 'object' && !Array.isArray(value);
}

function readStarterPayload(seed: string, row: Record<string, unknown>): UploadInput {
  const metadata = {
    kind: row.kind, title: row.title, description: row.description, tags: row.tags,
    summary: row.summary, license: row.license,
  };
  let input;
  if (row.route === 'file') {
    if (row.kind !== 'aedt-project') throw new Error('The file route is for AEDT projects.');
    const file = validateFileName(row.payload_file, KINDS['aedt-project']);
    const bytes = readFileSync(join(seed, file));
    input = checkFileUpload({ ...metadata, fileName: row.file_name ?? file }, bytes, 'aedt-project');
    const hits = scanAedtPrivacy(readAedtForPrivacy(bytes));
    if (hits.length) throw new Error(`AEDT privacy check found ${hits.length} hit(s):\n${hits.map(hit => `    ${describeAedtHit(hit)}`).join('\n')}`);
  } else if (row.route === 'toml') {
    const rule = kindRule(row.kind);
    if (!rule?.formats.includes('toml')) throw new Error('This starter kind does not accept TOML files.');
    const file = `${row.slug}.toml`;
    if (row.payload_file !== file) throw new Error(`The seed entry must name ${file} and use the TOML route.`);
    input = checkFileUpload({ ...metadata, fileName: file }, readFileSync(join(seed, file)));
  } else {
    const file = `${row.slug}.json`;
    if (row.route !== 'json' || row.payload_file !== file) throw new Error(`The seed entry must name ${file} and use the JSON route.`);
    input = validateUpload({ ...metadata, payload: readUtf8(join(seed, file)) });
  }
  input.summary = mergeSummaryFacts(input.summary, {});
  return input;
}

function starterRecord(id: string, input: UploadInput, now: number, featured: boolean,
  thumbnail: ReturnType<typeof readStudioThumbnail> | ReturnType<typeof resolveUploadThumbnail>) {
  const file = typeof input.payload === 'string' ? null : input.payload;
  const item = {
    id, owner_uid: OFFICIAL_UID, kind: input.kind, schema: input.schema, title: input.title,
    description: input.description, tags: JSON.stringify(input.tags), license: input.license, summary: JSON.stringify(input.summary),
    payload_bytes: input.payloadBytes, has_thumbnail: 1, remix_of: input.remixOf, status: 'published',
    downloads: 0, created_at: now, updated_at: now, format: input.format, file_name: file?.fileName ?? null,
    featured_at: featured ? now : null, opens: 0, like_count: 0, save_count: 0, comment_count: 0, make_count: 0, library: 0,
    thumbnail_type: thumbnail.type, thumbnail_source: thumbnail.source, thumbnail_generator: thumbnail.generator,
    thumbnail_rev: 1, cover_type: null, cover_rev: 0, image_changes: 0,
  } satisfies Record<string, SqlValue>;
  const sql = starterItemSql(item);
  return { item, sql, payload: typeof input.payload === 'string' ? input.payload : input.payload.bytes, thumbnail };
}

export function isStarterPlan(out: string): boolean {
  const path = join(out, 'plan.json');
  return existsSync(path) && JSON.parse(readUtf8(path)).kind === 'starters';
}

export function starterQueries(out: string) {
  return STARTER_TABLES.map((table) => {
    const expected = readJsonl(join(out, 'expected', `${table}.jsonl`));
    return { table, expected, file: `starters-${table}.json`, sql: starterSelect(table, expected) };
  });
}

function starterSelect(table: (typeof STARTER_TABLES)[number], expected: Row[]): string {
  if (table === 'users') {
    return `SELECT uid, display_name, official, public_id IS NOT NULL AS has_public_id FROM users WHERE uid = ${sqlLiteral(OFFICIAL_UID)}`;
  }
  const key = table === 'items' ? 'id' : 'batch';
  const ids = expected.map((row) => sqlLiteral(String(row[key]))).join(', ') || 'NULL';
  const columns = table === 'items' ? '*' : 'batch, source_version, items, applied_at > 0 AS applied';
  return `SELECT ${columns} FROM ${table} WHERE ${key} IN (${ids}) ORDER BY ${key}`;
}

export async function runStarterPlan(options: StarterOptions): Promise<{ accepted: number; refused: { slug: string; reason: string }[]; lines: string[] }> {
  if (!options.seed) throw new UsageError('Give --seed, the generated starter folder.');
  if (!options.out || !isPlanOutputAllowed(options.out)) throw new UsageError(`Give --out, ${PLAN_OUTPUT_LOCATION}.`);
  const seed = resolvedPath(options.seed);
  const out = resolvedPath(options.out);
  if (within(out, seed) || within(seed, out)) throw new UsageError('The plan and seed must be in separate folders.');
  if (existsSync(out) && readdirSync(out).length && !options.force) throw new UsageError('The --out folder is not empty; add --force to rewrite the plan.');
  const thumbnails = options.thumbnails === undefined ? undefined : resolvedPath(options.thumbnails);
  if (options.allowPlaceholderThumbs && (thumbnails || options.thumbnailView !== undefined)) {
    throw new UsageError('Use --allow-placeholder-thumbs alone for offline fixtures.');
  }
  if (options.thumbnailView !== undefined && !/^[a-z0-9][a-z0-9_-]*$/i.test(options.thumbnailView)) {
    throw new UsageError('Give a valid view ID for --thumbnail-view.');
  }
  if (thumbnails && (within(out, thumbnails) || within(thumbnails, out))) {
    throw new UsageError('The plan and thumbnails must be in separate folders.');
  }
  const now = epochMs(options.publishedAt);
  const publishedAt = new Date(now).toISOString();
  const tag = publishedAt.replace(/[-:.]/g, '');
  const batchSize = options.batchItems ?? 200;
  const dailyWriteBudget = validateDailyWriteBudget(options.dailyWriteBudget);
  if (!Number.isInteger(batchSize) || batchSize < 1 || batchSize > 1000) throw new UsageError('--batch-items must be 1 to 1000.');

  const manifest: unknown = JSON.parse(readUtf8(join(seed, 'manifest.json')));
  if (!isRecord(manifest) || typeof manifest.generated_at !== 'string' || !Array.isArray(manifest.items) || !manifest.items.length) {
    throw new UsageError('The seed manifest must contain generated_at and at least one item.');
  }
  const sourceVersion = new Date(epochMs(manifest.generated_at)).toISOString();
  const entries = new Map<string, Record<string, unknown>>();
  const reserved = new Set<string>();
  for (const row of manifest.items) {
    if (!isRecord(row) || typeof row.slug !== 'string' || !/^[a-z0-9]+(?:-[a-z0-9]+)*$/.test(row.slug)) {
      throw new UsageError('Every seed entry must have a valid slug.');
    }
    if (entries.has(row.slug)) throw new UsageError(`The seed slug ${row.slug} is listed twice.`);
    if (row.route === 'file' && typeof row.id === 'string' && AEDT_STARTER_IDS.has(row.id)) {
      if (reserved.has(row.id)) throw new UsageError(`The reserved AEDT id ${row.id} is listed twice.`);
      reserved.add(row.id);
    }
    entries.set(row.slug, row);
  }
  const feature = new Set(options.feature);
  for (const slug of feature) if (!entries.has(slug)) throw new UsageError(`Unknown --feature slug: ${slug}.`);

  const prepared = [];
  const refused = [];
  for (const [slug, row] of [...entries].sort(([a], [b]) => a.localeCompare(b, 'en'))) {
    try {
      const id = row.route === 'file'
        ? (typeof row.id === 'string' && AEDT_STARTER_IDS.has(row.id) ? row.id : undefined)
        : STARTER_IDS.get(slug);
      if (!id) throw new Error('This slug has no reserved item id.');
      if (!slug.startsWith(`${row.kind}-`)) throw new Error('The starter kind must match its slug.');
      prepared.push({ slug, id, input: readStarterPayload(seed, row) });
    } catch (error) {
      refused.push({ slug, reason: error instanceof Error ? error.message : String(error) });
    }
  }

  const view = options.thumbnailView ?? 'studio';
  const captured = thumbnails || options.allowPlaceholderThumbs || !prepared.length
    ? null : captureStarterThumbnails(prepared, view);
  const accepted = [];
  for (const { slug, id, input } of prepared) {
    try {
      const thumbnail = options.allowPlaceholderThumbs ? resolveUploadThumbnail({ id, input })
        : thumbnails ? readStudioThumbnail(thumbnails, id, view) : captured?.get(id);
      if (!thumbnail) throw new Error(`Missing ${view} snapshot for ${id}.`);
      accepted.push({ slug, ...starterRecord(id, input, now, feature.has(slug), thumbnail) });
    } catch (error) {
      refused.push({ slug, reason: error instanceof Error ? error.message : String(error) });
    }
  }

  if (options.force) {
    for (const name of PLAN_ENTRIES) rmSync(join(out, name), { recursive: true, force: true });
  }
  for (const dir of ['sql', 'objects', 'objects/files', 'expected']) mkdirSync(join(out, dir), { recursive: true });
  const write = (path: string, value: string) => writeFileSync(join(out, path), value, 'utf8');
  const json = (path: string, value: unknown) => write(path, JSON.stringify(value, null, 2) + '\n');
  const jsonl = (table: string, rows: Row[]) => write(`expected/${table}.jsonl`, rows.map((row) => JSON.stringify(row) + '\n').join(''));

  const bulk: Record<(typeof STARTER_OBJECT_TYPES)[number], BulkEntry[]> = { json: [], toml: [], aedt: [], svg: [], png: [], webp: [] };
  const hasAedtRoutes = [...entries.values()].some(row => row.route === 'file');
  for (const { item, payload, thumbnail } of accepted) {
    const type = item.format === 'binary' ? 'aedt' : item.format;
    const payloadFile = `objects/files/${item.id}.${type}`;
    const imageFile = `objects/files/${item.id}.${thumbnail.type}`;
    const key = storedKey(item.id, item.kind, item.format, item.file_name);
    if (!key) throw new Error(`No stored payload key for ${item.id}.`);
    writeFileSync(join(out, payloadFile), payload);
    writeFileSync(join(out, imageFile), thumbnail.bytes);
    bulk[type].push({ key, file: payloadFile });
    bulk[thumbnail.type].push({ key: thumbnailObjectKey(item.id, thumbnail.type), file: imageFile });
  }
  const hasJsonRoutes = [...entries.values()].some(row => row.route === 'json');
  const types = STARTER_OBJECT_TYPES.filter(type => bulk[type].length || (hasJsonRoutes && !hasAedtRoutes && (type === 'json' || (options.allowPlaceholderThumbs && type === 'svg'))));
  for (const type of types) json(`objects/${type}.json`, bulk[type]);

  const ledger: Row[] = [];
  const batches: { batch: string; items: number; status: string }[] = [];
  const sqlFiles: WriteBatch[] = [];
  const addBatch = (batch: string, items: number, statements: string[], replacements: ImportReplacement[] = []) => {
    sqlFiles.push({ file: `${batch}.sql`, lines: [...statements, ledgerSql(batch, sourceVersion, items)], replacements });
    ledger.push({ batch, source_version: sourceVersion, items, applied: 1 });
    batches.push({ batch, items, status: 'planned' });
  };
  const batchPrefix = hasAedtRoutes ? `starters-aedt-${tag}` : `starters-${tag}`;
  addBatch(`0000-${batchPrefix}-account`, 0, [accountSql(now)]);
  for (let i = 0; i < accepted.length; i += batchSize) {
    const slice = accepted.slice(i, i + batchSize);
    addBatch(`0100-${batchPrefix}-${String(1 + i / batchSize).padStart(3, '0')}`, slice.length,
      slice.map(({ sql }) => sql), slice.map(({ item }, line) => ({ line, id: String(item.id), tags: JSON.parse(String(item.tags)) as string[] })));
  }
  const writeBudget = await measureWriteBudget(sqlFiles, dailyWriteBudget);
  for (const { file, lines } of sqlFiles) write(`sql/${file}`, lines.join('\n') + '\n');
  jsonl('users', [{ uid: OFFICIAL_UID, display_name: OFFICIAL_NAME, official: 1, has_public_id: 1 }]);
  jsonl('items', accepted.map(({ item }) => item));
  jsonl('part_imports', ledger);
  const items = accepted.map(({ slug, item }) => ({ slug, id: item.id, featured: item.featured_at !== null }));
  json('plan.json', {
    kind: 'starters', written_utc: new Date().toISOString(), source_version: sourceVersion, published_at: publishedAt,
    official: { uid: OFFICIAL_UID, display_name: OFFICIAL_NAME, public_id: OFFICIAL_PUBLIC_ID },
    items, refused, batches: batches.map(({ batch, items }) => ({ file: `sql/${batch}.sql`, items })),
    write_budget: writeBudget,
    object_lists: types.map((type) => ({ file: `objects/${type}.json`, content_type: STARTER_CONTENT_TYPES[type], objects: bulk[type].length })),
  });
  json('state.json', { batches });
  const lines = [
    `plan-starters: ${items.length} accepted, ${refused.length} refused, ${items.filter((item) => item.featured).length} featured`,
    ...refused.map(({ slug, reason }) => `  refused ${slug}: ${reason}`),
    ...items.map(({ slug, id, featured }) => `  ${id} ${slug}${featured ? ' (featured)' : ''}`),
    '',
    'Before import, confirm migrations through 0008 and the matching Worker are live, with browse writes enabled. Confirm metahz-official is absent or already official. Resolve any item ID collision before uploading objects.',
    'From the plan folder, upload objects first, then execute the SQL files in order:',
    ...types.map((type) => `  wrangler r2 bulk put mcworld-items --remote --filename objects/${type}.json --ct "${STARTER_CONTENT_TYPES[type]}" --concurrency 20`),
    ...writeBudgetOrder(writeBudget),
    '',
    'For verify-rows, save wrangler d1 execute mcworld --remote --json --command results as:',
    ...starterQueries(out).map(({ file, sql }) => `  ${file}: ${sql}`),
  ];
  write('dry-run.txt', lines.join('\n') + '\n');
  return { accepted: items.length, refused, lines };
}
