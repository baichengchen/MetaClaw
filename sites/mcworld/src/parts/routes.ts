// The parts library routes (DESIGN-PARTS 3.1, 3.5, 3.6), mounted on the Worker's router by
// mountParts. HEAD is answered like GET and CORS is added by the router.

import { fileDownload } from '../binary-upload.ts';
import { ApiError, json, png } from '../http.ts';
import { getItem } from '../store.ts';
import { MAX_ARCHIVE_BYTES, PART_OBJECT_KEYS, attachmentKey, headOrGet, plotKey, readPartFile } from './files.ts';
import { parsePartListQuery } from './query.ts';
import { FAMILY_ID_PATTERN, PART_ID_PATTERN } from './specs.ts';
import {
  getFamily,
  getFamilyArchive,
  getNeighbours,
  getPartDetail,
  getPartFile,
  isPublishedPart,
  listFamilies,
  listParts,
  partFileSizes,
  partsForCheck,
  recordArchiveDownload,
} from './store.ts';
import type { PartFamily, PartsContext, PartsHandler, PartsRoute } from './types.ts';

const FAMILY_MISSING = 'That parts family does not exist.';
const PART_MISSING = 'That part does not exist.';
const ARCHIVE_MISSING = 'That archive is not available.';
const FILE_MISSING = 'That file is not available.';

export const CHECK_LIMIT_DEFAULT = 100;
export const CHECK_LIMIT_MAX = 200;

const ATTACHMENTS = {
  parameters: { contentType: 'application/toml; charset=utf-8', extension: 'toml' },
  geometry: { contentType: 'application/dxf', extension: 'dxf' },
} as const;

async function publishedFamily(c: PartsContext, id: string | null): Promise<PartFamily> {
  if (id === null || id === '') throw new ApiError('invalid', 'Choose a parts family.');
  if (!FAMILY_ID_PATTERN.test(id)) throw new ApiError('not_found', FAMILY_MISSING);
  const family = await getFamily(c.db, id);
  if (!family || family.count === 0) throw new ApiError('not_found', FAMILY_MISSING);
  return family;
}

function partIdParam(c: PartsContext): string {
  const id = c.params[0] ?? '';
  if (!PART_ID_PATTERN.test(id)) throw new ApiError('not_found', PART_MISSING);
  return id;
}

const getFamilies: PartsHandler = async (c) => {
  const families = await listFamilies(c.db);
  return json({ families, total: families.length });
};

const getFamilyRoute: PartsHandler = async (c) => json({ family: await publishedFamily(c, c.params[0] ?? '') });

const getPartsList: PartsHandler = async (c) => {
  const family = await publishedFamily(c, c.url.searchParams.get('family'));
  const q = parsePartListQuery(c.url.searchParams, family);
  const { entries, next, total, counts } = await listParts(c.db, q);
  return json({ parts: entries, next_cursor: next, total, ...(counts && { counts }) });
};

const getPart: PartsHandler = async (c) => {
  const id = partIdParam(c);
  const part = await getPartDetail(c.db, id);
  if (!part) throw new ApiError('not_found', PART_MISSING);
  return json({ part, neighbours: await getNeighbours(c.db, id) });
};

const getPlot: PartsHandler = async (c) => {
  const id = partIdParam(c);
  if (!(await isPublishedPart(c.db, id))) throw new ApiError('not_found', PART_MISSING);
  const bytes = await readPartFile(c.bucket, plotKey(id));
  if (!bytes) throw new ApiError('not_found', 'That part has no curve image.');
  return png(bytes);
};

const postFile: PartsHandler = async (c) => {
  const user = await c.host.signedInUser('contribute');
  const id = partIdParam(c);
  const slot = c.params[1];
  if (slot !== 'parameters' && slot !== 'geometry') throw new ApiError('not_found', FILE_MISSING);
  if (!(await isPublishedPart(c.db, id))) throw new ApiError('not_found', PART_MISSING);
  const file = await getPartFile(c.db, id, slot);
  if (!file) throw new ApiError('not_found', FILE_MISSING);
  const bytes = await readPartFile(c.bucket, attachmentKey(id, slot));
  const item = await getItem(c.db, id);
  if (!bytes || !item) throw new ApiError('not_found', FILE_MISSING);
  const { counted, pointsAwarded } = await c.host.countDownload(user, item);
  const { contentType, extension } = ATTACHMENTS[slot];
  return fileDownload(
    bytes,
    file.file_name,
    contentType,
    { slot, filename: file.file_name, counted, points_awarded: pointsAwarded, account: await c.host.accountView(user.uid) },
    `${id}-${slot}.${extension}`,
  );
};

const postArchive: PartsHandler = async (c) => {
  const user = await c.host.signedInUser('contribute');
  const id = c.params[0] ?? '';
  if (!FAMILY_ID_PATTERN.test(id)) throw new ApiError('not_found', FAMILY_MISSING);
  const row = await getFamilyArchive(c.db, id);
  if (!row || Number(row.part_count) === 0) throw new ApiError('not_found', FAMILY_MISSING);
  if (!row.archive_key || row.archive_bytes === null || Number(row.archive_bytes) > MAX_ARCHIVE_BYTES) {
    throw new ApiError('not_found', ARCHIVE_MISSING);
  }
  const size = await headOrGet(c.bucket, row.archive_key);
  if (size === null || size > MAX_ARCHIVE_BYTES) throw new ApiError('not_found', ARCHIVE_MISSING);
  const bytes = await readPartFile(c.bucket, row.archive_key);
  if (!bytes || bytes.byteLength > MAX_ARCHIVE_BYTES) throw new ApiError('not_found', ARCHIVE_MISSING);
  const counted = await recordArchiveDownload(c.db, { uid: user.uid, family: id, now: c.now });
  const name = `${id}-parts.zip`;
  return fileDownload(
    bytes,
    name,
    'application/zip',
    {
      family: id,
      parts: Number(row.archive_parts ?? 0),
      built_at: row.archive_built_at === null ? null : new Date(Number(row.archive_built_at)).toISOString(),
      counted,
    },
    name,
  );
};

const getAdminCheck: PartsHandler = async (c) => {
  const user = await c.host.signedInUser('account');
  if (!c.host.isAdmin(user.uid)) throw new ApiError('forbidden', 'Only an administrator can do this.');
  const family = await checkFamily(c, c.url.searchParams.get('family'));
  let limit = CHECK_LIMIT_DEFAULT;
  const limitRaw = c.url.searchParams.get('limit');
  if (limitRaw !== null) {
    const n = /^\d{1,3}$/.test(limitRaw) ? Number(limitRaw) : 0;
    if (n < 1 || n > CHECK_LIMIT_MAX) throw new ApiError('invalid', `The limit must be 1 to ${CHECK_LIMIT_MAX}.`);
    limit = n;
  }
  const cursorRaw = c.url.searchParams.get('cursor');
  let after: number | null = null;
  if (cursorRaw !== null && cursorRaw !== '') {
    if (!/^\d{1,8}$/.test(cursorRaw)) throw new ApiError('invalid', 'The page cursor is not valid.');
    after = Number(cursorRaw);
  }
  const { rows, next } = await partsForCheck(c.db, { family, after, limit });
  const sizes = await partFileSizes(c.db, rows.map((r) => r.item_id));
  const problems: { item_id: string; key: string; problem: 'missing' | 'size'; expected: number | null; found: number | null }[] = [];
  for (const row of rows) {
    const listed = sizes.get(row.item_id);
    const objects = PART_OBJECT_KEYS(row.item_id, row.file_name ?? '');
    const found = await Promise.all(objects.map((o) => headOrGet(c.bucket, o.key)));
    objects.forEach((o, i) => {
      let expected: number | null = null;
      if (o.kind === 'touchstone') expected = Number(row.payload_bytes);
      else if (o.kind !== 'thumbnail') expected = listed?.get(o.kind) ?? null;
      const size = found[i];
      if (size === null) problems.push({ item_id: row.item_id, key: o.key, problem: 'missing', expected, found: null });
      else if (expected !== null && size !== expected) problems.push({ item_id: row.item_id, key: o.key, problem: 'size', expected, found: size });
    });
  }
  return json({ family, checked: rows.length, problems, next_cursor: next });
};

async function checkFamily(c: PartsContext, id: string | null): Promise<string> {
  if (id === null || id === '') throw new ApiError('invalid', 'Choose a parts family.');
  if (!FAMILY_ID_PATTERN.test(id)) throw new ApiError('not_found', FAMILY_MISSING);
  const family = await getFamily(c.db, id);
  if (!family) throw new ApiError('not_found', FAMILY_MISSING);
  return family.id;
}

/** The eight routes, most specific first where patterns overlap (/parts/families before /parts/:id). */
export const PARTS_ROUTES: readonly PartsRoute[] = [
  { pattern: /^\/api\/v1\/parts\/families$/, methods: { GET: getFamilies } },
  { pattern: /^\/api\/v1\/parts\/families\/([^/]+)$/, methods: { GET: getFamilyRoute } },
  { pattern: /^\/api\/v1\/parts\/families\/([^/]+)\/archive$/, methods: { POST: postArchive } },
  { pattern: /^\/api\/v1\/parts$/, methods: { GET: getPartsList } },
  { pattern: /^\/api\/v1\/parts\/([^/]+)$/, methods: { GET: getPart } },
  { pattern: /^\/api\/v1\/parts\/([^/]+)\/plot$/, methods: { GET: getPlot } },
  { pattern: /^\/api\/v1\/parts\/([^/]+)\/files\/(parameters|geometry)$/, methods: { POST: postFile } },
  { pattern: /^\/api\/v1\/admin\/parts\/check$/, methods: { GET: getAdminCheck } },
];
