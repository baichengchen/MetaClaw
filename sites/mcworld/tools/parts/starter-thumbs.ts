import { spawnSync } from 'node:child_process';
import { existsSync, mkdirSync, mkdtempSync, readFileSync, readdirSync, rmSync, writeFileSync } from 'node:fs';
import { dirname, join } from 'node:path';
import { fileURLToPath } from 'node:url';
import { sub6AntennaIds } from '../../seed/antennas/sub6-iot.ts';
import { microwaveAntennaIds } from '../../seed/antennas/microwave-satcom.ts';
import { mmwaveAntennaIds } from '../../seed/antennas/mmwave-thz.ts';
import { inspectRaster } from '../../src/thumbs/raster-check.ts';
import { thumbnailContentType, thumbnailObjectKey } from '../../src/thumbs/store.ts';
import type { UploadInput } from '../../src/validate.ts';
import type { BulkEntry } from './objects.ts';
import { PLAN_OUTPUT_LOCATION, UsageError, isPlanOutputAllowed, resolvedPath, within } from './plan-paths.ts';
import { OFFICIAL_UID, accountSql, sqlLiteral } from './sql.ts';
import { measureWriteBudget, validateDailyWriteBudget, writeBudgetOrder } from './write-budget.ts';
import type { WriteBudget } from './write-budget.ts';

// These ids are part of the public URLs. Add a new entry for each new preset; never recycle an id.
const LEGACY_STARTER_IDS = new Map([
  ['unit-cell-millimirror', 'st00000001'],
  ['unit-cell-metasight', 'st00000002'],
  ['unit-cell-metavenom', 'st00000003'],
  ['unit-cell-polar-srr', 'st00000004'],
  ['metasurface-scene-indoor', 'st00000005'],
  ['metasurface-scene-outdoor', 'st00000006'],
  ['filter-draft-three-path-divider-2g45', 'st00000007'],
  ['filter-draft-cascade-baseline-2g45', 'st00000008'],
  ['filter-draft-three-path-equal-no-phase-2g45', 'st00000009'],
  ['filter-draft-three-path-nominal-only-2g4', 'st00000010'],
  ['filter-draft-two-path-divider-pla', 'st00000011'],
  ['filter-draft-hydra6-three-path-pcb-2g44', 'st00000012'],
]);

export const STARTER_IDS = new Map([
  ...LEGACY_STARTER_IDS,
  ['unit-cell-28ghz-pin-patch', 'st00000031'],
  ['unit-cell-10ghz-jerusalem-cross', 'st00000032'],
  ['unit-cell-5p8ghz-cross-dipole', 'st00000033'],
  ['unit-cell-39ghz-slot-reflectarray', 'st00000034'],
  ['unit-cell-77ghz-metalens', 'st00000035'],
  ['unit-cell-2p45ghz-meander-ris', 'st00000036'],
  ['filter-draft-5p8ghz-wlan-bpf', 'st00000037'],
  ['filter-draft-8p2ghz-coupled-line-bpf', 'st00000038'],
  ['filter-draft-3p5ghz-nr-bpf', 'st00000039'],
  ['filter-draft-10ghz-radar-bpf', 'st00000040'],
  ['antenna-project-wifi-patch-2g45', 'st00000041'],
  ['antenna-project-ism-patch-5g8', 'st00000042'],
  ['antenna-project-fr2-series-array-28g', 'st00000043'],
  ['antenna-project-mmwave-patch-60g', 'st00000044'],
  ['antenna-project-metarayban-dual-band', 'st00000045'],
  ['antenna-project-n78-patch-3g5', 'st00000046'],
  ['antenna-project-x-band-patch-10g', 'st00000047'],
  ['antenna-project-radar-patch-24g', 'st00000048'],
  ['antenna-project-ka-band-patch-39g', 'st00000049'],
  ['antenna-project-automotive-array-77g', 'st00000050'],
  ['lens-draft-5p8ghz-panel-collimator', 'st00000051'],
  ['lens-draft-10ghz-horn-collimator', 'st00000052'],
  ['lens-draft-10ghz-range-focus', 'st00000053'],
  ['lens-draft-24ghz-radar-focus', 'st00000054'],
  ['lens-draft-28ghz-fr2-collimator', 'st00000055'],
  ['lens-draft-39ghz-link-collimator', 'st00000056'],
  ['lens-draft-60ghz-indoor-focus', 'st00000057'],
  ['lens-draft-77ghz-radar-collimator', 'st00000058'],
  ['lens-draft-77ghz-bench-focus', 'st00000059'],
  ['lens-draft-94ghz-w-band-collimator', 'st00000060'],
  ...sub6AntennaIds,
  ...microwaveAntennaIds,
  ...mmwaveAntennaIds,
  ['unit-cell-paper-nrsurface', 'st00000151'],
  ['unit-cell-paper-rflens', 'st00000152'],
  ['unit-cell-paper-ibegtodiffract', 'st00000153'],
  ['unit-cell-paper-laia', 'st00000154'],
  ['unit-cell-paper-lava', 'st00000155'],
  ['unit-cell-paper-metalink', 'st00000156'],
  ['unit-cell-paper-metasoil', 'st00000157'],
  ['unit-cell-paper-mmwall', 'st00000158'],
  ['unit-cell-paper-ros', 'st00000159'],
  ['unit-cell-paper-scattermimo', 'st00000160'],
  ['unit-cell-paper-scrolls', 'st00000161'],
]);

// Assigned to paper slugs in the AEDT seed as projects are selected. Keep those assignments stable.
export const AEDT_STARTER_IDS = new Set(Array.from({ length: 18 }, (_, index) => `st${String(index + 13).padStart(8, '0')}`));

export const STARTER_RASTER_TYPES = ['webp', 'png'] as const;
type RasterType = (typeof STARTER_RASTER_TYPES)[number];

export function readStudioThumbnail(folder: string, id: string, view = 'studio') {
  const types = STARTER_RASTER_TYPES.filter(type => existsSync(join(folder, `${id}.${view}.${type}`)));
  if (types.length !== 1) throw new Error(`Expected exactly one ${id}.${view}.webp or ${id}.${view}.png in the thumbnails folder.`);
  const type = types[0];
  const file = `${id}.${view}.${type}`;
  const checked = inspectRaster(readFileSync(join(folder, file)), type, 'thumbnail');
  if ('refused' in checked) throw new Error(`${file}: ${checked.refused}`);
  return { ...checked, source: 'client' as const, generator: null };
}

/** Render the validated payload bytes in one browser session before the planner writes any release files. */
export function captureStarterThumbnails(starters: { id: string; slug: string; input: UploadInput }[], view: string) {
  const tmp = fileURLToPath(new URL('../../tmp/', import.meta.url));
  mkdirSync(tmp, { recursive: true });
  const scratch = mkdtempSync(join(tmp, 'starter-capture-'));
  try {
    const items = starters.map(({ id, slug, input }) => {
      mkdirSync(join(scratch, id));
      const file = join(id, typeof input.payload === 'string' ? `${slug}.json` : input.payload.fileName);
      writeFileSync(join(scratch, file), typeof input.payload === 'string' ? input.payload : input.payload.bytes);
      return { id, kind: input.kind, file };
    });
    const manifest = join(scratch, 'inputs.json');
    writeFileSync(manifest, JSON.stringify({ items }));
    const captures = join(scratch, 'images');
    const renderer = fileURLToPath(new URL('../thumbs/render-thumbs.mjs', import.meta.url));
    const run = spawnSync(process.execPath, [renderer, '--manifest', manifest, '--out', captures, '--only-view', view], { stdio: 'inherit' });
    if (run.error) throw run.error;
    if (run.status !== 0) throw new Error(`Studio snapshot capture failed for required view "${view}". See the renderer output above.`);
    return new Map(items.map(({ id }) => [id, readStudioThumbnail(captures, id, view)]));
  } finally {
    if (dirname(resolvedPath(scratch)) === resolvedPath(tmp)) rmSync(scratch, { recursive: true, force: true, maxRetries: 3 });
  }
}

export type StarterThumbPlan = {
  kind: 'starter-thumbs';
  from_rev?: number;
  items: { id: string; type: RasterType }[];
  object_lists: { file: string; content_type: string; objects: number }[];
  write_budget?: WriteBudget;
};

export function readStarterThumbPlan(out: string): StarterThumbPlan | null {
  const file = join(out, 'plan.json');
  if (!existsSync(file)) return null;
  const plan = JSON.parse(readFileSync(file, 'utf8'));
  return plan.kind === 'starter-thumbs' ? plan : null;
}

export async function runStarterThumbPlan(options: { thumbnails: string; out: string; only?: string[]; fromRev?: number; dailyWriteBudget?: number }): Promise<{ lines: string[] }> {
  if (!options.thumbnails) throw new UsageError('Give --thumbnails, the Studio capture folder.');
  if (!options.out || !isPlanOutputAllowed(options.out)) throw new UsageError(`Give --out, ${PLAN_OUTPUT_LOCATION}.`);
  const thumbnails = resolvedPath(options.thumbnails);
  const out = resolvedPath(options.out);
  if (within(out, thumbnails) || within(thumbnails, out)) throw new UsageError('The plan and thumbnails must be in separate folders.');
  if (existsSync(out) && readdirSync(out).length) throw new UsageError('The --out folder must be empty.');
  const dailyWriteBudget = validateDailyWriteBudget(options.dailyWriteBudget);

  const selected = options.only ?? [...LEGACY_STARTER_IDS.values()];
  const ids = [...STARTER_IDS.values(), ...AEDT_STARTER_IDS];
  if (!selected.length || new Set(selected).size !== selected.length || selected.some(id => !ids.includes(id))) {
    throw new UsageError('Give distinct official starter IDs for --only.');
  }
  const { fromRev } = options;
  if (fromRev !== undefined && (!Number.isSafeInteger(fromRev) || fromRev < 0 || fromRev >= Number.MAX_SAFE_INTEGER)) {
    throw new UsageError('Give a nonnegative safe integer for --from-rev that can be incremented.');
  }

  // Check all inputs before creating a plan that could be applied.
  const captures = selected.map(id => ({ id, ...readStudioThumbnail(thumbnails, id) }));
  const thumbnailGuard = fromRev === undefined
    ? "thumbnail_type = 'svg' AND thumbnail_source = 'generated'"
    : `thumbnail_type IN ('webp', 'png') AND thumbnail_rev = ${sqlLiteral(fromRev)}`;
  const sql = captures.map(({ id, type }) =>
    `UPDATE items SET thumbnail_type = ${sqlLiteral(type)}, thumbnail_source = 'client', thumbnail_generator = NULL, thumbnail_rev = thumbnail_rev + 1 WHERE id = ${sqlLiteral(id)} AND owner_uid = ${sqlLiteral(OFFICIAL_UID)} AND status = 'published' AND library = 0 AND has_thumbnail = 1 AND ${thumbnailGuard};`);
  const seed = [
    accountSql(1),
    ...selected.map(id =>
      `INSERT INTO items (id, owner_uid, kind, schema, title, description, tags, license, summary, payload_bytes, created_at, updated_at, has_thumbnail, thumbnail_type, thumbnail_source, thumbnail_rev)
      VALUES (${sqlLiteral(id)}, ${sqlLiteral(OFFICIAL_UID)}, 'unit-cell', 'example', 'Starter', '', '[]', 'CC-BY-4.0', '{}', 1, 1, 1, 1, ${fromRev === undefined ? "'svg', 'generated', 1" : `'webp', 'client', ${sqlLiteral(fromRev)}`});`),
  ];
  const sqlFile = '0100-starter-thumbs.sql';
  const writeBudget = await measureWriteBudget([{ file: sqlFile, lines: sql }], dailyWriteBudget, seed);
  const plan: StarterThumbPlan = {
    kind: 'starter-thumbs',
    ...(fromRev === undefined ? {} : { from_rev: fromRev }),
    items: captures.map(({ id, type }) => ({ id, type })),
    object_lists: [],
    write_budget: writeBudget,
  };
  const bulk: Record<RasterType, BulkEntry[]> = { webp: [], png: [] };
  mkdirSync(join(out, 'objects', 'files'), { recursive: true });
  mkdirSync(join(out, 'sql'), { recursive: true });
  const write = (file: string, contents: string) => writeFileSync(join(out, file), contents, 'utf8');
  const json = (file: string, value: unknown) => write(file, JSON.stringify(value, null, 2) + '\n');
  for (const { id, type, bytes } of captures) {
    const file = `objects/files/${id}.${type}`;
    writeFileSync(join(out, file), bytes);
    bulk[type].push({ key: thumbnailObjectKey(id, type), file });
  }
  for (const type of STARTER_RASTER_TYPES) {
    if (!bulk[type].length) continue;
    const file = `objects/${type}.json`;
    json(file, bulk[type]);
    plan.object_lists.push({ file, content_type: thumbnailContentType(type), objects: bulk[type].length });
  }
  write(`sql/${sqlFile}`, sql.join('\n') + '\n');
  if (fromRev === undefined) write('obsolete-svg-keys.txt', captures.map(({ id }) => thumbnailObjectKey(id, 'svg')).join('\n') + '\n');
  json('plan.json', plan);
  const lines = [
    `plan-starter-thumbs: ${captures.length} Studio images, ${plan.object_lists.length} object lists, ${sql.length} guarded updates`,
    'Confirm migrations through 0008 are live. Compare the current thumbnail type and revision, then upload the planned object lists before running the SQL.',
    ...writeBudgetOrder(writeBudget),
  ];
  write('dry-run.txt', lines.join('\n') + '\n');
  return { lines };
}
