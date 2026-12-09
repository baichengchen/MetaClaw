// MCWorld parts import tool (DESIGN-PARTS section 2). The offline planner reads the exporter's items
// folders and writes SQL batches, R2 bulk lists, family archives, expected rows and a dry-run report.
// The explicit upload-r2 command uploads the plan's object lists through Wrangler.
//
//   node sites/mcworld/tools/parts/import-parts.ts plan --export <items dir> [--export <dir>...] --out <plan dir>
//        --license CC-BY-4.0 --published-at <ISO UTC> [--source-version <ISO UTC>] [--families a,b] [--batch-items 200] [--daily-write-budget 90000] [--force]
//   node sites/mcworld/tools/parts/import-parts.ts plan-starters --seed <seed dir> --out <plan dir>
//        --published-at <ISO UTC> [--feature slug,slug] [--batch-items 200] [--force]
//        [[--thumbnails <capture dir>] [--thumbnail-view <id>] | --allow-placeholder-thumbs]
//   node sites/mcworld/tools/parts/import-parts.ts verify-local --out <plan dir> [--twice]
//   node sites/mcworld/tools/parts/import-parts.ts upload-r2 --out <plan dir> [--chunk-size 300] [--pace-ms 86000]
//   node sites/mcworld/tools/parts/import-parts.ts status --out <plan dir> [--ledger <file>]
//   node sites/mcworld/tools/parts/import-parts.ts verify-rows --out <plan dir> --rows <dir>

import { existsSync, mkdirSync, readdirSync, readFileSync, rmSync, writeFileSync } from 'node:fs';
import { isAbsolute, join, relative, resolve, sep } from 'node:path';
import { fileURLToPath } from 'node:url';
import { checkForeignFile } from '../../src/binary-upload.ts';
import { parseParamSpecs, partItemId } from '../../src/parts/specs.ts';
import type { ParamSpec } from '../../src/parts/types.ts';
import { KINDS, LICENSES, validateThumbnail, validateUploadMetadata } from '../../src/validate.ts';
import { describeAedtHit, readAedtPrivacyFile, scanAedtPrivacy, scrubAedt } from './aedt-privacy.ts';
import { parametersCsv, readmeText, writeZip } from './archive.ts';
import type { CsvPart } from './archive.ts';
import { buildFacts, buildSummary, checkFrequencies, readPartToml } from './facts.ts';
import { FAMILIES, buildParamSpecs, familyById, familyBySourceKey, normaliseUnit } from './families.ts';
import type { FamilyDef, TomlParam } from './families.ts';
import { coverPart, nearestNeighbours } from './neighbours.ts';
import { CONTENT_TYPES, OBJECT_TYPES, archiveFileName, familyArchiveKey, partObjects } from './objects.ts';
import type { BulkEntry, ObjectType } from './objects.ts';
import { PLAN_OUTPUT_LOCATION, UsageError, isPlanOutputAllowed, resolvedPath, within } from './plan-paths.ts';
import { FILE_NAME, listExport, readPartFiles } from './read-export.ts';
import type { ExportPart } from './read-export.ts';
import {
  OFFICIAL_NAME,
  OFFICIAL_PUBLIC_ID,
  OFFICIAL_UID,
  accountSql,
  epochMs,
  familySql,
  finishBrowseSql,
  finishSql,
  itemSql,
  ledgerSql,
  neighbourSql,
  partFileSql,
  partSql,
} from './sql.ts';
import type { FamilyRowSql, ItemRowSql, PartFileRowSql, PartRowSql } from './sql.ts';
import { isStarterPlan, runStarterPlan, starterQueries } from './starters.ts';
import { runStarterThumbPlan } from './starter-thumbs.ts';
import { readTouchstone, worstInsertionLossDb, worstReturnLossDb } from './touchstone.ts';
import { uploadR2 } from './upload-r2.ts';
import { PART_TABLES, compareRows, expectedRowsOf, readExpected, selectSql, wranglerRows } from './verify.ts';
import type { Difference, ExpectedPart, PartTable, Row } from './verify.ts';
import { measureWriteBudget, validateDailyWriteBudget, writeBudgetHeader, writeBudgetOrder, writeBudgetStatus } from './write-budget.ts';
import type { ImportReplacement, WriteBudget } from './write-budget.ts';

export { REPO_ROOT, TOOL_DIR, UsageError } from './plan-paths.ts';

const MIB = 1024 * 1024;
const MAX_PLOT_BYTES = 2 * MIB;
const MAX_PLOT_SIDE = 2048;
const MAX_ARCHIVE_BYTES = 64 * MIB;
const PLAN_ENTRIES = ['plan.json', 'dry-run.txt', 'state.json', 'sql', 'objects', 'archives', 'expected'];

// ---------------------------------------------------------------- options

export type PlanOptions = {
  exports: string[];
  out: string;
  license: string;
  publishedAt: string;
  sourceVersion?: string;
  families?: string[];
  batchItems?: number;
  dailyWriteBudget?: number;
  force?: boolean;
};

/** A path relative to the plan folder with forward slashes (absolute when on another drive). */
function planPath(out: string, file: string): string {
  const rel = relative(out, file);
  return (isAbsolute(rel) ? file : rel).split(sep).join('/');
}

function base64(bytes: Uint8Array): string {
  return Buffer.from(bytes.buffer, bytes.byteOffset, bytes.byteLength).toString('base64');
}

/** Width and height of a PNG, or null when the bytes do not start with a PNG signature and IHDR. */
export function pngSize(bytes: Uint8Array): { width: number; height: number } | null {
  const sig = [0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a];
  if (bytes.byteLength < 33 || sig.some((b, i) => bytes[i] !== b)) return null;
  const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  if (view.getUint32(8) !== 13 || String.fromCharCode(bytes[12], bytes[13], bytes[14], bytes[15]) !== 'IHDR') return null;
  return { width: view.getUint32(16), height: view.getUint32(20) };
}

// ---------------------------------------------------------------- plan

type Accepted = {
  def: FamilyDef;
  number: number;
  id: string;
  part: ExportPart;
  title: string;
  category: string;
  params: TomlParam[];
  values: Record<string, number | string>;
  item: ItemRowSql;
  factsJson: string;
  rl: number;
  il: number;
  fStartHz: number;
  fStopHz: number;
  fPoints: number;
  touchstoneName: string;
  touchstone: Uint8Array;
  tomlName: string;
  tomlBytes: number;
  dxfName: string;
  dxfBytes: number;
  thumbnailBytes: number;
  plotBytes: number;
};

export type Refusal = { family: string; folder: string; reason: string };

export type PlanResult = {
  out: string;
  families: Record<string, { parts: number; refused: number; archive: { file: string; key: string; bytes: number } | null }>;
  refused: Refusal[];
  batches: { file: string; items: number; first: string | null; last: string | null }[];
  objects: { file: string; content_type: string; count: number; bytes: number }[];
  totals: { parts: number; refused: number; objects: number; object_bytes: number; sql_bytes: number; archive_bytes: number };
  write_budget: WriteBudget;
  lines: string[];
};

function reasonOf(error: unknown): string {
  if (error instanceof SyntaxError) return 'Invalid JSON.';
  if (error instanceof Error && 'path' in error) return 'A local file could not be read or written.';
  const text = error instanceof Error ? error.message : String(error);
  return text.replace(/\s+/g, ' ').slice(0, 160);
}

function checkPart(def: FamilyDef, part: ExportPart, options: { license: string; publishedAtMs: number }, reference: TomlParam[] | undefined): Accepted {
  const files = readPartFiles(part);
  const item = files.item;
  if (item.family !== def.family || item.part_number !== part.number) throw new Error('item.json family or part number does not match the folder');
  if (item.kind !== 'foreign-touchstone') throw new Error('item.json kind is not foreign-touchstone');
  for (const name of [files.touchstoneName, files.tomlName, files.dxfName]) if (!FILE_NAME.test(name)) throw new Error('file name not valid');
  const rule = KINDS['foreign-touchstone'];
  const thumbnail = base64(files.thumbnail);
  const meta = validateUploadMetadata(
    {
      kind: 'foreign-touchstone',
      title: item.title,
      description: item.description,
      tags: item.tags,
      summary: item.summary,
      license: options.license,
      thumbnail_png_base64: thumbnail,
    },
    rule,
  );
  validateThumbnail(thumbnail);
  const plotSize = pngSize(files.plot);
  if (!plotSize) throw new Error('sparams.png is not a PNG image');
  if (plotSize.width < 1 || plotSize.height < 1 || plotSize.width > MAX_PLOT_SIDE || plotSize.height > MAX_PLOT_SIDE) throw new Error('sparams.png is larger than 2048 px');
  if (files.plot.byteLength > MAX_PLOT_BYTES) throw new Error('sparams.png is larger than 2 MiB');
  if (files.touchstone.byteLength > rule.maxBytes) throw new Error('Touchstone larger than 8 MiB');
  if (!files.touchstoneName.endsWith(`.s${def.ports}p`)) throw new Error(`Touchstone extension is not .s${def.ports}p`);
  const fileFacts = checkForeignFile('foreign-touchstone', files.touchstone, files.touchstoneName);
  const summary = buildSummary(meta.summary, fileFacts);
  const toml = readPartToml(files.toml, def);
  if (reference && toml.params.some((p, i) => p.name !== reference[i].name)) throw new Error('TOML parameter order differs from the family');
  if (reference && toml.params.some((p, i) => typeof p.value !== typeof reference[i].value || normaliseUnit(p.unit) !== normaliseUnit(reference[i].unit))) {
    throw new Error('TOML parameter type or unit differs from the family');
  }
  if (files.dxf.byteLength > KINDS['foreign-dxf'].maxBytes) throw new Error('DXF larger than 16 MiB');
  checkForeignFile('foreign-dxf', files.dxf, files.dxfName);
  const ts = readTouchstone(new TextDecoder().decode(files.touchstone), { ports: def.ports, points: toml.frequency.points });
  checkFrequencies(ts, toml.frequency);
  const rl = worstReturnLossDb(ts);
  const il = worstInsertionLossDb(ts);
  if (!Number.isFinite(rl) || !Number.isFinite(il)) throw new Error('derived figures are not finite');
  const category = typeof item.category === 'string' ? item.category : toml.category;
  const id = partItemId(def.idCode, part.number);
  const facts = buildFacts({ def, number: part.number, category, toml, ts, rl, il });
  const values: Record<string, number | string> = {};
  for (const p of toml.params) values[p.name] = p.value;
  return {
    def,
    number: part.number,
    id,
    part,
    title: meta.title,
    category,
    params: toml.params,
    values,
    item: {
      id,
      owner_uid: OFFICIAL_UID,
      kind: meta.kind,
      schema: meta.schema,
      title: meta.title,
      description: meta.description,
      tags: JSON.stringify(meta.tags),
      license: meta.license,
      summary: JSON.stringify(summary),
      payload_bytes: files.touchstone.byteLength,
      has_thumbnail: 1,
      remix_of: null,
      status: 'published',
      downloads: 0,
      created_at: options.publishedAtMs,
      updated_at: options.publishedAtMs,
      format: 'binary',
      file_name: files.touchstoneName,
      library: 1,
    },
    factsJson: JSON.stringify(facts),
    rl,
    il,
    fStartHz: toml.frequency.startGhz * 1e9,
    fStopHz: toml.frequency.stopGhz * 1e9,
    fPoints: toml.frequency.points,
    touchstoneName: files.touchstoneName,
    touchstone: files.touchstone,
    tomlName: files.tomlName,
    tomlBytes: files.tomlBytes.byteLength,
    dxfName: files.dxfName,
    dxfBytes: files.dxf.byteLength,
    thumbnailBytes: files.thumbnail.byteLength,
    plotBytes: files.plot.byteLength,
  };
}

function partRow(a: Accepted, specs: readonly ParamSpec[], sourceVersion: string): PartRowSql {
  const row: PartRowSql = {
    item_id: a.id, family: a.def.family, sample: a.number, category: a.category, ports: a.def.ports,
    p1: null, p2: null, p3: null, p4: null, p5: null, p6: null, p7: null, p8: null, p9: null, p10: null, c1: null,
    rl_min_db: a.rl, il_max_db: a.il, facts: a.factsJson, source_version: sourceVersion,
  };
  for (const s of specs) (row as unknown as Record<string, number | string | null>)[s.slot] = a.values[s.name];
  return row;
}

function fileRows(a: Accepted): PartFileRowSql[] {
  return [
    { item_id: a.id, slot: 'geometry', file_name: a.dxfName, content_type: CONTENT_TYPES.dxf, bytes: a.dxfBytes },
    { item_id: a.id, slot: 'parameters', file_name: a.tomlName, content_type: CONTENT_TYPES.toml, bytes: a.tomlBytes },
    { item_id: a.id, slot: 'plot', file_name: 'sparams.png', content_type: CONTENT_TYPES.png, bytes: a.plotBytes },
  ];
}

const fmt = (n: number) => n.toLocaleString('en-US');

/** The coordinator's remote order (DESIGN-PARTS 2.7), printed in dry-run.txt and the README. */
export function remoteOrder(budget: WriteBudget): string[] {
  return [
    'Run Wrangler commands from the plan folder and import-parts.ts commands from the repository root.',
    '1. Release: confirm migrations through 0008 and the matching Worker are live, with browse writes enabled. Confirm metahz-official is absent or already official.',
    '2. Objects: node sites/mcworld/tools/parts/import-parts.ts upload-r2 --out "<plan dir>"',
    '   Rerun the same command to resume. The same key gets the same bytes.',
    '3. Rows:',
    ...writeBudgetOrder(budget).map(line => `   ${line}`),
    '4. Resume: wrangler d1 execute mcworld --remote --json --command "SELECT batch, source_version, items FROM part_imports ORDER BY batch" > ledger.json,',
    '   then node sites/mcworld/tools/parts/import-parts.ts status --out "<plan dir>" --ledger "<plan dir>/ledger.json" lists the batches still to run.',
    '5. Verify rows: run each SELECT of the verify-rows list below through wrangler d1 execute mcworld --remote --json --command "<SELECT>",',
    '   save each output as <family>-<table>.json in one folder, then node sites/mcworld/tools/parts/import-parts.ts verify-rows --out "<plan dir>" --rows "<results dir>".',
    '6. Verify objects: Moderation page, "Parts library" check (GET /admin/parts/check), family by family: every expected key present with the expected size.',
    '7. Public check: /parts, one family page per family, one part page per family, one archive download.',
  ];
}

export async function runPlan(options: PlanOptions): Promise<PlanResult> {
  if (options.exports.length === 0) throw new UsageError('Give at least one --export folder.');
  if (!options.out || !isPlanOutputAllowed(options.out)) throw new UsageError(`Give --out, ${PLAN_OUTPUT_LOCATION}.`);
  const out = resolve(options.out);
  if (!(LICENSES as readonly string[]).includes(options.license)) throw new UsageError(`The licence must be one of ${LICENSES.join(', ')}.`);
  const publishedAtMs = epochMs(options.publishedAt);
  const dailyWriteBudget = validateDailyWriteBudget(options.dailyWriteBudget);
  const batchItems = options.batchItems ?? 200;
  if (!Number.isInteger(batchItems) || batchItems < 1 || batchItems > 1000) throw new UsageError('--batch-items must be 1 to 1000.');
  if (existsSync(out) && readdirSync(out).length > 0) {
    if (!options.force) throw new UsageError('The --out folder is not empty; add --force to rewrite the plan.');
  }
  const listing = listExport(options.exports);
  const sourceVersion = options.sourceVersion ?? listing.buildUtc;
  if (!sourceVersion) throw new UsageError('The export manifest has no source.build_utc; give --source-version.');
  const sourceMs = epochMs(sourceVersion);
  let wanted: Set<string> | null = null;
  if (options.families && options.families.length > 0) {
    wanted = new Set();
    for (const f of options.families) {
      const def = familyById(f) ?? familyBySourceKey(f);
      if (!def) throw new UsageError('An unknown family was requested.');
      wanted.add(def.family);
    }
  }

  const physicalOut = resolvedPath(out);
  if (options.exports.some((root) => {
    const physicalExport = resolvedPath(root);
    return within(physicalOut, physicalExport) || within(physicalExport, physicalOut);
  })) {
    throw new UsageError('The plan and export must be in separate folders.');
  }
  if (options.force) for (const name of PLAN_ENTRIES) rmSync(join(out, name), { recursive: true, force: true });
  for (const dir of ['sql', 'objects', 'archives', 'expected']) mkdirSync(join(out, dir), { recursive: true });
  const refused: Refusal[] = listing.refused.map((r) => ({ family: r.family, folder: r.folder, reason: r.reason }));
  const byFamily = new Map<string, ExportPart[]>();
  for (const part of listing.parts) {
    if (wanted && !wanted.has(part.family)) continue;
    if (!familyById(part.family)) {
      refused.push({ family: part.family, folder: part.folder, reason: 'unknown family' });
      continue;
    }
    const list = byFamily.get(part.family) ?? [];
    list.push(part);
    byFamily.set(part.family, list);
  }

  const bulk: Record<ObjectType, BulkEntry[]> = { touchstone: [], png: [], toml: [], dxf: [], zip: [] };
  const bulkBytes: Record<ObjectType, number> = { touchstone: 0, png: 0, toml: 0, dxf: 0, zip: 0 };
  const familyRows: FamilyRowSql[] = [];
  const familyExpected: Row[] = [];
  const finishRows: Parameters<typeof finishSql>[0][] = [];
  const partBatches: { file: string; lines: string[]; items: number; first: string; last: string; replacements: ImportReplacement[] }[] = [];
  const families: PlanResult['families'] = {};
  const counts = { items: 0, parts: 0, part_files: 0, part_neighbours: 0 };

  for (const def of FAMILIES) {
    const parts = (byFamily.get(def.family) ?? []).sort((a, b) => a.number - b.number);
    const accepted: Accepted[] = [];
    let refusedHere = refused.filter((r) => r.family === def.family).length;
    for (const part of parts) {
      try {
        const a = checkPart(def, part, { license: options.license, publishedAtMs }, accepted[0]?.params);
        if (accepted.length > 0) {
          const f0 = accepted[0];
          if (a.fStartHz !== f0.fStartHz || a.fStopHz !== f0.fStopHz || a.fPoints !== f0.fPoints) throw new Error('frequency grid differs from the family');
        }
        accepted.push(a);
      } catch (error) {
        refused.push({ family: def.family, folder: part.folder, reason: reasonOf(error) });
        refusedHere += 1;
      }
    }
    if (accepted.length === 0) {
      if (parts.length > 0 || refusedHere > 0) families[def.family] = { parts: 0, refused: refusedHere, archive: null };
      continue;
    }
    const specs = buildParamSpecs(def, accepted[0].params, accepted.map((a) => a.params));
    const specsJson = JSON.stringify(specs);
    parseParamSpecs(specsJson);
    const categories: string[] = [];
    for (const a of accepted) if (a.category !== '' && !categories.includes(a.category)) categories.push(a.category);
    const points = accepted.map((a) => ({ id: a.id, number: a.number, values: a.values }));
    const neighbours = nearestNeighbours(points, specs);
    const cover = coverPart(points, specs);
    const f0 = accepted[0];
    const familyRow: FamilyRowSql = {
      family: def.family, source_key: def.sourceKey, id_code: def.idCode, position: def.position, label: def.label, plural: def.plural,
      description: def.description, ports: def.ports, f_start_hz: f0.fStartHz, f_stop_hz: f0.fStopHz, f_points: f0.fPoints,
      params: specsJson, categories: JSON.stringify(categories), source_version: sourceVersion, updated_at: publishedAtMs,
    };
    familyRows.push(familyRow);

    // Archive: README, parameters.csv, every Touchstone byte for byte.
    const csvParts: CsvPart[] = accepted.map((a) => ({
      number: a.number, title: a.title, category: a.category, values: a.values, ports: def.ports, rl: a.rl, il: a.il,
      touchstoneFile: a.touchstoneName, url: `https://mcworld.metahz.ai/item/${a.id}`,
    }));
    const encoder = new TextEncoder();
    const zip = writeZip(
      [
        { name: `${def.family}/README.txt`, data: encoder.encode(readmeText({ family: def.family, plural: def.plural, description: def.description, ports: def.ports, parts: accepted.length, specs, sourceVersion, license: options.license, fStartHz: f0.fStartHz, fStopHz: f0.fStopHz, fPoints: f0.fPoints })) },
        { name: `${def.family}/parameters.csv`, data: encoder.encode(parametersCsv(specs, csvParts)) },
        ...accepted.map((a) => ({ name: `${def.family}/touchstone/${a.touchstoneName}`, data: a.touchstone })),
      ],
      new Date(sourceMs),
    );
    if (zip.byteLength > MAX_ARCHIVE_BYTES) throw new Error(`The ${def.family} archive is larger than 64 MiB.`);
    const zipName = archiveFileName(def.family, sourceVersion);
    writeFileSync(join(out, 'archives', zipName), zip);
    const zipKey = familyArchiveKey(def.family, sourceVersion);
    bulk.zip.push({ key: zipKey, file: `archives/${zipName}` });
    bulkBytes.zip += zip.byteLength;
    families[def.family] = { parts: accepted.length, refused: refusedHere, archive: { file: `archives/${zipName}`, key: zipKey, bytes: zip.byteLength } };
    const finish = {
      family: def.family, cover_item_id: cover ? cover.id : null, archive_key: zipKey, archive_bytes: zip.byteLength,
      archive_parts: accepted.length, archive_built_at: sourceMs, updated_at: publishedAtMs,
    };
    finishRows.push(finish);
    familyExpected.push({ ...familyRow, part_count: accepted.length, ...finish, updated_at: publishedAtMs, archive_downloads: 0 });

    // Rows, objects and expected lines.
    const expectedLines: string[] = [];
    let batch: string[] = [];
    let batchParts: Accepted[] = [];
    let replacements: ImportReplacement[] = [];
    const flush = () => {
      if (batchParts.length === 0) return;
      const n = partBatches.filter((b) => b.file.startsWith(`0100-${def.family}-`)).length + 1;
      const file = `0100-${def.family}-${String(n).padStart(3, '0')}.sql`;
      batch.push(ledgerSql(file.replace(/\.sql$/, ''), sourceVersion, batchParts.length));
      partBatches.push({ file, lines: batch, items: batchParts.length, first: batchParts[0].id, last: batchParts[batchParts.length - 1].id, replacements });
      batch = [];
      batchParts = [];
      replacements = [];
    };
    for (const a of accepted) {
      const pRow = partRow(a, specs, sourceVersion);
      const fRows = fileRows(a);
      const nRows = (neighbours.get(a.id) ?? []).map((n) => ({ item_id: a.id, rank: n.rank, neighbour_id: n.neighbourId, distance: n.distance }));
      replacements.push({ line: batch.length, id: a.id, tags: JSON.parse(a.item.tags) as string[] });
      batch.push(itemSql(a.item), partSql(pRow), ...fRows.map(partFileSql), ...nRows.map(neighbourSql));
      batchParts.push(a);
      counts.items += 1;
      counts.parts += 1;
      counts.part_files += fRows.length;
      counts.part_neighbours += nRows.length;
      const expected: ExpectedPart = { item_id: a.id, items: a.item, parts: pRow, part_files: fRows, part_neighbours: nRows };
      expectedLines.push(JSON.stringify(expected));
      for (const o of partObjects(a.id, {
        touchstoneName: a.touchstoneName, touchstoneBytes: a.touchstone.byteLength, thumbnailBytes: a.thumbnailBytes, plotBytes: a.plotBytes,
        tomlName: a.tomlName, tomlBytes: a.tomlBytes, dxfName: a.dxfName, dxfBytes: a.dxfBytes,
      })) {
        bulk[o.type].push({ key: o.key, file: planPath(out, join(a.part.dir, o.localName)) });
        bulkBytes[o.type] += o.bytes;
      }
      if (batchParts.length >= batchItems) flush();
    }
    flush();
    writeFileSync(join(out, 'expected', `${def.family}.jsonl`), expectedLines.join('\n') + '\n');
  }

  // SQL files.
  const sqlFiles: { file: string; lines: string[]; items: number; first: string | null; last: string | null; replacements?: ImportReplacement[] }[] = [];
  sqlFiles.push({ file: '0000-account.sql', lines: [accountSql(publishedAtMs), ledgerSql('0000-account', sourceVersion, 0)], items: 0, first: null, last: null });
  sqlFiles.push({ file: '0001-families.sql', lines: [...familyRows.map(familySql), ledgerSql('0001-families', sourceVersion, 0)], items: 0, first: null, last: null });
  for (const b of partBatches) sqlFiles.push(b);
  const totalParts = partBatches.reduce((n, b) => n + b.items, 0);
  sqlFiles.push({ file: '9000-finish.sql', lines: [...finishRows.flatMap(row => [finishSql(row), finishBrowseSql(row.family)]), ledgerSql('9000-finish', sourceVersion, 0)], items: 0, first: null, last: null });
  sqlFiles.sort((a, b) => (a.file < b.file ? -1 : a.file > b.file ? 1 : 0));
  const writeBudget = await measureWriteBudget(sqlFiles, dailyWriteBudget);
  let sqlBytes = 0;
  for (const s of sqlFiles) {
    const text = s.lines.join('\n') + '\n';
    sqlBytes += Buffer.byteLength(text);
    writeFileSync(join(out, 'sql', s.file), text);
  }

  // Objects, expected families, state.
  const objects: PlanResult['objects'] = [];
  for (const t of OBJECT_TYPES) {
    writeFileSync(join(out, 'objects', `${t}.json`), JSON.stringify(bulk[t], null, 1) + '\n');
    objects.push({ file: `objects/${t}.json`, content_type: CONTENT_TYPES[t], count: bulk[t].length, bytes: bulkBytes[t] });
  }
  writeFileSync(join(out, 'expected', 'families.jsonl'), familyExpected.map((r) => JSON.stringify(r)).join('\n') + (familyExpected.length ? '\n' : ''));
  const batches = sqlFiles.map((s) => ({ file: s.file, items: s.items, first: s.first, last: s.last }));
  writeFileSync(join(out, 'state.json'), JSON.stringify({ batches: batches.map((b) => ({ batch: b.file.replace(/\.sql$/, ''), items: b.items, status: 'planned' })) }, null, 1) + '\n');

  const refusedTotal = refused.length;
  const objectCount = objects.reduce((n, o) => n + o.count, 0);
  const objectBytes = objects.reduce((n, o) => n + o.bytes, 0);
  const archiveBytes = bulkBytes.zip;
  const totals = { parts: totalParts, refused: refusedTotal, objects: objectCount, object_bytes: objectBytes, sql_bytes: sqlBytes, archive_bytes: archiveBytes };

  // dry-run.txt (deterministic: no clock, no local folder).
  const report: string[] = [];
  report.push('MCWorld parts import plan (dry run)', '');
  report.push(`Source version: ${sourceVersion}`, `Published at: ${options.publishedAt}`, `Licence: ${options.license}`, `Official account: ${OFFICIAL_UID} (${OFFICIAL_NAME}, public id ${OFFICIAL_PUBLIC_ID})`, '');
  report.push('Families (accepted, refused, archive bytes)');
  for (const [family, f] of Object.entries(families)) report.push(`  ${family}: ${fmt(f.parts)} accepted, ${fmt(f.refused)} refused, archive ${f.archive ? fmt(f.archive.bytes) : '-'} bytes`);
  report.push(`  total: ${fmt(totalParts)} accepted, ${fmt(refusedTotal)} refused`, '');
  report.push('Refused parts');
  if (refused.length === 0) report.push('  none');
  for (const r of [...refused].sort((a, b) => (a.folder < b.folder ? -1 : a.folder > b.folder ? 1 : 0))) report.push(`  ${r.folder}: ${r.reason}`);
  report.push('', 'Rows');
  report.push(`  users: 1`, `  part_families: ${familyRows.length}`, `  items: ${fmt(counts.items)}`, `  parts: ${fmt(counts.parts)}`, `  part_files: ${fmt(counts.part_files)}`, `  part_neighbours: ${fmt(counts.part_neighbours)}`, `  part_imports: ${sqlFiles.length}`);
  report.push('', 'Objects (count, bytes)');
  for (const o of objects) report.push(`  ${o.file} (${o.content_type}): ${fmt(o.count)}, ${fmt(o.bytes)} bytes`);
  report.push(`  total: ${fmt(objectCount)}, ${fmt(objectBytes)} bytes`, '');
  report.push(`SQL: ${sqlFiles.length} files, ${fmt(sqlBytes)} bytes`);
  for (const s of sqlFiles) report.push(`  ${s.file}: ${s.lines.length} statements, ${s.items} parts`);
  report.push('', 'Coordinator remote order');
  report.push(...remoteOrder(writeBudget).map((l) => `  ${l}`));
  report.push('', 'verify-rows SELECT list (save each --json output as the named file)');
  const expectedForSelect = { families: familyExpected, parts: new Map<string, ExpectedPart[]>() };
  for (const family of Object.keys(families).filter((f) => families[f].parts > 0)) {
    for (const table of PART_TABLES) {
      const columns = Object.keys(sampleRow(table, family, expectedForSelect, out));
      report.push(`  ${family}-${table}.json: ${selectSql(table, family, columns)}`);
    }
  }
  writeFileSync(join(out, 'dry-run.txt'), report.join('\n') + '\n');

  const plan = {
    written_utc: new Date().toISOString(),
    source_version: sourceVersion,
    published_at: options.publishedAt,
    license: options.license,
    official: { uid: OFFICIAL_UID, public_id: OFFICIAL_PUBLIC_ID, display_name: OFFICIAL_NAME },
    families,
    batches,
    objects,
    totals,
    write_budget: writeBudget,
  };
  writeFileSync(join(out, 'plan.json'), JSON.stringify(plan, null, 1) + '\n');

  const lines = [
    `plan: ${fmt(totalParts)} parts accepted, ${fmt(refusedTotal)} refused, ${Object.values(families).filter((f) => f.parts > 0).length} families`,
    ...Object.entries(families).map(([family, f]) => `  ${family}: ${fmt(f.parts)} accepted, ${fmt(f.refused)} refused`),
    `  sql: ${sqlFiles.length} files, ${fmt(sqlBytes)} bytes`,
    `  ${writeBudgetHeader(writeBudget)}`,
    `  objects: ${fmt(objectCount)}, ${fmt(objectBytes)} bytes`,
    `  archives: ${Object.values(families).filter((f) => f.archive).length}, ${fmt(archiveBytes)} bytes`,
    '  written: plan.json, dry-run.txt, state.json, sql/, objects/, archives/, expected/',
  ];
  return { out, families, refused, batches, objects, totals, write_budget: writeBudget, lines };
}

/** The column list of a table's expected rows (for the SELECT text). */
function sampleRow(table: PartTable, family: string, expected: { families: Row[]; parts: Map<string, ExpectedPart[]> }, out: string): Row {
  if (table === 'part_families') return expected.families.find((f) => f.family === family) ?? {};
  const first = readFileSync(join(out, 'expected', `${family}.jsonl`), 'utf8').split('\n')[0];
  const part = JSON.parse(first) as ExpectedPart;
  if (table === 'items') return part.items as unknown as Row;
  if (table === 'parts') return part.parts as unknown as Row;
  if (table === 'part_files') return (part.part_files[0] ?? { item_id: '', slot: '', file_name: '', content_type: '', bytes: 0 }) as unknown as Row;
  return (part.part_neighbours[0] ?? { item_id: '', rank: 0, neighbour_id: '', distance: 0 }) as unknown as Row;
}

// ---------------------------------------------------------------- state, status, verify-rows

export type StateFile = { batches: { batch: string; items: number; status: string }[]; local?: unknown };

export function readState(out: string): StateFile {
  const path = join(resolve(out), 'state.json');
  if (!existsSync(path)) throw new UsageError('The plan folder has no state.json; run plan first.');
  return JSON.parse(readFileSync(path, 'utf8')) as StateFile;
}

export function writeState(out: string, state: StateFile): void {
  writeFileSync(join(resolve(out), 'state.json'), JSON.stringify(state, null, 1) + '\n');
}

function readWranglerJson(path: string): unknown {
  const bytes = readFileSync(path);
  // Windows PowerShell writes a UTF-16 LE BOM when a command's output is redirected.
  const encoding = bytes[0] === 0xff && bytes[1] === 0xfe ? 'utf-16le' : 'utf-8';
  return JSON.parse(new TextDecoder(encoding).decode(bytes));
}

export function runStatus(options: { out: string; ledger?: string }): { pending: string[]; lines: string[] } {
  const planFile = join(resolve(options.out), 'plan.json');
  if (!existsSync(planFile)) throw new UsageError('The plan folder has no plan.json; run plan first.');
  const plan = JSON.parse(readFileSync(planFile, 'utf8')) as { kind?: string; source_version?: string; write_budget?: WriteBudget };
  if (plan.kind === 'starter-thumbs') {
    if (!plan.write_budget) throw new UsageError('Regenerate this historical plan to measure its D1 writes.');
    if (options.ledger) throw new UsageError('Check the thumbnail revisions directly for thumbnail-only plans.');
    const pending = plan.write_budget.days.flatMap(day => day.batches.map(batch => batch.file));
    return { pending, lines: writeBudgetStatus(plan.write_budget, new Set(pending)) };
  }
  const state = readState(options.out);
  if (options.ledger) {
    const rows = wranglerRows(readWranglerJson(options.ledger));
    if (plan.write_budget && rows.some(row => typeof row.source_version !== 'string')) {
      throw new UsageError('Refresh the ledger using SELECT batch, source_version, items FROM part_imports ORDER BY batch.');
    }
    const applied = new Map(rows.map(row => [String(row.batch), row]));
    for (const b of state.batches) {
      const row = applied.get(b.batch);
      const matches = row && Number(row.items) === b.items && (row.source_version === undefined || row.source_version === plan.source_version);
      if (matches) {
        if (b.status !== 'verified-remote') b.status = 'applied-remote';
      } else if (b.status === 'applied-remote' || b.status === 'verified-remote') {
        b.status = 'planned';
      }
    }
    writeState(options.out, state);
  }
  const pending = state.batches.filter((b) => b.status !== 'applied-remote' && b.status !== 'verified-remote').map((b) => `${b.batch}.sql`);
  const byStatus = new Map<string, number>();
  for (const b of state.batches) byStatus.set(b.status, (byStatus.get(b.status) ?? 0) + 1);
  const itemLabel = isStarterPlan(options.out) ? 'starters' : 'parts';
  const lines = [
    `status: ${state.batches.length} batches; ${[...byStatus.entries()].map(([s, n]) => `${n} ${s}`).join(', ')}`,
    ...(options.ledger
      ? [pending.length === 0 ? 'every batch is applied remotely' : `still to run, in order (${pending.length})`]
      : state.batches.map((b) => `  sql/${b.batch}.sql: ${b.status}, ${b.items} ${itemLabel}`)),
    ...(plan.write_budget
      ? writeBudgetStatus(plan.write_budget, new Set(pending))
      : ['This historical plan has no D1 write budget. Regenerate it before applying SQL.', ...pending.map(f => `  sql/${f}`)]),
  ];
  return { pending, lines };
}

export function runVerifyRows(options: { out: string; rows: string }): { differences: Difference[]; checked: number; missingFiles: string[]; lines: string[] } {
  const out = resolve(options.out);
  const queries = isStarterPlan(out) ? starterQueries(out) : (() => {
    const expected = readExpected(out);
    return expected.families.flatMap(({ family }) => PART_TABLES.map((table) => ({
      table, file: `${family}-${table}.json`, expected: expectedRowsOf(table, String(family), expected),
    })));
  })();
  const differences: Difference[] = [];
  let checked = 0;
  const missingFiles: string[] = [];
  for (const query of queries) {
    const file = join(options.rows, query.file);
    if (!existsSync(file)) {
      missingFiles.push(query.file);
      continue;
    }
    const got = wranglerRows(readWranglerJson(file));
    checked += query.expected.length;
    differences.push(...compareRows(query.table, query.expected, got));
  }
  const lines = [
    `verify-rows: ${fmt(checked)} expected rows checked, ${fmt(differences.length)} differences, ${missingFiles.length} result files missing`,
    ...missingFiles.map((f) => `  missing file: ${f}`),
    ...differences.slice(0, 20).map((d) => `  ${d.table} ${d.key}: ${d.problem}${d.columns ? ` (${d.columns.join(', ')})` : ''}`),
  ];
  if (differences.length > 20) lines.push(`  ... ${differences.length - 20} more`);
  return { differences, checked, missingFiles, lines };
}

// ---------------------------------------------------------------- command line

function parseArgs(argv: string[]): { command: string; flags: Map<string, string[]>; switches: Set<string> } {
  const [command = '', ...rest] = argv;
  const flags = new Map<string, string[]>();
  const switches = new Set<string>();
  const valued = new Set(['--export', '--seed', '--feature', '--out', '--license', '--published-at', '--source-version', '--families', '--batch-items', '--daily-write-budget', '--ledger', '--rows', '--thumbnails', '--thumbnail-view', '--starter-plan', '--only', '--from-rev', '--file', '--chunk-size', '--pace-ms']);
  for (let i = 0; i < rest.length; i += 1) {
    const arg = rest[i];
    if (valued.has(arg)) {
      const v = rest[i + 1];
      if (v === undefined) throw new UsageError(`${arg} needs a value.`);
      flags.set(arg, [...(flags.get(arg) ?? []), v]);
      i += 1;
    } else if (arg === '--force' || arg === '--twice' || arg === '--allow-placeholder-thumbs') switches.add(arg);
    else throw new UsageError('Unknown command-line argument.');
  }
  return { command, flags, switches };
}

export async function main(argv: string[]): Promise<{ code: number; lines: string[] }> {
  try {
    const { command, flags, switches } = parseArgs(argv);
    const one = (name: string) => flags.get(name)?.[flags.get(name)!.length - 1];
    const out = one('--out') ?? '';
    if (command !== 'plan-starters' && switches.has('--allow-placeholder-thumbs')) {
      throw new UsageError('--allow-placeholder-thumbs applies to plan-starters.');
    }
    if (command !== 'upload-r2' && (flags.has('--chunk-size') || flags.has('--pace-ms'))) {
      throw new UsageError('--chunk-size and --pace-ms apply to upload-r2.');
    }
    const budgetFlag = one('--daily-write-budget');
    if (budgetFlag !== undefined && !['plan', 'plan-starters', 'plan-starter-thumbs'].includes(command)) {
      throw new UsageError('--daily-write-budget applies to plan commands.');
    }
    const dailyWriteBudget = budgetFlag === undefined ? undefined : Number(budgetFlag);
    if (command !== 'plan-starter-thumbs' && (flags.has('--only') || flags.has('--from-rev'))) {
      throw new UsageError('--only and --from-rev are for plan-starter-thumbs.');
    }
    if (command === 'check-aedt') {
      const files = flags.get('--file') ?? [];
      if (!files.length || out) throw new UsageError('Give one or more --file paths for the read-only check.');
      const lines: string[] = [];
      let code = 0;
      for (const file of files) {
        try {
          const hits = scanAedtPrivacy(readAedtPrivacyFile(file));
          lines.push(`${file}: ${hits.length} privacy hit(s)`);
          for (const hit of hits) lines.push(`  ${describeAedtHit(hit)}`);
          if (hits.length) code = 1;
        } catch (error) {
          code = 1;
          lines.push(`${file}: ${reasonOf(error)}`);
        }
      }
      return { code, lines };
    }
    if (command === 'scrub-aedt') {
      if (flags.get('--file')?.length !== 1) throw new UsageError('Give one --file and a new .aedt path for --out.');
      return { code: 0, lines: scrubAedt(one('--file')!, out) };
    }
    if (command === 'plan-starters') {
      const result = await runStarterPlan({
        seed: one('--seed') ?? '',
        thumbnails: one('--thumbnails'),
        thumbnailView: one('--thumbnail-view'),
        allowPlaceholderThumbs: switches.has('--allow-placeholder-thumbs'),
        out,
        publishedAt: one('--published-at') ?? '',
        feature: (flags.get('--feature') ?? []).flatMap((value) => value.split(',').map((slug) => slug.trim())),
        batchItems: one('--batch-items') === undefined ? undefined : Number(one('--batch-items')),
        dailyWriteBudget,
        force: switches.has('--force'),
      });
      return { code: result.refused.length ? 1 : 0, lines: result.lines };
    }
    if (command === 'plan-starter-thumbs') {
      const fromRev = one('--from-rev');
      if (fromRev !== undefined && !/^\d+$/.test(fromRev)) throw new UsageError('Give a nonnegative integer for --from-rev.');
      return { code: 0, lines: (await runStarterThumbPlan({
        thumbnails: one('--thumbnails') ?? '', out,
        only: one('--only')?.split(',').map(id => id.trim()),
        fromRev: fromRev === undefined ? undefined : Number(fromRev),
        dailyWriteBudget,
      })).lines };
    }
    if (command === 'plan') {
      const result = await runPlan({
        exports: (flags.get('--export') ?? []).flatMap((v) => v.split(',')).filter((v) => v !== ''),
        out,
        license: one('--license') ?? '',
        publishedAt: one('--published-at') ?? '',
        sourceVersion: one('--source-version'),
        families: one('--families')?.split(',').filter((v) => v !== ''),
        batchItems: one('--batch-items') === undefined ? undefined : Number(one('--batch-items')),
        dailyWriteBudget,
        force: switches.has('--force'),
      });
      return { code: 0, lines: result.lines };
    }
    if (!out) throw new UsageError('Give --out, the plan folder.');
    if (command === 'upload-r2') {
      const chunkSize = one('--chunk-size');
      const paceMs = one('--pace-ms');
      const { uploaded, skipped } = await uploadR2({
        out,
        chunkSize: chunkSize === undefined ? undefined : Number(chunkSize),
        paceMs: paceMs === undefined ? undefined : Number(paceMs),
      });
      return { code: 0, lines: [`upload-r2: ${uploaded} chunks uploaded, ${skipped} previously completed.`] };
    }
    if (command === 'verify-local') {
      const { verifyLocal } = await import('./local-workerd.ts');
      const result = await verifyLocal(out, { twice: switches.has('--twice'), starterPlan: one('--starter-plan') });
      return { code: result.ok ? 0 : 1, lines: result.lines };
    }
    if (command === 'status') return { code: 0, lines: runStatus({ out, ledger: one('--ledger') }).lines };
    if (command === 'verify-rows') {
      const rows = one('--rows');
      if (!rows) throw new UsageError('Give --rows, the folder of wrangler --json outputs.');
      const result = runVerifyRows({ out, rows });
      return { code: result.differences.length === 0 && result.missingFiles.length === 0 ? 0 : 1, lines: result.lines };
    }
    throw new UsageError('Use one of: plan, plan-starters, plan-starter-thumbs, check-aedt, scrub-aedt, verify-local, upload-r2, status, verify-rows.');
  } catch (error) {
    return { code: error instanceof UsageError ? 2 : 1, lines: [`error: ${reasonOf(error)}`] };
  }
}

if (process.argv[1] && resolve(process.argv[1]) === fileURLToPath(import.meta.url)) {
  const result = await main(process.argv.slice(2));
  for (const l of result.lines) console.log(l);
  process.exitCode = result.code;
}
