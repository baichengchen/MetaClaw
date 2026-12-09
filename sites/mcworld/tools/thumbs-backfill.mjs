#!/usr/bin/env node
// Local thumbnail backfill (lane mcwthumb, DESIGN-THUMBS 4) for the Worker's LOCAL workerd state only:
// opens the local D1 (binding DB, database `mcworld`) and R2 (binding ITEMS) that `wrangler dev` /
// `wrangler d1 ... --local` keep under --persist-to, through Miniflare from the site's node_modules, and
// runs the same backfillThumbnails() the administrator route runs. No network, nothing remote.
//
//   node sites/mcworld/tools/thumbs-backfill.mjs [--persist-to <dir>] [--apply] [--limit N]
//        [--regenerate-below V] [--check-objects]
//
// --persist-to is Miniflare's resource persistence path (wrangler's `<persist-to>/v3`); default
// sites/mcworld/.wrangler/state/v3. A dry run is the default: it prints one line per candidate
// (`<id> <kind> <reason>`) and a final count, and writes nothing. --apply writes the images.

import { existsSync, readFileSync } from 'node:fs';
import { createRequire } from 'node:module';
import { dirname, join, resolve } from 'node:path';
import { fileURLToPath, pathToFileURL } from 'node:url';

const HERE = dirname(fileURLToPath(import.meta.url));
const WORKER = resolve(HERE, '..');
const REPO = resolve(WORKER, '..', '..');

function usage(message) {
  if (message) console.error(message);
  console.error('usage: node sites/mcworld/tools/thumbs-backfill.mjs [--persist-to <dir>] [--apply] [--limit N] [--regenerate-below V] [--check-objects]');
  process.exit(2);
}

export function parseArgs(argv) {
  const options = { persistTo: join(WORKER, '.wrangler', 'state', 'v3'), apply: false, limit: 100, regenerateBelow: null, checkObjects: false };
  for (let i = 0; i < argv.length; i += 1) {
    const arg = argv[i];
    const value = () => {
      const next = argv[i + 1];
      if (next === undefined || next.startsWith('--')) usage(`${arg} needs a value.`);
      i += 1;
      return next;
    };
    if (arg === '--persist-to') options.persistTo = resolve(value());
    else if (arg === '--apply') options.apply = true;
    else if (arg === '--check-objects') options.checkObjects = true;
    else if (arg === '--limit') {
      const n = Number(value());
      if (!Number.isInteger(n) || n < 1 || n > 500) usage('--limit must be 1 to 500.');
      options.limit = n;
    } else if (arg === '--regenerate-below') {
      const n = Number(value());
      if (!Number.isInteger(n) || n < 1) usage('--regenerate-below must be a positive whole number.');
      options.regenerateBelow = n;
    } else if (arg === '--help' || arg === '-h') usage();
    else usage(`Unknown argument ${arg}.`);
  }
  return options;
}

/** The D1 database id and R2 bucket name the local state uses, from wrangler.jsonc (comment lines removed). */
function bindings() {
  const text = readFileSync(join(WORKER, 'wrangler.jsonc'), 'utf8');
  const config = JSON.parse(text.split('\n').filter((line) => !/^\s*\/\//.test(line)).join('\n'));
  const d1 = (config.d1_databases ?? []).find((d) => d.binding === 'DB');
  const r2 = (config.r2_buckets ?? []).find((b) => b.binding === 'ITEMS');
  if (!d1 || !r2) throw new Error('wrangler.jsonc has no DB or ITEMS binding.');
  return { database: d1.preview_database_id ?? d1.database_id, bucket: r2.preview_bucket_name ?? r2.bucket_name };
}

/** Runs the backfill against the local state; `log` receives each output line. Returns the totals. */
export async function runBackfill(options, log = (line) => console.log(line)) {
  const siteRequire = createRequire(join(REPO, 'demos', 'metaRayBan_antenna', 'site', 'package.json'));
  const { Miniflare, convertV4MiniflareOptions } = siteRequire('miniflare');
  const { backfillThumbnails } = await import(pathToFileURL(join(WORKER, 'src', 'thumbs', 'backfill.ts')).href);
  const { database, bucket: bucketName } = bindings();
  const mf = new Miniflare(convertV4MiniflareOptions({
    modules: true,
    script: 'export default { fetch() { return new Response(null, { status: 404 }); } };',
    compatibilityDate: '2026-09-01',
    d1Databases: { DB: database },
    r2Buckets: { ITEMS: bucketName },
    resourcePersistencePath: options.persistTo,
    cf: false,
    telemetry: { enabled: false },
  }));
  let candidates = 0;
  let written = 0;
  try {
    const db = await mf.getD1Database('DB');
    const bucket = await mf.getR2Bucket('ITEMS');
    let after = null;
    for (let page = 0; page < 100_000; page += 1) {
      const result = await backfillThumbnails(db, bucket, {
        dryRun: !options.apply,
        limit: options.limit,
        after,
        regenerateBelow: options.regenerateBelow,
        checkObjects: options.checkObjects,
        now: Date.now(),
      });
      for (const c of result.candidates) log(`${c.id} ${c.kind} ${c.reason}`);
      candidates += result.candidates.length;
      written += result.written;
      if (result.nextAfter === null) break;
      after = result.nextAfter;
    }
  } finally {
    await mf.dispose();
  }
  log(options.apply ? `${candidates} candidates, ${written} images written.` : `${candidates} candidates (dry run; nothing written).`);
  return { candidates, written };
}

if (process.argv[1] && resolve(process.argv[1]) === fileURLToPath(import.meta.url)) {
  const options = parseArgs(process.argv.slice(2));
  if (!existsSync(options.persistTo)) {
    console.error(`There is no local state at ${options.persistTo}; run the Worker locally first or pass --persist-to.`);
    process.exit(1);
  }
  runBackfill(options).catch((error) => {
    console.error(error instanceof Error ? error.message : String(error));
    process.exit(1);
  });
}
