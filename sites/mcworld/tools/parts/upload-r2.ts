import { spawn } from 'node:child_process';
import { existsSync, mkdirSync, readFileSync, renameSync, rmSync, writeFileSync } from 'node:fs';
import { join, resolve } from 'node:path';
import { setTimeout as sleep } from 'node:timers/promises';
import { CONTENT_TYPES, OBJECT_TYPES } from './objects.ts';
import type { BulkEntry } from './objects.ts';
import { REPO_ROOT, TOOL_DIR, UsageError } from './plan-paths.ts';

const BUCKET = 'mcworld-items';
const WRANGLER = join(REPO_ROOT, 'demos/metaRayBan_antenna/site/node_modules/wrangler/bin/wrangler.js');
const CONFIG = resolve(TOOL_DIR, '../../wrangler.jsonc');
const DEFAULT_CHUNK_SIZE = 300;
const DEFAULT_PACE_MS = 86_000;
const RETRY_BASE_MS = 310_000;
const RETRY_MAX_MS = 900_000;
const MAX_ATTEMPTS = 8;

type Chunk = { id: string; contentType: string; entries: BulkEntry[] };
type Dependencies = {
  bulkPut: (cwd: string, filename: string, contentType: string) => Promise<void>;
  wait: (ms: number) => Promise<unknown>;
  now: () => number;
  log: (message: string) => void;
};

function readJson<T>(file: string): T {
  return JSON.parse(readFileSync(file, 'utf8')) as T;
}

function atomicWrite(file: string, contents: string): void {
  // A process interruption leaves the previous checkpoint or the new one intact.
  const draft = `${file}.${process.pid}.tmp`;
  try {
    writeFileSync(draft, contents);
    renameSync(draft, file);
  } finally {
    rmSync(draft, { force: true });
  }
}

function readChunks(out: string, chunkSize: number): { manifest: string; chunks: Chunk[] } {
  const plan = readJson<{
    written_utc?: string;
    source_version?: string;
    objects?: { file: string; content_type: string; count: number }[];
  }>(join(out, 'plan.json'));
  if (!plan.written_utc || !plan.source_version || !Array.isArray(plan.objects) || plan.objects.length !== OBJECT_TYPES.length) {
    throw new UsageError('Give --out for a parts import plan.');
  }
  const keys = new Set<string>();
  const chunks: Chunk[] = [];
  for (const type of OBJECT_TYPES) {
    const file = `objects/${type}.json`;
    const group = plan.objects.find(entry => entry.file === file);
    const contentType = CONTENT_TYPES[type];
    if (!group || group.content_type !== contentType) throw new UsageError(`Invalid parts upload group: ${file}.`);
    const entries = readJson<BulkEntry[]>(join(out, file));
    if (!Array.isArray(entries) || entries.length !== group.count) throw new UsageError(`Invalid object count: ${file}.`);
    for (const entry of entries) {
      if (!entry || typeof entry.key !== 'string' || !entry.key || typeof entry.file !== 'string' || !entry.file || keys.has(entry.key)) {
        throw new UsageError(`Invalid object entry or duplicate key: ${file}.`);
      }
      keys.add(entry.key);
    }
    for (let offset = 0; offset < entries.length; offset += chunkSize) {
      chunks.push({
        id: `${type}-${offset / chunkSize + 1}`,
        contentType,
        entries: entries.slice(offset, offset + chunkSize),
      });
    }
  }
  const manifest = JSON.stringify({ version: 1, bucket: BUCKET, written: plan.written_utc, source: plan.source_version, chunkSize, chunks });
  return { manifest, chunks };
}

function isRateLimit(message: string): boolean {
  return /\b(?:too many requests|rate[-_ ]*limit(?:ed|ing)?)\b/i.test(message)
    || /\b(?:http(?: error)?|status(?: code)?|code)[:= ]+429\b/i.test(message)
    || /Failed to fetch .* - 429:/i.test(message)
    || /\b(?:error )?code[:= ]+1015\b/i.test(message);
}

/** Wrangler prints upload progress before each PUT. Only accept it together with a clean exit. */
function wranglerBulkPut(cwd: string, filename: string, contentType: string): Promise<void> {
  return new Promise((resolve, reject) => {
    const child = spawn(process.execPath, [
      WRANGLER, 'r2', 'bulk', 'put', BUCKET, '--remote', '--force', '--config', CONFIG,
      '--filename', filename, '--ct', contentType, '--concurrency', '4',
    ], { cwd, stdio: ['ignore', 'pipe', 'pipe'] });
    let output = '';
    child.stdout.setEncoding('utf8').on('data', (data: string) => { output += data; });
    child.stderr.setEncoding('utf8').on('data', (data: string) => { output += data; });
    child.once('error', reject);
    child.once('close', (code, signal) => {
      if (code === 0 && /\bUploaded 100%/.test(output)) {
        resolve();
        return;
      }
      const lines = output.split(/\r?\n/);
      const reason = lines.find(isRateLimit) ?? lines.find(line => /error|failed/i.test(line));
      reject(new Error(`Wrangler bulk upload failed (exit ${code ?? signal}). ${reason?.trim() ?? 'No completion received.'}`));
    });
  });
}

export async function uploadR2(
  options: { out: string; chunkSize?: number; paceMs?: number },
  deps: Dependencies = { bulkPut: wranglerBulkPut, wait: sleep, now: Date.now, log: console.log },
): Promise<{ uploaded: number; skipped: number }> {
  const out = resolve(options.out);
  const chunkSize = options.chunkSize ?? DEFAULT_CHUNK_SIZE;
  const paceMs = options.paceMs ?? Math.ceil(DEFAULT_PACE_MS * Math.max(1, chunkSize / DEFAULT_CHUNK_SIZE));
  if (!Number.isSafeInteger(chunkSize) || chunkSize < 1 || chunkSize > 1100) throw new UsageError('--chunk-size must be 1 to 1100.');
  if (!Number.isSafeInteger(paceMs) || paceMs < 0 || paceMs > 2_147_483_647) throw new UsageError('--pace-ms must be a valid nonnegative timer interval.');
  const { manifest, chunks } = readChunks(out, chunkSize);

  const stateDir = join(out, 'tmp', 'r2-upload');
  mkdirSync(stateDir, { recursive: true });
  const manifestFile = join(stateDir, 'manifest.json');
  if (!existsSync(manifestFile)) atomicWrite(manifestFile, manifest);
  if (readFileSync(manifestFile, 'utf8') !== manifest) {
    throw new UsageError('This plan or chunk size differs from the saved R2 upload. Resume with the original inputs or use a fresh plan folder.');
  }

  let uploaded = 0;
  let skipped = 0;
  let lastCompleted: number | undefined;
  const inputFile = join(stateDir, `bulk-${process.pid}.json`);
  try {
    for (const chunk of chunks) {
      const checkpoint = join(stateDir, `${chunk.id}.done.json`);
      if (existsSync(checkpoint)) {
        const completedAt = readJson<number>(checkpoint);
        if (!Number.isSafeInteger(completedAt) || completedAt < 0) throw new Error(`Invalid R2 checkpoint: ${chunk.id}.`);
        lastCompleted = Math.max(lastCompleted ?? 0, completedAt);
        skipped += 1;
        continue;
      }
      if (lastCompleted !== undefined) {
        const delay = lastCompleted + paceMs - deps.now();
        if (delay > 0) await deps.wait(delay);
      }
      writeFileSync(inputFile, JSON.stringify(chunk.entries));
      for (let attempt = 1; ; attempt += 1) {
        try {
          await deps.bulkPut(out, inputFile, chunk.contentType);
          break;
        } catch (error) {
          const message = error instanceof Error ? error.message : String(error);
          if (!isRateLimit(message) || attempt === MAX_ATTEMPTS) throw new Error(`${chunk.id}: ${message}`, { cause: error });
          const backoff = Math.min(RETRY_BASE_MS * 2 ** (attempt - 1), RETRY_MAX_MS);
          deps.log(`${chunk.id}: rate limited, retrying in ${backoff / 1000}s.`);
          await deps.wait(backoff);
        }
      }
      lastCompleted = deps.now();
      atomicWrite(checkpoint, JSON.stringify(lastCompleted));
      uploaded += 1;
      deps.log(`${chunk.id}: uploaded ${chunk.entries.length} objects.`);
    }
  } finally {
    rmSync(inputFile, { force: true });
  }
  return { uploaded, skipped };
}
