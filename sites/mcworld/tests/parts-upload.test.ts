import assert from 'node:assert/strict';
import { mkdirSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join, resolve } from 'node:path';
import test from 'node:test';
import type { TestContext } from 'node:test';
import { main } from '../tools/parts/import-parts.ts';
import { CONTENT_TYPES, OBJECT_TYPES } from '../tools/parts/objects.ts';
import type { BulkEntry, ObjectType } from '../tools/parts/objects.ts';
import { uploadR2 } from '../tools/parts/upload-r2.ts';

function plan(t: TestContext, counts: Partial<Record<ObjectType, number>>): string {
  const scratch = tmpdir();
  const out = mkdtempSync(join(scratch, 'parts-upload-'));
  assert.equal(resolve(out, '..'), resolve(scratch));
  t.after(() => rmSync(out, { recursive: true, force: true }));
  mkdirSync(join(out, 'objects'));
  const objects = OBJECT_TYPES.map(type => {
    const count = counts[type] ?? 0;
    const file = `objects/${type}.json`;
    const entries = Array.from({ length: count }, (_, index) => ({
      key: `${type}/${index + 1}`, file: `payloads/${type}-${index + 1}`,
    }));
    writeFileSync(join(out, file), JSON.stringify(entries));
    return { file, count, content_type: CONTENT_TYPES[type] };
  });
  writeFileSync(join(out, 'plan.json'), JSON.stringify({
    written_utc: '2026-12-04T01:00:00.000Z', source_version: '2026-12-04T00:00:00.000Z', objects,
  }));
  return out;
}

function entriesAt(filename: string): BulkEntry[] {
  return JSON.parse(readFileSync(filename, 'utf8')) as BulkEntry[];
}

function clock() {
  let time = Date.parse('2026-12-04T01:10:00.000Z');
  const waits: number[] = [];
  return {
    now: () => time,
    wait: async (ms: number) => { waits.push(ms); time += ms; },
    log: () => {},
    waits,
  };
}

test('parts upload backs off on 429 and rate-limit messages and preserves every object exactly once in R2', async t => {
  const out = plan(t, { touchstone: 301, png: 1 });
  const timer = clock();
  const starts: { size: number; type: string }[] = [];
  const objects = new Map<string, string>();
  const result = await uploadR2({ out }, {
    ...timer,
    bulkPut: async (cwd, file, type) => {
      assert.equal(cwd, out);
      const entries = entriesAt(file);
      starts.push({ size: entries.length, type });
      for (const entry of entries.slice(0, 1)) objects.set(entry.key, entry.file);
      if (starts.length === 1) throw new Error('Failed to fetch /r2/objects/touchstone/2 - 429: ;');
      if (starts.length === 2) throw new Error('Cloudflare API rate limit exceeded');
      for (const entry of entries) objects.set(entry.key, entry.file);
    },
  });
  assert.deepEqual(result, { uploaded: 3, skipped: 0 });
  assert.deepEqual(starts, [
    ...[300, 300, 300, 1].map(size => ({ size, type: CONTENT_TYPES.touchstone })),
    { size: 1, type: CONTENT_TYPES.png },
  ]);
  assert.deepEqual(timer.waits, [310_000, 620_000, 86_000, 86_000]);
  assert.deepEqual([...objects], [
    ...Array.from({ length: 301 }, (_, index) => [`touchstone/${index + 1}`, `payloads/touchstone-${index + 1}`]),
    ['png/1', 'payloads/png-1'],
  ]);
});

test('parts upload resumes at the interrupted chunk and skips completed chunks on subsequent runs', async t => {
  const out = plan(t, { dxf: 5 });
  const timer = clock();
  const attempted: string[][] = [];
  const objects = new Map<string, string>();
  let interrupt = true;
  const deps = {
    ...timer,
    bulkPut: async (_cwd: string, file: string) => {
      const entries = entriesAt(file);
      attempted.push(entries.map(entry => entry.key));
      for (const entry of entries) {
        objects.set(entry.key, entry.file);
        if (entry.key === 'dxf/3' && interrupt) throw new Error('Interrupted');
      }
    },
  };
  const options = { out, chunkSize: 2, paceMs: 45 };
  await assert.rejects(uploadR2(options, deps), /dxf-2: Interrupted/);
  interrupt = false;
  await assert.rejects(uploadR2({ ...options, chunkSize: 3 }, deps), /differs from the saved R2 upload/);
  assert.deepEqual(await uploadR2(options, deps), { uploaded: 2, skipped: 1 });
  assert.deepEqual(await uploadR2(options, deps), { uploaded: 0, skipped: 3 });
  assert.deepEqual(attempted, [['dxf/1', 'dxf/2'], ['dxf/3', 'dxf/4'], ['dxf/3', 'dxf/4'], ['dxf/5']]);
  assert.deepEqual(timer.waits, [45, 45]);
  assert.deepEqual([...objects.keys()], ['dxf/1', 'dxf/2', 'dxf/3', 'dxf/4', 'dxf/5']);

  // The CLI accepts these options and honors the saved state without invoking Wrangler.
  assert.deepEqual(await main(['upload-r2', '--out', out, '--chunk-size', '2', '--pace-ms', '45']), {
    code: 0, lines: ['upload-r2: 0 chunks uploaded, 3 previously completed.'],
  });
});
