// DESIGN-THUMBS 5: the thumbnail guarantee in local workerd (Miniflare) with a real D1 and R2 binding and
// every migration 0001..0007 present. No network: cf data off, telemetry off, nothing remote. The Worker
// is bundled from the test entry of tests/workerd.test.ts; the backfill runs in this process against
// Miniflare's D1 and R2 bindings. The upload case needs MOUNT-THUMBS.patch and skips before it.

import assert from 'node:assert/strict';
import { mkdtempSync, readFileSync, rmSync, writeFileSync } from 'node:fs';
import { createRequire } from 'node:module';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { fileURLToPath } from 'node:url';
import { after, before, test } from 'node:test';
import { assertSafeSvg } from '../../../demos/metaRayBan_antenna/site/lib/mcworld/thumbs/shared.ts';
import { backfillThumbnails } from '../src/thumbs/backfill.ts';
import type { Bucket, Db } from '../src/store.ts';
import { ACTIVATE_BROWSE_FIXTURE_SQL, migrationFiles, migrationStatements as statementsOf } from '../tools/parts/migration-statements.ts';
import { uploadBody } from './helpers/harness.ts';
import { touchstoneV1 } from './helpers/thumb-fixtures.ts';
import { fileEnvelope } from './helpers/thumb-harness.ts';
import { PROJECT_ID, createTestKey, firebaseClaims, signToken } from './helpers/tokens.ts';
import type { TestKey } from './helpers/tokens.ts';

const siteRequire = createRequire(new URL('../../../demos/metaRayBan_antenna/site/package.json', import.meta.url));
const esbuild = siteRequire('esbuild');
const { Miniflare, convertV4MiniflareOptions } = siteRequire('miniflare');
const ENTRY = new URL('./helpers/workerd-entry.ts', import.meta.url);

let mf: any;
let assetsDir = '';
let key: TestKey;
let db: Db & { prepare(sql: string): any };
let bucket: Bucket;
let mounted = false;

/** Apply every migration in file-name order. */
function migrationStatements(): string[] {
  return [...migrationFiles().flatMap((path) => statementsOf(readFileSync(path, 'utf8'))), ACTIVATE_BROWSE_FIXTURE_SQL];
}

before(async () => {
  key = await createTestKey('thumb-workerd-key');
  assetsDir = mkdtempSync(join(tmpdir(), 'mcworld-thumb-assets-'));
  writeFileSync(join(assetsDir, 'index.html'), '<!doctype html><title>MCWorld</title>');
  const built = await esbuild.build({
    entryPoints: [fileURLToPath(ENTRY)], bundle: true, format: 'esm', platform: 'neutral', target: 'es2022', write: false, logLevel: 'silent',
  });
  mf = new Miniflare(
    convertV4MiniflareOptions({
      modules: true,
      script: built.outputFiles[0].text,
      compatibilityDate: '2026-09-01',
      d1Databases: ['DB'],
      r2Buckets: ['ITEMS'],
      assets: { directory: assetsDir, binding: 'ASSETS', run_worker_first: ['/api/*'], routerConfig: { has_user_worker: true }, assetConfig: { not_found_handling: 'single-page-application' } },
      bindings: { FIREBASE_PROJECT_ID: PROJECT_ID, STUDIO_ORIGIN: 'https://metahz.ai', ADMIN_UIDS: 'workerd-admin', TEST_JWKS: JSON.stringify({ keys: [key.jwk] }) },
      cf: false,
      telemetry: { enabled: false },
    }),
  );
  db = await mf.getD1Database('DB');
  bucket = await mf.getR2Bucket('ITEMS');
  await db.batch(migrationStatements().map((sql) => db.prepare(sql)));
  const probe = await mf.dispatchFetch('http://localhost/api/v1/items/0000000000/cover', { method: 'PUT' });
  await probe.text();
  mounted = probe.status !== 404 && probe.status !== 405;
});

after(async () => {
  await mf?.dispose();
  if (assetsDir) rmSync(assetsDir, { recursive: true, force: true });
});

async function token(uid: string): Promise<string> {
  return signToken(key, firebaseClaims(uid, Date.now()));
}

async function seedUser(uid: string): Promise<void> {
  await db.prepare('INSERT OR IGNORE INTO users (uid, display_name, points, created_at) VALUES (?, ?, 0, ?)').bind(uid, `Seed ${uid}`, Date.now()).run();
  await db.prepare(`INSERT INTO points_ledger (uid, delta, reason, item_id, created_at) VALUES (?, 5580, 'seed', NULL, ?)`).bind(uid, Date.now()).run();
  await db.prepare('UPDATE users SET points = 5580 WHERE uid = ?').bind(uid).run();
}

test('workerd: an upload without an image stores the generated SVG and serves it at thumbnail_url', async (t) => {
  if (!mounted) {
    t.skip('needs MOUNT-THUMBS.patch (publishItem stores the image)');
    return;
  }
  await seedUser('w-maker');
  const json = await mf.dispatchFetch('http://localhost/api/v1/items', {
    method: 'POST',
    headers: { Authorization: `Bearer ${await token('w-maker')}`, 'Content-Type': 'application/json' },
    body: JSON.stringify(uploadBody({ summary: {} })),
  });
  const created = JSON.parse(await json.text());
  assert.equal(json.status, 201, JSON.stringify(created));
  assert.deepEqual(created.thumbnail, { source: 'generated' });
  const { payload: _payload, ...metadata } = uploadBody({ kind: 'foreign-touchstone', fileName: 'f.s2p', summary: {} });
  const file = await mf.dispatchFetch('http://localhost/api/v1/items', {
    method: 'POST',
    headers: { Authorization: `Bearer ${await token('w-maker')}`, 'Content-Type': 'application/octet-stream' },
    body: new Uint8Array(await fileEnvelope(metadata, new TextEncoder().encode(touchstoneV1(2, 101, 'DB'))).arrayBuffer()),
  });
  const fileItem = JSON.parse(await file.text());
  assert.equal(file.status, 201, JSON.stringify(fileItem));
  for (const item of [created.item, fileItem.item]) {
    const row = await db.prepare('SELECT has_thumbnail, thumbnail_type, thumbnail_source FROM items WHERE id = ?').bind(item.id).first();
    assert.deepEqual({ ...row }, { has_thumbnail: 1, thumbnail_type: 'svg', thumbnail_source: 'generated' });
    const object = await bucket.get(`items/${item.id}/thumbnail.svg`);
    assert.ok(object);
    const svg = await object.text();
    assertSafeSvg(svg);
    const served = await mf.dispatchFetch(`http://localhost${item.thumbnail_url}`);
    assert.equal(served.status, 200);
    assert.equal(served.headers.get('Content-Type'), 'image/svg+xml; charset=utf-8');
    assert.equal(await served.text(), svg);
  }
  const plotted = await (await bucket.get(`items/${fileItem.item.id}/thumbnail.svg`))!.text();
  assert.equal((plotted.match(/<polyline /g) ?? []).length, 2, 'the Touchstone curves are drawn from the uploaded file');
});

test('workerd: the backfill over real D1 and R2 bindings (dry run, apply, idempotent second apply)', async () => {
  await seedUser('w-owner');
  const now = Date.now();
  const ids = ['wb00000001', 'wb00000002', 'wb00000003'];
  const kinds = ['unit-cell', 'foreign-touchstone', 'foreign-step'];
  for (let i = 0; i < ids.length; i += 1) {
    const binary = kinds[i] !== 'unit-cell';
    const fileText = kinds[i] === 'foreign-touchstone' ? touchstoneV1(1, 51) : binary ? 'ISO-10303-21;' : '{}';
    const fileName = kinds[i] === 'foreign-touchstone' ? 'a.s1p' : binary ? 'a.step' : null;
    await db.prepare(`INSERT INTO items (id, owner_uid, kind, schema, title, description, tags, license, summary, payload_bytes,
        has_thumbnail, remix_of, status, downloads, created_at, updated_at, format, file_name)
      VALUES (?, 'w-owner', ?, 'x', 'Seeded', '', '[]', 'CC0-1.0', '{}', ?, 0, NULL, 'published', 0, ?, ?, ?, ?)`)
      .bind(ids[i], kinds[i], fileText.length, now, now, binary ? 'binary' : 'json', fileName).run();
    const key = binary ? `items/${ids[i]}/design.${fileName!.split('.').pop()}` : `items/${ids[i]}/payload.json`;
    await bucket.put(key, fileText, { customMetadata: fileName ? { fileName } : {} });
  }
  const options = { dryRun: true, limit: 100, after: 'wb00000000', regenerateBelow: null, checkObjects: false, now };
  const dry = await backfillThumbnails(db, bucket, options);
  assert.deepEqual(dry.candidates.map((c) => c.id), ids);
  assert.equal(dry.written, 0);
  assert.equal(await bucket.get(`items/${ids[0]}/thumbnail.svg`), null);
  const applied = await backfillThumbnails(db, bucket, { ...options, dryRun: false });
  assert.equal(applied.written, 3);
  for (const id of ids) {
    const object = await bucket.get(`items/${id}/thumbnail.svg`);
    assert.ok(object, id);
    assertSafeSvg(await object.text());
    const row = await db.prepare('SELECT has_thumbnail, thumbnail_type, thumbnail_rev FROM items WHERE id = ?').bind(id).first();
    assert.deepEqual({ ...row }, { has_thumbnail: 1, thumbnail_type: 'svg', thumbnail_rev: 1 });
    if (mounted) {
      // Before the mount patch the old thumbnail route serves PNG only.
      const served = await mf.dispatchFetch(`http://localhost/api/v1/items/${id}/thumbnail`);
      assert.equal(served.status, 200);
      assert.match(served.headers.get('Content-Type') ?? '', /^image\/svg\+xml/);
      await served.arrayBuffer();
    }
  }
  const again = await backfillThumbnails(db, bucket, { ...options, dryRun: false });
  assert.deepEqual(again, { candidates: [], written: 0, nextAfter: null });
});

test('workerd: tools/thumbs-backfill.mjs over a persisted local state (dry run, apply, idempotent second apply)', async () => {
  const tool = await import(new URL('../tools/thumbs-backfill.mjs', import.meta.url).href) as {
    runBackfill(options: { persistTo: string; apply: boolean; limit: number; regenerateBelow: number | null; checkObjects: boolean }, log: (line: string) => void): Promise<{ candidates: number; written: number }>;
  };
  const wrangler = JSON.parse(readFileSync(new URL('../wrangler.jsonc', import.meta.url), 'utf8').split('\n').filter((l) => !/^\s*\/\//.test(l)).join('\n'));
  const persistTo = mkdtempSync(join(tmpdir(), 'mcworld-thumb-state-'));
  try {
    const local = new Miniflare(convertV4MiniflareOptions({
      modules: true,
      script: 'export default { fetch() { return new Response(null, { status: 404 }); } };',
      compatibilityDate: '2026-09-01',
      d1Databases: { DB: wrangler.d1_databases[0].database_id },
      r2Buckets: { ITEMS: wrangler.r2_buckets[0].bucket_name },
      resourcePersistencePath: persistTo,
      cf: false,
      telemetry: { enabled: false },
    }));
    try {
      const ldb = await local.getD1Database('DB');
      const lbucket = await local.getR2Bucket('ITEMS');
      await ldb.batch(migrationStatements().map((sql) => ldb.prepare(sql)));
      await ldb.prepare('INSERT INTO users (uid, display_name, points, created_at) VALUES (?, ?, 0, 0)').bind('t-owner', 'Owner').run();
      for (const [id, kind] of [['tl00000001', 'unit-cell'], ['tl00000002', 'lens-form'], ['tl00000003', 'foreign-spice']]) {
        await ldb.prepare(`INSERT INTO items (id, owner_uid, kind, schema, title, description, tags, license, summary, payload_bytes,
            has_thumbnail, remix_of, status, downloads, created_at, updated_at, format, file_name)
          VALUES (?, 't-owner', ?, 'x', 'Seeded', '', '[]', 'CC0-1.0', '{}', 2, 0, NULL, 'published', 0, 0, 0, 'json', NULL)`).bind(id, kind).run();
        await lbucket.put(`items/${id}/payload.json`, '{}');
      }
    } finally {
      await local.dispose();
    }
    const options = { persistTo, apply: false, limit: 2, regenerateBelow: null, checkObjects: false };
    const lines: string[] = [];
    assert.deepEqual(await tool.runBackfill(options, (l) => lines.push(l)), { candidates: 3, written: 0 });
    assert.deepEqual(lines, ['tl00000001 unit-cell missing', 'tl00000002 lens-form missing', 'tl00000003 foreign-spice missing', '3 candidates (dry run; nothing written).']);
    assert.deepEqual(await tool.runBackfill({ ...options, apply: true }, () => undefined), { candidates: 3, written: 3 });
    assert.deepEqual(await tool.runBackfill({ ...options, apply: true }, () => undefined), { candidates: 0, written: 0 });
  } finally {
    rmSync(persistTo, { recursive: true, force: true });
  }
});
