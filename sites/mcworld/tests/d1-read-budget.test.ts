import assert from 'node:assert/strict';
import { readFileSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { test } from 'node:test';
import { fileURLToPath } from 'node:url';
import { ADMIN_UID, migrationFiles, migrationStatements, startLocal } from '../tools/parts/local-workerd.ts';
import type { LocalWorkerd } from '../tools/parts/local-workerd.ts';
import { browseRebuildStatements } from '../tools/rebuild-browse.ts';
import type { D1Trace } from './helpers/d1-read-entry.ts';
import { AUTHOR, AUTHOR_PUBLIC, FAMILY, ITEM, ITEMS, LEGACY_VIEWER, MAKE, PART, TICKET, VIEWER,
  checkBudgetSeed, seedBudgetCommunity, seedBudgetParts } from './helpers/d1-read-fixture.ts';

type Probe = { name: string; path: string; budget: number; as?: string; status?: number; next?: boolean; populated?: boolean; repeat?: boolean };
type Measurement = { name: string; path: string; status: number; read: number; written: number; sql: D1Trace[] };
type SqlResult = { meta: { rows_read: number; rows_written: number } };

function traces(statements: string[], results: SqlResult[]): D1Trace[] {
  return results.map(({ meta }, i) => ({
    sql: statements[i].replace(/\s+/g, ' ').trim(), read: meta.rows_read, written: meta.rows_written,
  }));
}

async function measureRoute(local: LocalWorkerd, probe: Probe, enforceBudget: boolean): Promise<Measurement> {
  const url = new URL(`/api/v1${probe.path}`, 'https://mcworld.test');
  const call = (path: string) => local.call('GET', path, probe.as);
  let answer = await call(url.pathname + url.search);
  if (probe.next) {
    assert.equal(answer.status, 200, probe.path);
    assert.ok(answer.json?.next_cursor, `${probe.path} must return a cursor`);
    url.searchParams.set('cursor', answer.json.next_cursor);
    answer = await call(url.pathname + url.search);
  }
  if (probe.repeat) {
    assert.equal(answer.status, 200, probe.path);
    const initial = JSON.parse(answer.headers.get('X-MCWorld-Test-D1') ?? '[]') as D1Trace[];
    assert.ok(initial.some(({ read }) => read > 0), 'The initial request should read D1');
    const fresh = await call(url.pathname + url.search);
    assert.deepEqual(fresh.json, answer.json, 'The cached response should match the initial response');
    answer = fresh;
  }
  const raw = answer.headers.get('X-MCWorld-Test-D1');
  assert.ok(raw, `Missing workerd D1 trace for ${probe.path}`);
  const sql: D1Trace[] = JSON.parse(raw);
  const read = sql.reduce((total, statement) => total + statement.read, 0);
  const written = sql.reduce((total, statement) => total + statement.written, 0);
  const expected = probe.status ?? 200;
  assert.equal(answer.status, expected, `${probe.path} replied ${JSON.stringify(answer.json)}`);
  if (probe.populated) assert.ok(answer.json?.items?.length > 0, `${probe.path} should contain trending items`);
  if (enforceBudget) {
    assert.ok(read <= probe.budget, `GET ${probe.path} read ${read} rows, budget ${probe.budget}\n${JSON.stringify(sql, null, 2)}`);
    if (!probe.as && !probe.path.includes('/payload')) assert.equal(written, 0, `Public GET ${probe.path} wrote ${written} rows`);
  }
  return { name: probe.name, path: url.pathname + url.search, status: answer.status, read, written, sql };
}

function probes(officialPlan: boolean): Probe[] {
  const range = officialPlan ? '&f.drill_mm=0.2,0.25' : '&f.w_mm=0.2~0.35';
  const idList = [...ITEMS, ...Array.from({ length: 34 }, (_, i) => `pv${String(i + 1).padStart(8, '0')}`)].join(',');
  return [
    { name: 'Levels', path: '/levels', budget: 0 },
    { name: 'Discover default capped', path: '/items', budget: 160 },
    { name: 'Discover include all', path: '/items?parts=include&limit=48', budget: 200 },
    { name: 'Discover warm cache repeat', path: '/items?parts=include&limit=6', budget: 0, repeat: true },
    { name: 'Discover keyset after first page', path: '/items?parts=include&limit=48', budget: 205, next: true },
    { name: 'Discover popular keyset after first page', path: '/items?parts=include&sort=popular&limit=48', budget: 205, next: true },
    { name: 'Discover all, kind/license/official and popular', path: '/items?parts=include&kind=unit-cell,aedt-project&license=CC-BY-4.0&sort=popular', budget: 250 },
    { name: 'Discover all, owner/tag/since', path: `/items?parts=include&owner=${AUTHOR_PUBLIC}&tag=antenna&since_days=365`, budget: 200 },
    { name: 'Discover all, selective text', path: '/items?parts=include&q=Budget%20design&limit=48', budget: 250 },
    { name: 'Discover all, absent text', path: '/items?parts=include&q=xyzmissing&limit=48', budget: 250 },
    { name: 'Discover parts-only sorted', path: '/items?parts=only&sort=popular&limit=48', budget: 200 },
    { name: 'Discover newest kind, keyset', path: '/items?parts=include&kind=foreign-touchstone&limit=48', budget: 275, next: true },
    { name: 'Discover featured', path: '/items?parts=include&sort=featured', budget: 100 },
    { name: 'Discover trending list order', path: '/items?parts=include&sort=trending', budget: 200 },
    { name: 'Discover facets default community', path: '/facets', budget: 150 },
    { name: 'Discover facets all', path: '/facets?parts=include', budget: 150 },
    { name: 'Discover facets all, kind/license/official', path: '/facets?parts=include&kind=foreign-touchstone&license=CC-BY-4.0&official=1', budget: 200 },
    { name: 'Discover facets text', path: '/facets?parts=include&q=Budget%20design', budget: 250 },
    { name: 'Discover facets parts-only', path: '/facets?parts=only', budget: 150 },
    { name: 'Maker search', path: '/makers?q=Budget', budget: 40 },
    { name: 'Maker with full official catalogue', path: '/makers/metahz0000', budget: 8 },
    { name: 'Item detail', path: `/items/${ITEM}`, budget: 8 },
    { name: 'Part as item detail', path: `/items/${PART}`, budget: 12 },
    { name: 'Item payload with valid ticket', path: `/items/${ITEM}/payload?ticket=${TICKET}`, budget: 12 },
    { name: 'Item payload with already used ticket', path: `/items/${ITEM}/payload?ticket=${TICKET}`, budget: 4, status: 403 },
    { name: 'Item thumbnail revision', path: `/items/${ITEM}/thumbnail?v=1`, budget: 3 },
    { name: 'Item cover revision', path: `/items/${ITEM}/cover?v=1`, budget: 3 },
    { name: 'Part thumbnail', path: `/items/${PART}/thumbnail`, budget: 3 },
    { name: 'Parts families', path: '/parts/families', budget: 20 },
    { name: 'Parts family detail', path: `/parts/families/${FAMILY}`, budget: 6 },
    { name: 'Parts first page and facets', path: `/parts?family=${FAMILY}&counts=1`, budget: 300 },
    { name: 'Parts sorted page and counts', path: `/parts?family=${FAMILY}&sort=return_loss&order=desc`, budget: 300, next: true },
    { name: 'Parts filtered page and facets', path: `/parts?family=${FAMILY}&counts=1${range}`, budget: 300 },
    { name: 'Parts maximum page and facets', path: `/parts?family=${FAMILY}&counts=1&limit=96`, budget: 400 },
    { name: 'Parts family with text choices', path: '/parts?family=bga-ball-transition&counts=1&limit=12', budget: 70 },
    { name: 'Part detail and neighbours', path: `/parts/${PART}`, budget: 45 },
    { name: 'Part plot image', path: `/parts/${PART}/plot`, budget: 4 },
    { name: 'Social rules', path: '/social/rules', budget: 0 },
    { name: 'Public collection', path: '/collections/1', budget: 25 },
    { name: 'Maker collections', path: `/makers/${AUTHOR_PUBLIC}/collections`, budget: 25 },
    { name: 'Maker likes', path: `/makers/${AUTHOR_PUBLIC}/likes`, budget: 30 },
    { name: 'Item comments', path: `/items/${ITEM}/comments`, budget: 30 },
    { name: 'Comment replies', path: '/comments/1/replies', budget: 20 },
    { name: 'Item makes', path: `/items/${ITEM}/makes`, budget: 30 },
    { name: 'Make detail', path: `/makes/${MAKE}`, budget: 8 },
    { name: 'Make image', path: `/makes/${MAKE}/image`, budget: 5 },
    { name: 'Maker makes', path: '/makers/a000000101/makes', budget: 25 },
    { name: 'Maker social', path: `/makers/${AUTHOR_PUBLIC}/social`, budget: 8 },
    { name: 'Maker followers', path: `/makers/${AUTHOR_PUBLIC}/followers`, budget: 16 },
    { name: 'Maker following', path: `/makers/${AUTHOR_PUBLIC}/following`, budget: 16 },
    { name: 'Trending feed cold', path: '/feed?tab=trending', budget: 200 },
    { name: 'Trending feed populated', path: '/feed?tab=trending&limit=20', budget: 200, populated: true },
    { name: 'Trending feed filtered', path: '/feed?tab=trending&kind=unit-cell', budget: 200 },
    { name: 'Remixes', path: `/items/${ITEM}/remixes`, budget: 25 },
    { name: 'Item social signed out', path: `/items/${ITEM}/social`, budget: 20 },
    { name: 'Item social signed in', path: `/items/${ITEM}/social`, as: VIEWER, budget: 25 },
    { name: 'Item social with remix parent', path: `/items/${ITEMS[1]}/social`, as: VIEWER, budget: 25 },
    { name: 'Viewer flags for 48 ids', path: `/me/item-states?ids=${idList}`, as: VIEWER, budget: 160 },
    { name: 'Following feed', path: '/feed?tab=following', as: VIEWER, budget: 170 },
    { name: 'Following feed, follows official catalogue', path: '/feed?tab=following&kind=foreign-touchstone&limit=48', as: AUTHOR, budget: 280 },
    { name: 'Account', path: '/me', as: VIEWER, budget: 25 },
    { name: 'Own items', path: '/me/items', as: VIEWER, budget: 30 },
    { name: 'Own collections', path: `/me/collections?item=${ITEMS[1]}`, as: AUTHOR, budget: 25 },
    { name: 'Notifications', path: '/me/notifications', as: VIEWER, budget: 25 },
    { name: 'Unread notifications', path: '/me/notifications/unread', as: VIEWER, budget: 15 },
    { name: 'Account assigns missing public ID', path: '/me', as: LEGACY_VIEWER, budget: 25 },
    { name: 'Admin reports', path: '/admin/reports', as: ADMIN_UID, budget: 30 },
    { name: 'Admin content reports', path: '/admin/content-reports', as: ADMIN_UID, budget: 30 },
    { name: 'Admin parts check', path: `/admin/parts/check?family=${FAMILY}&limit=12`, as: ADMIN_UID, budget: 105 },
  ];
}

test('D1 read budgets on production-sized local workerd', async (t) => {
  const out = process.env.MCWORLD_CENSUS_OUT;
  const plan = process.env.MCWORLD_CENSUS_PARTS_PLAN;
  const workerRoot = process.env.MCWORLD_CENSUS_BASELINE;
  const local = await startLocal(tmpdir(), {
    workerRoot, entry: fileURLToPath(new URL('./helpers/d1-read-entry.ts', import.meta.url)), migrationLimit: 7,
  });
  t.after(() => local.dispose());
  await seedBudgetParts(local, plan);
  await seedBudgetCommunity(local, ADMIN_UID);
  await checkBudgetSeed(local);

  let migration: D1Trace[] = [];
  let activation: D1Trace[] = [];
  let rebuild: D1Trace[] = [];
  let scheduled: D1Trace[] = [];
  const compatibility: Measurement[] = [];
  const migrationFile = migrationFiles().find((file) => file.endsWith('0008_browse_budget.sql'));
  assert.ok(migrationFile, 'Expected the additive D1 cost migration');
  const statements = migrationStatements(readFileSync(migrationFile, 'utf8'));
  const run = async (sql: string[]) => traces(sql, await local.db.batch(sql.map((statement) => local.db.prepare(statement))));
  if (!workerRoot) {
    migration = await run(statements);
    assert.equal(await local.db.prepare('SELECT enabled FROM browse_control WHERE id = 1').first('enabled'), 0);
    activation = await run(browseRebuildStatements(true));
    assert.equal(await local.db.prepare('SELECT enabled FROM browse_control WHERE id = 1').first('enabled'), 1);
    if (out) rebuild = await run(browseRebuildStatements());
  }
  const measurements: Measurement[] = [];
  for (const probe of probes(Boolean(plan))) {
    await t.test(probe.name, async () => { measurements.push(await measureRoute(local, probe, !workerRoot)); });
    if (!workerRoot && probe.name === 'Trending feed cold') {
      const response = await local.call('POST', '/api/_test/scheduled');
      assert.equal(response.status, 204);
      scheduled = JSON.parse(response.headers.get('X-MCWorld-Test-D1') ?? '[]');
      assert.ok(scheduled.length > 0, 'Scheduled fixture failed to build trending');
    }
  }
  if (workerRoot && out) {
    await t.test('old Worker writes after additive 0008', async () => {
      migration = await run(statements);
      assert.equal(await local.db.prepare('SELECT enabled FROM browse_control WHERE id = 1').first('enabled'), 0);
      const options = [
        { name: 'Admin feature', path: `/api/v1/admin/items/${ITEMS[2]}/feature`, as: ADMIN_UID, field: 'featured' },
        { name: 'Counted download', path: `/api/v1/items/${ITEMS[2]}/download`, as: VIEWER, field: 'counted' },
      ];
      for (const { name, path, as, field } of options) {
        const answer = await local.call('POST', path, as);
        assert.equal(answer.status, 200, JSON.stringify(answer.json));
        assert.equal(answer.json[field], true);
        const sql: D1Trace[] = JSON.parse(answer.headers.get('X-MCWorld-Test-D1') ?? '[]');
        const read = sql.reduce((total, statement) => total + statement.read, 0);
        const written = sql.reduce((total, statement) => total + statement.written, 0);
        compatibility.push({ name, path, status: answer.status, read, written, sql });
      }
    });
  }
  if (out) writeFileSync(out, JSON.stringify({ migration, activation, rebuild, scheduled, measurements, compatibility }, null, 2) + '\n');
});
