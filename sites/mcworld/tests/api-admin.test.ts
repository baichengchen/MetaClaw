import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { DatabaseSync } from 'node:sqlite';
import { test } from 'node:test';
import { MIGRATION_URLS } from './helpers/d1.ts';
import { createHarness, uploadBody } from './helpers/harness.ts';

type Harness = Awaited<ReturnType<typeof createHarness>>;
const queue = '/api/v1/admin/reports';
const admin = { as: 'admin-1' };

async function upload(h: Harness, as = 'test-owner') {
  const r = await h.call('POST', '/api/v1/items', { as, body: uploadBody() });
  assert.equal(r.status, 201, r.text);
  return r.json.item.id as string;
}

async function file(h: Harness, item: string, as: string, reason = 'Check this design') {
  const r = await h.call('POST', `/api/v1/items/${item}/report`, { as, body: { reason } });
  assert.equal(r.status, 200, r.text);
  assert.deepEqual(r.json, { ok: true });
}

function itemAction(h: Harness, item: string, action: 'hide' | 'restore' | 'remove') {
  return h.call('POST', `/api/v1/admin/items/${item}/${action}`, admin);
}

function reportRows(h: Harness, item: string) {
  return h.db.raw.prepare('SELECT id, reason, created_at, resolved_at, resolution, resolved_by FROM reports WHERE item_id = ? ORDER BY id')
    .all(item).map((row) => ({ ...row }));
}

test('the reports queue answers 401 signed out and 403 to a signed-in non-administrator', async () => {
  const h = await createHarness();
  for (const [method, path] of [['GET', queue], ['POST', `${queue}/1/dismiss`]]) {
    const signedOut = await h.call(method, path);
    assert.equal(signedOut.status, 401);
    assert.equal(signedOut.json.error.code, 'unauthenticated');
    const other = await h.call(method, path, { as: 'test-user' });
    assert.equal(other.status, 403);
    assert.deepEqual(other.json.error, { code: 'forbidden', message: 'Only an administrator can do this.' });
  }
  const head = await h.call('HEAD', queue, admin);
  assert.equal(head.status, 200);
  assert.equal(head.text, '');
  assert.equal((await h.call('HEAD', queue)).status, 401);
});

test('the reports queue lists open reports newest first with the item, reason, reporter standing and time, and no uid', async () => {
  const h = await createHarness();
  const owner = 'test-owner';
  const otherOwner = 'other-test-owner';
  const reporter = 'test-reporter';
  const otherReporter = 'orphaned-reporter';
  const joined = h.clock.now;
  const name = await h.call('PUT', '/api/v1/me', { as: owner, body: { display_name: 'Design Maker' } });
  assert.equal(name.status, 200);
  h.seedUser(reporter, 15, 'Known Maker');
  const item = await upload(h, owner);
  const previous = await upload(h, otherOwner);
  await file(h, previous, reporter);
  assert.equal((await h.call('POST', `${queue}/1/dismiss`, admin)).status, 200);

  h.clock.now += 1000;
  const olderTime = new Date(h.clock.now).toISOString();
  const reason = '<img src=x onerror=alert(1)> is shown in the title';
  await file(h, item, reporter, reason);
  h.clock.now += 1000;
  const newerTime = new Date(h.clock.now).toISOString();
  await file(h, item, otherReporter, 'Missing account');
  h.db.raw.prepare('DELETE FROM users WHERE uid = ?').run(otherReporter);
  h.db.raw.prepare('INSERT INTO reports (item_id, uid, reason, created_at) VALUES (?, ?, ?, ?)')
    .run('orphaned-item', reporter, 'Missing item', h.clock.now);

  const summary = {
    id: item, title: 'Square ring cell', kind: 'unit-cell', status: 'published', license: uploadBody().license,
    owner: { display_name: 'Design Maker' }, open_reports: 2, cover_url: null,
  };
  const r = await h.call('GET', queue, admin);
  assert.equal(r.status, 200, r.text);
  assert.deepEqual(r.json, { reports: [
    { id: 3, reason: 'Missing account', created_at: newerTime, reporter: {
      display_name: 'Unknown account', points: 0, level: 1, joined_at: null, reports_filed: 1, reports_dismissed: 0,
    }, item: summary },
    { id: 2, reason, created_at: olderTime, reporter: {
      display_name: 'Known Maker', points: 15, level: 2, joined_at: new Date(joined).toISOString(), reports_filed: 3, reports_dismissed: 1,
    }, item: summary },
  ], next_cursor: null });
  const body = JSON.stringify(r.json);
  for (const uid of [owner, otherOwner, reporter, otherReporter, admin.as]) assert.ok(!body.includes(uid));
  assert.ok(!body.includes('"uid"'));
});

test('the reports queue pages with a cursor and refuses a bad cursor or limit', async () => {
  const h = await createHarness();
  const item = await upload(h);
  for (const as of ['first-reporter', 'second-reporter', 'third-reporter']) await file(h, item, as);
  const first = await h.call('GET', `${queue}?limit=2`, admin);
  assert.equal(first.status, 200, first.text);
  assert.deepEqual(first.json.reports.map((r: { id: number }) => r.id), [3, 2]);
  assert.equal(first.json.next_cursor, '2');
  const second = await h.call('GET', `${queue}?limit=2&cursor=${first.json.next_cursor}`, admin);
  assert.equal(second.status, 200, second.text);
  assert.deepEqual(second.json.reports.map((r: { id: number }) => r.id), [1]);
  assert.equal(second.json.next_cursor, null);
  assert.equal((await h.call('GET', `${queue}?limit=100&cursor=9999999999999999`, admin)).status, 200);

  for (const cursor of ['', '0', '01', '-1', '1.2', '10000000000000000', 'hello']) {
    const r = await h.call('GET', `${queue}?cursor=${cursor}`, admin);
    assert.equal(r.status, 400);
    assert.deepEqual(r.json.error, { code: 'invalid', message: 'That page address is not valid.' });
  }
  for (const limit of ['', '0', '101', '1.5', '1e1', 'not-a-number']) {
    const r = await h.call('GET', `${queue}?limit=${limit}`, admin);
    assert.equal(r.status, 400);
    assert.deepEqual(r.json.error, { code: 'invalid', message: 'Use a limit from 1 to 100.' });
  }
});

test('resolve and dismiss close one report; a closed or unknown report answers 404', async () => {
  const h = await createHarness();
  const item = await upload(h);
  await file(h, item, 'first-reporter');
  await file(h, item, 'second-reporter');
  const resolved = await h.call('POST', `${queue}/1/resolve`, admin);
  assert.equal(resolved.status, 200);
  assert.deepEqual(resolved.json, { ok: true, resolution: 'resolved' });
  const one = await h.call('GET', queue, admin);
  assert.deepEqual(one.json.reports.map((r: { id: number }) => r.id), [2]);
  assert.equal(one.json.reports[0].item.open_reports, 1);

  h.clock.now += 2000;
  const dismissed = await h.call('POST', `${queue}/2/dismiss`, admin);
  assert.equal(dismissed.status, 200);
  assert.deepEqual(dismissed.json, { ok: true, resolution: 'dismissed' });
  assert.deepEqual((await h.call('GET', queue, admin)).json, { reports: [], next_cursor: null });
  const rows = reportRows(h, item);
  assert.deepEqual(rows.map((r) => [r.resolution, r.resolved_by, r.resolved_at]), [
    ['resolved', admin.as, h.clock.now - 2000], ['dismissed', admin.as, h.clock.now],
  ]);
  for (const id of ['1', '2', '3', '0', '-1', '01', '1.2', 'unknown', '10000000000000000']) {
    const r = await h.call('POST', `${queue}/${id}/resolve`, admin);
    assert.equal(r.status, 404);
    assert.deepEqual(r.json.error, { code: 'not_found', message: 'That report is not open.' });
  }
});

test("hide closes the item's open reports as hidden; restore leaves reports closed; a new report reopens the queue entry", async () => {
  const h = await createHarness();
  const item = await upload(h);
  await file(h, item, 'first-reporter');
  await file(h, item, 'second-reporter');
  assert.deepEqual((await itemAction(h, item, 'hide')).json, { ok: true, status: 'hidden' });
  assert.deepEqual(reportRows(h, item).map((r) => [r.resolution, r.resolved_by, r.resolved_at]), [
    ['hidden', admin.as, h.clock.now], ['hidden', admin.as, h.clock.now],
  ]);
  await file(h, item, 'test-owner');
  assert.deepEqual((await itemAction(h, item, 'hide')).json, { ok: true, status: 'hidden' });
  const closedRows = reportRows(h, item);
  assert.equal(closedRows[2].resolution, 'hidden');
  assert.deepEqual((await itemAction(h, item, 'restore')).json, { ok: true, status: 'published' });
  assert.deepEqual(reportRows(h, item), closedRows);
  assert.deepEqual((await h.call('GET', queue, admin)).json, { reports: [], next_cursor: null });

  h.clock.now += 3000;
  await file(h, item, 'first-reporter', 'Reported again');
  assert.deepEqual(reportRows(h, item)[0], {
    id: closedRows[0].id, reason: 'Reported again', created_at: h.clock.now, resolved_at: null, resolution: null, resolved_by: null,
  });
  const opened = await h.call('GET', queue, admin);
  assert.deepEqual(opened.json.reports.map((r: { id: number }) => r.id), [closedRows[0].id]);
  assert.equal((await h.call('DELETE', `/api/v1/items/${item}`, { as: 'test-owner' })).status, 200);
  assert.equal(reportRows(h, item)[0].resolved_at, null);
});

test("remove closes the item's open reports as removed and takes back the upload points once", async () => {
  const h = await createHarness();
  const owner = 'test-owner';
  const item = await upload(h, owner);
  assert.equal(h.points(owner), 2);
  await file(h, item, 'first-reporter');
  await file(h, item, 'second-reporter');
  h.db.failBatches = 1;
  assert.equal((await itemAction(h, item, 'remove')).status, 500);
  assert.equal(h.points(owner), 2);
  assert.deepEqual(reportRows(h, item).map((r) => r.resolved_at), [null, null]);

  assert.deepEqual((await itemAction(h, item, 'remove')).json, { ok: true, status: 'removed' });
  assert.deepEqual(reportRows(h, item).map((r) => [r.resolution, r.resolved_by, r.resolved_at]), [
    ['removed', admin.as, h.clock.now], ['removed', admin.as, h.clock.now],
  ]);
  assert.equal(h.points(owner), 0);
  assert.deepEqual((await h.call('GET', queue, admin)).json, { reports: [], next_cursor: null });
  h.clock.now += 1000;
  assert.equal((await itemAction(h, item, 'remove')).status, 200);
  assert.equal(h.points(owner), 0);
  assert.equal(reportRows(h, item)[0].resolved_at, h.clock.now - 1000);
  const debits = h.db.raw.prepare('SELECT delta FROM points_ledger WHERE uid = ? AND reason = ?').all(owner, 'admin_removal');
  assert.deepEqual(debits.map((r) => r.delta), [-2]);
});

test('reporting uses item visibility at the time of the write', async (t) => {
  for (const status of ['hidden', 'removed']) {
    const h = await createHarness();
    const item = await upload(h);
    const prepare = h.db.prepare.bind(h.db);
    const mock = t.mock.method(h.db, 'prepare', (sql: string) => {
      if (sql.startsWith('INSERT INTO reports')) {
        h.db.raw.prepare('UPDATE items SET status = ? WHERE id = ?').run(status, item);
      }
      return prepare(sql);
    });
    const report = await h.call('POST', `/api/v1/items/${item}/report`, {
      as: 'late-reporter', body: { reason: 'Check this design' },
    });
    mock.mock.restore();
    assert.equal(report.status, 404, `${status}: ${report.text}`);
    assert.deepEqual(reportRows(h, item), []);
    if (status === 'hidden') await file(h, item, 'test-owner');
  }
});

test('hiding rolls back when the report closure cannot be written', async (t) => {
  t.mock.method(console, 'error', () => undefined);
  const h = await createHarness();
  const item = await upload(h);
  await file(h, item, 'test-reporter');
  h.db.raw.exec(`CREATE TRIGGER refuse_report_closure BEFORE UPDATE ON reports
    BEGIN SELECT RAISE(ABORT, 'report closure failed'); END;`);
  assert.equal((await itemAction(h, item, 'hide')).status, 500);
  const visible = await h.call('GET', `/api/v1/items/${item}`);
  assert.equal(visible.status, 200);
  assert.equal(reportRows(h, item)[0].resolved_at, null);
});

test('/me says is_admin true only for an administrator', async () => {
  const h = await createHarness();
  assert.equal((await h.call('GET', '/api/v1/me', admin)).json.account.is_admin, true);
  assert.equal((await h.call('GET', '/api/v1/me', { as: 'test-user' })).json.account.is_admin, false);
  const renamed = await h.call('PUT', '/api/v1/me', { ...admin, body: { display_name: 'Moderator' } });
  assert.equal(renamed.json.account.is_admin, true);
});

test('an administrator can read a hidden item; another signed-in account cannot', async () => {
  const h = await createHarness();
  const item = await upload(h);
  assert.equal((await itemAction(h, item, 'hide')).status, 200);
  const path = `/api/v1/items/${item}`;
  const read = await h.call('GET', path, admin);
  assert.equal(read.status, 200);
  assert.equal(read.json.item.status, 'hidden');
  assert.equal((await h.call('GET', path, { as: 'test-user' })).status, 404);
  assert.equal((await h.call('POST', `${path}/download`, admin)).status, 404);
  assert.equal((await h.call('POST', `${path}/open-ticket`, admin)).status, 404);
  assert.equal((await h.call('POST', `${path}/report`, { ...admin, body: { reason: 'Hidden' } })).status, 404);
  assert.equal((await itemAction(h, item, 'remove')).status, 200);
  assert.equal((await h.call('GET', path, admin)).status, 404);
});

test('the migration adds the resolution columns', async () => {
  const h = await createHarness();
  const columns = h.db.raw.prepare('PRAGMA table_info(reports)').all().map((r) => [r.name, r.type]);
  assert.deepEqual(columns.slice(-3), [['resolved_at', 'INTEGER'], ['resolution', 'TEXT'], ['resolved_by', 'TEXT']]);
});

test('migration 0002 keeps existing reports open and the old Worker report statement still works after it', () => {
  const [init, resolution] = MIGRATION_URLS.map((url) => readFileSync(url, 'utf8'));
  const db = new DatabaseSync(':memory:');
  try {
    db.exec(init);
    db.prepare('INSERT INTO reports (item_id, uid, reason, created_at) VALUES (?, ?, ?, ?)').run('abcdefghjk', 'live-reporter', 'Filed before', 1);
    db.exec(resolution);
    assert.deepEqual({ ...db.prepare('SELECT item_id, uid, reason, created_at, resolved_at, resolution, resolved_by FROM reports').get() }, {
      item_id: 'abcdefghjk', uid: 'live-reporter', reason: 'Filed before', created_at: 1, resolved_at: null, resolution: null, resolved_by: null,
    });
    // The statement the Worker of commit 666a0078c runs while the migration is already applied.
    const old = db.prepare('INSERT OR IGNORE INTO reports (item_id, uid, reason, created_at) VALUES (?, ?, ?, ?)');
    assert.equal(old.run('abcdefghjk', 'live-reporter', 'Again', 2).changes, 0);
    assert.equal(old.run('abcdefghjk', 'other-reporter', 'New', 3).changes, 1);
    const indices = db.prepare("SELECT name FROM sqlite_master WHERE type = 'index' AND tbl_name = 'reports' AND name NOT LIKE 'sqlite_%' ORDER BY name").all();
    assert.deepEqual(indices.map((r) => r.name), ['reports_open', 'reports_uid']);
  } finally {
    db.close();
  }
});

test('the reports queue answers 50 reports by default and 100 at most', async () => {
  const h = await createHarness();
  const item = await upload(h);
  for (let n = 0; n < 101; n += 1) {
    h.db.raw.prepare('INSERT INTO reports (item_id, uid, reason, created_at) VALUES (?, ?, ?, ?)').run(item, `bulk-${n}`, `Bulk ${n}`, h.clock.now + n);
  }
  const first = await h.call('GET', queue, admin);
  assert.equal(first.status, 200, first.text);
  assert.equal(first.json.reports.length, 50);
  assert.equal(first.json.reports[0].id, 101);
  assert.equal(first.json.next_cursor, '52');
  const most = await h.call('GET', `${queue}?limit=100`, admin);
  assert.equal(most.json.reports.length, 100);
  assert.equal(most.json.next_cursor, '2');
  const last = await h.call('GET', `${queue}?limit=100&cursor=2`, admin);
  assert.deepEqual(last.json.reports.map((r: { id: number }) => r.id), [1]);
  assert.equal(last.json.next_cursor, null);
  assert.equal(last.json.reports[0].item.open_reports, 101);
});

test('the item administration routes keep their refusals for signed-out and non-administrator callers', async () => {
  const h = await createHarness();
  const item = await upload(h);
  await file(h, item, 'first-reporter');
  for (const action of ['hide', 'restore', 'remove']) {
    const path = `/api/v1/admin/items/${item}/${action}`;
    assert.equal((await h.call('POST', path)).status, 401);
    const other = await h.call('POST', path, { as: 'test-user' });
    assert.equal(other.status, 403);
    assert.deepEqual(other.json.error, { code: 'forbidden', message: 'Only an administrator can do this.' });
    const owner = await h.call('POST', path, { as: 'test-owner' });
    assert.equal(owner.status, 403);
  }
  assert.equal(reportRows(h, item)[0].resolved_at, null);
  assert.equal((await itemAction(h, item, 'hide')).status, 200);
  const path = `/api/v1/items/${item}`;
  assert.equal((await h.call('GET', path)).status, 404);
  const listed = await h.call('GET', '/api/v1/items');
  assert.deepEqual(listed.json.items, []);
  const adminList = await h.call('GET', '/api/v1/items', admin);
  assert.deepEqual(adminList.json.items, []);
});
