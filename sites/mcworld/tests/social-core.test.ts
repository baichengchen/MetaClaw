// Package s1-core of the social layer: migration 0005, store primitives and counters, the
// handler context and the meta route (DESIGN-SOCIAL sections 1, 2.1, 3, 6).

import assert from 'node:assert/strict';
import { existsSync, readFileSync } from 'node:fs';
import { DatabaseSync } from 'node:sqlite';
import { test } from 'node:test';
import { createTokenVerifier } from '../src/auth.ts';
import { json } from '../src/http.ts';
import { parseTimeCursor, parseLimit, parseRowCursor, encodeTimeCursor, isRowId } from '../src/social/cursor.ts';
import { getSocialItemRow, readableItem, requirePublishedItem, toSocialItem } from '../src/social/items.ts';
import { SOCIAL_DAILY, dailyLimit, decayFactors, socialQuotaError } from '../src/social/limits.ts';
import { PARTICIPATE_MESSAGE } from '../src/social/mount.ts';
import {
  dayStart,
  makeImageKey,
  makerRefs,
  notifyStatements,
  purgeAccountSocial,
  quotaGuard,
  recountComments,
  recountFollows,
  recountLikes,
  recountMakes,
  recountSaves,
  refusal,
  requireNewAccountWait,
  userByPublicId,
} from '../src/social/store-core.ts';
import type { SocialAction, SocialContext, SocialRoute, SocialUser } from '../src/social/types.ts';
import { getItem, toItem } from '../src/store.ts';
import type { Db } from '../src/store.ts';
import { MIGRATION_URLS } from './helpers/d1.ts';
import { createHarness, uploadBody } from './helpers/harness.ts';
import { applySocialMigrations, createSocialHarness } from './helpers/social-harness.ts';
import type { SocialHarness } from './helpers/social-harness.ts';
import { composeSocialFetch } from './helpers/social-router.ts';
import { PROJECT_ID } from './helpers/tokens.ts';

const M = (name: string) => new URL(`../migrations/${name}`, import.meta.url);
const MIN = 60_000;

/** A conditional like insert guarded by quotaGuard, as S2 writes it; true when a row was added. */
async function guardedLike(h: SocialHarness, uid: string, itemId: string, points: number, now: number): Promise<boolean> {
  const db = h.db as unknown as Db;
  const guard = quotaGuard('like', uid, points, now);
  const result = await db
    .prepare(`INSERT OR IGNORE INTO likes (uid, item_id, created_at) SELECT ?, ?, ? WHERE ${guard.sql}`)
    .bind(uid, itemId, now, ...guard.binds)
    .run();
  return result.meta.changes === 1;
}

test('migration 0005 applies after 0004 and adds the social tables and counters with zero defaults', async () => {
  const raw = new DatabaseSync(':memory:');
  for (const name of ['0001_init.sql', '0002_report_resolution.sql', '0003_item_format.sql']) raw.exec(readFileSync(M(name), 'utf8'));
  if (existsSync(M('0004_community.sql'))) raw.exec(readFileSync(M('0004_community.sql'), 'utf8'));
  else raw.exec('ALTER TABLE users ADD COLUMN public_id TEXT; CREATE UNIQUE INDEX users_public_id ON users(public_id);');
  raw.prepare(`INSERT INTO users (uid, display_name, points, created_at) VALUES ('old', 'Old', 0, 1)`).run();
  raw.exec(readFileSync(M('0005_social.sql'), 'utf8'));
  const tables = (raw.prepare(`SELECT name FROM sqlite_master WHERE type = 'table'`).all() as Array<{ name: string }>).map((r) => r.name);
  for (const t of ['likes', 'collections', 'collection_items', 'comments', 'makes', 'follows', 'notifications', 'content_reports', 'trending', 'social_meta']) {
    assert.ok(tables.includes(t), `table ${t}`);
  }
  assert.deepEqual({ ...raw.prepare(`SELECT follower_count, following_count, likes_public FROM users WHERE uid = 'old'`).get() }, {
    follower_count: 0,
    following_count: 0,
    likes_public: 1,
  });
  assert.deepEqual({ ...raw.prepare(`SELECT value FROM social_meta WHERE key = 'trending_computed_at'`).get() }, { value: 0 });

  const h = await createSocialHarness();
  const id = await h.seedItem('mig-owner');
  const row = h.db.raw.prepare('SELECT like_count, save_count, comment_count, make_count FROM items WHERE id = ?').get(id);
  assert.deepEqual({ ...row }, { like_count: 0, save_count: 0, comment_count: 0, make_count: 0 });
  assert.ok(/^[0-9a-f]{10}$|^[0-9a-hjkmnp-tv-z]{10}$/.test(h.publicId('mig-owner')));
});

test('migration 0005 is additive: the previous Worker still lists, publishes and downloads on the migrated database', async () => {
  const h = await createHarness();
  applySocialMigrations(h.db.raw);
  assert.ok(h.db.raw.prepare(`SELECT 1 FROM sqlite_master WHERE name = 'likes'`).get());
  const published = await h.call('POST', '/api/v1/items', { as: 'add-owner', body: uploadBody() });
  assert.equal(published.status, 201, published.text);
  const id = published.json.item.id;
  const listed = await h.call('GET', '/api/v1/items');
  assert.equal(listed.status, 200, listed.text);
  assert.ok(listed.json.items.some((it: { id: string }) => it.id === id));
  const downloaded = await h.call('POST', `/api/v1/items/${id}/download`, { as: 'add-reader' });
  assert.equal(downloaded.status, 200, downloaded.text);
});

test('GET /api/v1/social/rules answers the limits, points and text limits, and HEAD like GET', async () => {
  const h = await createSocialHarness();
  const r = await h.call('GET', '/api/v1/social/rules');
  assert.equal(r.status, 200, r.text);
  assert.deepEqual(r.json, {
    daily: {
      like: [50, 100, 300, 1000, 1000, 1000],
      save: [50, 100, 300, 1000, 1000, 1000],
      comment: [10, 30, 100, 300, 500, 500],
      make: [2, 5, 20, 50, 100, 100],
      follow: [20, 50, 100, 300, 500, 500],
    },
    points: { make: 1 },
    text: { comment: 2000, comment_links: 3, make_note: 1000, make_tool: 60, collection_name: 60, collection_description: 500, report_reason: 500 },
    caps: { collections: 100, collection_items: 500, following: 2000, make_results: 8, make_image_bytes: 2097152, make_image_side: 4096 },
    new_account_wait_ms: 3600000,
  });
  const head = await h.call('HEAD', '/api/v1/social/rules');
  assert.equal(head.status, 200);
  assert.equal(head.text, '');
  assert.equal(head.headers.get('Content-Type'), r.headers.get('Content-Type'));
  const post = await h.call('POST', '/api/v1/social/rules');
  assert.equal(post.status, 405);
  assert.equal(post.headers.get('Allow'), 'GET, HEAD, OPTIONS');
});

test("quotaGuard admits up to the daily limit of the account's level and refusal names the daily limit", async () => {
  const h = await createSocialHarness();
  h.seedUser('q-liker');
  const items: string[] = [];
  for (let i = 0; i < 51; i += 1) items.push(await h.seedItem('q-owner'));
  const t0 = dayStart(h.clock.now);
  // Two minutes apart, so the burst limit never applies.
  for (let i = 0; i < 50; i += 1) assert.equal(await guardedLike(h, 'q-liker', items[i], 0, t0 + i * 2 * MIN), true, `like ${i}`);
  const now = t0 + 50 * 2 * MIN;
  assert.equal(await guardedLike(h, 'q-liker', items[50], 0, now), false);
  const error = await refusal(h.db as unknown as Db, 'like', 'q-liker', 0, now);
  assert.equal(error.status, 429);
  assert.equal(error.code, 'quota_exceeded');
  assert.equal(error.message, 'You have used all 50 likes for today; the limit resets at 00:00 UTC.');
  assert.deepEqual(error.extra, { limit: 50, used: 50, resets_at: new Date(t0 + 86_400_000).toISOString() });
  // The next UTC day admits again; level 2 (10 points) has 100 likes a day.
  assert.equal(await guardedLike(h, 'q-liker', items[50], 0, t0 + 86_400_000), true);
  assert.equal(dailyLimit('like', 10), 100);
  assert.equal(quotaGuard('like', 'x', 10, now).binds[2], 100);
  for (const action of Object.keys(SOCIAL_DAILY) as SocialAction[]) assert.equal(dailyLimit(action, 6000), SOCIAL_DAILY[action][5]);
  assert.equal(socialQuotaError('make', 1, 1, now).message, "You have used today's make; the limit resets at 00:00 UTC.");
  assert.equal(socialQuotaError('follow', 20, 20, now).message, 'You have used all 20 follows for today; the limit resets at 00:00 UTC.');
});

test('quotaGuard refuses a burst within 60 seconds with the burst sentence', async () => {
  const h = await createSocialHarness();
  const items: string[] = [];
  for (let i = 0; i < 32; i += 1) items.push(await h.seedItem('b-owner'));
  const now = h.clock.now;
  for (let i = 0; i < 30; i += 1) assert.equal(await guardedLike(h, 'b-liker', items[i], 0, now + i * 1000), true, `like ${i}`);
  const at = now + 30_000;
  assert.equal(await guardedLike(h, 'b-liker', items[30], 0, at), false);
  const error = await refusal(h.db as unknown as Db, 'like', 'b-liker', 0, at);
  assert.equal(error.message, 'Too many in a minute; wait a moment and try again.');
  assert.deepEqual(error.extra, { limit: 30, used: 30, resets_at: new Date(at + 60_000).toISOString() });
  // A minute after the first likes, the window has room again.
  assert.equal(await guardedLike(h, 'b-liker', items[30], 0, now + 60_000 + 500), true);
  // The same item twice is ignored by the primary key, whatever the guard says.
  assert.equal(await guardedLike(h, 'b-liker', items[0], 0, now + 10 * MIN), false);
  for (const action of ['save', 'comment', 'make', 'follow'] as SocialAction[]) {
    const g = quotaGuard(action, 'u', 0, now);
    assert.equal(g.binds.length, 6);
    assert.deepEqual(g.binds.slice(3), ['u', now - 60_000, ({ like: 30, save: 30, comment: 3, make: 1, follow: 10 } as Record<SocialAction, number>)[action]]);
  }
});

test('recount statements count only visible rows and distinct savers', async () => {
  const h = await createSocialHarness();
  const item = await h.seedItem('rc-owner');
  const raw = h.db.raw;
  const now = h.clock.now;
  for (const uid of ['a', 'b', 'c']) raw.prepare('INSERT INTO likes (uid, item_id, created_at) VALUES (?, ?, ?)').run(uid, item, now);
  raw.prepare(`INSERT INTO collections (owner_uid, name, created_at, updated_at) VALUES ('a', 'One', 0, 0), ('a', 'Two', 0, 0), ('b', 'Saved', 0, 0)`).run();
  raw.prepare(`INSERT INTO collection_items (collection_id, item_id, owner_uid, added_at) VALUES (1, ?, 'a', 0), (2, ?, 'a', 0), (3, ?, 'b', 0)`).run(item, item, item);
  const top = raw.prepare(`INSERT INTO comments (item_id, author_uid, body, created_at) VALUES (?, 'a', 'Top', 0)`).run(item).lastInsertRowid;
  raw.prepare(`INSERT INTO comments (item_id, author_uid, parent_id, body, created_at) VALUES (?, 'b', ?, 'Reply', 0)`).run(item, top);
  for (const status of ['deleted', 'hidden', 'removed']) {
    raw.prepare(`INSERT INTO comments (item_id, author_uid, body, status, created_at) VALUES (?, 'c', 'x', ?, 0)`).run(item, status);
  }
  let n = 0;
  for (const status of ['visible', 'visible', 'deleted', 'hidden', 'removed']) {
    n += 1;
    raw.prepare(`INSERT INTO makes (id, item_id, author_uid, method, note, status, created_at) VALUES (?, ?, 'c', 'simulation', 'n', ?, 0)`).run(`mk${n}`, item, status);
  }
  raw.prepare(`INSERT INTO follows (follower_uid, followee_uid, created_at) VALUES ('a', 'rc-owner', 0), ('b', 'rc-owner', 0), ('rc-owner', 'a', 0)`).run();
  const db = h.db as unknown as Db;
  await db.batch([recountLikes(db, item), recountSaves(db, item), recountComments(db, item), recountMakes(db, item), ...recountFollows(db, 'rc-owner')]);
  assert.deepEqual({ ...raw.prepare('SELECT like_count, save_count, comment_count, make_count FROM items WHERE id = ?').get(item) }, {
    like_count: 3,
    save_count: 2,
    comment_count: 2,
    make_count: 2,
  });
  assert.deepEqual({ ...raw.prepare(`SELECT follower_count, following_count FROM users WHERE uid = 'rc-owner'`).get() }, { follower_count: 2, following_count: 1 });
});

test('notifyStatements skips self, is unique per recipient, kind, actor and ref, and keeps at most 200', async () => {
  const h = await createSocialHarness();
  const db = h.db as unknown as Db;
  const now = h.clock.now;
  assert.deepEqual(notifyStatements(db, { recipientUid: 'n-r', kind: 'comment', actorUid: 'n-r', itemId: null, ref: '1', now }), []);
  const once = { recipientUid: 'n-r', kind: 'comment' as const, actorUid: 'n-a', itemId: 'abcdefghjk', ref: '7', now };
  await db.batch(notifyStatements(db, once));
  await db.batch(notifyStatements(db, { ...once, now: now + 1 }));
  assert.equal(h.count(`SELECT COUNT(*) FROM notifications WHERE recipient_uid = 'n-r'`), 1);
  await db.batch(notifyStatements(db, { ...once, kind: 'reply' }));
  assert.equal(h.count(`SELECT COUNT(*) FROM notifications WHERE recipient_uid = 'n-r'`), 2);
  // An old row (over 90 days) goes at the next insert; beyond 200 the oldest ids go.
  h.db.raw.prepare(`INSERT INTO notifications (recipient_uid, kind, actor_uid, ref, created_at) VALUES ('n-r', 'follow', 'old', '', ?)`).run(now - 91 * 86_400_000);
  for (let i = 0; i < 205; i += 1) await db.batch(notifyStatements(db, { ...once, kind: 'make', ref: `m${i}`, now: now + i }));
  assert.equal(h.count(`SELECT COUNT(*) FROM notifications WHERE recipient_uid = 'n-r'`), 200);
  assert.equal(h.count(`SELECT COUNT(*) FROM notifications WHERE actor_uid = 'old'`), 0);
  assert.equal(h.count(`SELECT COUNT(*) FROM notifications WHERE recipient_uid = 'n-r' AND ref = 'm204'`), 1);
  assert.equal(h.count(`SELECT COUNT(*) FROM notifications WHERE recipient_uid = 'n-r' AND ref = 'm4'`), 0);
});

test('toSocialItem adds stats and keeps every Item field of toItem', async () => {
  const h = await createSocialHarness();
  const parent = await h.seedItem('ti-owner', { title: 'Parent' });
  const child = await h.seedItem('ti-remixer');
  const hiddenChild = await h.seedItem('ti-remixer', { status: 'hidden' });
  h.db.raw.prepare('UPDATE items SET remix_of = ? WHERE id IN (?, ?)').run(parent, child, hiddenChild);
  h.db.raw.prepare('UPDATE items SET like_count = 4, save_count = 3, comment_count = 2, make_count = 1 WHERE id = ?').run(parent);
  const db = h.db as unknown as Db;
  const row = await getSocialItemRow(db, parent);
  assert.ok(row);
  const social = toSocialItem(row);
  const plainRow = await getItem(db, parent);
  assert.ok(plainRow);
  const plain = JSON.parse(JSON.stringify(toItem(plainRow)));
  const { stats, ...rest } = JSON.parse(JSON.stringify(social));
  assert.deepEqual(stats, { likes: 4, saves: 3, comments: 2, makes: 1, remixes: 1 });
  delete plain.stats;
  assert.deepEqual(rest, plain);
  assert.ok(!('owner_uid' in social));
  assert.equal(await readableItem(db, hiddenChild, { uid: null, admin: false }), null);
  assert.equal((await readableItem(db, hiddenChild, { uid: 'ti-remixer', admin: false }))?.id, hiddenChild);
  assert.equal((await readableItem(db, hiddenChild, { uid: 'x', admin: true }))?.id, hiddenChild);
  assert.equal(await readableItem(db, 'not-an-id!', { uid: null, admin: true }), null);
  h.db.raw.prepare(`UPDATE items SET status = 'removed' WHERE id = ?`).run(hiddenChild);
  assert.equal(await readableItem(db, hiddenChild, { uid: 'x', admin: true }), null);
  await assert.rejects(requirePublishedItem(db, hiddenChild), { status: 404, message: 'That MCItem does not exist.' });
  assert.equal((await requirePublishedItem(db, parent)).id, parent);
});

test('a social user needs Google or a verified email to participate, with the social sentence', async () => {
  // A probe route served through the same socialContext the Worker uses (in either mode).
  const probe: SocialRoute = {
    pattern: /^\/api\/v1\/social\/test-probe\/(account|participate)$/,
    methods: {
      GET: async (c: SocialContext) => {
        const user = await c.user(c.params[0] as 'account' | 'participate');
        return json({ public_id: user.public_id, level: user.level, viewer: (await c.viewerUid()) === user.uid });
      },
    },
  };
  const h = await createSocialHarness();
  const verifier = createTokenVerifier({ projectId: PROJECT_ID, fetchKeys: h.jwks.fetcher, now: () => h.clock.now });
  const fetch = composeSocialFetch({
    base: (request, env) => h.worker.fetch(request, env),
    routes: [probe],
    deps: { verifier: () => verifier, adminUids: new Set(['admin-1']) },
    now: () => h.clock.now,
  });
  const ask = async (path: string, token?: string) => {
    const response = await fetch(new Request(`https://mcworld.metahz.ai${path}`, { headers: token ? { Authorization: `Bearer ${token}` } : {} }), h.env);
    return { status: response.status, json: (await response.json()) as any };
  };
  const unverified = await h.tokenFor('p-user', { email_verified: false });
  const none = await ask('/api/v1/social/test-probe/participate');
  assert.deepEqual([none.status, none.json.error.message], [401, 'Sign in to continue.']);
  const refused = await ask('/api/v1/social/test-probe/participate', unverified);
  assert.deepEqual([refused.status, refused.json.error.code, refused.json.error.message], [403, 'forbidden', PARTICIPATE_MESSAGE]);
  const account = await ask('/api/v1/social/test-probe/account', unverified);
  assert.equal(account.status, 200);
  const google = await h.tokenFor('p-google', { email_verified: false, firebase: { sign_in_provider: 'google.com' } });
  const ok = await ask('/api/v1/social/test-probe/participate', google);
  assert.equal(ok.status, 200);
  assert.equal(ok.json.level, 1);
  assert.equal(ok.json.viewer, true);
  // A row an older Worker wrote without a public id gets one.
  h.db.raw.prepare(`UPDATE users SET public_id = NULL WHERE uid = 'p-google'`).run();
  const again = await ask('/api/v1/social/test-probe/participate', google);
  assert.equal(again.status, 200);
  assert.equal(typeof again.json.public_id, 'string');
  assert.equal(again.json.public_id, h.db.raw.prepare(`SELECT public_id FROM users WHERE uid = 'p-google'`).get()?.public_id);
  const expired = await ask('/api/v1/social/test-probe/participate', 'not.a.token');
  assert.deepEqual([expired.status, expired.json.error.message], [401, 'Your sign-in has expired; sign in again.']);
});

test('the new-account wait applies to level 1 for one hour', async () => {
  const h = await createSocialHarness();
  const now = h.clock.now;
  const user = (points: number, createdAt: number): SocialUser =>
    ({ uid: 'w', display_name: 'W', points, created_at: createdAt, public_id: 'abcdefghjk', level: points >= 10 ? 2 : 1 }) as SocialUser;
  assert.throws(() => requireNewAccountWait(user(0, now - 59 * MIN), now, 'comment'), { status: 403, message: 'New accounts can comment an hour after joining.' });
  assert.throws(() => requireNewAccountWait(user(0, now), now, 'make'), { status: 403, message: 'New accounts can post a make an hour after joining.' });
  requireNewAccountWait(user(0, now - 60 * MIN), now, 'comment');
  requireNewAccountWait(user(10, now), now, 'make');
  h.seedUser('w-aged');
  h.age('w-aged', 2 * 60 * MIN);
  assert.equal(h.count(`SELECT created_at FROM users WHERE uid = 'w-aged'`), now - 2 * 60 * MIN);
});

test("purgeAccountSocial removes the account's social rows and recomputes every affected counter", async () => {
  const h = await createSocialHarness();
  const raw = h.db.raw;
  const db = h.db as unknown as Db;
  const now = h.clock.now;
  const a = await h.seedItem('pg-owner');
  const b = await h.seedItem('pg-owner');
  h.seedUser('pg-gone');
  h.seedUser('pg-friend');
  for (const [uid, item] of [['pg-gone', a], ['pg-gone', b], ['pg-friend', a]]) raw.prepare('INSERT INTO likes (uid, item_id, created_at) VALUES (?, ?, ?)').run(uid, item, now);
  raw.prepare(`INSERT INTO collections (owner_uid, name, is_default, created_at, updated_at) VALUES ('pg-gone', 'Saved', 1, 0, 0), ('pg-friend', 'Saved', 1, 0, 0)`).run();
  raw.prepare(`INSERT INTO collection_items (collection_id, item_id, owner_uid, added_at) VALUES (1, ?, 'pg-gone', 0), (2, ?, 'pg-friend', 0)`).run(a, a);
  raw.prepare(`INSERT INTO comments (item_id, author_uid, body, created_at) VALUES (?, 'pg-gone', 'Mine', 0), (?, 'pg-friend', 'Theirs', 0)`).run(a, a);
  raw.prepare(`INSERT INTO makes (id, item_id, author_uid, method, note, image_type, created_at) VALUES ('pgmake0001', ?, 'pg-gone', 'measurement', 'n', 'png', 0), ('pgmake0002', ?, 'pg-friend', 'simulation', 'n', NULL, 0)`).run(b, b);
  await h.r2.put(makeImageKey('pgmake0001', 'png'), new Uint8Array([1, 2, 3]));
  raw.prepare(`INSERT INTO follows (follower_uid, followee_uid, created_at) VALUES ('pg-gone', 'pg-owner', 0), ('pg-friend', 'pg-gone', 0), ('pg-friend', 'pg-owner', 0)`).run();
  await db.batch([
    ...notifyStatements(db, { recipientUid: 'pg-owner', kind: 'follow', actorUid: 'pg-gone', itemId: null, ref: '', now }),
    ...notifyStatements(db, { recipientUid: 'pg-gone', kind: 'follow', actorUid: 'pg-friend', itemId: null, ref: '', now }),
    ...notifyStatements(db, { recipientUid: 'pg-owner', kind: 'follow', actorUid: 'pg-friend', itemId: null, ref: '', now }),
  ]);
  const accounts = ['pg-owner', 'pg-gone', 'pg-friend'];
  await db.batch([a, b].flatMap((id) => [recountLikes(db, id), recountSaves(db, id), recountComments(db, id), recountMakes(db, id)]).concat(accounts.flatMap((u) => recountFollows(db, u))));
  assert.equal(h.count('SELECT like_count FROM items WHERE id = ?', a), 2);

  await purgeAccountSocial(db, h.r2 as never, 'pg-gone', now + 5);

  assert.equal(h.count(`SELECT COUNT(*) FROM likes WHERE uid = 'pg-gone'`), 0);
  assert.equal(h.count(`SELECT COUNT(*) FROM collections WHERE owner_uid = 'pg-gone'`), 0);
  assert.equal(h.count(`SELECT COUNT(*) FROM collection_items WHERE owner_uid = 'pg-gone'`), 0);
  assert.equal(h.count(`SELECT COUNT(*) FROM follows WHERE follower_uid = 'pg-gone' OR followee_uid = 'pg-gone'`), 0);
  assert.equal(h.count(`SELECT COUNT(*) FROM notifications WHERE recipient_uid = 'pg-gone' OR actor_uid = 'pg-gone'`), 0);
  assert.equal(h.count(`SELECT COUNT(*) FROM notifications`), 1);
  assert.deepEqual({ ...raw.prepare(`SELECT body, status, deleted_by, deleted_at FROM comments WHERE author_uid = 'pg-gone'`).get() }, {
    body: '',
    status: 'deleted',
    deleted_by: 'account',
    deleted_at: now + 5,
  });
  assert.equal(raw.prepare(`SELECT status FROM makes WHERE id = 'pgmake0001'`).get()?.status, 'deleted');
  assert.equal(raw.prepare(`SELECT body FROM comments WHERE author_uid = 'pg-friend'`).get()?.body, 'Theirs');
  assert.equal(await h.r2.get(makeImageKey('pgmake0001', 'png')), null);
  assert.deepEqual({ ...raw.prepare('SELECT like_count, save_count, comment_count, make_count FROM items WHERE id = ?').get(a) }, {
    like_count: 1,
    save_count: 1,
    comment_count: 1,
    make_count: 0,
  });
  assert.deepEqual({ ...raw.prepare('SELECT like_count, make_count FROM items WHERE id = ?').get(b) }, { like_count: 0, make_count: 1 });
  assert.deepEqual({ ...raw.prepare(`SELECT follower_count, following_count FROM users WHERE uid = 'pg-owner'`).get() }, { follower_count: 1, following_count: 0 });
  assert.deepEqual({ ...raw.prepare(`SELECT follower_count, following_count FROM users WHERE uid = 'pg-friend'`).get() }, { follower_count: 0, following_count: 1 });
  assert.deepEqual({ ...raw.prepare(`SELECT follower_count, following_count FROM users WHERE uid = 'pg-gone'`).get() }, { follower_count: 0, following_count: 0 });
  // Maker references and public ids of the remaining accounts.
  const refs = await makerRefs(db, ['pg-owner', 'pg-friend', 'nobody']);
  assert.deepEqual([...refs.keys()].sort(), ['pg-friend', 'pg-owner']);
  assert.deepEqual(refs.get('pg-owner'), { id: h.publicId('pg-owner'), display_name: 'Seed pg-owner', level: 1 });
  assert.equal((await userByPublicId(db, h.publicId('pg-friend')))?.uid, 'pg-friend');
  assert.equal(await userByPublicId(db, 'NOT-VALID'), null);
});

test('cursor and limit parsing refuse malformed values with the existing sentences', () => {
  const p = (q: string) => new URLSearchParams(q);
  assert.equal(parseLimit(p(''), 'items'), 24);
  assert.equal(parseLimit(p(''), 'list'), 20);
  assert.equal(parseLimit(p('limit=48'), 'items'), 48);
  assert.equal(parseLimit(p('limit=50'), 'list'), 50);
  for (const bad of ['0', '49', '-1', '1.5', 'x', '', '007']) {
    assert.throws(() => parseLimit(p(`limit=${bad}`), 'items'), { status: 400, message: 'The limit must be 1 to 48.' }, bad);
  }
  assert.throws(() => parseLimit(p('limit=51'), 'list'), { status: 400, message: 'The limit must be 1 to 50.' });
  const cursor = encodeTimeCursor(1764669600000, 'abcdefghjk');
  assert.equal(cursor, '1764669600000.abcdefghjk');
  assert.deepEqual(parseTimeCursor(cursor, 'item'), { ms: 1764669600000, id: 'abcdefghjk' });
  assert.deepEqual(parseTimeCursor('5.42', 'row'), { ms: 5, id: '42' });
  assert.equal(parseTimeCursor(null, 'item'), null);
  for (const bad of ['', '5', '.abcdefghjk', '5.ABCDEFGHJK', '5.abcdefghj', 'x.abcdefghjk', '-1.abcdefghjk', `${'1'.repeat(60)}.abcdefghjk`]) {
    assert.throws(() => parseTimeCursor(bad, 'item'), { status: 400, message: 'The page cursor is not valid.' }, bad);
  }
  assert.throws(() => parseTimeCursor('5.0', 'row'), { message: 'The page cursor is not valid.' });
  assert.equal(parseRowCursor(null), null);
  assert.equal(parseRowCursor('42'), 42);
  for (const bad of ['0', '01', '-3', 'x', '9999999999999999', '1'.repeat(70)]) {
    assert.throws(() => parseRowCursor(bad), { status: 400, message: 'The page cursor is not valid.' }, bad);
  }
  assert.equal(isRowId('12'), true);
  assert.equal(isRowId(12), false);
  assert.equal(decayFactors().length, 14);
  assert.equal(decayFactors()[3], 0.5);
  assert.ok(MIGRATION_URLS.length >= 3);
});
