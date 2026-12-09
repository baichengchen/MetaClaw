// Package s4-people in local workerd (Miniflare): real D1 binds, the json_extract decay of the
// trending recompute and the following feed. No network.

import assert from 'node:assert/strict';
import { test } from 'node:test';
import { refreshTrendingIfStale } from '../src/social/feeds.ts';
import { startSocialWorkerd } from './helpers/social-workerd.ts';

const DAY = 86_400_000;

test('follow, the trending recompute (json_extract decay) and the following feed work on local workerd', async () => {
  const w = await startSocialWorkerd([{ file: new URL('../src/social/people-routes.ts', import.meta.url), exportName: 'PEOPLE_ROUTES' }]);
  try {
    // Account rows through the Worker, then fixed public ids.
    for (const uid of ['wp-reader', 'wp-maker']) {
      const me = await w.call('GET', '/api/v1/me', { as: uid });
      assert.equal(me.status, 200, me.text);
    }
    await w.db.prepare('UPDATE users SET public_id = ? WHERE uid = ?').bind('a0a0a0a0a0', 'wp-maker').run();
    await w.db.prepare('UPDATE users SET public_id = ? WHERE uid = ?').bind('b1b1b1b1b1', 'wp-reader').run();

    const now = Date.now();
    const insertItem = (id: string, createdAt: number) =>
      w.db
        .prepare(
          `INSERT INTO items (id, owner_uid, kind, schema, title, description, tags, license, summary, payload_bytes,
             has_thumbnail, remix_of, status, downloads, created_at, updated_at)
           VALUES (?, 'wp-maker', 'unit-cell', 'metahz.unit-cell-project/1', ?, '', '[]', 'CC0-1.0', '{}', 10, 0, NULL, 'published', 0, ?, ?)`,
        )
        .bind(id, `Workerd ${id}`, createdAt, createdAt)
        .run();
    await insertItem('wpaaaa0001', now - 3 * DAY);
    await insertItem('wpaaaa0002', now - DAY);
    await w.db.prepare('INSERT INTO likes (uid, item_id, created_at) VALUES (?, ?, ?)').bind('wp-reader', 'wpaaaa0001', now - 2 * DAY - 1000).run();
    await w.db.prepare('INSERT INTO likes (uid, item_id, created_at) VALUES (?, ?, ?)').bind('wp-reader', 'wpaaaa0002', now - 1000).run();

    const follow = await w.call('PUT', '/api/v1/makers/a0a0a0a0a0/follow', { as: 'wp-reader' });
    assert.equal(follow.status, 200, follow.text);
    assert.deepEqual(follow.json, { following: true, follower_count: 1 });
    const social = await w.call('GET', '/api/v1/makers/a0a0a0a0a0/social', { as: 'wp-reader' });
    assert.equal(social.status, 200, social.text);
    assert.equal(social.json.maker.follower_count, 1);
    assert.deepEqual(social.json.viewer, { is_self: false, following: true });
    const followers = await w.call('GET', '/api/v1/makers/a0a0a0a0a0/followers');
    assert.equal(followers.status, 200, followers.text);
    assert.deepEqual(followers.json.makers.map((m: { id: string }) => m.id), ['b1b1b1b1b1']);

    await refreshTrendingIfStale(w.db, now);
    const trending = await w.call('GET', '/api/v1/feed?tab=trending');
    assert.equal(trending.status, 200, trending.text);
    assert.deepEqual(trending.json.items.map((i: { id: string }) => i.id), ['wpaaaa0002', 'wpaaaa0001']);
    const snapshot = await w.db.prepare('SELECT ranks FROM browse_trending WHERE key = 1').first<{ ranks: string }>();
    assert.ok(snapshot);
    const byId = new Map((JSON.parse(snapshot.ranks) as [string, string, number][]).map(([id, , score]) => [id, score]));
    assert.ok(Math.abs(Number(byId.get('wpaaaa0001')) - 0.5 ** (2 / 3)) < 1e-9, `decayed score ${byId.get('wpaaaa0001')}`);
    assert.equal(byId.get('wpaaaa0002'), 1);

    const feed = await w.call('GET', '/api/v1/feed?tab=following&limit=1', { as: 'wp-reader' });
    assert.equal(feed.status, 200, feed.text);
    assert.deepEqual(feed.json.items.map((i: { id: string }) => i.id), ['wpaaaa0002']);
    const next = await w.call('GET', `/api/v1/feed?tab=following&limit=1&cursor=${encodeURIComponent(feed.json.next_cursor)}`, { as: 'wp-reader' });
    assert.equal(next.status, 200, next.text);
    assert.deepEqual(next.json.items.map((i: { id: string }) => i.id), ['wpaaaa0001']);
    assert.equal(next.json.next_cursor, null);
  } finally {
    await w.stop();
  }
});
