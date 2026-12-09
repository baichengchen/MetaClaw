// Package s5-viewer in local workerd (Miniflare): real D1 and R2 bindings, every migration, no network.

import assert from 'node:assert/strict';
import { test } from 'node:test';
import { startSocialWorkerd } from './helpers/social-workerd.ts';

test('the social state, item states and notifications answer on local workerd', async () => {
  const w = await startSocialWorkerd([{ file: new URL('../src/social/viewer-routes.ts', import.meta.url), exportName: 'VIEWER_ROUTES' }]);
  try {
    // The owner signs in once so the Worker creates the account row.
    const me = await w.call('GET', '/api/v1/me', { as: 'wd-owner' });
    assert.equal(me.status, 200, me.text);
    await w.db.prepare(`INSERT INTO users (uid, display_name, points, created_at, public_id) VALUES ('wd-fan', 'Fan', 0, 1, 'a1b2c3d4e5')`).run();
    const now = Date.now();
    for (const [id, remixOf] of [
      ['p000000001', null],
      ['c000000001', 'p000000001'],
    ] as const) {
      await w.db
        .prepare(
          `INSERT INTO items (id, owner_uid, kind, schema, title, description, tags, license, summary, payload_bytes,
             has_thumbnail, remix_of, status, downloads, created_at, updated_at)
           VALUES (?, ?, 'unit-cell', 'metahz.unit-cell-project/1', ?, '', '[]', 'CC-BY-4.0', '{}', 10, 0, ?, 'published', 0, ?, ?)`,
        )
        .bind(id, id === 'p000000001' ? 'wd-owner' : 'wd-fan', `Design ${id}`, remixOf, now, now)
        .run();
    }
    await w.db.prepare(`INSERT INTO likes (uid, item_id, created_at) VALUES ('wd-owner', 'c000000001', ?)`).bind(now).run();
    await w.db.prepare(`UPDATE items SET like_count = 1 WHERE id = 'c000000001'`).run();
    await w.db
      .prepare(`INSERT INTO notifications (recipient_uid, kind, actor_uid, item_id, ref, created_at) VALUES ('wd-owner', 'remix', 'wd-fan', 'p000000001', 'c000000001', ?)`)
      .bind(now)
      .run();

    const social = await w.call('GET', '/api/v1/items/c000000001/social', { as: 'wd-owner' });
    assert.equal(social.status, 200, social.text);
    assert.equal(social.json.stats.likes, 1);
    assert.equal(social.json.remix_parent.id, 'p000000001');
    assert.deepEqual(social.json.owner, { id: 'a1b2c3d4e5', display_name: 'Fan', level: 1, follower_count: 0 });
    assert.deepEqual(social.json.viewer, { is_owner: false, liked: true, saved: false, collection_ids: [], following_owner: false });

    const remixes = await w.call('GET', '/api/v1/items/p000000001/remixes');
    assert.deepEqual(remixes.json.items.map((it: { id: string }) => it.id), ['c000000001']);

    const states = await w.call('GET', '/api/v1/me/item-states?ids=c000000001,p000000001', { as: 'wd-owner' });
    assert.deepEqual(states.json.states, { c000000001: { liked: true, saved: false }, p000000001: { liked: false, saved: false } });

    const list = await w.call('GET', '/api/v1/me/notifications', { as: 'wd-owner' });
    assert.equal(list.status, 200, list.text);
    assert.equal(list.json.unread, 1);
    assert.deepEqual(list.json.notifications[0].remix, { id: 'c000000001', title: 'Design c000000001' });
    const read = await w.call('POST', '/api/v1/me/notifications/read', { as: 'wd-owner', body: { up_to: list.json.notifications[0].id } });
    assert.deepEqual(read.json, { ok: true, unread: 0 });
    const unread = await w.call('GET', '/api/v1/me/notifications/unread', { as: 'wd-owner' });
    assert.deepEqual(unread.json, { unread: 0 });
    assert.equal((await w.call('GET', '/api/v1/me/notifications')).status, 401);
    for (const r of [social, remixes, states, list]) assert.ok(!r.text.includes('wd-owner') && !r.text.includes('wd-fan'), r.text);
  } finally {
    await w.stop();
  }
});
