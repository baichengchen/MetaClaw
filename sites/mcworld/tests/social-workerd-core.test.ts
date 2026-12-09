// Package s1-core in local workerd (Miniflare): real D1 and R2 bindings, every migration, no network.

import assert from 'node:assert/strict';
import { test } from 'node:test';
import { startSocialWorkerd } from './helpers/social-workerd.ts';

test('migrations 0001 to 0005 apply on local workerd and /social/rules answers', async () => {
  const w = await startSocialWorkerd([{ file: new URL('../src/social/meta-routes.ts', import.meta.url), exportName: 'META_ROUTES' }]);
  try {
    const meta = await w.db.prepare(`SELECT value FROM social_meta WHERE key = 'trending_computed_at'`).first();
    assert.equal(Number(meta?.value), 0);
    const columns = await w.db.prepare(`SELECT like_count, save_count, comment_count, make_count FROM items LIMIT 1`).all();
    assert.deepEqual(columns.results, []);
    const rules = await w.call('GET', '/api/v1/social/rules');
    assert.equal(rules.status, 200, rules.text);
    assert.deepEqual(rules.json.daily.like, [50, 100, 300, 1000, 1000, 1000]);
    assert.deepEqual(rules.json.points, { make: 1 });
    const head = await w.call('HEAD', '/api/v1/social/rules');
    assert.deepEqual([head.status, head.text], [200, '']);
    // The real Worker still answers its own routes behind the social router.
    const levels = await w.call('GET', '/api/v1/levels');
    assert.equal(levels.status, 200, levels.text);
    const me = await w.call('GET', '/api/v1/me', { as: 'workerd-social-user' });
    assert.equal(me.status, 200, me.text);
  } finally {
    await w.stop();
  }
});
