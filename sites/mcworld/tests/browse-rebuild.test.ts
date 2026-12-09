import assert from 'node:assert/strict';
import { test } from 'node:test';
import { browseRebuildStatements } from '../tools/rebuild-browse.ts';
import { createHarness } from './helpers/harness.ts';

test('activation includes legacy writes and a repeat rebuild repairs drift', async () => {
  const h = await createHarness();
  h.db.raw.prepare('UPDATE browse_control SET enabled = 0 WHERE id = 1').run();
  const first = await h.seedItem('legacy', { tags: ['legacy'] });
  assert.equal((await h.call('GET', '/api/v1/facets')).json.total, 0);

  const activate = browseRebuildStatements(true);
  assert.equal(activate.length, 1);
  await h.db.batch(activate.map((sql) => h.db.prepare(sql)));
  const after = await h.call('GET', '/api/v1/facets?tag=legacy');
  assert.equal(after.json.total, 1);

  const update = h.db.raw.prepare('UPDATE items SET status = ? WHERE id = ?');
  update.run('hidden', first);
  assert.equal((await h.call('GET', '/api/v1/facets')).json.total, 0);
  update.run('published', first);
  const active = await h.call('GET', '/api/v1/facets');
  assert.equal(active.json.total, 1);
  assert.deepEqual(active.json.tags, [{ tag: 'legacy', count: 1 }]);

  h.db.raw.prepare('DELETE FROM browse_counts').run();
  assert.equal((await h.call('GET', '/api/v1/facets')).json.total, 0);
  await h.db.batch(browseRebuildStatements().map((sql) => h.db.prepare(sql)));
  assert.deepEqual((await h.call('GET', '/api/v1/facets')).json, active.json);
});
