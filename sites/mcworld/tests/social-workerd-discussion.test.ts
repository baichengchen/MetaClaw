// Package s3-discussion in local workerd (Miniflare): real D1 and R2 bindings, every migration, no network.

import assert from 'node:assert/strict';
import { test } from 'node:test';
import { startSocialWorkerd } from './helpers/social-workerd.ts';

function cat(...parts: Uint8Array[]): Uint8Array {
  const out = new Uint8Array(parts.reduce((n, p) => n + p.length, 0));
  let at = 0;
  for (const p of parts) {
    out.set(p, at);
    at += p.length;
  }
  return out;
}

function be32(n: number): Uint8Array {
  return new Uint8Array([(n >>> 24) & 255, (n >>> 16) & 255, (n >>> 8) & 255, n & 255]);
}

function chunk(type: string, data: Uint8Array): Uint8Array {
  return cat(be32(data.length), new TextEncoder().encode(type), data, new Uint8Array(4));
}

const PNG = cat(
  new Uint8Array([0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a]),
  chunk('IHDR', cat(be32(40), be32(30), new Uint8Array([8, 2, 0, 0, 0]))),
  chunk('tEXt', new TextEncoder().encode('Author\0hidden name')),
  chunk('IDAT', new Uint8Array([9, 9])),
  chunk('IEND', new Uint8Array(0)),
);

test('a comment, a make with an image and a content report work on local workerd', async () => {
  const w = await startSocialWorkerd([{ file: new URL('../src/social/discussion-routes.ts', import.meta.url), exportName: 'DISCUSSION_ROUTES' }]);
  try {
    const old = Date.now() - 2 * 3_600_000;
    await w.db.batch([
      w.db.prepare(`INSERT INTO users (uid, display_name, points, created_at, public_id) VALUES ('wd-owner', 'Owner', 0, ?, 'wdwner0001')`).bind(old),
      w.db.prepare(`INSERT INTO users (uid, display_name, points, created_at, public_id) VALUES ('wd-a', 'Maker A', 0, ?, 'wdmakera01')`).bind(old),
      w.db
        .prepare(
          `INSERT INTO items (id, owner_uid, kind, schema, title, description, tags, license, summary, payload_bytes,
             has_thumbnail, remix_of, status, downloads, created_at, updated_at)
           VALUES ('wdxtem0001', 'wd-owner', 'unit-cell', 'x', 'Workerd item', '', '[]', 'CC0-1.0', '{}', 2, 0, NULL, 'published', 0, ?, ?)`,
        )
        .bind(old, old),
    ]);
    const posted = await w.call('POST', '/api/v1/items/wdxtem0001/comments', { as: 'wd-a', body: { body: 'Works on workerd.' } });
    assert.equal(posted.status, 201, posted.text);
    assert.equal(posted.json.comment_count, 1);
    const listed = await w.call('GET', '/api/v1/items/wdxtem0001/comments');
    assert.equal(listed.status, 200, listed.text);
    assert.equal(listed.json.comments[0].author.id, 'wdmakera01');

    const make = await w.call('POST', '/api/v1/items/wdxtem0001/makes', {
      as: 'wd-a',
      body: { method: 'simulation', agreement: 'matches', note: 'Same S11.', results: [{ quantity: 's11_db', frequency_hz: 5e9, value: -20 }], image_base64: Buffer.from(PNG).toString('base64') },
    });
    assert.equal(make.status, 201, make.text);
    assert.equal(make.json.points_awarded, 1);
    const id = make.json.make.id as string;
    const image = await w.call('GET', `/api/v1/makes/${id}/image`);
    assert.equal(image.status, 200, image.text);
    assert.equal(image.headers.get('Content-Type'), 'image/png');
    assert.equal(image.headers.get('Content-Security-Policy'), "default-src 'none'; sandbox");
    assert.ok(!image.text.includes('hidden name'), 'metadata stripped');

    const reported = await w.call('POST', `/api/v1/comments/${posted.json.comment.id}/report`, { as: 'wd-owner', body: { reason: 'Test report' } });
    assert.deepEqual([reported.status, reported.json], [200, { ok: true }]);
    const queue = await w.call('GET', '/api/v1/admin/content-reports', { as: 'workerd-admin' });
    assert.equal(queue.status, 200, queue.text);
    assert.equal(queue.json.reports.length, 1);
    assert.equal(queue.json.reports[0].target.text, 'Works on workerd.');
    const removed = await w.call('POST', `/api/v1/admin/makes/${id}/remove`, { as: 'workerd-admin' });
    assert.deepEqual([removed.status, removed.json], [200, { ok: true, status: 'removed' }]);
    assert.equal((await w.call('GET', `/api/v1/makes/${id}/image`)).status, 404);
    const points = await w.db.prepare(`SELECT points FROM users WHERE uid = 'wd-a'`).first();
    assert.equal(Number(points?.points), 0);
  } finally {
    await w.stop();
  }
});
