// HEAD, the ticket payload route's single 403, missing script and style files, static
// response headers and preflight headers (contract sections 6 and 10).

import assert from 'node:assert/strict';
import { readFile } from 'node:fs/promises';
import { test } from 'node:test';
import { isChunkPath } from '../src/worker.ts';
import { ASSET_FILES, CHUNK_CACHE, createHarness } from './helpers/harness.ts';

const SECURITY = {
  'X-Frame-Options': 'DENY',
  'Content-Security-Policy': "frame-ancestors 'none'",
  'X-Content-Type-Options': 'nosniff',
  'Referrer-Policy': 'strict-origin-when-cross-origin',
};

const BAD_LINK = 'This link has expired or was already used; open the MCItem again.';

test('HEAD answers like GET with the same status and headers and no body on every GET route', async () => {
  const h = await createHarness();
  const id = await h.seedItem('owner', { thumbnail: true });
  const cases: Array<[string, string | undefined]> = [
    ['/api/v1/levels', undefined],
    ['/api/v1/items', undefined],
    ['/api/v1/items?q=ring&sort=popular', undefined],
    [`/api/v1/items/${id}`, undefined],
    [`/api/v1/items/${id}/thumbnail`, undefined],
    ['/api/v1/items/zzzzzzzzzz', undefined],
    ['/api/v1/me', 'reader'],
    ['/api/v1/me', undefined],
    ['/api/v1/me/items', 'reader'],
    ['/api/v1/nothing', undefined],
  ];
  for (const [path, as] of cases) {
    const get = await h.call('GET', path, { as, origin: 'https://metahz.ai' });
    const head = await h.call('HEAD', path, { as, origin: 'https://metahz.ai' });
    assert.equal(head.status, get.status, path);
    assert.equal(head.text, '', path);
    for (const name of ['Content-Type', 'Cache-Control', 'X-Content-Type-Options', 'Referrer-Policy', 'Access-Control-Allow-Origin', 'Vary', 'Content-Security-Policy']) {
      assert.equal(head.headers.get(name), get.headers.get(name), `${path} ${name}`);
    }
  }
  assert.equal((await h.call('HEAD', '/api/v1/levels')).status, 200);
});

test('HEAD on a route without GET answers 405 with the route Allow list and no body', async () => {
  const h = await createHarness();
  const r = await h.call('HEAD', '/api/v1/items/abcdefghjk/download');
  assert.equal(r.status, 405);
  assert.equal(r.text, '');
  assert.equal(r.headers.get('Allow'), 'POST, OPTIONS');
});

test('HEAD on the ticket payload route answers 405 and leaves the ticket unused', async () => {
  const h = await createHarness();
  const item = await h.seedItem('owner');
  const t = await h.call('POST', `/api/v1/items/${item}/open-ticket`, { as: 'reader' });
  assert.equal(t.status, 200);
  const path = `/api/v1/items/${item}/payload?ticket=${t.json.ticket}`;
  const head = await h.call('HEAD', path, { origin: 'https://metahz.ai' });
  assert.equal(head.status, 405);
  assert.equal(head.text, '');
  assert.equal(head.headers.get('Allow'), 'GET, OPTIONS');
  const pre = await h.call('OPTIONS', path, { origin: 'https://metahz.ai' });
  assert.equal(pre.headers.get('Access-Control-Allow-Methods'), 'GET, OPTIONS');
  const get = await h.call('GET', path);
  assert.equal(get.status, 200);
  assert.equal(JSON.parse(get.text).schema, 'metahz.unit-cell-project/1');
});

test('payload route: a malformed item id answers the same 403 as a bad ticket and redeems nothing', async () => {
  const h = await createHarness();
  const item = await h.seedItem('owner');
  const t = await h.call('POST', `/api/v1/items/${item}/open-ticket`, { as: 'reader' });
  const badTicket = await h.call('GET', `/api/v1/items/${item}/payload?ticket=${'0'.repeat(32)}`);
  assert.equal(badTicket.status, 403);
  assert.deepEqual(badTicket.json, { error: { code: 'forbidden', message: BAD_LINK } });
  for (const id of ['NOT-AN-ID', 'abc', `${item}x`, item.toUpperCase(), '%ff%fe']) {
    for (const query of [`?ticket=${t.json.ticket}`, '?ticket=zz', '']) {
      const r = await h.call('GET', `/api/v1/items/${id}/payload${query}`);
      assert.equal(r.status, 403, `${id}${query}`);
      assert.deepEqual(r.json, badTicket.json, `${id}${query}`);
    }
  }
  assert.equal((await h.call('GET', `/api/v1/items/${item}/payload?ticket=${t.json.ticket}`)).status, 200);
});

test('a missing chunk answers 404 instead of the HTML page; other missing files still get the page', async () => {
  const h = await createHarness();
  for (const path of ['/chunks/old-ABCDEF12.js', '/chunks/', '/chunks/a/b.png', '/chunks/old.css.map']) {
    for (const method of ['GET', 'HEAD']) {
      const r = await h.call(method, path);
      assert.equal(r.status, 404, `${method} ${path}`);
      assert.equal(r.text, method === 'GET' ? 'Not found.\n' : '', `${method} ${path}`);
      assert.equal(r.headers.get('Content-Type'), 'text/plain; charset=utf-8', path);
      assert.equal(r.headers.get('Cache-Control'), 'no-store', path);
      for (const [name, value] of Object.entries(SECURITY)) assert.equal(r.headers.get(name), value, `${path} ${name}`);
    }
  }
  // Outside /chunks/ the single-page fallback answers, as before the change (asset-first paths).
  for (const path of ['/', '/item/abcdefghjk', '/upload', '/me', '/gone.js', '/main.css.map', '/x/y/style.css']) {
    const r = await h.call('GET', path);
    assert.equal(r.status, 200, path);
    assert.match(r.text, /MCWorld/, path);
  }
});

test('a conditional GET for a missing chunk with the page ETag answers 404, not the 304 of the page', async () => {
  const h = await createHarness();
  const page = await h.call('GET', '/');
  const etag = page.headers.get('ETag');
  assert.ok(etag);
  const r = await h.call('GET', '/chunks/old-ABCDEF12.js', { headers: { 'If-None-Match': etag } });
  assert.equal(r.status, 404);
  assert.equal(r.headers.get('Cache-Control'), 'no-store');
});

test('chunks: 200 and 304 carry the immutable Cache-Control, any other status no-store', async () => {
  const h = await createHarness();
  const ok = await h.call('GET', '/chunks/app-ABCD1234.js');
  assert.equal(ok.status, 200);
  assert.equal(ok.text, ASSET_FILES['/chunks/app-ABCD1234.js'].body);
  assert.equal(ok.headers.get('Cache-Control'), CHUNK_CACHE);
  for (const [name, value] of Object.entries(SECURITY)) assert.equal(ok.headers.get(name), value, name);
  const etag = ok.headers.get('ETag');
  assert.ok(etag);
  const again = await h.call('GET', '/chunks/app-ABCD1234.js', { headers: { 'If-None-Match': etag } });
  assert.deepEqual([again.status, again.text], [304, '']);
  assert.equal(again.headers.get('Cache-Control'), CHUNK_CACHE);
  const post = await h.call('POST', '/chunks/x.js');
  assert.equal(post.status, 405);
  assert.equal(post.headers.get('Cache-Control'), 'no-store');
  // Headers the asset store already set (web/_headers applied) are left as they are.
  const framed = await h.call('GET', '/chunks/framed-EFGH5678.js');
  for (const [name, value] of Object.entries(ASSET_FILES['/chunks/framed-EFGH5678.js'].headers ?? {})) {
    assert.equal(framed.headers.get(name), value, name);
  }
});

test('entry files outside /chunks/ are passed through untouched', async () => {
  const h = await createHarness();
  for (const path of ['/main.js', '/main.css']) {
    const r = await h.call('GET', path);
    assert.equal(r.status, 200, path);
    assert.equal(r.text, ASSET_FILES[path].body, path);
    assert.equal(r.headers.get('Cache-Control'), 'public, max-age=0, must-revalidate', path);
    // The Worker adds nothing here; in production these paths never reach it (web/_headers sets them).
    assert.equal(r.headers.get('X-Frame-Options'), null, path);
  }
});

test('run_worker_first sends exactly the API and /chunks/ to the Worker', async () => {
  const text = await readFile(new URL('../wrangler.jsonc', import.meta.url), 'utf8');
  const config = JSON.parse(text.split('\n').filter((line) => !/^\s*\/\//.test(line)).join('\n'));
  const rules: string[] = config.assets.run_worker_first;
  assert.deepEqual(rules, ['/api', '/api/*', '/chunks/*']);
  assert.equal(config.assets.not_found_handling, 'single-page-application');
  // The asset router's glob: '*' matches any characters, '/' included; whole path, case-sensitive.
  const globs = rules.filter((r) => !r.startsWith('/api')).map((rule) =>
    new RegExp(`^${rule.split('*').map((part) => part.replace(/[-/\\^$*+?.()|[\]{}]/g, '\\$&')).join('.*')}$`));
  const routed = (p: string) => globs.some((re) => re.test(p));
  for (const path of ['/main.js', '/main.css', '/metahz-theme.css', '/chunks/a-1.js', '/chunks/', '/chunks//a.js', '/a/b/c.map',
    '/x.js', '/', '/index.html', '/item/abcdefghjk', '/Chunks/a.js', '/chunksx/a.png']) {
    assert.equal(isChunkPath(path), routed(path), path);
  }
});

test('preflight 204 carries the base API headers', async () => {
  const h = await createHarness();
  for (const path of ['/api/v1/me', '/api/v1/levels', '/api/v1/items/abcdefghjk/download']) {
    const r = await h.call('OPTIONS', path, { origin: 'https://metahz.ai' });
    assert.equal(r.status, 204, path);
    assert.equal(r.headers.get('X-Content-Type-Options'), 'nosniff', path);
    assert.equal(r.headers.get('Referrer-Policy'), 'no-referrer', path);
    assert.equal(r.headers.get('Cache-Control'), 'no-store', path);
    assert.match(r.headers.get('Vary') ?? '', /Origin/, path);
  }
});
