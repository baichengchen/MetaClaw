#!/usr/bin/env node
import { once } from 'node:events';
import { execFileSync } from 'node:child_process';
import { existsSync } from 'node:fs';
import { mkdir, mkdtemp, readFile, readdir, realpath, rm, writeFile } from 'node:fs/promises';
import { createServer } from 'node:http';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { parseArgs } from 'node:util';
import { KINDS, kindRule, validateFileName } from '../../src/validate.ts';
import { siteRequire } from '../browser-build.mjs';
import { AEDT_STARTER_IDS, STARTER_IDS } from '../parts/starter-thumbs.ts';

const usage = 'Usage: node tools/thumbs/render-thumbs.mjs (--manifest <json> | --starters <plan folder> | --seed <seed folder>) --out <folder> [--require-view <id> | --only-view <id>]';
const safeId = value => typeof value === 'string' && /^[a-z0-9][a-z0-9_-]*$/i.test(value);
const readJson = async file => JSON.parse(await readFile(file, 'utf8'));

async function readItems(manifest, starters, seed) {
  let items, base;
  if (seed) {
    base = path.resolve(seed);
    const input = await readJson(path.join(base, 'manifest.json'));
    if (!Array.isArray(input?.items)) throw new Error('The seed manifest must contain items.');
    items = input.items.map(({ id, slug, kind, route, payload_file }) => {
      const validSlug = typeof slug === 'string' && /^[a-z0-9]+(?:-[a-z0-9]+)*$/.test(slug) && slug.startsWith(`${kind}-`);
      if (validSlug && route === 'file' && kind === 'aedt-project' && AEDT_STARTER_IDS.has(id)) {
        return { id, kind, file: validateFileName(payload_file, KINDS[kind]) };
      }
      if (validSlug && route === 'json' && STARTER_IDS.has(slug) && payload_file === `${slug}.json`) {
        return { id: STARTER_IDS.get(slug), kind, file: payload_file };
      }
      if (validSlug && route === 'toml' && STARTER_IDS.has(slug) && payload_file === `${slug}.toml` && kindRule(kind)?.formats.includes('toml')) {
        return { id: STARTER_IDS.get(slug), kind, file: payload_file };
      }
      throw new Error('Each seed entry needs a reserved starter id, matching kind and valid payload file.');
    });
  } else if (starters) {
    base = path.resolve(starters);
    const plan = await readJson(path.join(base, 'plan.json'));
    if (plan.kind !== 'starters' || !Array.isArray(plan.items) || plan.refused?.length) {
      throw new Error('Use a starter plan with no refused entries.');
    }
    const rows = (await readFile(path.join(base, 'expected/items.jsonl'), 'utf8'))
      .split(/\r?\n/).filter(line => line.trim()).map(line => JSON.parse(line));
    const byId = new Map(rows.map(row => [row.id, row]));
    items = plan.items.map(({ id }) => {
      const row = byId.get(id);
      if (!row || !['binary', 'toml', 'json'].includes(row.format)) throw new Error(`Missing or unsupported payload for ${id}.`);
      const extension = row.format === 'binary' ? 'aedt' : row.format;
      return { id, kind: row.kind, file: `objects/files/${id}.${extension}` };
    });
  } else {
    base = path.dirname(path.resolve(manifest));
    const input = await readJson(manifest);
    items = Array.isArray(input) ? input : input?.items;
  }
  if (!Array.isArray(items) || !items.length) throw new Error('The manifest must contain at least one item.');
  const ids = new Set();
  return items.map(item => {
    if (!item || !safeId(item.id) || !safeId(item.kind) || typeof item.file !== 'string' || !item.file.trim()) {
      throw new Error('Each item needs a valid id, kind and file.');
    }
    const { id, kind, file } = item;
    if (ids.has(id.toLowerCase())) throw new Error(`Duplicate item ID: ${id}`);
    ids.add(id.toLowerCase());
    return { id, kind, file: path.resolve(base, file) };
  });
}

async function bundle(scratch) {
  const entry = path.join(scratch, 'entry.ts');
  const dist = path.join(scratch, 'tmp/auth-dist');
  const harness = fileURLToPath(new URL('./harness.ts', import.meta.url));
  await writeFile(entry, `void import(${JSON.stringify(harness.replaceAll('\\', '/'))});\n`);
  execFileSync(process.execPath, [fileURLToPath(new URL('../../build.mjs', import.meta.url)),
    `--proof-entry=${entry}`, `--proof-dist=${dist}`], { stdio: ['ignore', 'pipe', 'inherit'] });
  const types = { '.js': 'text/javascript', '.css': 'text/css', '.glb': 'model/gltf-binary' };
  const files = new Map();
  for (const relative of await readdir(dist, { recursive: true })) {
    const type = types[path.extname(relative)];
    if (type) files.set('/' + relative.replaceAll('\\', '/'), [type, await readFile(path.join(dist, relative))]);
  }
  files.set('/', ['text/html; charset=utf-8', `<!doctype html><html lang="en"><meta charset="utf-8">
    <title>MCWorld thumbnail capture</title><link rel="stylesheet" href="/metahz-theme.css">
    ${files.has('/main.css') ? '<link rel="stylesheet" href="/main.css">' : ''}
    <script type="module" src="/main.js"></script><body></body></html>`]);
  return files;
}

function serve(files, items) {
  return createServer(async (request, response) => {
    const file = files.get(request.url);
    if (file) {
      response.writeHead(200, { 'Content-Type': file[0] }).end(file[1]);
      return;
    }
    const match = /^\/input\/(\d+)$/.exec(request.url);
    const item = match && items[Number(match[1])];
    if (!item) {
      response.writeHead(404).end();
      return;
    }
    try {
      const bytes = await readFile(item.file);
      response.writeHead(200, { 'Content-Type': 'application/octet-stream' }).end(bytes);
    } catch (error) {
      response.writeHead(error.code === 'ENOENT' ? 404 : 500).end();
    }
  });
}

async function openBrowser(origin, profile) {
  const puppeteer = siteRequire('puppeteer');
  const installed = 'C:/Program Files/Google/Chrome/Application/chrome.exe';
  const executablePath = process.env.CHROME_BIN ?? (existsSync(installed) ? installed : undefined);
  const failures = [];
  const modes = [
    ['GPU', ['--disable-software-rasterizer']],
    ['SwiftShader', ['--use-angle=swiftshader', '--enable-unsafe-swiftshader']],
  ];
  for (const [name, flags] of modes) {
    let browser;
    try {
      browser = await puppeteer.launch({
        executablePath, headless: true, pipe: true, userDataDir: path.join(profile, name),
        args: ['--no-sandbox', ...flags],
      });
      const page = await browser.newPage();
      await page.setViewport({ width: 1440, height: 900 });
      await page.setRequestInterception(true);
      page.on('request', request => {
        const url = new URL(request.url());
        return url.origin === origin || url.protocol === 'data:' ? request.continue() : request.abort();
      });
      await page.goto(origin);
      await page.waitForFunction(() => typeof window.renderItem === 'function', { timeout: 10_000 });
      const webgl = await page.evaluate(() => {
        const gl = document.createElement('canvas').getContext('webgl2');
        if (!gl || gl.isContextLost()) return false;
        gl.getExtension('WEBGL_lose_context')?.loseContext();
        return true;
      });
      if (!webgl) throw new Error('WebGL 2 is unavailable.');
      console.log(`Browser: ${name}`);
      return { browser, page };
    } catch (error) {
      await browser?.close();
      failures.push(`${name}: ${error.message}`);
    }
  }
  throw new Error(failures.join('\n'));
}

async function writeViews(out, id, views) {
  const ids = new Set();
  const images = views.map(({ data, ...view }, index) => {
    if (!safeId(view.id) || ids.has(view.id.toLowerCase())) throw new Error('Invalid or duplicate view ID.');
    ids.add(view.id.toLowerCase());
    const ext = { 'image/webp': 'webp', 'image/png': 'png' }[view.type];
    if (!ext) throw new Error(`Unexpected view type: ${view.type}`);
    const file = `${id}.${view.id}.${ext}`;
    const bytes = Buffer.from(data, 'base64');
    return { bytes, entry: { ...view, file, bytes: bytes.length, first: index === 0 } };
  });
  for (const { entry, bytes } of images) await writeFile(path.join(out, entry.file), bytes);
  return images.map(image => image.entry);
}

async function main() {
  const { values } = parseArgs({ options: {
    manifest: { type: 'string' }, starters: { type: 'string' }, seed: { type: 'string' }, out: { type: 'string' },
    'require-view': { type: 'string' }, 'only-view': { type: 'string' }, help: { type: 'boolean' },
  } });
  if (values.help) { console.log(usage); return; }
  const only = values['only-view'];
  const required = only ?? values['require-view'];
  if ([values.manifest, values.starters, values.seed].filter(Boolean).length !== 1 || !values.out ||
      (only !== undefined && values['require-view'] !== undefined) || (required !== undefined && !safeId(required))) {
    throw new Error(usage);
  }

  const items = await readItems(values.manifest, values.starters, values.seed);
  await mkdir(values.out, { recursive: true });
  const out = await realpath(values.out);
  if ((await readdir(out)).length) throw new Error('The output folder must be empty.');
  const scratch = await mkdtemp(path.join(out, 'capture-'));
  let browser, server;
  try {
    server = serve(await bundle(scratch), items);
    server.listen(0, '127.0.0.1');
    await once(server, 'listening');
    const { page, browser: launched } = await openBrowser(`http://127.0.0.1:${server.address().port}`, scratch);
    browser = launched;
    const results = [];
    for (const [index, { id, kind, file }] of items.entries()) {
      let views = [], error;
      try {
        const rendered = await page.evaluate(
          (kind, fileName, url, onlyView) => window.renderItem(kind, fileName, url, onlyView),
          kind, path.basename(file), `/input/${index}`, only,
        );
        views = await writeViews(out, id, rendered);
        if (!views.length) error = 'no view';
        else if (required && !views.some(view => view.id === required)) error = `missing required view "${required}"`;
      } catch (cause) {
        error = cause.message.replace(/\s+/g, ' ');
      }
      results.push({ id, kind, first: views[0]?.id ?? null, views, ...(error ? { error } : {}) });
      console.log(`${id} ${kind}: ${views.map(view => view.id).join(', ') || 'no views'}${error ? ` (FAIL: ${error})` : ''}`);
    }
    await writeFile(path.join(out, 'manifest.json'), JSON.stringify({ items: results }, null, 2) + '\n');
    if (results.some(item => item.error)) process.exitCode = 1;
  } finally {
    try {
      await browser?.close();
    } finally {
      if (server) await new Promise(resolve => server.close(resolve));
      if (path.dirname(await realpath(scratch)) === out) {
        await rm(scratch, { recursive: true, force: true, maxRetries: 3 });
      }
    }
  }
}

main().catch(error => {
  console.error(error.message);
  process.exitCode = 1;
});
