#!/usr/bin/env node
/* Builds the MCWorld web app (docs/architecture/mcworld.md, sections 3 and 7) into sites/mcworld/dist:
 * esbuild bundles web/main.tsx (ESM, split so the account service, the unit-cell parser and the .aedt writer
 * load only when used), then index.html and the shared MetaHz theme are copied beside it.
 * Usage: node sites/mcworld/build.mjs */
import { copyFile, mkdir, readdir, rm, stat, writeFile } from 'node:fs/promises';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import * as esbuild from 'esbuild';
import { browserBuildOptions, themeFile } from './tools/browser-build.mjs';

const here = path.dirname(fileURLToPath(import.meta.url));
const repo = path.resolve(here, '../..');
const proofEntryArg = process.argv.find(arg => arg.startsWith('--proof-entry='));
const proofDistArg = process.argv.find(arg => arg.startsWith('--proof-dist='));
const proofEntry = proofEntryArg?.slice('--proof-entry='.length);
const proofDist = proofDistArg?.slice('--proof-dist='.length);
if ((proofEntryArg || proofDistArg) && (!proofEntry || !proofDist
  || path.resolve(proofDist) !== path.resolve(path.dirname(proofEntry), 'tmp/auth-dist'))) {
  throw new Error('Supply both --proof-entry and --proof-dist, with the output in tmp/auth-dist beside the proof entry.');
}
const entryFile = proofEntry ? path.resolve(proofEntry) : path.join(here, 'web/main.tsx');
const dist = proofDist ? path.resolve(proofDist) : path.join(here, 'dist');
const raybanModel = 'demos/metaRayBan_antenna/site/public/models/rayban_meta.glb';

async function listFiles(dir, prefix = '') {
  const out = [];
  for (const entry of await readdir(dir, { withFileTypes: true })) {
    const relative = prefix ? `${prefix}/${entry.name}` : entry.name;
    if (entry.isDirectory()) out.push(...await listFiles(path.join(dir, entry.name), relative));
    else out.push(relative);
  }
  return out.sort();
}

await rm(dist, { recursive: true, force: true });
await mkdir(dist, { recursive: true });

const result = await esbuild.build({
  entryPoints: { main: entryFile },
  outdir: dist,
  ...browserBuildOptions,
});

await copyFile(path.join(here, 'web/index.html'), path.join(dist, 'index.html'));
await copyFile(themeFile, path.join(dist, 'metahz-theme.css'));
await mkdir(path.join(dist, 'models'));
await copyFile(path.join(repo, raybanModel), path.join(dist, 'models/rayban_meta.glb'));
// Response headers for static answers (contract section 10); wrangler reads it and does not upload it as a file.
await copyFile(path.join(here, 'web/_headers'), path.join(dist, '_headers'));

// `--inputs=<file>` lists every source file the web app was built from (repository-relative, one per
// line, packages left out), so a release can check that each one is committed.
const inputsArg = process.argv.find(arg => arg.startsWith('--inputs='));
if (inputsArg) {
  const sources = new Set([
    'sites/mcworld/build.mjs',
    'sites/mcworld/tools/browser-build.mjs',
    'sites/mcworld/web/index.html',
    'sites/mcworld/web/_headers',
    'demos/metaRayBan_antenna/site/public/static/metahz-theme.css',
    raybanModel,
  ]);
  for (const input of Object.keys(result.metafile.inputs)) {
    const relative = path.relative(repo, path.resolve(input.replace(/^[a-z-]+:(?![\\/])/, ''))).replaceAll('\\', '/');
    if (!relative.includes('node_modules/') && !relative.startsWith('..')) sources.add(relative);
  }
  await writeFile(path.resolve(inputsArg.slice('--inputs='.length)), `${[...sources].sort().join('\n')}\n`, 'utf8');
}

// Which output carries the lazily loaded parts: they must not be in the entry chunk.
const inputsOf = output => Object.keys(result.metafile.outputs[output]?.inputs ?? {});
// The page's own entry (web/main.tsx): with splitting, each dynamically imported module is an entry point too.
const entry = Object.keys(result.metafile.outputs).find(output => {
  const source = result.metafile.outputs[output].entryPoint;
  return source && path.resolve(source) === entryFile && output.endsWith('.js');
});
// The browser downloads every static dependency of main before any route is opened.
const eager = new Set();
function visitEager(output) {
  if (!output || eager.has(output)) return;
  eager.add(output);
  for (const dependency of result.metafile.outputs[output]?.imports ?? []) {
    if (dependency.kind !== 'dynamic-import' && !dependency.external) visitEager(dependency.path);
  }
}
visitEager(entry);
const placed = marker => Object.keys(result.metafile.outputs).filter(output => inputsOf(output).some(input => input.includes(marker)));
const lazy = { firebase: 'node_modules/firebase/', '@firebase': 'node_modules/@firebase/', 'unit-cell parser': 'lib/unit-cell/project.ts', 'unit-cell .aedt writer': 'lib/unit-cell/aedt.ts', 'metasurface parser': 'lib/metasurface-scene/model.ts', 'filter draft parser': 'lib/filter-studio/workspace.ts', 'thumbnail modules': 'lib/mcworld/thumbs/', 'foreign readers': 'lib/mcworld/foreign/', 'three.js': 'node_modules/three/',
  'make image encoder': 'lib/mcworld/social/make-image.ts', 'maker profile': 'components/mcworld/maker.tsx',
  'collection pages': 'components/mcworld/collections-page.tsx', 'notification page': 'components/mcworld/notifications-page.tsx',
  'social reports': 'components/mcworld/content-reports.tsx',
  'comments tab': 'components/mcworld/social-comments.tsx', 'makes tab': 'components/mcworld/social-makes.tsx',
  'remixes tab': 'components/mcworld/social-remixes.tsx',
};

const files = await listFiles(dist);
let total = 0;
console.log(`MCWorld web app built into ${path.relative(repo, dist).replaceAll('\\', '/')}`);
for (const file of files) {
  const { size } = await stat(path.join(dist, file));
  total += size;
  console.log(`  ${file.padEnd(48)} ${(size / 1024).toFixed(1).padStart(9)} KiB`);
}
console.log(`  ${'total'.padEnd(48)} ${(total / 1024).toFixed(1).padStart(9)} KiB`);
let failed = !entry;
if (!entry) console.error('The MCWorld web entry chunk is missing.');
for (const [label, marker] of Object.entries(lazy)) {
  const outputs = placed(marker).map(output => path.relative(dist, output).replaceAll('\\', '/'));
  const inEntry = placed(marker).some(output => eager.has(output));
  if (inEntry) failed = true;
  console.log(`  ${label}: ${outputs.length ? outputs.join(', ') : 'not bundled'}${inEntry ? '  <- loaded by the entry chunk' : ''}`);
}
if (failed) {
  console.error('A lazily loaded part is required by the entry chunk.');
  process.exitCode = 1;
}
