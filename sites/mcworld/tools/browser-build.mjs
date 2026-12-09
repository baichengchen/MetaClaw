import { readFile } from 'node:fs/promises';
import { createRequire } from 'node:module';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { loads } from '../../../src/utils/yaml-codec.mjs';
import { sourceLiteral } from '../../../src/utils/source-literal.mjs';

export const site = fileURLToPath(new URL('../../../demos/metaRayBan_antenna/site/', import.meta.url));
export const siteRequire = createRequire(path.join(site, 'package.json'));
export const themeFile = path.join(site, 'public/static/metahz-theme.css');

/** Compile owned YAML data to a JavaScript value, as the site's Vite plugin does. */
const yamlData = {
  name: 'metaclaw-owned-yaml-data',
  setup(build) {
    build.onLoad({ filter: /\.ya?ml$/i }, async args => ({
      contents: `export default ${sourceLiteral(loads(await readFile(args.path, 'utf8')), 0)};\n`,
      loader: 'js',
    }));
  },
};

export const browserBuildOptions = {
  bundle: true,
  format: 'esm',
  splitting: true,
  minify: true,
  sourcemap: false,
  platform: 'browser',
  target: ['es2022'],
  jsx: 'automatic',
  tsconfig: path.join(site, 'tsconfig.json'),
  nodePaths: [path.join(site, 'node_modules')],
  loader: { '.css': 'css' },
  entryNames: '[name]',
  chunkNames: 'chunks/[name]-[hash]',
  assetNames: 'assets/[name]-[hash]',
  define: { 'process.env.NODE_ENV': '"production"' },
  legalComments: 'none',
  metafile: true,
  logLevel: 'warning',
  plugins: [yamlData],
};
