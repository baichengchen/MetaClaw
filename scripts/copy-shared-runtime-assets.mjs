/** Copy non-TypeScript source modules required by compiled runtime imports. */
import { copyFileSync, lstatSync, mkdirSync } from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const repositoryRoot = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');
export const SHARED_RUNTIME_ASSETS = Object.freeze(['yaml-codec', 'yaml-file', 'source-literal', 'yaml-browser']
  .flatMap(name => [`utils/${name}.mjs`, `utils/${name}.d.mts`]));
export function copySharedRuntimeAssets(root = repositoryRoot) {
  for (const relative of SHARED_RUNTIME_ASSETS) {
    const source = path.join(root, 'src', relative);
    const stat = lstatSync(source);
    if (!stat.isFile() || stat.isSymbolicLink()) throw new Error(`Runtime asset is not a regular source file: ${relative}`);
  }
  for (const relative of SHARED_RUNTIME_ASSETS) {
    const destination = path.join(root, 'dist', relative);
    mkdirSync(path.dirname(destination), { recursive: true });
    copyFileSync(path.join(root, 'src', relative), destination);
  }
  return [...SHARED_RUNTIME_ASSETS];
}
if (process.argv[1] && path.resolve(process.argv[1]) === fileURLToPath(import.meta.url)) {
  try { console.log(`Copied ${copySharedRuntimeAssets().length} shared runtime assets.`); }
  catch (error) { console.error(error.message); process.exitCode = 1; }
}
