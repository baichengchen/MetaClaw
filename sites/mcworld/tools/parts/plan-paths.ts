import { existsSync, realpathSync } from 'node:fs';
import { dirname, isAbsolute, join, relative, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';

export const TOOL_DIR = dirname(fileURLToPath(import.meta.url));
export const REPO_ROOT = resolve(TOOL_DIR, '..', '..', '..', '..');

export class UsageError extends Error {}

export function within(child: string, parent: string): boolean {
  const rel = relative(parent, child);
  return !isAbsolute(rel) && rel.split(/[\\/]/)[0] !== '..';
}

/** Resolve an output path including links in its nearest existing ancestor. */
export function resolvedPath(path: string): string {
  let ancestor = resolve(path);
  while (!existsSync(ancestor) && dirname(ancestor) !== ancestor) ancestor = dirname(ancestor);
  return resolve(realpathSync(ancestor), relative(ancestor, resolve(path)));
}

export const PLAN_OUTPUT_LOCATION = 'a folder outside the repository or a dedicated subfolder of sites/mcworld/tmp';

export function isPlanOutputAllowed(dir: string): boolean {
  const lexical = resolve(dir);
  const physical = resolvedPath(dir);
  const physicalRepo = realpathSync(REPO_ROOT);
  if (!within(lexical, REPO_ROOT) && !within(physical, physicalRepo)) return true;
  const scratch = join(REPO_ROOT, 'sites', 'mcworld', 'tmp');
  const physicalScratch = join(physicalRepo, 'sites', 'mcworld', 'tmp');
  return Boolean(relative(scratch, lexical) && relative(physicalScratch, physical))
    && within(lexical, scratch) && within(physical, physicalScratch);
}
