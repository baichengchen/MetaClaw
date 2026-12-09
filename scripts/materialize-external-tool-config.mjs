/** Explicit YAML boundary for npm/Node and TypeScript's required JSON files. */
import { existsSync, lstatSync, mkdirSync, readFileSync, renameSync, unlinkSync, writeFileSync } from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { isDeepStrictEqual } from 'node:util';
import { loads, dumps } from '../src/utils/yaml-codec.mjs';

const repositoryRoot = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');
const MAX_BYTES = 16 * 1024 * 1024;
const FRONTEND = 'demos/metaRayBan_antenna/site';
export const EXTERNAL_TOOL_CONFIGS = Object.freeze(['', FRONTEND].flatMap(directory =>
  ['package', 'package-lock', 'tsconfig'].map(name => Object.freeze({
    source: [directory, `${name}.yaml`].filter(Boolean).join('/'),
    target: [directory, `${name}.json`].filter(Boolean).join('/'),
    consumer: name === 'tsconfig' ? 'TypeScript compiler/editor' : 'npm/Node',
    kind: name,
  }))));

function checkedPath(root, relative) {
  const absolute = path.resolve(root, relative);
  const suffix = path.relative(root, absolute);
  if (!suffix || suffix.startsWith(`..${path.sep}`) || suffix === '..' || path.isAbsolute(suffix)) {
    throw new Error('External tool path escaped the selected checkout.');
  }
  let current = root;
  for (const part of suffix.split(path.sep)) {
    current = path.join(current, part);
    if (existsSync(current) && lstatSync(current).isSymbolicLink()) {
      throw new Error(`External tool config cannot follow a link: ${relative}`);
    }
  }
  return absolute;
}

function readDocument(filename) {
  const stat = lstatSync(filename);
  if (!stat.isFile() || stat.size > MAX_BYTES) throw new Error(`Invalid or oversized external tool document: ${filename}`);
  return new TextDecoder('utf-8', { fatal: true }).decode(readFileSync(filename));
}

// This encoder is deliberately confined to named external npm/TypeScript
// contracts. Owned documents use the shared YAML writer, never this function.
export function encodeExternalToolJson(value) {
  const seen = new Set();
  function assertCompatible(item, depth = 0) {
    if (depth > 64) throw new Error('External tool document exceeds nesting limit.');
    if (item === null || typeof item === 'string' || typeof item === 'boolean') return;
    if (typeof item === 'number') {
      if (!Number.isFinite(item) || Object.is(item, -0) || (Number.isInteger(item) && !Number.isSafeInteger(item))) {
        throw new Error('External tool JSON cannot preserve this numeric value.');
      }
      return;
    }
    if (!item || typeof item !== 'object' || seen.has(item)
      || (!Array.isArray(item) && ![Object.prototype, null].includes(Object.getPrototypeOf(item)))) {
      throw new Error('External tool JSON requires plain, acyclic data values.');
    }
    seen.add(item);
    for (const child of Object.values(item)) assertCompatible(child, depth + 1);
    seen.delete(item);
  }
  assertCompatible(value);
  const output = `${JSON.stringify(value, null, 2)}\n`;
  if (Buffer.byteLength(output, 'utf8') > MAX_BYTES) throw new Error('External tool JSON exceeds size limit.');
  return output;
}

function validateDocument(value, contract) {
  if (!value || typeof value !== 'object' || Array.isArray(value)) {
    throw new Error(`${contract.source} must contain a mapping.`);
  }
  if (contract.kind === 'package' && (typeof value.name !== 'string' || typeof value.version !== 'string')) {
    throw new Error(`${contract.source} must preserve npm package name and version.`);
  }
  if (contract.kind === 'package-lock' && (!Number.isInteger(value.lockfileVersion) || value.lockfileVersion < 1)) {
    throw new Error(`${contract.source} must preserve npm lockfileVersion.`);
  }
  if (contract.kind === 'tsconfig' && (!value.compilerOptions || typeof value.compilerOptions !== 'object'
    || Array.isArray(value.compilerOptions))) {
    throw new Error(`${contract.source} must contain compilerOptions.`);
  }
  return encodeExternalToolJson(value);
}

function atomicWrite(filename, text, overwrite) {
  mkdirSync(path.dirname(filename), { recursive: true });
  const temporary = `${filename}.materialize-${process.pid}-${Math.random().toString(36).slice(2)}.tmp`;
  try {
    writeFileSync(temporary, text, { encoding: 'utf8', flag: 'wx' });
    if (!overwrite && existsSync(filename)) throw new Error(`Refusing to overwrite canonical source: ${filename}`);
    renameSync(temporary, filename);
  } finally {
    if (existsSync(temporary)) unlinkSync(temporary);
  }
}

/** Validate every input before any output. Each changed file is replaced atomically. */
export function materializeExternalToolConfigs(root = repositoryRoot, { mode = 'check', overwrite = false } = {}) {
  if (!['check', 'write', 'import-external'].includes(mode)) throw new Error(`Unknown operation: ${mode}`);
  if (overwrite && mode !== 'import-external') throw new Error('--overwrite is only valid with --import-external.');
  root = path.resolve(root);
  if (!lstatSync(root).isDirectory() || lstatSync(root).isSymbolicLink()) throw new Error('Checkout root must be an ordinary directory.');
  const plans = EXTERNAL_TOOL_CONFIGS.map(contract => {
    const source = checkedPath(root, contract.source), target = checkedPath(root, contract.target);
    if (mode === 'import-external') {
      // Strict external JSON import is explicit; JSON is never an owned export.
      const value = JSON.parse(readDocument(target));
      const normalized = validateDocument(value, contract);
      const text = dumps(value);
      if (!isDeepStrictEqual(JSON.parse(encodeExternalToolJson(loads(text))), JSON.parse(normalized))) {
        throw new Error(`YAML import changed external tool values: ${contract.target}`);
      }
      const same = existsSync(source) && readDocument(source) === text;
      if (!same && existsSync(source) && !overwrite) throw new Error(`Refusing to overwrite canonical source: ${contract.source}`);
      return { contract, filename: source, text, same };
    }
    const text = validateDocument(loads(readDocument(source)), contract);
    const existing = existsSync(target) ? readDocument(target) : null;
    let same = false;
    if (existing !== null) {
      try { same = isDeepStrictEqual(JSON.parse(existing), JSON.parse(text)); }
      catch (error) { if (!(error instanceof SyntaxError)) throw error; }
    }
    return { contract, filename: target, text, same };
  });
  if (mode === 'check') {
    const stale = plans.filter(plan => !plan.same).map(plan => plan.contract.target);
    if (stale.length) throw new Error(`External tool copies are missing or stale: ${stale.join(', ')}. Run --write.`);
  } else {
    for (const plan of plans) if (!plan.same) atomicWrite(plan.filename, plan.text, mode === 'write' || overwrite);
  }
  return { mode, changed: plans.filter(plan => !plan.same).length,
    files: plans.map(plan => ({ ...plan.contract, status: plan.same ? 'current' : 'written' })) };
}

function main(args) {
  if (args.includes('--help')) {
    console.log('Usage: node scripts/materialize-external-tool-config.mjs [--check | --write | --import-external [--overwrite]] [--root <checkout>]');
    console.log('Default: --check. YAML is canonical; JSON is retained only for npm/Node and TypeScript. No dependencies or tools are installed/run.');
    return;
  }
  let mode = 'check', selected = false, root = repositoryRoot, overwrite = false;
  for (let index = 0; index < args.length; index += 1) {
    const argument = args[index];
    if (['--check', '--write', '--import-external'].includes(argument)) {
      if (selected) throw new Error('Choose exactly one operation.');
      selected = true; mode = argument.slice(2);
    } else if (argument === '--overwrite') overwrite = true;
    else if (argument === '--root' && args[index + 1] && !args[index + 1].startsWith('--')) root = args[++index];
    else throw new Error(`Unknown or incomplete argument: ${argument}`);
  }
  const result = materializeExternalToolConfigs(root, { mode, overwrite });
  console.log(`${result.files.length} external tool contracts checked; ${result.changed} ${mode === 'import-external' ? 'canonical YAML sources imported' : 'tool copies written'}.`);
}

if (process.argv[1] && path.resolve(process.argv[1]) === fileURLToPath(import.meta.url)) {
  try { main(process.argv.slice(2)); }
  catch (error) { console.error(error.message); process.exitCode = 1; }
}
