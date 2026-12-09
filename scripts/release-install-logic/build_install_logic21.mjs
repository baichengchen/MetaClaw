/** Bundle the online installer logic (install.cjs and app.cjs) from ONE committed source tree, exactly as
 * scripts/package-online-installer.mjs does: esbuild bundle, minify, platform node, target node22, cjs, external
 * @aws-sdk/client-s3. The two generated data modules (src/installer/python-assets.ts and
 * src/installer/repository-contract-assets.ts) are rendered in memory by that tree's own scripts/embed-python.js,
 * so the embedded Python runtime, agent skills and repository contracts are the commit's (release source = main,
 * user instruction 2026-11-14). No retained bundle, literal dump or frozen published source is read, and nothing in
 * the source tree is written.
 *
 * Usage: node build_install_logic21.mjs --source-root <committed tree> --node-modules <dir holding esbuild>
 *        --output <new folder> [--untracked-input python/<rel>=<file> ...]
 * --untracked-input names a runtime file the payload policy requires but git does not track (gitignored); it is added
 * to a private copy of <tree>/python (the tree is never written) and listed in metafile.json. A listed path that the
 * tree already has is refused, so the list cannot hide a committed file.
 * Writes <output>/install.cjs, <output>/app.cjs, <output>/closure/<every bundled source file, repo-relative>
 * (the two generated modules included) and <output>/metafile.json (entries, inputs, embedded file counts).
 * The install bundle records the selected Windows x64 CRT distribution in metafile.json.
 */
import fs from 'node:fs';
import path from 'node:path';
import { createRequire } from 'node:module';
import { fileURLToPath, pathToFileURL } from 'node:url';
import { selectWindowsX64Crt, WINDOWS_X64_CRT_DEFINE_INPUT, windowsX64CrtDefines } from './windows-x64-crt.mjs';

export const ENTRIES = Object.freeze([['src/installer/online/install.ts', 'install.cjs'], ['src/installer/online/app-entry.ts', 'app.cjs']]);
export const GENERATED = Object.freeze(['src/installer/python-assets.ts', 'src/installer/repository-contract-assets.ts']);
const USAGE = 'Usage: node build_install_logic21.mjs --source-root <committed tree> --node-modules <dir holding esbuild> --output <new folder> [--untracked-input python/<rel>=<file> ...]';

export function parseArguments(argv) {
  const keys = { '--source-root': 'root', '--node-modules': 'nodeModules', '--output': 'output' }, options = { untracked: [] };
  for (let i = 0; i < argv.length; i += 2) {
    if (argv[i] === '--untracked-input' && argv[i + 1]?.includes('=')) {
      const at = argv[i + 1].indexOf('=');
      options.untracked.push({ rel: argv[i + 1].slice(0, at), file: path.resolve(argv[i + 1].slice(at + 1)) });
      continue;
    }
    const key = keys[argv[i]];
    if (!key || key in options || !argv[i + 1] || argv[i + 1].startsWith('--')) throw Error(USAGE);
    options[key] = path.resolve(argv[i + 1]);
  }
  for (const key of Object.values(keys)) if (!options[key]) throw Error(USAGE);
  return options;
}

/** esbuild plugin: the two generated modules resolve to the in-memory rendering of the committed tree. */
export function generatedModulesPlugin(root, modules) {
  const byName = new Map(GENERATED.map(rel => [path.basename(rel, '.ts'), rel]));
  return {
    name: 'committed-generated-modules',
    setup(b) {
      b.onResolve({ filter: /(^|[\\/])(python-assets|repository-contract-assets)(\.js|\.ts)?$/ }, args => {
        const rel = byName.get(path.basename(args.path).replace(/\.(js|ts)$/, ''));
        const expected = path.join(root, ...rel.split('/'));
        if (path.resolve(args.resolveDir, args.path).replace(/\.(js|ts)$/, '') !== expected.replace(/\.ts$/, '')) throw Error(`Unexpected generated-module import: ${args.path} from ${args.resolveDir}`);
        return { path: rel, namespace: 'committed-generated' };
      });
      b.onLoad({ filter: /.*/, namespace: 'committed-generated' }, args => ({ loader: 'ts', contents: modules[args.path],
        resolveDir: path.join(root, ...path.posix.dirname(args.path).split('/')) }));
    },
  };
}

export async function buildInstallLogic({ root, nodeModules, output, untracked = [] }) {
  if (fs.existsSync(output)) throw Error(`Output must be new: ${output}`);
  for (const [entry] of ENTRIES) if (!fs.existsSync(path.join(root, ...entry.split('/')))) throw Error(`The source tree lacks ${entry}: ${root}`);
  for (const { rel, file } of untracked) {
    const parts = rel.split('/');
    if (parts[0] !== 'python' || parts.length < 2 || parts.some(p => !p || p === '.' || p === '..') || rel.includes('\\')) throw Error(`An untracked input must be a python/ path: ${rel}`);
    if (fs.existsSync(path.join(root, ...parts))) throw Error(`${rel} is in the source tree; remove it from the untracked inputs.`);
    if (!fs.statSync(file, { throwIfNoEntry: false })?.isFile()) throw Error(`Untracked input ${rel} is missing: ${file}`);
  }
  const { build, version } = createRequire(path.join(nodeModules, 'package.json'))('esbuild');
  const windowsX64Crt = selectWindowsX64Crt();
  const embed = await import(pathToFileURL(path.join(root, 'scripts', 'embed-python.js')).href);
  fs.mkdirSync(output, { recursive: true });
  // Without untracked inputs the payload is read from <tree>/python itself; with them, from a private copy plus those files.
  let pythonDir = path.join(root, 'python');
  if (untracked.length) {
    pythonDir = path.join(output, 'python-with-untracked');
    fs.cpSync(path.join(root, 'python'), pythonDir, { recursive: true, filter: from => !from.split(path.sep).includes('__pycache__') });
    for (const { rel, file } of untracked) {
      const to = path.join(pythonDir, ...rel.split('/').slice(1));
      fs.mkdirSync(path.dirname(to), { recursive: true }); fs.copyFileSync(file, to, fs.constants.COPYFILE_EXCL);
    }
  }
  const options = { root, pythonDir };
  const modules = { [GENERATED[0]]: embed.renderPythonAssetsModule(options), [GENERATED[1]]: embed.renderRepositoryContractAssetsModule(options) };
  const counts = { python: embed.collectPythonRuntimeAssets(options).manifest.fileCount, agentSkills: embed.collectAgentSkillRuntimeAssets(options).manifest.fileCount,
    repositoryContracts: embed.collectRepositoryContractRuntimeAssets(options).manifest.fileCount };
  if (untracked.length) fs.rmSync(pythonDir, { recursive: true });
  const inputs = new Set(), outputs = {};
  for (const [entry, target] of ENTRIES) {
    const outfile = path.join(output, target);
    const result = await build({ absWorkingDir: root, entryPoints: [path.join(root, ...entry.split('/'))], outfile,
      bundle: true, minify: true, platform: 'node', target: 'node22', format: 'cjs', metafile: true,
      define: windowsX64CrtDefines(entry, windowsX64Crt.payload),
      external: ['@aws-sdk/client-s3'], logLevel: 'warning', plugins: [generatedModulesPlugin(root, modules)], nodePaths: [nodeModules], write: true });
    for (const input of Object.keys(result.metafile.inputs)) {
      if (input !== WINDOWS_X64_CRT_DEFINE_INPUT) inputs.add(input);
    }
    outputs[target] = fs.statSync(outfile).size;
  }
  // The closure: every bundled file of the committed tree plus the two generated modules, under their repo paths.
  const closure = path.join(output, 'closure'), listed = [];
  for (const input of [...inputs].sort()) {
    const generated = input.replace(/^committed-generated:/, '');
    if (GENERATED.includes(generated)) continue;
    const file = path.resolve(root, input), rel = path.relative(root, file).replaceAll('\\', '/');
    if (rel.startsWith('..') || path.isAbsolute(rel) || !fs.statSync(file).isFile()) continue; // node_modules outside the tree are not commit source
    fs.mkdirSync(path.dirname(path.join(closure, rel)), { recursive: true }); fs.copyFileSync(file, path.join(closure, rel)); listed.push(rel);
  }
  for (const rel of GENERATED) { fs.mkdirSync(path.dirname(path.join(closure, rel)), { recursive: true }); fs.writeFileSync(path.join(closure, rel), modules[rel]); listed.push(rel); }
  const meta = { schema: 'metaclaw.install-logic-from-commit/1', esbuild: version, sourceRoot: root, entries: Object.fromEntries(ENTRIES),
    outputs, embedded: counts, untrackedInputs: untracked.map(({ rel, file }) => ({ path: rel, source: file, bytes: fs.statSync(file).size })),
    windowsX64Crt: windowsX64Crt.provenance,
    closureFiles: listed.sort(), inputs: [...inputs].sort() };
  fs.writeFileSync(path.join(output, 'metafile.json'), JSON.stringify(meta, null, 1) + '\n', { flag: 'wx' });
  return { output, outputs, embedded: counts, untrackedInputs: untracked.length, closure, closureFiles: listed.length,
    esbuild: version, windowsX64Crt: windowsX64Crt.provenance };
}

if (process.argv[1] && path.resolve(process.argv[1]) === fileURLToPath(import.meta.url)) {
  try { console.log(JSON.stringify(await buildInstallLogic(parseArguments(process.argv.slice(2))))); }
  catch (error) { console.error(error.message); process.exitCode = 1; }
}
