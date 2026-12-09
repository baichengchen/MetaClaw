/** Freeze installer inputs without copying experiments, settings or credentials. */
import fs from 'node:fs';
import path from 'node:path';
import { pathToFileURL, fileURLToPath } from 'node:url';

function plain(candidate) {
  const absolute = path.resolve(candidate);
  for (let item = absolute; ; item = path.dirname(item)) {
    const info = fs.lstatSync(item);
    if (info.isSymbolicLink()) throw Error('Source capture cannot follow links.');
    if (path.dirname(item) === item) break;
  }
  return absolute;
}

export async function preparePrivateRuntimeSource(repository, destination) {
  const source = plain(repository), output = path.resolve(destination);
  if (fs.existsSync(output)) throw Error('Use a new retained source capture directory.');
  const relative = path.relative(source, output);
  if (relative === '' || relative === '..' || source.startsWith(output + path.sep)) throw Error('Source capture overlaps source ancestor.');
  let parent = path.dirname(output);
  while (!fs.existsSync(parent)) parent = path.dirname(parent);
  plain(parent);
  const { PYTHON_RUNTIME_FILES, AGENT_SKILL_RUNTIME_FILES, REPOSITORY_CONTRACT_RUNTIME_FILES } =
    await import(pathToFileURL(path.join(source, 'scripts/python-runtime-files.js')).href);
  const files = new Set([
    ...PYTHON_RUNTIME_FILES.map(name => `python/${name}`),
    ...AGENT_SKILL_RUNTIME_FILES, ...REPOSITORY_CONTRACT_RUNTIME_FILES,
    'python/simulation/whatsapp_helper_bundled.cjs', 'imgs/Logo_NoText.ico', 'papers/references.yaml',
    'python/metaclaw_solvers/aedt_templates/native_worker.py', 'python/metaclaw_hfss/runtime/com_import_probe.py',
    'package.json', 'package-lock.json', 'tsconfig.json', 'LICENSE',
    // Fixed dependencies of the optional circuit role in package-rust-suite.mjs.
    'rust/metaclaw-circuit/src/devices/vbic/LICENSE-IHP-DATA',
    'rust/metaclaw-circuit/src/devices/vbic/PROVENANCE.md',
  ]);
  const extensions = new Set(['.ts','.tsx','.js','.mjs','.cjs','.json','.yaml','.yml','.py','.ps1','.cs','.toml','.txt','.md']);
  function visit(relative) {
    const directory = plain(path.join(source, relative));
    for (const name of fs.readdirSync(directory).sort()) {
      if (name.startsWith('.') || ['node_modules','tests','__tests__','__pycache__','tmp','dist','output'].includes(name)) continue;
      const member = `${relative}/${name}`, absolute = plain(path.join(source, member));
      const info = fs.lstatSync(absolute);
      if (info.isDirectory()) visit(member);
      else if (info.isFile() && extensions.has(path.extname(name).toLowerCase())) files.add(member);
    }
  }
  for (const directory of ['src','scripts','sites/metahz','shared']) visit(directory);
  const rows = [];
  fs.mkdirSync(path.dirname(output), { recursive: true });
  fs.mkdirSync(output);
  for (const member of [...files].sort()) {
    if (path.isAbsolute(member) || member.split('/').some(part => part === '..' || part === '')
        || /(^|\/)(?:\.env[^/]*|sshInfo\.txt)$/i.test(member)) throw Error('Unsafe source selection.');
    const input = plain(path.join(source, member)), target = path.join(output, member);
    const before = fs.statSync(input);
    if (!before.isFile() || before.size > 64 * 1024 * 1024) throw Error(`Unexpected source member: ${member}`);
    const bytes = fs.readFileSync(input), after = fs.statSync(plain(input));
    if (before.ino !== after.ino || before.size !== after.size || before.mtimeMs !== after.mtimeMs || bytes.length !== before.size) throw Error(`Source changed during capture: ${member}`);
    fs.mkdirSync(path.dirname(target), { recursive: true });
    fs.writeFileSync(target, bytes, { flag: 'wx' });
    rows.push({ path: member, bytes: bytes.length });
  }
  // This link is build tooling only, never part of the application payload or
  // the installed numerical interpreter. It avoids dependency installation.
  const dependencies = plain(path.join(source, 'node_modules'));
  fs.symlinkSync(dependencies, path.join(output, 'node_modules'), process.platform === 'win32' ? 'junction' : 'dir');
  // Recheck exact source bytes after the complete capture; do not calculate a
  // second digest. Root must freeze writers before invoking this operation.
  for (const row of rows) {
    if (!fs.readFileSync(plain(path.join(source,row.path))).equals(fs.readFileSync(path.join(output,row.path)))) {
      throw Error(`Source changed before capture completed: ${row.path}`);
    }
  }
  const receipt = { schema: 'metaclaw.private-runtime-source/1', captured_utc: new Date().toISOString(),
    source, output, files: rows, external_build_dependencies: dependencies,
    build_dependency_scope: 'Existing pinned Node toolchain only; no dependency install. Installed Python/application must not import this location.',
    status: 'captured_not_built_not_installed' };
  fs.writeFileSync(path.join(output,'PRIVATE_SOURCE.json'),JSON.stringify(receipt,null,2)+'\n',{encoding:'utf8',flag:'wx'});
  return receipt;
}

if (process.argv[1] && path.resolve(process.argv[1]) === fileURLToPath(import.meta.url)) {
  const args=process.argv.slice(2);
  if (args.length!==4 || args[0]!=='--source' || args[2]!=='--output') throw Error('Usage: node scripts/prepare_private_runtime_source.mjs --source <repository> --output <new source capture>');
  const result=await preparePrivateRuntimeSource(args[1],args[3]);
  console.log(JSON.stringify({output:result.output,files:result.files.length,status:result.status}));
}
