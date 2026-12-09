/** Prepare the Board Studio service package under <output>/metaclaw_board/.
 * In a suite the output is the resource root board/python, which the binding
 * board_profile.python_package_root names. Only production source is copied;
 * numpy, scipy and shapely stay owned by the managed interpreter and its locks.
 * Nothing from the package is executed: imports are read from the syntax tree.
 * The builder needs no other file of the checkout than python/metaclaw_board and
 * the companion files (COMPANIONS) the board imports, which are copied beside it.
 */
import fs from 'node:fs';
import path from 'node:path';
import { spawnSync } from 'node:child_process';
import { fileURLToPath } from 'node:url';

const repositoryRoot = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');

export const BOARD_PACKAGE = 'metaclaw_board';
export const DEFAULT_SOURCE_ROOT = path.join(repositoryRoot, 'python');
export const MAX_FILE_BYTES = 2 * 1024 * 1024;
/** The whole third-party surface of the package; each name is a pinned managed dependency. */
export const THIRD_PARTY = Object.freeze(['numpy', 'scipy', 'shapely']);
export const FORBIDDEN = Object.freeze(['torch', 'cupy', 'pyaedt', 'ansys', 'skrf', 'matplotlib', 'yaml',
  'metaclaw_core', 'metaclaw_solvers', 'simulation']);
/** Shared modules outside the package that the board may import, each with the exact files it needs.
 * A companion is copied (under its own path beside metaclaw_board/) only when a board file imports it;
 * its Python files may import the standard library only. Any other metaclaw_core import stays forbidden.
 */
export const COMPANIONS = Object.freeze({
  'metaclaw_core.materials': Object.freeze(['metaclaw_core/__init__.py', 'metaclaw_core/materials/__init__.py',
    'metaclaw_core/materials/catalogue.json']),
});
/** The service entry and the package initializer must be part of every closure. */
export const REQUIRED_FILES = Object.freeze([`${BOARD_PACKAGE}/__init__.py`, `${BOARD_PACKAGE}/worker.py`]);

// Standalone board-kit leftovers. A development build folder and the kit's own
// project name must not spread through the installed package. The known lines
// stay as they are: find_circuit_worker is on no service route, and project_id
// is part of every native request the recorded references were made with. Each
// is admitted by file and exact line text, once; any other occurrence fails.
export const REFUSED_LITERALS = Object.freeze(['tmp/rust-target', 'board-kit']);
export const PINNED_LITERAL_LINES = Object.freeze([
  { literal: 'tmp/rust-target', file: `${BOARD_PACKAGE}/circuit_request.py`,
    line: '    candidates = [root / "tmp/rust-target/release/metaclaw-circuit.exe"]' },
  { literal: 'tmp/rust-target', file: `${BOARD_PACKAGE}/circuit_request.py`,
    line: '        raise FileNotFoundError("No existing metaclaw-circuit worker in tmp/rust-target/release or installed runtime")' },
  { literal: 'board-kit', file: `${BOARD_PACKAGE}/harp_input.py`,
    line: '        "schema": schema, "project_id": "board-kit", "project_revision": 0,' },
].map(Object.freeze));

const EXCLUDED_FOLDERS = new Set(['tests', '__pycache__']);
const TEST_FILE = /^(?:test_.*|.*_test|conftest)\.py$/;
const MODULE_PATH = /^[A-Za-z_][A-Za-z0-9_]*(?:\/[A-Za-z_][A-Za-z0-9_]*)*\.py$/;

// Reads import statements from the syntax tree of the submitted bytes. Function
// bodies, try blocks and type-checking branches are included. Relative imports
// must name a copied module (or a name its package initializer binds); every
// absolute import must be the standard library or one approved dependency.
const scanner = String.raw`
import ast, base64, json, sys
request = json.loads(base64.b64decode(PAYLOAD))
package = request['package']
allowed = set(request['third_party'])
forbidden = tuple(request['forbidden'])
companions = request['companions']
companion_sources = {name: base64.b64decode(text) for name, text in request['companion_files'].items()}
used = set()
sources = {name: base64.b64decode(text) for name, text in request['files'].items()}
modules, dotted, trees, errors, third_party = {}, {}, {}, [], set()
for relative in sorted(sources):
    parts = relative[:-3].split('/')
    if parts[-1] == '__init__':
        parts.pop()
    dotted[relative] = '.'.join(parts)
    if dotted[relative] in modules:
        errors.append(f'Ambiguous module {dotted[relative]}: {modules[dotted[relative]]} and {relative}')
    modules[dotted[relative]] = relative
    try:
        trees[relative] = ast.parse(sources[relative], filename=relative)
    except (SyntaxError, ValueError) as error:
        errors.append(f'Cannot parse {relative}: {error}')

def absolute(name, where):
    top = name.split('.')[0]
    companion = next((item for item in companions if name == item or name.startswith(item + '.')), None)
    if companion is not None:
        used.add(companion)
    elif any(name == item or name.startswith(item + '.') for item in forbidden):
        errors.append(f'Forbidden dependency {name} imported by {where}')
    elif top == package:
        errors.append(f'Project import must be relative: {name} imported by {where}')
    elif top in allowed:
        third_party.add(top)
    elif top not in sys.stdlib_module_names:
        errors.append(f'Unapproved interpreter dependency {name} imported by {where}')

def resolve(level, module, owner, where):
    parts = owner.split('.')
    if level > len(parts):
        errors.append(f'Relative import escapes {package}: level {level} at {where}')
        return None
    return '.'.join(parts[:len(parts) - level + 1] + (module.split('.') if module else []))

def bound(relative):
    names = set()
    for node in trees[relative].body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            names.add(node.name)
        elif isinstance(node, (ast.Import, ast.ImportFrom)):
            names.update((alias.asname or alias.name).split('.')[0] for alias in node.names)
        elif isinstance(node, ast.Assign):
            names.update(item.id for target in node.targets for item in ast.walk(target)
                         if isinstance(item, ast.Name))
        elif isinstance(node, (ast.AnnAssign, ast.AugAssign)) and isinstance(node.target, ast.Name):
            names.add(node.target.id)
    return names

def missing(name, where):
    errors.append(f'Required board source is missing: {name} (imported by {where})')

for relative, tree in trees.items():
    module = dotted[relative]
    owner = module if relative.endswith('/__init__.py') else module.rpartition('.')[0]
    for node in ast.walk(tree):
        where = f'{relative}:{getattr(node, "lineno", 0)}'
        if isinstance(node, ast.Import):
            for alias in node.names:
                absolute(alias.name, where)
        elif isinstance(node, ast.ImportFrom):
            if not node.level:
                absolute(node.module, where)
                continue
            target = resolve(node.level, node.module, owner, where)
            if target is None:
                continue
            if target not in modules:
                missing(target, where)
                continue
            is_package = modules[target].endswith('/__init__.py')
            if not is_package:
                continue
            for alias in node.names:
                member = target + '.' + alias.name
                if alias.name == '*' or member in modules:
                    continue
                if modules[target] in trees and alias.name in bound(modules[target]):
                    continue
                missing(member, where)
        elif isinstance(node, ast.Call):
            called = (node.func.id if isinstance(node.func, ast.Name)
                      else node.func.attr if isinstance(node.func, ast.Attribute) else '')
            if called not in ('import_module', '__import__'):
                continue
            first = node.args[0] if node.args else None
            if not (isinstance(first, ast.Constant) and isinstance(first.value, str)):
                errors.append(f'Dynamic import cannot be scanned: {where}')
            elif first.value.startswith('.'):
                name = first.value.lstrip('.')
                target = resolve(len(first.value) - len(name), name, owner, where)
                if target is not None and target not in modules:
                    missing(target, where)
            else:
                absolute(first.value, where)
# A companion that is imported: every Python file it lists is present and imports the standard library only.
for companion in sorted(used):
    for relative in companions[companion]:
        if not relative.endswith('.py'):
            continue
        if relative not in companion_sources:
            errors.append(f'Required companion source is missing: {relative} (for {companion})')
            continue
        try:
            tree = ast.parse(companion_sources[relative], filename=relative)
        except (SyntaxError, ValueError) as error:
            errors.append(f'Cannot parse {relative}: {error}')
            continue
        for node in ast.walk(tree):
            where = f'{relative}:{getattr(node, "lineno", 0)}'
            names = ([alias.name for alias in node.names] if isinstance(node, ast.Import)
                     else [node.module or ''] if isinstance(node, ast.ImportFrom) and not node.level else [])
            if isinstance(node, ast.ImportFrom) and node.level:
                errors.append(f'Companion {relative} may import the standard library only: relative import at {where}')
            for name in names:
                if name.split('.')[0] not in sys.stdlib_module_names:
                    errors.append(f'Companion {relative} may import the standard library only: {name} at {where}')
            if isinstance(node, ast.Call):
                called = (node.func.id if isinstance(node.func, ast.Name)
                          else node.func.attr if isinstance(node.func, ast.Attribute) else '')
                if called in ('import_module', '__import__'):
                    errors.append(f'Companion {relative} may not import dynamically: {where}')
if not errors and third_party != allowed:
    errors.append('Third-party imports must be exactly ' + ', '.join(sorted(allowed))
                  + '; not imported: ' + ', '.join(sorted(allowed - third_party)))
print(json.dumps({'errors': errors, 'third_party': sorted(third_party), 'companions': sorted(used)}))
`;

function fail(problems) {
  throw new Error(`Board Python closure refused:\n${problems.join('\n')}`);
}

function literalProblems(relative, text) {
  const problems = [];
  const used = new Set();
  text.split('\n').forEach((line, index) => {
    for (const literal of REFUSED_LITERALS) {
      if (!line.includes(literal)) continue;
      const pin = PINNED_LITERAL_LINES.find(item => item.file === relative && item.literal === literal && item.line === line);
      if (!pin) problems.push(`Refused literal "${literal}" at ${relative}:${index + 1}`);
      else if (used.has(pin)) problems.push(`Pinned line for "${literal}" occurs more than once at ${relative}:${index + 1}`);
      else used.add(pin);
    }
  });
  return problems;
}

/** Bytes of one file that passes the closure's file rules, or null with the refusal added to `problems`. */
function checkedBytes(full, relative, problems) {
  let stat;
  try { stat = fs.lstatSync(full); }
  catch { return null; }
  if (stat.isSymbolicLink()) { problems.push(`Symbolic link refused: ${relative}`); return null; }
  if (!stat.isFile()) { problems.push(`Not a regular file: ${relative}`); return null; }
  const bytes = fs.readFileSync(full);
  if (bytes.length > MAX_FILE_BYTES) { problems.push(`File over 2 MiB refused: ${relative} (${bytes.length} bytes)`); return null; }
  if (bytes.includes(13)) { problems.push(`Carriage return refused: ${relative}`); return null; }
  try { new TextDecoder('utf-8', { fatal: true }).decode(bytes); }
  catch { problems.push(`Not UTF-8 text: ${relative}`); return null; }
  return bytes;
}

/** The companion files present under the source root: Map<relative path, bytes> (absent files are left out). */
function readCompanions(sourceRoot, problems) {
  const found = new Map();
  for (const relative of new Set(Object.values(COMPANIONS).flat())) {
    const bytes = checkedBytes(path.join(path.resolve(sourceRoot), ...relative.split('/')), relative, problems);
    if (bytes) found.set(relative, bytes);
  }
  return found;
}

function walk(directory, prefix, sources, problems, seen) {
  for (const name of fs.readdirSync(directory).sort()) {
    if (EXCLUDED_FOLDERS.has(name)) continue;
    const full = path.join(directory, name);
    const relative = prefix + name;
    const stat = fs.lstatSync(full);
    seen.add(relative);
    if (stat.isSymbolicLink()) {
      problems.push(`Symbolic link refused: ${relative}`);
    } else if (stat.isDirectory()) {
      walk(full, `${relative}/`, sources, problems, seen);
    } else if (name.endsWith('.py')) {
      if (TEST_FILE.test(name)) problems.push(`Test file refused outside tests/: ${relative}`);
      else if (!stat.isFile()) problems.push(`Not a regular file: ${relative}`);
      else if (!MODULE_PATH.test(relative)) problems.push(`Unsupported module path: ${relative}`);
      else if (stat.size > MAX_FILE_BYTES) problems.push(`File over 2 MiB refused: ${relative} (${stat.size} bytes)`);
      else {
        const bytes = fs.readFileSync(full);
        if (bytes.length > MAX_FILE_BYTES) problems.push(`File over 2 MiB refused: ${relative} (${bytes.length} bytes)`);
        else if (bytes.includes(13)) problems.push(`Carriage return refused: ${relative}`);
        else {
          let text;
          try { text = new TextDecoder('utf-8', { fatal: true }).decode(bytes); }
          catch { problems.push(`Not UTF-8 text: ${relative}`); continue; }
          problems.push(...literalProblems(relative, text));
          sources.set(relative, bytes);
        }
      }
    }
  }
}

const VERSION_PROBE = 'import sys; raise SystemExit(0 if sys.version_info[:2] == (3, 11) else 3)';

/** Interpreter candidates for a tree that carries this builder without
 * scripts/run-python311.js (the frozen release tree): the launcher's order,
 * shortened to explicit settings, the metaclawsim Conda environment and PATH.
 */
export function boardPythonCandidates(env = process.env) {
  const candidates = [env.METACLAW_BUILD_PYTHON, env.METACLAW_PYTHON].filter(Boolean).map(command => [command]);
  const windows = process.platform === 'win32';
  for (const distribution of ['anaconda3', 'miniconda3', 'mambaforge', 'miniforge3']) {
    const home = windows ? env.USERPROFILE : env.HOME;
    if (home) candidates.push([path.join(home, distribution, 'envs', 'metaclawsim', windows ? 'python.exe' : 'bin/python')]);
  }
  if (windows) candidates.push(['py', '-3.11']);
  candidates.push(['python3.11'], ['python']);
  return candidates;
}

/** The CPython 3.11 that reads the syntax trees: { command, prefix }. Only ast, base64, json and sys are used. */
export function boardPython(env = process.env) {
  const launcher = path.join(repositoryRoot, 'scripts/run-python311.js');
  if (fs.existsSync(launcher)) return { command: process.execPath, prefix: [launcher] };
  for (const [command, ...prefix] of boardPythonCandidates(env)) {
    const probe = spawnSync(command, [...prefix, '-I', '-c', VERSION_PROBE], { windowsHide: true, timeout: 60_000 });
    if (probe.status === 0) return { command, prefix };
  }
  throw new Error('Board Python import scan needs CPython 3.11: set METACLAW_BUILD_PYTHON or METACLAW_PYTHON to its executable');
}

function scanImports(sources, companionFiles = new Map()) {
  const payload = Buffer.from(JSON.stringify({
    package: BOARD_PACKAGE, third_party: THIRD_PARTY, forbidden: FORBIDDEN, companions: COMPANIONS,
    files: Object.fromEntries([...sources].map(([name, bytes]) => [name, bytes.toString('base64')])),
    companion_files: Object.fromEntries([...companionFiles].filter(([name]) => name.endsWith('.py'))
      .map(([name, bytes]) => [name, bytes.toString('base64')])),
  })).toString('base64');
  // The request travels inside the script, in ASCII, so the interpreter's
  // console encoding and argument quoting cannot change it.
  const literal = payload.match(/.{1,4000}/g).map(chunk => `"${chunk}"`).join('\n');
  const { command, prefix } = boardPython();
  const result = spawnSync(command, [...prefix, '-I', '-B', '-'], {
    input: `PAYLOAD = (\n${literal}\n)\n${scanner}`, encoding: 'utf8', windowsHide: true,
    timeout: 120_000, maxBuffer: 16 * 1024 * 1024,
  });
  if (result.error) throw new Error(`Board Python import scan failed: ${result.error.message}`);
  if (result.status !== 0) throw new Error(`Board Python import scan failed:\n${result.stderr || result.stdout}`);
  const report = JSON.parse(result.stdout);
  if (report.errors.length) fail(report.errors);
  return report.companions;
}

/** Read and validate the production sources; returns Map<relative path, bytes>, sorted. */
export function readBoardPythonSources({ sourceRoot = DEFAULT_SOURCE_ROOT } = {}) {
  const packageRoot = path.resolve(sourceRoot, BOARD_PACKAGE);
  let stat;
  try { stat = fs.lstatSync(packageRoot); }
  catch { fail([`Required board source is missing: ${BOARD_PACKAGE}/ under ${path.resolve(sourceRoot)}`]); }
  if (stat.isSymbolicLink()) fail([`Symbolic link refused: ${BOARD_PACKAGE}`]);
  if (!stat.isDirectory()) fail([`Required board source is missing: ${BOARD_PACKAGE}/ is not a directory`]);
  const found = new Map();
  const problems = [];
  const seen = new Set();
  walk(packageRoot, `${BOARD_PACKAGE}/`, found, problems, seen);
  const sources = new Map([...found].sort(([left], [right]) => (left < right ? -1 : left > right ? 1 : 0)));
  // A file that exists but was refused above is reported once, by its refusal.
  const expected = new Set(REQUIRED_FILES);
  for (const relative of sources.keys()) expected.add(`${path.posix.dirname(relative)}/__init__.py`);
  for (const relative of expected) {
    if (!seen.has(relative)) problems.push(`Required board source is missing: ${relative}`);
  }
  const companionFiles = readCompanions(sourceRoot, problems);
  if (problems.length) fail(problems);
  const used = scanImports(sources, companionFiles);
  // The imported companions travel whole, under their own paths beside the package.
  const missing = [];
  for (const companion of used) {
    for (const relative of COMPANIONS[companion]) {
      if (companionFiles.has(relative)) sources.set(relative, companionFiles.get(relative));
      else missing.push(`Required companion source is missing: ${relative} (for ${companion})`);
    }
  }
  if (missing.length) fail(missing);
  return new Map([...sources].sort(([left], [right]) => (left < right ? -1 : left > right ? 1 : 0)));
}

/** The validated production file list, without writing anything. */
export function collectBoardPythonFiles(options = {}) {
  return [...readBoardPythonSources(options).keys()];
}

function assertFreshDestination(destination, packageRoot) {
  const inside = path.relative(packageRoot, destination);
  if (inside === '' || (!inside.startsWith('..') && !path.isAbsolute(inside))) {
    throw new Error('Output must lie outside the source package');
  }
  let stat;
  try { stat = fs.lstatSync(destination); }
  catch (error) { if (error.code === 'ENOENT') return; throw error; }
  if (stat.isSymbolicLink() || !stat.isDirectory() || fs.readdirSync(destination).length) {
    throw new Error('Output must be a new or empty directory; refusing to mix the board closure with existing files');
  }
}

/** Validate everything first, then write the validated bytes under <outDir>/metaclaw_board/. */
export function prepareBoardPython(outDir, { sourceRoot = DEFAULT_SOURCE_ROOT, log = console.log } = {}) {
  if (!outDir) throw new Error('An output directory is required');
  const destination = path.resolve(outDir);
  const packageRoot = path.resolve(sourceRoot, BOARD_PACKAGE);
  assertFreshDestination(destination, packageRoot);
  const sources = readBoardPythonSources({ sourceRoot });
  assertFreshDestination(destination, packageRoot);
  fs.mkdirSync(destination, { recursive: true });
  for (const [relative, bytes] of sources) {
    const target = path.join(destination, relative);
    fs.mkdirSync(path.dirname(target), { recursive: true });
    fs.writeFileSync(target, bytes, { flag: 'wx' });
    log(relative);
  }
  return [...sources.keys()];
}

const USAGE = 'Usage: node scripts/prepare-board-python.mjs [--source <folder that holds metaclaw_board/>] --output <new or empty folder>'
  + ' (suite resource root board/python; default source is this checkout\'s python/)';

function parseArguments(argv) {
  const options = {};
  for (let index = 0; index < argv.length; index += 2) {
    const key = argv[index] === '--source' ? 'source' : argv[index] === '--output' ? 'output' : null;
    if (!key || key in options || !argv[index + 1]) throw new Error(USAGE);
    options[key] = argv[index + 1];
  }
  if (!options.output) throw new Error(USAGE);
  return options;
}

if (process.argv[1] && path.resolve(process.argv[1]) === fileURLToPath(import.meta.url)) {
  try {
    const options = parseArguments(process.argv.slice(2));
    const selected = prepareBoardPython(options.output, options.source ? { sourceRoot: options.source } : {});
    console.log(`${selected.length} files`);
  } catch (error) {
    console.error(error.message);
    process.exitCode = 1;
  }
}
