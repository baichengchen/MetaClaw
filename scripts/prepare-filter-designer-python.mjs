/** Prepare Filter Designer under <suite>/designer/filter-python/.
 * Keep this separate from the HFSS payload at <suite>/designer/python/.
 * Only source is copied; numpy/scipy remain owned by the managed interpreter.
 */
import fs from 'node:fs';
import path from 'node:path';
import { spawnSync } from 'node:child_process';
import { fileURLToPath } from 'node:url';

const repositoryRoot = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');

// Parse imports without executing project modules. Package initializers, local
// literal dynamic imports and service lazy stages participate in the closure.
// Lens policies need the lens package's import-time closure only. Its unrelated
// analytical.evaluate() defers PNGF until a lens EM request; that optional route
// is not bundled. All copied code, including function bodies, is still scanned
// for direct torch/CUDA/PyAEDT imports. HARP-033: the Filter Designer's HARP
// route is the Rust two-port worker; the archived Python HARP solver stays
// forbidden everywhere, including literal import_module() probes.
const discovery = String.raw`
import ast, importlib.util, json, pathlib, sys
root = pathlib.Path(sys.argv[1]).resolve()
files, pending = set(), []
external = {'numpy', 'scipy'} | sys.stdlib_module_names
solver_files = {'metaclaw_solvers/__init__.py', 'metaclaw_solvers/lens/__init__.py',
                'metaclaw_solvers/lens/lattice_ado.py', 'metaclaw_solvers/lens/analytical.py'}
forbidden = ('torch', 'cupy', 'pycuda', 'cuda', 'cudart', 'pyaedt', 'ansys.aedt',
             'numba.cuda', 'nvidia', 'triton', 'metaclaw_solvers.harp')
def source(relative):
    parent = root / 'python'
    if not relative.startswith(('metaclaw_core/', 'metaclaw_solvers/')):
        parent /= 'simulation'
    return parent / relative
def canonical(module):
    return module[len('simulation.'):] if module.startswith('simulation.') else module
def lookup(module):
    relative = canonical(module).replace('.', '/')
    for candidate in (relative + '.py', relative + '/__init__.py'):
        if source(candidate).is_file(): return candidate
def check(module, origin):
    module = canonical(module)
    if any(module == name or module.startswith(name + '.') for name in forbidden):
        raise ValueError(f'Forbidden dependency {module} imported by {origin}')
def enqueue(module, origin, *, optional=False):
    module = canonical(module)
    check(module, origin)
    if module == 'simulation': return
    local = module.startswith(('filterlib', 'filter_designer_', 'metaclaw_core', 'metaclaw_solvers'))
    if not local:
        if module.split('.')[0] not in external:
            raise ValueError(f'Unapproved interpreter dependency {module} imported by {origin}')
        return
    relative = lookup(module)
    if relative is None:
        if optional: return
        raise ValueError(f'Required Filter Designer source is missing: {module} (imported by {origin})')
    if relative.startswith('metaclaw_solvers/') and relative not in solver_files:
        raise ValueError(f'Unapproved solver source {relative} imported by {origin}')
    if any(part in ('tests', '__pycache__', 'research') for part in pathlib.PurePosixPath(relative).parts):
        raise ValueError(f'Excluded source {relative} imported by {origin}')
    resolved = source(relative).resolve()
    if not resolved.is_relative_to(root):
        raise ValueError(f'Filter Designer source escapes the checkout: {relative}')
    if relative not in files:
        files.add(relative)
        pending.append(relative)
    parts = module.split('.')
    for index in range(1, len(parts)):
        enqueue('.'.join(parts[:index]), origin)

def import_time_nodes(tree):
    yield tree
    if isinstance(tree, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda)):
        return
    for child in ast.iter_child_nodes(tree):
        yield from import_time_nodes(child)

for entry in ('filter_designer_worker', 'filter_designer_service'):
    enqueue(entry, 'worker entrypoint')
while pending:
    relative = pending.pop()
    tree = ast.parse(source(relative).read_text(encoding='utf-8-sig'), filename=relative)
    module = relative[:-3].replace('/', '.')
    is_package = module.endswith('.__init__')
    module = module[:-len('.__init__')] if is_package else module
    package = module if is_package else module.rpartition('.')[0]
    # Ban direct GPU/native imports even when nested in an uncalled function.
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names: check(alias.name, relative)
        elif isinstance(node, ast.ImportFrom):
            base = '.' * node.level + (node.module or '')
            base = importlib.util.resolve_name(base, package) if node.level else base
            check(base, relative)
            for alias in node.names: check(base + '.' + alias.name, relative)
        elif isinstance(node, ast.Call) and node.args and isinstance(node.args[0], ast.Constant) and isinstance(node.args[0].value, str):
            called = node.func.id if isinstance(node.func, ast.Name) else node.func.attr if isinstance(node.func, ast.Attribute) else ''
            if called in ('import_module', '__import__'):
                check(node.args[0].value, relative)
    nodes = import_time_nodes(tree) if relative.startswith('metaclaw_solvers/lens/') else ast.walk(tree)
    for node in nodes:
        if isinstance(node, ast.Import):
            for alias in node.names: enqueue(alias.name, relative)
        elif isinstance(node, ast.ImportFrom):
            base = '.' * node.level + (node.module or '')
            base = importlib.util.resolve_name(base, package) if node.level else base
            enqueue(base, relative)
            for alias in node.names:
                member = base + '.' + alias.name
                check(member, relative)
                if lookup(member) or node.module is None: enqueue(member, relative)
        elif isinstance(node, ast.Call) and node.args and isinstance(node.args[0], ast.Constant) and isinstance(node.args[0].value, str):
            called = node.func.id if isinstance(node.func, ast.Name) else node.func.attr if isinstance(node.func, ast.Attribute) else ''
            target = node.args[0].value
            if relative == 'filter_designer_service.py' and called in ('_get_module', '_try_import', '_can_import'):
                enqueue('filterlib.designer.' + target, relative, optional=called != '_get_module')
            elif called in ('import_module', '__import__'):
                if target.startswith('.'):
                    target = importlib.util.resolve_name(target, module if is_package else package)
                enqueue(target, relative)
print(json.dumps(sorted(files)))
`;

export function sourcePath(relative, sourceRoot = repositoryRoot) {
  const canonical = relative.startsWith('metaclaw_core/') || relative.startsWith('metaclaw_solvers/');
  return path.join(sourceRoot, 'python', canonical ? '' : 'simulation', relative);
}

/** Discover and validate the local import closure using standard-library AST. */
export function collectFilterDesignerPythonFiles({ sourceRoot = repositoryRoot } = {}) {
  const result = spawnSync(process.execPath, [path.join(repositoryRoot, 'scripts/run-python311.js'),
    '-I', '-B', '-', path.resolve(sourceRoot)], {
    input: discovery, encoding: 'utf8', windowsHide: true, timeout: 60_000, maxBuffer: 4 * 1024 * 1024,
  });
  if (result.error) throw new Error(`Filter Designer import discovery failed: ${result.error.message}`);
  if (result.status !== 0) throw new Error(`Filter Designer import discovery failed:\n${result.stderr || result.stdout}`);
  return JSON.parse(result.stdout);
}

/** Copy validated inputs only, refusing to mix Filter Designer and HFSS trees. */
export function prepareFilterDesignerPython(outDir, { sourceRoot = repositoryRoot, log = console.log } = {}) {
  if (!outDir) throw new Error('An output directory is required');
  const destination = path.resolve(outDir);
  const selected = collectFilterDesignerPythonFiles({ sourceRoot });
  if (fs.existsSync(destination) && (!fs.statSync(destination).isDirectory() || fs.readdirSync(destination).length)) {
    throw new Error('Output must be a new or empty directory; refusing to mix a source closure with existing files');
  }
  // Discovery completes before any output write, including missing-source and
  // forbidden-dependency checks across imports nested in functions.
  fs.mkdirSync(destination, { recursive: true });
  for (const relative of selected) {
    const target = path.join(destination, relative);
    fs.mkdirSync(path.dirname(target), { recursive: true });
    fs.copyFileSync(sourcePath(relative, sourceRoot), target, fs.constants.COPYFILE_EXCL);
    log(relative);
  }
  return selected;
}

if (process.argv[1] && path.resolve(process.argv[1]) === fileURLToPath(import.meta.url)) {
  try {
    if (process.argv.length !== 3) {
      throw new Error('Usage: node scripts/prepare-filter-designer-python.mjs <suite>/designer/filter-python/ (separate from HFSS designer/python/)');
    }
    prepareFilterDesignerPython(process.argv[2]);
  } catch (error) {
    console.error(error.message);
    process.exitCode = 1;
  }
}
