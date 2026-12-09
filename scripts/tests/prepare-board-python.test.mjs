import assert from 'node:assert/strict';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { spawnSync } from 'node:child_process';
import { test } from 'node:test';
import { fileURLToPath } from 'node:url';
import {
  BOARD_PACKAGE,
  COMPANIONS,
  FORBIDDEN,
  MAX_FILE_BYTES,
  PINNED_LITERAL_LINES,
  REFUSED_LITERALS,
  THIRD_PARTY,
  boardPython,
  boardPythonCandidates,
  collectBoardPythonFiles,
  prepareBoardPython,
} from '../prepare-board-python.mjs';

const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '../..');
const script = path.join(root, 'scripts/prepare-board-python.mjs');

// The reviewed production closure: 42 board files and the material catalogue companion (3 files, SOL-004).
// models_store (WEB-039) is the service's retained 3D part-model store.
// A new production module, a removed one or a test file that reaches the closure changes this list on purpose.
const REVIEWED = [...['__init__', 'assistant_tools', 'blocks', 'board', 'board_json', 'brep', 'checks',
  'circuit_request', 'coplanar', 'edit', 'editing', 'geom', 'harp_cost', 'harp_input', 'harp_summary', 'hybrid_census', 'hybrid_plan', 'hybrid_solve', 'impedance',
  'materials', 'models', 'models_store', 'network', 'nport', 'objects', 'ortho', 'parts', 'paths', 'placement', 'ports', 'prewarm', 'region',
  'revisions', 's_parameters', 'sblock', 'service', 'settings', 'sexpr', 'solvers/__init__', 'solvers/harp',
  'solvers/mock', 'stackup', 'worker'].map(name => `${BOARD_PACKAGE}/${name}.py`),
  'metaclaw_core/__init__.py', 'metaclaw_core/materials/__init__.py', 'metaclaw_core/materials/catalogue.json'];

function fixture(run) {
  const temporary = fs.mkdtempSync(path.join(os.tmpdir(), 'metaclaw-board-closure-'));
  try { return run(temporary); }
  finally { fs.rmSync(temporary, { recursive: true, force: true }); }
}

function filesUnder(folder, prefix = '') {
  return fs.readdirSync(folder, { withFileTypes: true }).flatMap(entry => {
    const relative = prefix + entry.name;
    return entry.isDirectory() ? filesUnder(path.join(folder, entry.name), relative + '/') : [relative];
  }).sort();
}

const WORKER = 'import numpy as np\nimport scipy.special\nfrom shapely.geometry import box\nfrom . import helper\n';

/** A minimal package that passes every rule; `files` adds to it or replaces a member. */
function writePackage(sourceRoot, files = {}) {
  const members = { '__init__.py': '', 'worker.py': WORKER, 'helper.py': '', ...files };
  for (const [relative, content] of Object.entries(members)) {
    const filename = path.join(sourceRoot, BOARD_PACKAGE, relative);
    fs.mkdirSync(path.dirname(filename), { recursive: true });
    fs.writeFileSync(filename, content);
  }
}

/** Every refusal happens before the output folder exists. */
function refused(temporary, files, pattern, label = 'case') {
  const sourceRoot = path.join(temporary, `source-${label}`);
  const out = path.join(temporary, `bundle-${label}`);
  writePackage(sourceRoot, files);
  assert.throws(() => prepareBoardPython(out, { sourceRoot, log: () => {} }), pattern, label);
  assert(!fs.existsSync(out), `${label}: output was created`);
}

test('the reviewed closure is 46 files and is copied byte for byte, each file printed', () => fixture(temporary => {
  assert.equal(REVIEWED.length, 46);
  assert.deepEqual(collectBoardPythonFiles(), REVIEWED);
  const out = path.join(temporary, 'bundle');
  const logged = [];
  assert.deepEqual(prepareBoardPython(out, { log: name => logged.push(name) }), REVIEWED);
  assert.deepEqual(logged, REVIEWED);
  assert.deepEqual(filesUnder(out), REVIEWED);
  for (const name of REVIEWED) {
    const copied = fs.readFileSync(path.join(out, name));
    assert.deepEqual(copied, fs.readFileSync(path.join(root, 'python', name)));
    assert(!copied.includes(13), `${name} holds a carriage return`);
    assert(!/(?:^|\/)(?:tests|__pycache__)\//.test(name));
  }
}));

test('the kit leftovers exist only on their pinned lines of the real package', () => {
  const seen = new Map(PINNED_LITERAL_LINES.map(pin => [pin, 0]));
  let occurrences = 0;
  for (const name of REVIEWED) {
    for (const line of fs.readFileSync(path.join(root, 'python', name), 'utf8').split('\n')) {
      for (const literal of REFUSED_LITERALS) {
        if (!line.includes(literal)) continue;
        occurrences += 1;
        const pin = PINNED_LITERAL_LINES.find(item => item.file === name && item.literal === literal && item.line === line);
        assert(pin, `unpinned "${literal}" in ${name}: ${line}`);
        seen.set(pin, seen.get(pin) + 1);
      }
    }
  }
  assert.equal(occurrences, 3);
  assert.deepEqual([...seen.values()], [1, 1, 1]);
  assert.deepEqual(PINNED_LITERAL_LINES.map(pin => [pin.file, pin.literal]), [
    ['metaclaw_board/circuit_request.py', 'tmp/rust-target'],
    ['metaclaw_board/circuit_request.py', 'tmp/rust-target'],
    ['metaclaw_board/harp_input.py', 'board-kit'],
  ]);
});

test('the dependency policy is the reviewed one', () => {
  assert.deepEqual([...THIRD_PARTY], ['numpy', 'scipy', 'shapely']);
  assert.deepEqual([...FORBIDDEN], ['torch', 'cupy', 'pyaedt', 'ansys', 'skrf', 'matplotlib', 'yaml',
    'metaclaw_core', 'metaclaw_solvers', 'simulation']);
  assert.deepEqual([...REFUSED_LITERALS], ['tmp/rust-target', 'board-kit']);
  assert.deepEqual(COMPANIONS, { 'metaclaw_core.materials': ['metaclaw_core/__init__.py',
    'metaclaw_core/materials/__init__.py', 'metaclaw_core/materials/catalogue.json'] });
  assert.equal(MAX_FILE_BYTES, 2 * 1024 * 1024);
});

test('output must be absent or empty and outside the source package', () => fixture(temporary => {
  const out = path.join(temporary, 'bundle');
  fs.mkdirSync(out);
  fs.writeFileSync(path.join(out, 'retained.txt'), 'retained');
  assert.throws(() => prepareBoardPython(out, { log: () => {} }), /new or empty directory/);
  assert.deepEqual(filesUnder(out), ['retained.txt']);
  assert.equal(fs.readFileSync(path.join(out, 'retained.txt'), 'utf8'), 'retained');
  const file = path.join(temporary, 'a-file');
  fs.writeFileSync(file, '');
  assert.throws(() => prepareBoardPython(file, { log: () => {} }), /new or empty directory/);
  assert.throws(() => prepareBoardPython('', { log: () => {} }), /output directory is required/);

  const sourceRoot = path.join(temporary, 'source');
  writePackage(sourceRoot);
  for (const inside of ['', 'bundle', 'tests/bundle']) {
    assert.throws(() => prepareBoardPython(path.join(sourceRoot, BOARD_PACKAGE, inside), { sourceRoot, log: () => {} }),
      /outside the source package/);
  }
  assert.deepEqual(filesUnder(path.join(sourceRoot, BOARD_PACKAGE)), ['__init__.py', 'helper.py', 'worker.py']);

  const empty = path.join(temporary, 'empty');
  fs.mkdirSync(empty);
  assert.deepEqual(prepareBoardPython(empty, { sourceRoot, log: () => {} }),
    ['__init__', 'helper', 'worker'].map(name => `${BOARD_PACKAGE}/${name}.py`));
  assert.throws(() => prepareBoardPython(empty, { sourceRoot, log: () => {} }), /new or empty directory/);
}));

test('CLI validates arguments, prints the file list and the count', () => fixture(temporary => {
  const run = (argv, options = {}) => spawnSync(process.execPath, [script, ...argv],
    { encoding: 'utf8', windowsHide: true, ...options });
  for (const argv of [[], ['--output'], ['--source', 'python'], ['--output', 'a', '--output', 'b'],
    ['--elsewhere', 'x', '--output', path.join(temporary, 'never')], [path.join(temporary, 'never')],
    ['constructor', 'x', '--output', path.join(temporary, 'never')]]) {
    const invalid = run(argv);
    assert.equal(invalid.status, 1, argv.join(' '));
    assert.match(invalid.stderr, /^Usage: /);
    assert.equal(invalid.stdout, '');
  }
  assert(!fs.existsSync(path.join(temporary, 'never')));
  // The release command: a source folder relative to the checkout it runs in.
  const result = run(['--source', 'python', '--output', path.join(temporary, 'bundle')], { cwd: root });
  assert.equal(result.status, 0, result.stderr);
  assert.deepEqual(result.stdout.trim().split(/\r?\n/), [...REVIEWED, '46 files']);
  assert.deepEqual(filesUnder(path.join(temporary, 'bundle')), REVIEWED);
  const byDefault = run(['--output', path.join(temporary, 'default-source')], { cwd: temporary });
  assert.equal(byDefault.status, 0, byDefault.stderr);
  assert.deepEqual(byDefault.stdout.trim().split(/\r?\n/), [...REVIEWED, '46 files']);
  const refusal = run(['--source', path.join(temporary, 'absent'), '--output', path.join(temporary, 'refused')]);
  assert.equal(refusal.status, 1);
  assert.match(refusal.stderr, /Required board source is missing/);
  assert(!fs.existsSync(path.join(temporary, 'refused')));
}));

test('tests/, __pycache__ and non-Python files are left out at every depth; source is never executed', () => fixture(temporary => {
  const sourceRoot = path.join(temporary, 'source');
  const marker = path.join(temporary, 'executed.txt');
  writePackage(sourceRoot, {
    '__init__.py': 'VERSION = 1\n',
    'helper.py': `open(${JSON.stringify(marker)}, 'w').close()\nraise RuntimeError('Source must not execute')\n`,
    'worker.py': WORKER + 'from . import VERSION\nfrom .sub import inner, LIMIT\nfrom .sub.inner import value\n',
    'README.md': 'not source\n',
    'data.json': '{}\n',
    'tests/__init__.py': '',
    'tests/test_worker.py': 'import pytest\nimport torch\n',
    'tests/conftest.py': 'import yaml\n',
    '__pycache__/helper.cpython-311.pyc': 'bytecode',
    '__pycache__/stale.py': 'import torch\n',
    'sub/__init__.py': 'LIMIT: int = 2\n',
    'sub/inner.py': 'def late():\n    from .. import helper\n    from ..helper import anything\n    import json\n',
    'sub/tests/test_inner.py': 'import torch\n',
    'sub/__pycache__/inner.cpython-311.pyc': 'bytecode',
    'sub/notes.txt': 'not source\n',
  });
  const expected = ['__init__', 'helper', 'sub/__init__', 'sub/inner', 'worker'].map(name => `${BOARD_PACKAGE}/${name}.py`);
  assert.deepEqual(collectBoardPythonFiles({ sourceRoot }), expected);
  const out = path.join(temporary, 'bundle');
  assert.deepEqual(prepareBoardPython(out, { sourceRoot, log: () => {} }), expected);
  assert.deepEqual(filesUnder(out), expected);
  assert(!fs.existsSync(marker));
}));

test('a missing package, entry point, initializer or relative target fails before any output', () => fixture(temporary => {
  const absent = path.join(temporary, 'absent');
  assert.throws(() => prepareBoardPython(path.join(temporary, 'bundle-absent'), { sourceRoot: absent, log: () => {} }),
    /Required board source is missing: metaclaw_board\//);
  assert(!fs.existsSync(path.join(temporary, 'bundle-absent')));
  const notFolder = path.join(temporary, 'not-folder');
  fs.mkdirSync(notFolder);
  fs.writeFileSync(path.join(notFolder, BOARD_PACKAGE), '');
  assert.throws(() => collectBoardPythonFiles({ sourceRoot: notFolder }), /is not a directory/);

  const sourceRoot = path.join(temporary, 'no-worker');
  writePackage(sourceRoot);
  fs.rmSync(path.join(sourceRoot, BOARD_PACKAGE, 'worker.py'));
  assert.throws(() => collectBoardPythonFiles({ sourceRoot }), /Required board source is missing: metaclaw_board\/worker\.py/);
  fs.rmSync(path.join(sourceRoot, BOARD_PACKAGE, '__init__.py'));
  assert.throws(() => collectBoardPythonFiles({ sourceRoot }), /Required board source is missing: metaclaw_board\/__init__\.py/);

  refused(temporary, { 'sub/inner.py': '' }, /Required board source is missing: metaclaw_board\/sub\/__init__\.py/, 'namespace');
  refused(temporary, { 'helper.py': 'from . import absent\n' }, /source is missing: metaclaw_board\.absent \(imported by metaclaw_board\/helper\.py:1\)/, 'member');
  refused(temporary, { 'helper.py': 'def late():\n    from .absent import value\n' }, /source is missing: metaclaw_board\.absent \(imported by metaclaw_board\/helper\.py:2\)/, 'module');
  refused(temporary, { 'helper.py': 'from .sub import absent\n', 'sub/__init__.py': '' }, /source is missing: metaclaw_board\.sub\.absent/, 'package-member');
  refused(temporary, { 'helper.py': 'from .tests import fixtures\n', 'tests/__init__.py': '', 'tests/fixtures.py': '' },
    /source is missing: metaclaw_board\.tests/, 'tests-import');
  refused(temporary, { 'helper.py': 'from .. import sibling\n' }, /Relative import escapes metaclaw_board/, 'escape');
  refused(temporary, { 'sub/__init__.py': '', 'sub/inner.py': 'from ... import sibling\n' }, /Relative import escapes metaclaw_board/, 'deep-escape');
  refused(temporary, { 'helper.py': 'def broken(:\n' }, /Cannot parse metaclaw_board\/helper\.py/, 'syntax');
  refused(temporary, { 'sub.py': '', 'sub/__init__.py': '' },
    /Ambiguous module metaclaw_board\.sub: metaclaw_board\/sub\.py and metaclaw_board\/sub\/__init__\.py/, 'ambiguous');
  // A required file that exists but is refused is reported by its refusal, not as missing.
  const sourceRoot2 = path.join(temporary, 'refused-worker');
  writePackage(sourceRoot2, { 'worker.py': WORKER.replaceAll('\n', '\r\n') });
  assert.throws(() => collectBoardPythonFiles({ sourceRoot: sourceRoot2 }),
    error => error.message === 'Board Python closure refused:\nCarriage return refused: metaclaw_board/worker.py');
}));

test('project imports must be relative', () => fixture(temporary => {
  for (const [label, statement] of Object.entries({
    plain: 'import metaclaw_board',
    dotted: 'import metaclaw_board.helper',
    from: 'from metaclaw_board import helper',
    member: 'from metaclaw_board.helper import value',
    dynamic: "import importlib\nimportlib.import_module('metaclaw_board.helper')",
  })) {
    refused(temporary, { 'extra.py': `def late():\n    ${statement.replace('\n', '\n    ')}\n` },
      /Project import must be relative: metaclaw_board/, label);
  }
}));

test('forbidden dependencies are refused anywhere in copied code', () => fixture(temporary => {
  for (const name of FORBIDDEN) {
    refused(temporary, { 'extra.py': `def uncalled():\n    import ${name}\n` },
      new RegExp(`Forbidden dependency ${name} imported by metaclaw_board/extra\\.py:2`), `import-${name}`);
  }
  for (const [label, statement] of Object.entries({
    'from-torch': 'from torch import nn',
    'ansys-core': 'import ansys.aedt.core',
    'from-ansys': 'from ansys.aedt.core import Hfss',
    pyplot: 'import matplotlib.pyplot as plt',
    'core-member': 'from metaclaw_core.owned_process import run',
    'solver-member': 'from metaclaw_solvers import harp',
    'simulation-member': 'from simulation.filterlib import spec',
    'typed-branch': 'from typing import TYPE_CHECKING\nif TYPE_CHECKING:\n    import skrf',
    guarded: 'try:\n    import yaml\nexcept ImportError:\n    yaml = None',
    'dynamic-module': "import importlib\ncupy = importlib.import_module('cupy')",
    'dynamic-builtin': "torch = __import__('torch')",
  })) {
    refused(temporary, { 'extra.py': statement + '\n' }, /Forbidden dependency /, label);
  }
}));

test('third-party imports are exactly numpy, scipy and shapely', () => fixture(temporary => {
  for (const name of ['requests', 'pandas', 'pytest', 'numba', 'kicad', 'helper', 'settings']) {
    refused(temporary, { 'extra.py': `import ${name}\n` },
      new RegExp(`Unapproved interpreter dependency ${name} imported by metaclaw_board/extra\\.py:1`), name);
  }
  refused(temporary, { 'extra.py': "from importlib import import_module\nimport_module('networkx.algorithms')\n" },
    /Unapproved interpreter dependency networkx\.algorithms/, 'dynamic');
  refused(temporary, { 'extra.py': 'import importlib\ndef load(name):\n    return importlib.import_module(name)\n' },
    /Dynamic import cannot be scanned: metaclaw_board\/extra\.py:3/, 'computed');
  refused(temporary, { 'extra.py': 'def load(name):\n    return __import__(name)\n' },
    /Dynamic import cannot be scanned/, 'computed-builtin');
  refused(temporary, { 'worker.py': 'import numpy\nimport scipy\nfrom . import helper\n' },
    /Third-party imports must be exactly numpy, scipy, shapely; not imported: shapely/, 'no-shapely');
  refused(temporary, { 'worker.py': 'import json, os, sys\nfrom . import helper\n' },
    /not imported: numpy, scipy, shapely/, 'standard-library-only');
}));

test('a symbolic link, an oversized file, a carriage return, a test file and unreadable text are refused', () => fixture(temporary => {
  refused(temporary, { 'helper.py': 'value = 1\r\n' }, /Carriage return refused: metaclaw_board\/helper\.py/, 'crlf');
  refused(temporary, { 'sub/__init__.py': '', 'sub/inner.py': 'value = 1\rother = 2\n' }, /Carriage return refused: metaclaw_board\/sub\/inner\.py/, 'cr');
  for (const name of ['test_helper.py', 'helper_test.py', 'conftest.py', 'sub/test_inner.py']) {
    refused(temporary, { 'sub/__init__.py': '', [name]: '' }, new RegExp(`Test file refused outside tests/: metaclaw_board/${name}`), name.replace('/', '-'));
  }
  refused(temporary, { 'helper.py': Buffer.from([0x76, 0x20, 0x3d, 0x20, 0x22, 0xff, 0xfe, 0x22, 0x0a]) }, /Not UTF-8 text: metaclaw_board\/helper\.py/, 'encoding');
  refused(temporary, { 'my-module.py': '' }, /Unsupported module path: metaclaw_board\/my-module\.py/, 'name');
  refused(temporary, { '.hidden/inner.py': '' }, /Unsupported module path: metaclaw_board\/\.hidden\/inner\.py/, 'hidden');

  const comment = '# ' + 'x'.repeat(61) + '\n';
  const atLimit = comment.repeat(MAX_FILE_BYTES / comment.length);
  assert.equal(Buffer.byteLength(atLimit), MAX_FILE_BYTES);
  refused(temporary, { 'helper.py': atLimit + '\n' }, /File over 2 MiB refused: metaclaw_board\/helper\.py \(2097153 bytes\)/, 'oversized');
  const sourceRoot = path.join(temporary, 'source-at-limit');
  writePackage(sourceRoot, { 'helper.py': atLimit });
  assert.equal(collectBoardPythonFiles({ sourceRoot }).length, 3);

  // A junction needs no privilege on Windows; lstat reports it as a symbolic link.
  const linkedRoot = path.join(temporary, 'source-link');
  const elsewhere = path.join(temporary, 'elsewhere');
  writePackage(linkedRoot);
  fs.mkdirSync(elsewhere);
  fs.writeFileSync(path.join(elsewhere, '__init__.py'), '');
  fs.writeFileSync(path.join(elsewhere, 'outside.py'), '');
  fs.symlinkSync(elsewhere, path.join(linkedRoot, BOARD_PACKAGE, 'linked'), process.platform === 'win32' ? 'junction' : 'dir');
  const out = path.join(temporary, 'bundle-link');
  assert.throws(() => prepareBoardPython(out, { sourceRoot: linkedRoot, log: () => {} }), /Symbolic link refused: metaclaw_board\/linked/);
  assert(!fs.existsSync(out));
  const linkedPackage = path.join(temporary, 'source-linked-package');
  fs.mkdirSync(linkedPackage);
  fs.symlinkSync(path.join(linkedRoot, BOARD_PACKAGE), path.join(linkedPackage, BOARD_PACKAGE), process.platform === 'win32' ? 'junction' : 'dir');
  assert.throws(() => prepareBoardPython(out, { sourceRoot: linkedPackage, log: () => {} }), /Symbolic link refused: metaclaw_board/);
  assert(!fs.existsSync(out));
  const fileLinkRoot = path.join(temporary, 'source-file-link');
  writePackage(fileLinkRoot);
  let fileLink = true;
  try { fs.symlinkSync(path.join(elsewhere, 'outside.py'), path.join(fileLinkRoot, BOARD_PACKAGE, 'outside.py'), 'file'); }
  catch (error) {
    // Windows without Developer Mode refuses file links; the junction cases above cover the rule.
    assert.equal(error.code, 'EPERM');
    fileLink = false;
  }
  if (fileLink) {
    assert.throws(() => prepareBoardPython(out, { sourceRoot: fileLinkRoot, log: () => {} }), /Symbolic link refused: metaclaw_board\/outside\.py/);
    assert(!fs.existsSync(out));
  }
}));

test('kit leftovers are admitted only on their pinned lines, once', () => fixture(temporary => {
  const [candidates, notFound, project] = PINNED_LITERAL_LINES.map(pin => pin.line);
  const circuit = `def find_circuit_worker(root):\n${candidates}\n    if not candidates:\n        pass\n${notFound}\n`;
  const harp = `def request():\n    return {"input": {\n${project}\n    }}\n`;
  const sourceRoot = path.join(temporary, 'source-pinned');
  writePackage(sourceRoot, { 'circuit_request.py': circuit, 'harp_input.py': harp });
  assert.equal(collectBoardPythonFiles({ sourceRoot }).length, 5);

  refused(temporary, { 'helper.py': '# built in tmp/rust-target\n' }, /Refused literal "tmp\/rust-target" at metaclaw_board\/helper\.py:1/, 'comment');
  refused(temporary, { 'helper.py': 'value = 1\nNAME = "board-kit"\n' }, /Refused literal "board-kit" at metaclaw_board\/helper\.py:2/, 'string');
  refused(temporary, { 'helper.py': `def find_circuit_worker(root):\n${candidates}\n` }, /Refused literal "tmp\/rust-target" at metaclaw_board\/helper\.py:2/, 'other-file');
  refused(temporary, { 'circuit_request.py': harp }, /Refused literal "board-kit" at metaclaw_board\/circuit_request\.py:3/, 'swapped');
  refused(temporary, { 'circuit_request.py': circuit, 'harp_input.py': harp.replace('"project_revision": 0,', '"project_revision": 1,') },
    /Refused literal "board-kit" at metaclaw_board\/harp_input\.py:3/, 'edited');
  refused(temporary, { 'circuit_request.py': circuit.replace(candidates, candidates.trimStart().padStart(candidates.length + 4)) },
    /Refused literal "tmp\/rust-target" at metaclaw_board\/circuit_request\.py:2/, 'indented');
  refused(temporary, { 'harp_input.py': `def request():\n    return [{\n${project}\n    }, {\n${project}\n    }]\n` },
    /Pinned line for "board-kit" occurs more than once at metaclaw_board\/harp_input\.py:5/, 'twice');
  refused(temporary, { 'circuit_request.py': circuit + 'ROOT = "tmp/rust-target"\n' }, /Refused literal "tmp\/rust-target" at metaclaw_board\/circuit_request\.py:6/, 'third');
}));

test('a tree that holds only the builder finds CPython 3.11 itself, or says which setting names it', () => fixture(temporary => {
  assert.deepEqual(boardPythonCandidates({ METACLAW_BUILD_PYTHON: 'first', METACLAW_PYTHON: 'second' }).slice(0, 2),
    [['first'], ['second']]);
  const home = process.platform === 'win32' ? { USERPROFILE: temporary } : { HOME: temporary };
  const named = boardPythonCandidates(home);
  assert.deepEqual(named[0], [path.join(temporary, 'anaconda3', 'envs', 'metaclawsim',
    process.platform === 'win32' ? 'python.exe' : 'bin/python')]);
  assert.deepEqual(named.slice(-2), [['python3.11'], ['python']]);

  // The frozen release tree receives this script without scripts/run-python311.js.
  const lone = path.join(temporary, 'tree/scripts/prepare-board-python.mjs');
  fs.mkdirSync(path.dirname(lone), { recursive: true });
  fs.copyFileSync(script, lone);
  const empty = path.join(temporary, 'empty');
  fs.mkdirSync(empty);
  // Windows process creation restores an unset USERPROFILE from the parent, so the home folder is named too.
  const bare = { PATH: empty, USERPROFILE: empty, HOME: empty,
    ...(process.env.SystemRoot ? { SystemRoot: process.env.SystemRoot } : {}) };
  const run = (name, env) => spawnSync(process.execPath, [lone, '--source', path.join(root, 'python'),
    '--output', path.join(temporary, name)], { encoding: 'utf8', windowsHide: true, cwd: empty, env });
  const closure = [...REVIEWED, '46 files'];

  const discovered = run('discovered', process.env);
  assert.equal(discovered.status, 0, discovered.stderr);
  assert.deepEqual(discovered.stdout.trim().split(/\r?\n/), closure);

  const none = run('none', bare);
  assert.equal(none.status, 1, none.stdout);
  assert.match(none.stderr, /needs CPython 3\.11: set METACLAW_BUILD_PYTHON or METACLAW_PYTHON/);
  assert(!fs.existsSync(path.join(temporary, 'none')));

  const { command, prefix } = boardPython();
  const executable = spawnSync(command, [...prefix, '-I', '-c', 'import sys; print(sys.executable)'],
    { encoding: 'utf8', windowsHide: true }).stdout.trim();
  assert(path.isAbsolute(executable), executable);
  const build = run('build-setting', { ...bare, METACLAW_BUILD_PYTHON: executable });
  assert.equal(build.status, 0, build.stderr);
  assert.deepEqual(build.stdout.trim().split(/\r?\n/), closure);
  const second = run('second-setting', { ...bare, METACLAW_BUILD_PYTHON: path.join(empty, 'absent-python'), METACLAW_PYTHON: executable });
  assert.equal(second.status, 0, second.stderr);
  assert.deepEqual(filesUnder(path.join(temporary, 'second-setting')), REVIEWED);
}));

test('the prepared closure starts in isolated mode, greets and answers capabilities', () => fixture(temporary => {
  const out = path.join(temporary, 'bundle');
  prepareBoardPython(out, { log: () => {} });
  const input = JSON.stringify({ id: 1, method: 'GET', path: '/api/board/capabilities', query: '',
    owner: 'closure-test', content_type: 'application/json', body_b64: '' }) + '\n';
  const { command, prefix } = boardPython();
  const result = spawnSync(command, [...prefix, '-I', '-B', '-c',
    "import runpy,sys;sys.path.insert(0,sys.argv.pop(1));runpy.run_module('metaclaw_board.worker',run_name='__main__')",
    out, '--root', path.join(temporary, 'data')], { input, encoding: 'utf8', windowsHide: true, timeout: 120_000 });
  assert.equal(result.status, 0, result.stderr || result.error?.message);
  const lines = result.stdout.trim().split(/\r?\n/).map(line => JSON.parse(line));
  assert.equal(lines.length, 2);
  assert.equal(lines[0].schema, 'metaclaw.board-worker/1');
  assert.equal(lines[0].ready, true);
  assert.deepEqual([lines[1].id, lines[1].status], [1, 200]);
  const capabilities = JSON.parse(Buffer.from(lines[1].body_b64, 'base64').toString('utf8'));
  assert.deepEqual(capabilities.dependencies, { numpy: true, shapely: true, scipy: true });
  // The material catalogue companion imports in isolated mode from the closure alone (SOL-004).
  assert.equal(capabilities.brep.material_catalogue, true);
  // Isolated mode and -B: the interpreter leaves no bytecode in the closure.
  assert.deepEqual(filesUnder(out), REVIEWED);
}));

/** Companion files under a fixture source root; `files` maps relative paths to text (null leaves one out). */
function writeCompanion(sourceRoot, files = {}) {
  const members = { 'metaclaw_core/__init__.py': '', 'metaclaw_core/materials/__init__.py': 'import json\n',
    'metaclaw_core/materials/catalogue.json': '{}\n', ...files };
  for (const [relative, content] of Object.entries(members)) {
    if (content === null) continue;
    const filename = path.join(sourceRoot, ...relative.split('/'));
    fs.mkdirSync(path.dirname(filename), { recursive: true });
    fs.writeFileSync(filename, content);
  }
}

test('a companion is copied only when the board imports it, and only the standard library may follow it', () => fixture(temporary => {
  const importing = { 'extra.py': 'try:\n    import metaclaw_core.materials as catalogue\nexcept ImportError:\n    catalogue = None\n' };
  const plain = path.join(temporary, 'plain');
  writePackage(plain);
  writeCompanion(plain);
  assert.deepEqual(collectBoardPythonFiles({ sourceRoot: plain }).filter(name => name.startsWith('metaclaw_core/')), []);
  const used = path.join(temporary, 'used');
  writePackage(used, importing);
  writeCompanion(used);
  const out = path.join(temporary, 'bundle-used');
  prepareBoardPython(out, { sourceRoot: used, log: () => {} });
  assert.deepEqual(filesUnder(out).filter(name => name.startsWith('metaclaw_core/')), COMPANIONS['metaclaw_core.materials']);
  for (const [label, files, pattern] of [
    ['missing-json', { 'metaclaw_core/materials/catalogue.json': null }, /Required companion source is missing: metaclaw_core\/materials\/catalogue\.json/],
    ['missing-init', { 'metaclaw_core/__init__.py': null }, /Required companion source is missing: metaclaw_core\/__init__\.py/],
    ['third-party', { 'metaclaw_core/materials/__init__.py': 'import numpy\n' }, /standard library only: numpy/],
    ['relative', { 'metaclaw_core/materials/__init__.py': 'from .. import aedt_edit\n' }, /standard library only: relative import/],
    ['carriage-return', { 'metaclaw_core/materials/catalogue.json': '{}\r\n' }, /Carriage return refused: metaclaw_core\/materials\/catalogue\.json/],
  ]) {
    const sourceRoot = path.join(temporary, `source-${label}`);
    writePackage(sourceRoot, importing);
    writeCompanion(sourceRoot, files);
    assert.throws(() => prepareBoardPython(path.join(temporary, `out-${label}`), { sourceRoot, log: () => {} }), pattern, label);
    assert(!fs.existsSync(path.join(temporary, `out-${label}`)), label);
  }
  // Other metaclaw_core modules, and the package itself, stay forbidden.
  for (const [label, statement] of Object.entries({ package: 'from metaclaw_core import materials',
    geometry: 'import metaclaw_core.geometry.model' })) {
    refused(temporary, { 'extra.py': statement + '\n' }, /Forbidden dependency metaclaw_core/, `core-${label}`);
  }
}));
