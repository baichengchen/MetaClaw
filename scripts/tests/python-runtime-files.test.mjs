import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';
import { test } from 'node:test';
import { PYTHON_RUNTIME_FILES } from '../python-runtime-files.js';
import { collectPythonRuntimeAssets } from '../embed-python.js';

// Static selection guards. The personalized HFSS designer ships only its
// explicit adapter and the existing aedt_edit parser closure; tests, README and
// native evidence stay outside the payload. HARP-033: Rust is the only HARP
// solver, so the archived Python solver is neither listed nor selected, and no
// retained antenna entrypoint reaches it through a module-level import.
const root = path.resolve(import.meta.dirname, '../..');
const pythonDir = path.join(root, 'python');
const retired = ['metaclaw_solvers/harp/', 'metaclaw_solvers/antenna_evaluation/'];
const isRetired = name => retired.some(prefix => name.startsWith(prefix));
const retainedAntennaEntrypoints = ['simulation/antenna_preview.py', 'simulation/antenna_local.py', 'simulation/antenna_reduced.py'];
const read = name => fs.readFileSync(path.join(pythonDir, name), 'utf8');
const selected = new Set(collectPythonRuntimeAssets({ root }).manifest.files.map(row => row.path));
const asFile = dotted => {
  const base = dotted.split('.').join('/');
  if (selected.has(base + '.py') || fs.existsSync(path.join(pythonDir, base + '.py'))) return base + '.py';
  return base + '/__init__.py';
};
const moduleLevelProjectImports = (file, source) => {
  const pkg = path.posix.dirname(file).split('/');
  const targets = [];
  for (const m of source.matchAll(/^from (\.+[\w.]*|metaclaw_\w+(?:\.\w+)*|simulation(?:\.\w+)*) import ([^\n(]+|\([^)]*\))/gm)) {
    const [, origin, names] = m;
    if (!origin.startsWith('.')) { targets.push(asFile(origin)); continue; }
    const dots = origin.match(/^\.+/)[0].length;
    const base = pkg.slice(0, pkg.length - (dots - 1)).join('/');
    const rest = origin.slice(dots);
    if (rest) { targets.push(asFile(base.split('/').join('.') + '.' + rest)); continue; }
    for (const name of names.replace(/[()]/g, '').split(',').map(s => s.trim().split(/\s+as\s+/)[0]).filter(Boolean)) {
      if (fs.existsSync(path.join(pythonDir, base, name + '.py'))) targets.push(base + '/' + name + '.py');
    }
  }
  for (const m of source.matchAll(/^import (metaclaw_\w+(?:\.\w+)*|simulation(?:\.\w+)*)/gm)) targets.push(asFile(m[1]));
  return targets;
};

test('the archived Python HARP solver is neither listed nor selected', () => {
  assert.deepEqual(PYTHON_RUNTIME_FILES.filter(isRetired), []);
  assert.deepEqual([...selected].filter(isRetired), []);
});

test('module-level project imports of retained antenna entrypoints are selected and never retired', () => {
  const queue = [...retainedAntennaEntrypoints];
  const seen = new Set();
  while (queue.length) {
    const file = queue.shift();
    if (seen.has(file)) continue;
    seen.add(file);
    assert(!isRetired(file), `module-level import ${file} reaches the archived Python HARP solver`);
    assert(selected.has(file), `module-level import ${file} is not selected for the installed runtime`);
    for (const target of moduleLevelProjectImports(file, read(file))) queue.push(target);
  }
  assert(seen.size > retainedAntennaEntrypoints.length);
});

test('personalized HFSS designer ships only its explicit adapter and parser closure', () => {
  const required = [
    'hfss_designer/__init__.py', 'hfss_designer/native.py', 'hfss_designer/inspect_upload.py',
    'hfss_designer/corpus.py', 'hfss_designer/corpus_extract.py',
    'metaclaw_core/__init__.py', 'metaclaw_core/aedt_edit/__init__.py',
    'metaclaw_core/aedt_edit/document.py',
  ];
  for (const name of required) {
    assert.equal(PYTHON_RUNTIME_FILES.filter(entry => entry === name).length, 1, name);
    assert(selected.has(name), `policy did not select ${name}`);
  }
  assert(!selected.has('hfss_designer/tests/test_native.py'));
  assert(!selected.has('hfss_designer/tests/test_corpus.py'));
  assert(!selected.has('hfss_designer/tests/test_corpus_extract.py'));
  assert(!selected.has('hfss_designer/README.md'));
  assert.match(read('hfss_designer/native.py'), /^\s+from metaclaw_core\.aedt_edit\.document import AedtDocument/m);
});
