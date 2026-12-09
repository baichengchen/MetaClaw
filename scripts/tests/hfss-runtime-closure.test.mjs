import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';
import { test } from 'node:test';
import { PYTHON_RUNTIME_FILES } from '../python-runtime-files.js';
import { PYTHON_RUNTIME_POLICY } from '../python-runtime-policy.js';
import { collectAgentSkillRuntimeAssets, collectPythonRuntimeAssets, collectRepositoryContractRuntimeAssets, classifyExcluded } from '../embed-python.js';

const root = path.resolve(import.meta.dirname, '../..');
const prefix = 'metaclaw_solvers/hfss/';
const folder = path.join(root, 'python', prefix);
const packageModules = () => fs.readdirSync(folder).filter(name => name.endsWith('.py') && !name.startsWith('test_')).sort();

test('the installed antenna preview and construction closure carries every declared source and its trusted prompt', () => {
  const canonical = fs.readFileSync(path.join(root, 'rust/metaclaw-runtime/src/studio_service/antenna_assistant/file_generation/canonical.rs'), 'utf8');
  const declaration = canonical.match(/const SOURCES: &\[&str\] = &\[([\s\S]*?)\];/)[1];
  const required = [...declaration.matchAll(/"([^"]+)"/g)].map(row => row[1]);
  const skill = canonical.match(/const INSTALLED_SKILL: &str = "([^"]+)";/)[1];
  const python = collectPythonRuntimeAssets({ root }).manifest.files.map(row => 'python/' + row.path);
  const contracts = collectRepositoryContractRuntimeAssets({ root }).manifest.files.map(row => row.path);
  const skills = collectAgentSkillRuntimeAssets({ root }).manifest.files.map(row => row.path);
  const preparation = [
    'python/metaclaw_hfss/preparation/__init__.py',
    'python/metaclaw_hfss/preparation/native_proof.py',
    'python/metaclaw_hfss/preparation/native_records.py',
    'python/metaclaw_hfss/preparation/queue.py',
  ];
  const actual = [...python, ...contracts, ...skills];
  assert(!python.some(file => file.startsWith('python/metamaxwell/')));
  for (const file of [...required, ...preparation, skill]) {
    assert.equal(actual.filter(entry => entry === file).length, 1, file);
  }
  const hfssSkill = 'skills/hfss-desktop-pyaedt/';
  assert.deepEqual(contracts.filter(file => file.startsWith(hfssSkill)).sort(), [
    skill,
    hfssSkill + 'scripts/lib/HfssV242LicenseGate.psm1',
    hfssSkill + 'scripts/license_gate_v242.ps1',
  ].sort());
  assert.deepEqual(skills.filter(file => file.startsWith(hfssSkill)), []);
});

test('reviewed installer closure contains every canonical HFSS module exactly once', () => {
  const expected = packageModules().map(name => prefix + name);
  assert.deepEqual(PYTHON_RUNTIME_FILES.filter(name => name.startsWith(prefix)).sort(), expected);
  assert(PYTHON_RUNTIME_POLICY.rootDirectories.includes('metaclaw_solvers/hfss'));
  const selected = collectPythonRuntimeAssets({ root });
  assert.deepEqual(selected.manifest.files.map(row => row.path).filter(name => name.startsWith(prefix)), expected);
  assert(classifyExcluded(prefix + 'tests/test_protocol.py', PYTHON_RUNTIME_POLICY));
  assert(classifyExcluded(prefix + '__pycache__/protocol.pyc', PYTHON_RUNTIME_POLICY));
});

test('host snapshot and native support use the canonical declared closures', () => {
  const init = fs.readFileSync(path.join(folder, '__init__.py'), 'utf8');
  const worker = [...init.match(/WORKER_MODULES\s*=\s*\(([^)]+)\)/)[1].matchAll(/"([^"]+\.py)"/g)].map(m => m[1]);
  const extra = [...init.match(/HOST_MODULES\s*=\s*WORKER_MODULES\s*\+\s*\(([^)]+)\)/)[1].matchAll(/"([^"]+\.py)"/g)].map(m => m[1]);
  assert.deepEqual([...worker, ...extra].sort(), packageModules());
  const host = fs.readFileSync(path.join(root, 'python/metaclaw_hfss/runtime/design_host.py'), 'utf8');
  const declared = [...host.match(/_ASSETS\s*=\s*\(([\s\S]*?)\n\)/)[1].matchAll(/"python\/metaclaw_solvers\/hfss\/([^"]+)"/g)].map(m => m[1]).sort();
  assert.deepEqual(declared, packageModules());
  const capture = fs.readFileSync(path.join(root, 'python/metaclaw_hfss/runtime/design_campaign.py'), 'utf8');
  assert.match(capture, /from metaclaw_solvers\.hfss import WORKER_MODULES/);
  assert.match(capture, /"metaclaw_solvers\/hfss"\s*\/\s*name for name in WORKER_MODULES/);
  assert(!worker.includes('client.py') && !worker.includes('worker.py'));
});

test('new unreviewed HFSS runtime modules fail closed without changing repository source', () => {
  const tmpParent = path.join(root, 'tmp');
  fs.mkdirSync(tmpParent, { recursive: true });
  const temporary = fs.mkdtempSync(path.join(tmpParent, 'hfss-package-closure-'));
  const absolute = path.resolve(temporary);
  assert(absolute.startsWith(path.resolve(tmpParent) + path.sep));
  try {
    const base = path.join(temporary, prefix);
    fs.mkdirSync(base, { recursive: true });
    fs.writeFileSync(path.join(base, '__init__.py'), '# package test fixture\n');
    fs.writeFileSync(path.join(base, 'unreviewed.py'), 'value = 1\n');
    const policy = { ...PYTHON_RUNTIME_POLICY, files: [prefix + '__init__.py'],
      rootFiles: [], rootDirectories: ['metaclaw_solvers/hfss'] };
    assert.throws(() => collectPythonRuntimeAssets({ pythonDir: temporary, policy }), /not allowlisted.*unreviewed\.py/);
  } finally {
    // This is the freshly created and checked task-local directory only.
    fs.rmSync(absolute, { recursive: true, force: true });
  }
});
