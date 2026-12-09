import test from 'node:test';
import assert from 'node:assert/strict';
import { cpSync, existsSync, mkdirSync, mkdtempSync, readFileSync, writeFileSync } from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { spawnSync } from 'node:child_process';
import {
  EXTERNAL_TOOL_CONFIGS, encodeExternalToolJson, materializeExternalToolConfigs,
} from '../materialize-external-tool-config.mjs';

const repositoryRoot = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '../..');
const scratch = path.join(repositoryRoot, 'tmp/yaml-migration/external-tool-config-tests');
const fixtures = {
  package: 'name: bootstrap-fixture\nversion: "1.0.0"\ntype: module\ndescription: "Unicode: Ω and # literal"\nscripts:\n  explain: "echo yes:no"\ndependencies:\n  "@fixture/tool": "^2.3.4"\n',
  'package-lock': 'name: bootstrap-fixture\nversion: "1.0.0"\nlockfileVersion: 3\nrequires: true\npackages:\n  "":\n    name: bootstrap-fixture\n    version: "1.0.0"\n    dependencies:\n      "@fixture/tool": "^2.3.4"\n',
  tsconfig: 'compilerOptions:\n  target: ES2022\n  strict: true\ninclude:\n  - "src/**/*.ts"\n',
};
function fixture() {
  mkdirSync(scratch, { recursive: true });
  const root = mkdtempSync(path.join(scratch, 'case-'));
  for (const contract of EXTERNAL_TOOL_CONFIGS) {
    const source = path.join(root, contract.source);
    mkdirSync(path.dirname(source), { recursive: true });
    writeFileSync(source, fixtures[contract.kind]);
  }
  return root;
}

test('materializes exactly six named tool documents and preserves their values', () => {
  const root = fixture();
  assert.equal(materializeExternalToolConfigs(root, { mode: 'write' }).changed, 6);
  assert.equal(EXTERNAL_TOOL_CONFIGS.length, 6);
  for (const contract of EXTERNAL_TOOL_CONFIGS) {
    const document = JSON.parse(readFileSync(path.join(root, contract.target), 'utf8'));
    assert.equal(readFileSync(path.join(root, contract.source), 'utf8'), fixtures[contract.kind]);
    if (contract.kind === 'package') {
      assert.equal(document.description, 'Unicode: Ω and # literal');
      assert.deepEqual(document.dependencies, { '@fixture/tool': '^2.3.4' });
    }
    if (contract.kind === 'package-lock') assert.equal(document.packages[''].version, '1.0.0');
    if (contract.kind === 'tsconfig') assert.deepEqual(document.include, ['src/**/*.ts']);
  }
  assert.equal(materializeExternalToolConfigs(root).changed, 0);
  assert.equal(materializeExternalToolConfigs(root, { mode: 'write' }).changed, 0);
});

test('check is read-only, rejects drift, and write repairs an invalid generated copy', () => {
  const root = fixture(), target = path.join(root, 'package.json');
  assert.throws(() => materializeExternalToolConfigs(root), /missing or stale/);
  assert.equal(existsSync(target), false);
  materializeExternalToolConfigs(root, { mode: 'write' });
  writeFileSync(target, 'not a JSON object');
  assert.throws(() => materializeExternalToolConfigs(root), /missing or stale/);
  assert.equal(readFileSync(target, 'utf8'), 'not a JSON object');
  assert.equal(materializeExternalToolConfigs(root, { mode: 'write' }).changed, 1);
});

test('all canonical inputs must validate before the first working copy changes', () => {
  const root = fixture();
  const final = EXTERNAL_TOOL_CONFIGS.at(-1);
  writeFileSync(path.join(root, final.source), 'compilerOptions:\n  strict: true\n  strict: false\n');
  assert.throws(() => materializeExternalToolConfigs(root, { mode: 'write' }), /duplicate/i);
  for (const contract of EXTERNAL_TOOL_CONFIGS) assert.equal(existsSync(path.join(root, contract.target)), false);
});

test('external import is explicit, protects existing YAML, and produces block YAML', () => {
  const root = fixture();
  materializeExternalToolConfigs(root, { mode: 'write' });
  const canonical = readFileSync(path.join(root, 'package.yaml'), 'utf8');
  writeFileSync(path.join(root, 'package.json'), '{"name":"bootstrap-fixture","version":"1.1.0","type":"module"}\n');
  assert.throws(() => materializeExternalToolConfigs(root, { mode: 'import-external' }), /Refusing to overwrite/);
  assert.equal(readFileSync(path.join(root, 'package.yaml'), 'utf8'), canonical);
  materializeExternalToolConfigs(root, { mode: 'import-external', overwrite: true });
  const imported = readFileSync(path.join(root, 'package.yaml'), 'utf8');
  assert.match(imported, /(?:^|\n)(?:name|"name"):/);
  assert.doesNotMatch(imported.trimStart(), /^\{/);
  assert.equal(materializeExternalToolConfigs(root).changed, 0);
  assert.equal(JSON.parse(readFileSync(path.join(root, 'package.json'), 'utf8')).version, '1.1.0');
});

test('external encoder rejects values that JSON would silently discard or change', () => {
  for (const value of [{ n: NaN }, { n: Infinity }, { n: -0 }, { n: 2 ** 53 }, { value: undefined }, new Date()]) {
    assert.throws(() => encodeExternalToolJson(value));
  }
  const circular = {}; circular.self = circular;
  assert.throws(() => encodeExternalToolJson(circular));
});

test('fresh checkout bootstrap needs Node only and works before package.json exists', () => {
  const root = fixture();
  mkdirSync(path.join(root, 'scripts'), { recursive: true });
  mkdirSync(path.join(root, 'src/utils'), { recursive: true });
  cpSync(path.join(repositoryRoot, 'scripts/materialize-external-tool-config.mjs'), path.join(root, 'scripts/materialize-external-tool-config.mjs'));
  cpSync(path.join(repositoryRoot, 'src/utils/yaml-codec.mjs'), path.join(root, 'src/utils/yaml-codec.mjs'));
  const run = spawnSync(process.execPath, ['scripts/materialize-external-tool-config.mjs', '--write'], {
    cwd: root, encoding: 'utf8', timeout: 15_000, windowsHide: true,
  });
  assert.equal(run.status, 0, run.stderr);
  assert.match(run.stdout, /6 external tool contracts checked; 6 tool copies written/);
  assert.equal(existsSync(path.join(root, 'node_modules')), false);
  const check = spawnSync(process.execPath, ['scripts/materialize-external-tool-config.mjs', '--check'], {
    cwd: root, encoding: 'utf8', timeout: 15_000, windowsHide: true,
  });
  assert.equal(check.status, 0, check.stderr);
});
