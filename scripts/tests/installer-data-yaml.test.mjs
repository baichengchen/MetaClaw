import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync, mkdirSync, mkdtempSync, writeFileSync } from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { loads } from '../../src/utils/yaml-codec.mjs';
import { installerDataSource } from '../generate-installer-data.mjs';

const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '../..');
test('canonical installer YAML preserves all original pins and reference data', () => {
  for (const [source, original] of [
    ['src/installer/online/runtime-pins.yaml', 'runtime-pins.json'],
    ['src/installer/online/torch-builds.yaml', 'torch-builds.json'],
    ['papers/references.yaml', 'papers-references.json'],
  ]) {
    assert.deepEqual(loads(readFileSync(path.join(root, source))), loads(readFileSync(path.join(root, 'research/retained-formats/installer-metadata-v1', original))));
  }
  assert.equal(installerDataSource(root), readFileSync(path.join(root, 'src/installer/online/installer-data.ts'), 'utf8'));
});

test('source projection rejects malformed owned YAML before emitting TypeScript', () => {
  const parent = path.join(root, 'tmp/yaml-migration/installer-generator-tests');
  mkdirSync(parent, { recursive: true });
  const fixture = mkdtempSync(path.join(parent, 'case-'));
  const directory = path.join(fixture, 'src/installer/online'); mkdirSync(directory, { recursive: true });
  writeFileSync(path.join(directory, 'runtime-pins.yaml'), 'version: one\nversion: two\n');
  writeFileSync(path.join(directory, 'torch-builds.yaml'), 'builds: {}\n');
  assert.throws(() => installerDataSource(fixture), /Duplicate/);
});
