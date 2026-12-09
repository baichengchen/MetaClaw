import test from 'node:test';
import assert from 'node:assert/strict';
import { cpSync, existsSync, mkdirSync, mkdtempSync, readFileSync, writeFileSync } from 'node:fs';
import path from 'node:path';
import { fileURLToPath, pathToFileURL } from 'node:url';
import { copySharedRuntimeAssets, SHARED_RUNTIME_ASSETS } from '../copy-shared-runtime-assets.mjs';
import { prepareYamlCodec } from '../../sites/metahz/prepare-yaml-codec.mjs';

const repositoryRoot = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '../..');
function fixture() {
  const scratch = path.join(repositoryRoot, 'tmp/yaml-migration/shared-asset-tests');
  mkdirSync(scratch, { recursive: true });
  const root = mkdtempSync(path.join(scratch, 'case-'));
  mkdirSync(path.join(root, 'src/utils'), { recursive: true });
  for (const name of SHARED_RUNTIME_ASSETS) {
    cpSync(path.join(repositoryRoot, 'src', name), path.join(root, 'src', name));
  }
  return root;
}

test('compiled-runtime assets provide the actual dependency-free YAML module', async () => {
  const root = fixture();
  assert.equal(copySharedRuntimeAssets(root).length, 8);
  const module = await import(pathToFileURL(path.join(root, 'dist/utils/yaml-codec.mjs')));
  assert.deepEqual(module.loads('name: compiled\nenabled: true\n'), { name: 'compiled', enabled: true });
  assert.equal(existsSync(path.join(root, 'dist/utils/yaml-codec.d.mts')), true);
  const files = await import(pathToFileURL(path.join(root, 'dist/utils/yaml-file.mjs')));
  const output = path.join(root, 'artifact.yaml');
  await files.writeYaml(output, { kind: 'compiled file adapter' });
  assert.deepEqual(await files.readYaml(output), { kind: 'compiled file adapter' });
});

test('standalone frontend receives the same codec and a local typed import', async () => {
  const root = fixture(), target = path.join(root, 'stage');
  mkdirSync(path.join(target, 'lib'), { recursive: true });
  writeFileSync(path.join(target, 'lib/yaml-codec.ts'), "export * from '../../../../src/utils/yaml-codec.mjs';\n");
  writeFileSync(path.join(target, 'lib/yaml-vite-plugin.ts'), "import { loads } from '../../../../src/utils/yaml-codec.mjs';\nimport { sourceLiteral } from '../../../../src/utils/source-literal.mjs';\n");
  prepareYamlCodec(root, target);
  assert.equal(readFileSync(path.join(target, 'lib/yaml-codec.ts'), 'utf8'), "export * from './shared/yaml-codec.mjs';\n");
  const module = await import(pathToFileURL(path.join(target, 'lib/shared/yaml-codec.mjs')));
  assert.deepEqual(module.loads('items:\n  - browser\n'), { items: ['browser'] });
  assert.equal(existsSync(path.join(target, 'lib/shared/yaml-codec.d.mts')), true);
  assert.equal(existsSync(path.join(target, 'lib/shared/source-literal.d.mts')), true);
  assert.match(readFileSync(path.join(target, 'lib/yaml-vite-plugin.ts'), 'utf8'), /from '\.\/shared\/source-literal\.mjs'/);
});

test('changed wrapper binding fails before copying a substitute module', () => {
  const root = fixture(), target = path.join(root, 'stage');
  mkdirSync(path.join(target, 'lib'), { recursive: true });
  writeFileSync(path.join(target, 'lib/yaml-codec.ts'), "export * from './different-codec.mjs';\n");
  assert.throws(() => prepareYamlCodec(root, target), /import changed/);
  assert.equal(existsSync(path.join(target, 'lib/shared')), false);
});
