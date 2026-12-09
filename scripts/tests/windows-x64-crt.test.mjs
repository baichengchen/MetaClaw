import assert from 'node:assert/strict';
import { mkdirSync, mkdtempSync, rmSync, writeFileSync } from 'node:fs';
import path from 'node:path';
import test from 'node:test';
import { fileURLToPath } from 'node:url';
import { inflateRawSync } from 'node:zlib';
import { build } from 'esbuild';
import { loadWindowsX64Crt, selectWindowsX64Crt, WINDOWS_X64_CRT_DEFINE_INPUT, windowsX64CrtDefines } from '../release-install-logic/windows-x64-crt.mjs';

const filenames = ['msvcp140.dll', 'vcruntime140.dll', 'vcruntime140_1.dll'];
const scratch = fileURLToPath(new URL('../../tmp', import.meta.url));

function fixture(t) {
  mkdirSync(scratch, { recursive: true });
  const root = mkdtempSync(path.join(scratch, 'windows-x64-crt-'));
  t.after(() => {
    assert.equal(path.dirname(root), scratch);
    rmSync(root, { recursive: true, force: true });
  });
  return root;
}

function library(tag, machine = 0x8664) {
  const bytes = Buffer.alloc(256);
  bytes.write('MZ');
  bytes.writeUInt32LE(64, 60);
  bytes.writeUInt32LE(0x4550, 64);
  bytes.writeUInt16LE(machine, 68);
  bytes.writeUInt16LE(0x2000, 86);
  bytes.writeUInt16LE(0x20b, 88);
  bytes.write(tag, 96);
  return bytes;
}

function redist(installation, version, files, arch = 'x64') {
  const folder = path.join(installation, 'VC', 'Redist', 'MSVC', version, arch, 'Microsoft.VC143.CRT');
  mkdirSync(folder, { recursive: true });
  for (const [name, bytes] of Object.entries(files)) writeFileSync(path.join(folder, name), bytes);
}

test('selects the latest complete x64 redist numerically and preserves each selected DLL', t => {
  const root = fixture(t);
  const selected = Object.fromEntries(filenames.map(name => [name, library(`selected ${name}`)]));
  const older = Object.fromEntries(filenames.map(name => [name, library(`older ${name}`)]));
  redist(root, '14.9.1', older);
  redist(root, '14.10.1', { ...selected, 'vcomp140.dll': library('excluded') });
  redist(root, '14.44.1', { 'msvcp140.dll': library('incomplete') });
  redist(root, '14.45.1', older, 'x86');
  const { payload, provenance } = loadWindowsX64Crt([path.join(root, 'absent'), root]);
  assert.deepEqual(payload.map(file => file.name), filenames);
  assert.equal(provenance.redist, 'VC/Redist/MSVC/14.10.1/x64/Microsoft.VC143.CRT');
  for (const { name, data } of payload) {
    const compressed = Buffer.from(data, 'base64');
    assert.deepEqual(inflateRawSync(compressed), selected[name]);
    assert.deepEqual(provenance.files.find(file => file.name === name), {
      name, bytes: selected[name].length, deflatedBytes: compressed.length,
    });
  }
});

test('requires every member to come from one vendor redist folder', t => {
  const root = fixture(t);
  redist(root, '14.44.1', { 'msvcp140.dll': library('one') });
  redist(root, '14.43.1', { 'vcruntime140.dll': library('two'), 'vcruntime140_1.dll': library('three') });
  assert.throws(() => loadWindowsX64Crt([root]), /complete x64 Microsoft\.VC143\.CRT/);
});

test('refuses a full folder with a wrong machine type or malformed DLL', t => {
  const root = fixture(t);
  const files = Object.fromEntries(filenames.map(name => [name, library(name)]));
  for (const bytes of [library('wrong architecture', 0x14c), Buffer.from('MZ'), Buffer.alloc(256)]) {
    redist(root, '14.44.1', { ...files, 'vcruntime140_1.dll': bytes });
    assert.throws(() => loadWindowsX64Crt([root]), /Expected an x64 PE32\+ CRT DLL: .*vcruntime140_1\.dll/);
  }
});

test('defines the real esbuild payload only for the installer entry', async () => {
  const payload = [{ name: 'msvcp140.dll', data: 'fixture-crt-payload' }];
  const options = {
    stdin: { contents: 'console.log(typeof METACLAW_WINDOWS_X64_CRT, METACLAW_WINDOWS_X64_CRT);' },
    bundle: true, minify: true, metafile: true, write: false,
  };
  const install = await build({ ...options, define: windowsX64CrtDefines('src/installer/online/install.ts', payload) });
  const app = await build({ ...options, define: windowsX64CrtDefines('app-entry.ts', payload) });
  assert.match(install.outputFiles[0].text, /fixture-crt-payload/);
  assert.doesNotMatch(app.outputFiles[0].text, /fixture-crt-payload/);
  assert.ok(Object.hasOwn(install.metafile.inputs, WINDOWS_X64_CRT_DEFINE_INPUT));
  assert.ok(!Object.hasOwn(app.metafile.inputs, WINDOWS_X64_CRT_DEFINE_INPUT));
});

test('system distribution produces an installer with an external prerequisite and no DLL payload', async () => {
  const prior = process.env.METACLAW_WINDOWS_CRT_SOURCE;
  delete process.env.METACLAW_WINDOWS_CRT_SOURCE;
  let distribution;
  try {
    distribution = selectWindowsX64Crt();
  } finally {
    if (prior !== undefined) process.env.METACLAW_WINDOWS_CRT_SOURCE = prior;
  }
  assert.deepEqual(distribution, selectWindowsX64Crt('system'));
  const { payload, provenance } = distribution;
  assert.equal(payload, undefined);
  assert.deepEqual(provenance.files, []);
  assert.equal(provenance.source, 'system-prerequisite');
  assert.throws(() => selectWindowsX64Crt('other'), /application-local or system/);
  const bundle = await build({
    stdin: { contents: 'export default METACLAW_WINDOWS_X64_CRT' },
    define: windowsX64CrtDefines('install.ts', payload), format: 'esm', write: false,
  });
  const code = bundle.outputFiles[0].text;
  const result = await import('data:text/javascript,' + encodeURIComponent(code));
  assert.equal(result.default, undefined);
});
