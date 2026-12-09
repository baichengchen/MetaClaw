import fs from 'node:fs';
import path from 'node:path';
import { afterEach, expect, it } from 'vitest';
import { dumps } from '../utils/yaml-codec.mjs';
import { readInstalledVersion } from '../installer/setup.js';
import { promoteInstallation } from '../installer/online/promote.js';
import { reusablePython, PRIVATE_PYTHON_PATH, copyPrivatePython } from '../installer/online/reuse.js';

const roots: string[] = [];
function scratch() {
  const parent = path.resolve('tmp/installer-yaml-tests'); fs.mkdirSync(parent, { recursive: true });
  const result = fs.mkdtempSync(path.join(parent, 'case-')); roots.push(result); return result;
}
afterEach(() => { for (const root of roots.splice(0)) fs.rmSync(root, { recursive: true, force: true }); });

it('prefers YAML and rejects malformed YAML without consulting a valid legacy version', () => {
  const root = scratch();
  fs.writeFileSync(path.join(root, 'version.json'), '{"version":"old"}');
  fs.writeFileSync(path.join(root, 'version.yaml'), dumps({ version: 'new' }));
  expect(readInstalledVersion(root)).toBe('new');
  fs.writeFileSync(path.join(root, 'version.yaml'), 'version: one\nversion: two\n');
  expect(readInstalledVersion(root)).toBeNull();
  expect(fs.readFileSync(path.join(root, 'version.json'), 'utf8')).toBe('{"version":"old"}');
});

it('promotes YAML metadata while preserving historical files and opaque user data', () => {
  const parent = scratch(); const stage = path.join(parent, '.metaclaw-online-fixture'); const destination = path.join(parent, 'installed');
  fs.mkdirSync(stage); fs.mkdirSync(destination);
  fs.writeFileSync(path.join(stage, 'version.yaml'), dumps({ schema: 'metaclaw.installation.v2', version: 'new' }));
  fs.writeFileSync(path.join(destination, 'version.json'), '{"schema":"metaclaw.installation.v2","version":"old"}');
  fs.writeFileSync(path.join(destination, 'metaclaw.exe'), 'fixture-only');
  fs.mkdirSync(path.join(destination, '.metaclaw'));
  fs.writeFileSync(path.join(destination, '.metaclaw/runtime-setup.yaml'), 'opaque fixture');
  const backup = promoteInstallation(stage, destination)!;
  expect(readInstalledVersion(destination)).toBe('new');
  expect(fs.existsSync(path.join(destination, 'version.json'))).toBe(false);
  expect(readInstalledVersion(backup)).toBe('old');
  expect(fs.readFileSync(path.join(destination, '.metaclaw/runtime-setup.yaml'), 'utf8')).toBe('opaque fixture');
});

it('refuses invalid prepared YAML before moving either directory', () => {
  const parent = scratch(); const stage = path.join(parent, '.metaclaw-online-fixture'); const destination = path.join(parent, 'installed');
  fs.mkdirSync(stage); fs.mkdirSync(destination);
  fs.writeFileSync(path.join(stage, 'version.yaml'), 'schema: one\nschema: two\n');
  fs.writeFileSync(path.join(stage, 'version.json'), '{"schema":"metaclaw.installation.v2"}');
  expect(() => promoteInstallation(stage, destination)).toThrow();
  expect(fs.existsSync(stage)).toBe(true); expect(fs.existsSync(destination)).toBe(true);
});

it('reuses matching YAML metadata regardless of mapping order and copies a YAML profile exactly', () => {
  const root = scratch(), lock = 'b'.repeat(64), pins = { node: { version: '22' }, python: { version: '3.11.7' } };
  const runtime = path.join(root, 'python-runtime', lock.slice(0, 16)); fs.mkdirSync(runtime, { recursive: true });
  fs.writeFileSync(path.join(runtime, 'python.exe'), 'fixture'); fs.writeFileSync(path.join(runtime, 'python311._pth'), PRIVATE_PYTHON_PATH);
  const profile = dumps({ schema: 'metaclaw.hfss-managed-python-profile/2', files: { 'python.exe': {} } });
  fs.writeFileSync(path.join(runtime, 'metaclaw-hfss-profile.yaml'), profile);
  const metadata = { schema: 'metaclaw.installation.v2', distribution: 'online-exe', onlineDownloads: { python: pins.python, node: pins.node },
    managedPython: { version: '3.11.7', verified: true, dependencyLockSha256: lock, relativeExecutable: `python-runtime/${lock.slice(0, 16)}/python.exe` } };
  fs.writeFileSync(path.join(root, 'version.yaml'), dumps(metadata));
  expect(reusablePython(root, lock, pins)).toBe(runtime);
  const copy = path.join(root, 'copy'); copyPrivatePython(runtime, copy);
  expect(fs.readFileSync(path.join(copy, 'metaclaw-hfss-profile.yaml'), 'utf8')).toBe(profile);
  fs.writeFileSync(path.join(root, 'version.yaml'), 'schema: one\nschema: two');
  expect(() => reusablePython(root, lock, pins)).toThrow();
});
