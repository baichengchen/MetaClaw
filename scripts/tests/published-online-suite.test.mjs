import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';
import { test } from 'node:test';
import { fileURLToPath } from 'node:url';
import { spawnSync } from 'node:child_process';
import { readReleaseData, writeReleaseData } from '../../sites/metahz/release-data.mjs';
import { preparePublishedOnlineSuite, resolvePublishedOnlineSuite } from '../published-online-suite.mjs';

const repo = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '../..');
const pointer = 'sites/metahz/runtime-installer.yaml';
const verification = 'sites/metahz/installer-r2-release-verification.yaml';
const catalog = 'sites/metahz/runtime-suite-delivery.json';
const version = readReleaseData(path.join(repo, pointer)).version;
const suite = `suite-${version}`;
const descriptor = `tmp/runtime-suite-public/${suite}/suite-download.json`;
const fixtureDescriptor = {
  schema: 'metaclaw.suite-download/1',
  product: 'MetaClaw',
  version: suite,
  archive: { name: 'metaclaw-suite.zip', bytes: 48 },
  chunk_bytes: 1024,
  chunks: [{
    name: 'metaclaw-suite.zip.part-000',
    bytes: 48,
    sha256: 'a'.repeat(64),
    url: `https://metahz.ai/runtime-suite/${suite}/metaclaw-suite.zip.part-000`,
  }],
};

function fixture(t) {
  const scratch = path.join(repo, 'tmp');
  fs.mkdirSync(scratch, { recursive: true });
  const root = fs.mkdtempSync(path.join(scratch, 'published-suite-test-'));
  t.after(() => {
    const resolved = fs.realpathSync(root);
    assert.equal(path.dirname(resolved), fs.realpathSync(scratch));
    fs.rmSync(resolved, { recursive: true, force: true });
  });
  for (const relative of [pointer, verification, catalog]) {
    const dest = path.join(root, relative);
    fs.mkdirSync(path.dirname(dest), { recursive: true });
    fs.copyFileSync(path.join(repo, relative), dest);
  }
  return root;
}

function writeDescriptor(root, value) {
  const file = path.join(root, descriptor);
  fs.mkdirSync(path.dirname(file), { recursive: true });
  fs.writeFileSync(file, JSON.stringify(value));
}

function useInstallerByteCount(root, bytes) {
  for (const relative of [pointer, verification]) {
    const file = path.join(root, relative);
    const record = readReleaseData(file);
    record.bytes = bytes;
    writeReleaseData(file, record);
  }
}

function fixtureInstaller(root, members) {
  const file = path.join(root, 'fixture.exe');
  const python = path.join(repo, 'scripts/run-python311.js');
  const code = `
import json, pathlib, sys, zipfile
file = pathlib.Path(sys.argv[1])
file.write_bytes(b"MZ" + b"\\0" * (1024 * 1024))
with zipfile.ZipFile(file, "a") as archive:
    for member in json.loads(sys.argv[2]):
        archive.writestr("suite-download.json", json.dumps(member))
`;
  const run = spawnSync(process.execPath, [python, '-I', '-B', '-c', code, file, JSON.stringify(members)], {
    encoding: 'utf8', timeout: 30000, windowsHide: true,
  });
  assert.equal(run.status, 0, run.stderr || run.error?.message);
  const bytes = fs.readFileSync(file);
  useInstallerByteCount(root, bytes.length);
  const url = readReleaseData(path.join(root, pointer)).url;
  return (input, options) => {
    assert.equal(input, url);
    assert.equal(options.redirect, 'error');
    const response = new Response(bytes, { status: 200 });
    Object.defineProperty(response, 'url', { value: url });
    return response;
  };
}

test('default resolves only the current committed installer and delivery binding', t => {
  const root = fixture(t);
  assert.throws(() => resolvePublishedOnlineSuite(root), /Missing tmp\/runtime-suite-public/);
  writeDescriptor(root, fixtureDescriptor);
  assert.deepEqual(resolvePublishedOnlineSuite(root), {
    file: path.join(root, descriptor),
    descriptor: fixtureDescriptor,
    version,
  });
});

test('missing or inconsistent verified records and malformed or wrong-version descriptors refuse', t => {
  const root = fixture(t);
  writeDescriptor(root, {});
  assert.throws(() => resolvePublishedOnlineSuite(root), /descriptor fields differ/);
  const older = 'suite-20260901T000000.000Z';
  writeDescriptor(root, { ...fixtureDescriptor, version: older, chunks: [{
    ...fixtureDescriptor.chunks[0],
    url: `https://metahz.ai/runtime-suite/${older}/metaclaw-suite.zip.part-000`,
  }] });
  assert.throws(() => resolvePublishedOnlineSuite(root), /descriptor differs from the verified installer version/);
  writeDescriptor(root, fixtureDescriptor);
  const catalogFile = path.join(root, catalog);
  const roster = readReleaseData(catalogFile);
  roster.deliveries = roster.deliveries.filter(entry => entry.descriptor !== descriptor);
  fs.writeFileSync(catalogFile, JSON.stringify(roster));
  assert.throws(() => resolvePublishedOnlineSuite(root), /no unique canonical delivery/);
  fs.unlinkSync(path.join(root, verification));
  assert.throws(() => resolvePublishedOnlineSuite(root), /Missing sites\/metahz\/installer-r2/);
});

test('fresh checkout extracts and caches the exact suite descriptor without executing the installer', async t => {
  const root = fixture(t);
  fs.mkdirSync(path.join(root, 'scripts'));
  fs.copyFileSync(path.join(repo, 'scripts/run-python311.js'), path.join(root, 'scripts/run-python311.js'));
  const fetchFixture = fixtureInstaller(root, [fixtureDescriptor]);
  const recovery = await preparePublishedOnlineSuite(root, fetchFixture);
  assert.deepEqual(recovery.descriptor, fixtureDescriptor);
  assert.deepEqual(resolvePublishedOnlineSuite(root), recovery);
  assert.deepEqual(await preparePublishedOnlineSuite(root, () => assert.fail('already cached')), recovery);
  assert.ok(fs.readdirSync(path.join(root, 'tmp')).every(name => !name.startsWith('published-installer-')));
});

test('duplicate or malformed descriptor, redirect and byte-count mismatches refuse without caching', async t => {
  const root = fixture(t);
  fs.mkdirSync(path.join(root, 'scripts'));
  fs.copyFileSync(path.join(repo, 'scripts/run-python311.js'), path.join(root, 'scripts/run-python311.js'));
  const duplicate = fixtureInstaller(root, [fixtureDescriptor, fixtureDescriptor]);
  await assert.rejects(preparePublishedOnlineSuite(root, duplicate), /bounded suite descriptor/);
  await assert.rejects(preparePublishedOnlineSuite(root, fixtureInstaller(root, [{}])), /descriptor fields differ/);
  await assert.rejects(preparePublishedOnlineSuite(root, () => new Response(null, { status: 302 })), /did not return a direct download/);
  const truncated = () => {
    const response = new Response('MZ', { status: 200 });
    Object.defineProperty(response, 'url', { value: readReleaseData(path.join(root, pointer)).url });
    return response;
  };
  await assert.rejects(preparePublishedOnlineSuite(root, truncated), /differs from the verified byte count/);
  assert.ok(!fs.existsSync(path.join(root, descriptor)));
  writeDescriptor(root, {});
  await assert.rejects(preparePublishedOnlineSuite(root, () => assert.fail('malformed descriptor must not fetch')), /descriptor fields differ/);
});

test('Windows release.bat refuses before npm dispatch until its suite preflight binds', { skip: process.platform !== 'win32' }, t => {
  const root = fixture(t);
  for (const relative of ['release.bat', 'scripts/published-online-suite.mjs',
    'scripts/online-release-identity.mjs', 'scripts/package-rust-suite-download.mjs',
    'sites/metahz/release-data.mjs', 'sites/metahz/runtime-suite-assets.mjs',
    'sites/metahz/prepare-runtime-setup.mjs', 'src/utils/yaml-codec.mjs']) {
    const dest = path.join(root, relative);
    fs.mkdirSync(path.dirname(dest), { recursive: true });
    fs.copyFileSync(path.join(repo, relative), dest);
  }
  // Dependency-presence checks remain part of the real batch launcher. No installer
  // or recursive verify:package workload runs inside this regression.
  for (const relative of ['node_modules', 'demos/metaRayBan_antenna/site/node_modules']) {
    fs.mkdirSync(path.join(root, relative), { recursive: true });
  }
  fs.writeFileSync(path.join(root, 'package.json'), JSON.stringify({
    scripts: { 'package:online': 'node -e "console.log(\'fixture-dispatched\')"' },
  }));
  // Name the batch file by an explicit relative path: cmd.exe does not search the
  // current directory when NoDefaultCurrentDirectoryInExePath is set (agent shells set it).
  const run = () => spawnSync(process.env.ComSpec || 'cmd.exe', ['/d', '/c', '.\\release.bat'], {
    cwd: root, input: '', encoding: 'utf8', timeout: 30000, windowsHide: true,
  });
  writeDescriptor(root, {});
  const malformed = run();
  assert.equal(malformed.status, 1, malformed.error?.message);
  assert.match(malformed.stdout, /Release suite binding failed/);
  assert.doesNotMatch(malformed.stdout, /fixture-dispatched/);
  writeDescriptor(root, fixtureDescriptor);
  const bound = run();
  assert.equal(bound.status, 0, bound.stderr || bound.error?.message);
  assert.match(bound.stdout, /Bound current verified public suite/);
  assert.match(bound.stdout, /fixture-dispatched/);
});
