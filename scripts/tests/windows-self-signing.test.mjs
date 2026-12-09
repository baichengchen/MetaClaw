import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { spawnSync } from 'node:child_process';
import { signWindowsArtifact } from '../sign-online-installer.mjs';

const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '../..');
test('native self-signing timestamps a harmless EXE and rejects an altered signed file', {
  skip: process.platform !== 'win32' || process.env.METACLAW_NATIVE_SIGNING_TEST !== '1',
  timeout: 240_000,
}, () => {
  fs.mkdirSync(path.join(root, 'tmp'), { recursive: true });
  const fixture = fs.mkdtempSync(path.join(root, 'tmp/self-signing-native-test-'));
  const source = path.join(fixture, 'SigningFixture.cs');
  const executable = path.join(fixture, 'SigningFixture.exe');
  fs.writeFileSync(source, 'public static class SigningFixture { public static int Main() { return 0; } }\n');
  const csc = path.join(process.env.WINDIR, 'Microsoft.NET/Framework64/v4.0.30319/csc.exe');
  const compile = spawnSync(csc, ['/nologo', '/target:exe', '/platform:x64', `/out:${executable}`, source],
    { encoding: 'utf8', windowsHide: true, timeout: 30_000 });
  assert.equal(compile.status, 0, compile.stderr || compile.stdout);
  const signed = signWindowsArtifact(executable, {
    publicCertificatePath: path.join(fixture, 'MetaClaw-Self-Signed.cer'),
    reportPath: path.join(fixture, 'signature.yaml'),
  });
  assert.deepEqual(signed.signing, { mode: 'self-signed', publisher: 'MetaClaw', trusted: false, timestamped: true });
  assert.equal(signed.privateKeyExported, false);
  assert.equal(signed.trustStoresModified, false);
  assert.equal(signWindowsArtifact(executable, { verifyOnly: true }).signing.timestamped, true);
  assert.throws(() => signWindowsArtifact(executable), /existing or invalid signature/);
  const altered = path.join(fixture, 'AlteredFixture.exe');
  const bytes = fs.readFileSync(executable);
  // DOS-stub content is signed, but this change never executes the fixture.
  bytes[0x40] ^= 1;
  fs.writeFileSync(altered, bytes);
  assert.throws(() => signWindowsArtifact(altered, { verifyOnly: true }), /HashMismatch|verification rejected|did not verify/);
  console.log(`Native signing evidence: ${fixture}`);
});
