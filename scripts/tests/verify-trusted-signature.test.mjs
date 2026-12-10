import assert from 'node:assert/strict';
import { spawnSync } from 'node:child_process';
import { existsSync, mkdirSync, mkdtempSync, readdirSync, rmdirSync, unlinkSync, writeFileSync } from 'node:fs';
import path from 'node:path';
import test from 'node:test';
import { fileURLToPath } from 'node:url';
import { classifySignature, readEmbeddedSignatures } from '../verify-trusted-signature.mjs';

const publisher = 'SignPath Foundation';
const publicSigner = { publisher, selfSigned: false, publicRoot: true, rfc3161: true };
const rootError = 'SignTool Error: A certificate chain processed, but terminated in a root\r\n' +
  '\tcertificate which is not trusted by the trust provider.';

function section(index, leaf = publisher) {
  return `Signature Index: ${index}${index === 0 ? ' (Primary Signature)' : ''}

Signing Certificate Chain:
    Issued to: Public Root CA
    Issued by: Public Root CA
        Issued to: Code Signing CA
        Issued by: Public Root CA
            Issued to: ${leaf}
            Issued by: Code Signing CA

The signature is timestamped: Tue Nov 11 01:43:22 2025
Timestamp Verified by:
    Issued to: Timestamp Root CA
        Issued to: Timestamp Service
`;
}

function transcript(count = 1) {
  return Array.from({ length: count }, (_, index) => section(index)).join('\n') +
    `\nSuccessfully verified: MetaClaw-Setup-Online.exe\n\nNumber of signatures successfully Verified: ${count}\n` +
    'Number of warnings: 0\nNumber of errors: 0\n';
}

function classify(overrides = {}) {
  return classifySignature({
    output: transcript(), exitCode: 0, signers: [publicSigner], expectedPublisher: publisher, ...overrides,
  }).status;
}

test('accepts a publicly issued matching leaf with validated RFC 3161 evidence', () => {
  assert.equal(classify({ output: transcript().replaceAll('\n', '\r\n') }), 'trusted_public');
});

test('requires every SignTool section and every CMS signer to pass', () => {
  const both = [publicSigner, publicSigner];
  assert.equal(classify({ output: transcript(2), signers: both }), 'trusted_public');
  assert.equal(classify({ output: transcript(2), signers: [publicSigner] }), 'untrusted');
  assert.equal(classify({ output: transcript(2).replace('Index: 1', 'Index: 0'), signers: both }), 'untrusted');
  assert.equal(classify({ output: transcript(2), signers: [publicSigner, { ...publicSigner, rfc3161: false }] }), 'untrusted');
  assert.equal(classify({ output: transcript(2), signers: [publicSigner, { ...publicSigner, publisher: 'Other' }] }), 'untrusted');
  const missingTsa = transcript(2).replace('Timestamp Verified by:', 'Unrecognized section:');
  assert.equal(classify({ output: missingTsa, signers: both }), 'untrusted');
});

test('generic SignTool timestamps and legacy countersignatures cannot establish RFC 3161', () => {
  for (const value of [false, undefined, 'true']) {
    assert.equal(classify({ signers: [{ ...publicSigner, rfc3161: value }] }), 'untrusted');
  }
  assert.equal(classify({ output: transcript().replace('The signature is timestamped:', 'Missing timestamp:') }), 'untrusted');
});

test('matches the exact publisher against the CMS signer and the SignTool signing leaf', () => {
  for (const name of ['', '  ', 'Foundation', 'SignPath Foundation, Inc.', 'signpath foundation', 'Other']) {
    assert.equal(classify({ expectedPublisher: name }), 'untrusted');
  }
  const disguised = transcript().replace(`Issued to: ${publisher}`, 'Issued to: Unrelated Publisher')
    .replaceAll('Public Root CA', publisher).replace('Timestamp Service', publisher);
  assert.equal(classify({ output: disguised }), 'untrusted');
  assert.equal(classify({ signers: [{ ...publicSigner, publisher: 'Unrelated Publisher' }] }), 'untrusted');
});

test('requires a public issuer even if the verification machine trusts a private CA', () => {
  assert.equal(classify({ signers: [{ ...publicSigner, publicRoot: false }] }), 'untrusted');
});

test('refuses nonzero and missing native exit codes despite successful-looking text', () => {
  for (const exitCode of [1, 2, 7, null, undefined, '0']) {
    assert.equal(classify({ exitCode }), 'untrusted');
  }
});

test('refuses missing, truncated, warning or error output even with exit zero', () => {
  for (const output of ['', 'Successfully verified: file.exe', transcript().replace('warnings: 0', 'warnings: 1'),
    transcript().replace('errors: 0', 'errors: 1'), transcript().replace('Index: 0', 'Index: 0wrong'),
    transcript().replace('successfully Verified: 1', 'successfully Verified: 0'), transcript() + 'SignTool Error: error']) {
    assert.equal(classify({ output }), 'untrusted');
  }
});

test('unsigned requires both an empty PE certificate table and the native no-signature result', () => {
  const unsigned = { output: 'SignTool Error: No signature found.\r\n', signers: [], exitCode: 1 };
  assert.equal(classify(unsigned), 'unsigned');
  assert.equal(classify({ ...unsigned, exitCode: 0 }), 'untrusted');
  assert.equal(classify({ ...unsigned, signers: [publicSigner] }), 'untrusted');
  assert.equal(classify({ ...unsigned, output: 'SignTool Error: File not found.' }), 'untrusted');
});

test('diagnoses a cryptographically self-signed leaf with the wrapped untrusted-root diagnostic', () => {
  const signers = [{ ...publicSigner, publicRoot: false, selfSigned: true, publisher: 'MetaClaw' }];
  const output = 'Number of errors: 1\n' + rootError;
  assert.equal(classify({ signers, output, exitCode: 1 }), 'self_signed');
  assert.equal(classify({ signers }), 'self_signed');
  assert.equal(classify({ signers: [{ ...publicSigner, publicRoot: false }], output, exitCode: 1 }), 'untrusted');
  assert.equal(classify({ signers, output: output + '\nSignTool Error: bad digest', exitCode: 1 }), 'untrusted');
  assert.equal(classify({ signers, output: 'SignTool Error: The digital signature of the object did not verify.', exitCode: 1 }), 'untrusted');
  assert.equal(classify({ signers, output, exitCode: 2 }), 'untrusted');
});

// Minimal PE headers with independently chosen offsets. These bytes exercise
// table extraction only. The native CMS parser must still authenticate a file.
function peImage({ plus = true, entries = [Buffer.from('CMS'), Buffer.from('second')], type = 2 } = {}) {
  const pe = 128;
  const optional = pe + 24;
  const dirs = plus ? 112 : 96;
  const tableOffset = 512;
  const table = Buffer.concat(entries.map(content => {
    const declared = 8 + content.length;
    const record = Buffer.alloc(Math.ceil(declared / 8) * 8);
    record.writeUInt32LE(declared);
    record.writeUInt16LE(0x200, 4);
    record.writeUInt16LE(type, 6);
    content.copy(record, 8);
    return record;
  }));
  const bytes = Buffer.alloc(tableOffset + table.length);
  bytes.write('MZ');
  bytes.writeUInt32LE(pe, 60);
  bytes.writeUInt32LE(0x4550, pe);
  bytes.writeUInt16LE(dirs + 16 * 8, pe + 20);
  bytes.writeUInt16LE(plus ? 0x20b : 0x10b, optional);
  bytes.writeUInt32LE(16, optional + dirs - 4);
  bytes.writeUInt32LE(table.length ? tableOffset : 0, optional + dirs + 32);
  bytes.writeUInt32LE(table.length, optional + dirs + 36);
  table.copy(bytes, tableOffset);
  return bytes;
}

const repo = fileURLToPath(new URL('../../', import.meta.url));
test('extracts only declared PE32 and PE32+ certificate records and refuses malformed tables', t => {
  const tmp = path.join(repo, 'tmp');
  mkdirSync(tmp, { recursive: true });
  const dir = mkdtempSync(path.join(tmp, 'rel047-certificate-'));
  const file = path.join(dir, 'fixture.exe');
  t.after(() => { unlinkSync(file); rmdirSync(dir); });
  for (const plus of [false, true]) {
    writeFileSync(file, peImage({ plus }));
    assert.deepEqual(readEmbeddedSignatures(file).map(b => b.toString()), ['CMS', 'second']);
    writeFileSync(file, peImage({ plus, entries: [] }));
    assert.deepEqual(readEmbeddedSignatures(file), []);
  }
  const invalidSize = peImage();
  invalidSize.writeUInt32LE(0, 512);
  for (const malformed of [invalidSize, peImage({ type: 1 }), peImage().subarray(0, 521), Buffer.alloc(65)]) {
    writeFileSync(file, malformed);
    assert.throws(() => readEmbeddedSignatures(file));
  }
});

test('CLI returns a failing JSON verdict when invoked without required arguments', () => {
  const cli = fileURLToPath(new URL('../verify-trusted-signature.mjs', import.meta.url));
  const result = spawnSync(process.execPath, [cli], { encoding: 'utf8' });
  assert.equal(result.status, 1);
  assert.equal(JSON.parse(result.stderr).status, 'untrusted');
});

test('Windows SDK and Crypt32 verify a genuine OpenJS Node executable and reject a different publisher', {
  skip: process.platform === 'win32' ? false : 'Requires the Windows SDK',
  timeout: 300_000,
}, t => {
  const sdk = path.join(process.env['ProgramFiles(x86)'] ?? process.env.ProgramFiles, 'Windows Kits/10/bin');
  const versions = existsSync(sdk) ? readdirSync(sdk).filter(name => /^\d+(\.\d+){3}$/.test(name)) : [];
  versions.sort((a, b) => b.localeCompare(a, 'en', { numeric: true }));
  const signtool = versions.map(version => path.join(sdk, version, 'x64/signtool.exe')).find(existsSync);
  if (!signtool) return t.skip('No x64 Windows SDK SignTool installed');

  // Check fixture provenance independently of the code under test. A custom,
  // unsigned or previously re-signed Node installation is not this fixture.
  const ps = path.join(process.env.SystemRoot, 'System32/WindowsPowerShell/v1.0/powershell.exe');
  const probe = spawnSync(ps, ['-NoProfile', '-NonInteractive', '-Command',
    "$ErrorActionPreference = 'Stop'; $s = Get-AuthenticodeSignature -LiteralPath $env:REL047_NODE_FIXTURE; " +
    "if ($s.SignerCertificate) { $s.SignerCertificate.GetNameInfo('SimpleName', $false) }; " +
    '$s.Status.ToString(); $s.SignatureType.ToString()',
  ], {
    encoding: 'utf8', windowsHide: true, timeout: 120_000, env: { ...process.env, REL047_NODE_FIXTURE: process.execPath },
  });
  assert.equal(probe.status, 0, 'Could not identify the Windows Node fixture');
  const identity = probe.stdout.trim().replaceAll('\r', '');
  if (identity !== 'OpenJS Foundation\nValid\nAuthenticode') {
    return t.skip('Requires an official, Windows-trusted OpenJS Foundation build of Node');
  }
  const cli = fileURLToPath(new URL('../verify-trusted-signature.mjs', import.meta.url));
  function run(expected) {
    return spawnSync(process.execPath, [cli, '--signtool', signtool, '--expected-publisher', expected, process.execPath],
      { encoding: 'utf8', windowsHide: true, timeout: 120_000 });
  }
  const accepted = run('OpenJS Foundation');
  assert.equal(accepted.status, 0, accepted.stdout || accepted.stderr);
  assert.equal(JSON.parse(accepted.stdout).status, 'trusted_public');
  const rejected = run(publisher);
  assert.equal(rejected.status, 1, rejected.stdout || rejected.stderr);
  assert.equal(JSON.parse(rejected.stdout).status, 'untrusted');
});
