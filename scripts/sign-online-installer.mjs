/** Self-sign the existing online installer without rebuilding its application. */
import fs from 'node:fs';
import path from 'node:path';
import { spawnSync } from 'node:child_process';
import { fileURLToPath } from 'node:url';
import { sha256File } from './release-integrity.js';

import { readReleaseInput, writeReleaseData, releaseInputPath, loads, dumps } from '../sites/metahz/release-data.mjs';

const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');

export function signWindowsArtifact(file, { verifyOnly = false, publicCertificatePath, reportPath } = {}) {
  const powershell = path.join(process.env.WINDIR ?? 'C:/Windows', 'System32/WindowsPowerShell/v1.0/powershell.exe');
  const args = ['-NoLogo', '-NoProfile', '-NonInteractive', '-File', path.join(root, 'scripts/sign-windows-artifact.ps1'),
    '-FilePath', path.resolve(file), '-Mode', verifyOnly ? 'Verify' : 'Sign', '-NodeExecutable', process.execPath];
  if (publicCertificatePath) args.push('-PublicCertificatePath', path.resolve(publicCertificatePath));
  if (reportPath) args.push('-ReportPath', path.resolve(reportPath));
  // A PowerShell 7 host can export its module path into Windows PowerShell 5.1,
  // hiding the Windows certificate provider. Let the Windows host use its own.
  const env = Object.fromEntries(Object.entries(process.env).filter(([name]) => name.toLowerCase() !== 'psmodulepath'));
  const result = spawnSync(powershell, args, { env, encoding: 'utf8', windowsHide: true, timeout: 180_000 });
  if (result.error || result.status !== 0) throw Error(result.error?.message ?? result.stderr ?? 'Windows signing failed.');
  return loads(result.stdout);
}

export function signExistingOnlineInstaller() {
  const output = path.join(root, 'output/online-installer');
  const manifestFile = path.join(output, 'build-manifest.yaml');
  const originalPath = releaseInputPath(manifestFile);
  const original = readReleaseInput(manifestFile);
  const executable = path.join(output, 'MetaClaw-Setup-Online.exe');
  const stat = fs.lstatSync(executable);
  if (original.schema !== 'metaclaw.online-installer-build/1' || original.artifact.name !== path.basename(executable)
      || !stat.isFile() || stat.isSymbolicLink() || stat.nlink !== 1 || stat.size !== original.artifact.bytes) {
    throw Error('The existing online installer does not match its build record.');
  }
  if (original.signed) return signWindowsArtifact(executable, { verifyOnly: true });
  fs.mkdirSync(path.join(root, 'tmp'), { recursive: true });
  const staged = fs.mkdtempSync(path.join(root, 'tmp/self-signed-installer-'));
  const candidate = path.join(staged, path.basename(executable));
  fs.copyFileSync(executable, candidate);
  const receipt = signWindowsArtifact(candidate, {
    publicCertificatePath: path.join(output, 'MetaClaw-Self-Signed.cer'),
    reportPath: path.join(staged, 'signature.yaml'),
  });
  // Signing changes the file. Refresh its existing packaging record, without
  // rebuilding inputs or adding a separate checksum-verification workflow.
  const manifest = { ...original, artifact: { ...original.artifact, bytes: fs.statSync(candidate).size, sha256: sha256File(candidate) },
    signed: true, signing: receipt.signing, status: 'self-signed-local-candidate-not-published',
    signatureScope: 'Outer installer EXE; embedded application and launcher unchanged.',
    signedAtUtc: receipt.verifiedAtUtc };
  const archive = path.join(root, 'output/installer-release-history', `unsigned-before-self-sign-${Date.now()}`);
  fs.mkdirSync(archive, { recursive: true });
  fs.copyFileSync(executable, path.join(archive, path.basename(executable)));
  const retainedManifest = path.join(archive, 'build-manifest' + path.extname(originalPath));
  fs.copyFileSync(originalPath, retainedManifest);
  try {
    fs.copyFileSync(candidate, executable);
    writeReleaseData(manifestFile, manifest);
  } catch (error) {
    fs.copyFileSync(path.join(archive, path.basename(executable)), executable);
    if (originalPath === manifestFile) fs.copyFileSync(retainedManifest, manifestFile);
    else fs.rmSync(manifestFile, { force: true });
    throw error;
  }
  receipt.file = executable;
  writeReleaseData(path.join(output, 'signature.yaml'), receipt);
  return { ...receipt, rollbackDirectory: archive, publicCertificate: path.join(output, 'MetaClaw-Self-Signed.cer') };
}

if (process.argv[1] && path.resolve(process.argv[1]) === fileURLToPath(import.meta.url)) {
  if (process.argv.length !== 2) throw Error('Usage: node scripts/sign-online-installer.mjs');
  try { console.log(dumps(signExistingOnlineInstaller())); }
  catch (error) { console.error(error.message); process.exitCode = 1; }
}
