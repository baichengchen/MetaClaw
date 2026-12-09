/** Build the online EXE without embedding interpreters, wheels or documents. */
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { createHash } from 'node:crypto';
import { spawnSync } from 'node:child_process';
import { build } from 'esbuild';
import { writePythonAssets, verifyPythonAssetsParity } from './embed-python.js';
import { readReleaseData, writeReleaseData, dumps } from '../sites/metahz/release-data.mjs';
import { signWindowsArtifact } from './sign-online-installer.mjs';
import { MAX_ONLINE_INSTALLER_BYTES } from '../sites/metahz/prepare-runtime-setup.mjs';
import { SUITE_DOWNLOAD_NAME, checkSuiteDownloadDescriptor } from './package-rust-suite-download.mjs';
import { onlineReleaseIdentity } from './online-release-identity.mjs';
import { preparePublishedOnlineSuite } from './published-online-suite.mjs';
import { selectWindowsX64Crt, WINDOWS_X64_CRT_DEFINE_INPUT, windowsX64CrtDefines } from './release-install-logic/windows-x64-crt.mjs';

const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');
const args = process.argv.slice(2);
let selfSign = false, publishedSuiteDefault = false, privateWorkbench, suiteArchive, suiteDownload, suiteDescriptor;
for (let index = 0; index < args.length; index++) {
  const arg = args[index];
  if (arg === '--self-sign' && !selfSign) selfSign = true;
  else if (arg === '--published-suite-default' && !publishedSuiteDefault) publishedSuiteDefault = true;
  else if (arg === '--suite-download' && suiteDownload === undefined && args[index + 1] && !args[index + 1].startsWith('--')) {
    // Small descriptor from scripts/package-rust-suite-download.mjs; the installer downloads
    // its pinned chunks from https://metahz.ai/runtime-suite/<version>/ and checks the archive.
    suiteDownload = path.resolve(args[++index]);
    for (let parent = suiteDownload; ; parent = path.dirname(parent)) {
      if (fs.lstatSync(parent).isSymbolicLink()) throw Error('Suite download descriptor cannot follow links.');
      if (path.dirname(parent) === parent) break;
    }
    const info = fs.statSync(suiteDownload);
    if (!info.isFile() || !info.size || info.size > 64 * 1024) throw Error('Invalid suite download descriptor.');
    suiteDescriptor = checkSuiteDownloadDescriptor(JSON.parse(fs.readFileSync(suiteDownload, 'utf8').replace(/^﻿/, '')));
  }
  else if (arg === '--suite-archive' && suiteArchive === undefined && args[index + 1] && !args[index + 1].startsWith('--')) {
    // Prepared by scripts/package-rust-suite.mjs; the installer checks it completely before promotion.
    suiteArchive = path.resolve(args[++index]);
    for (let parent = suiteArchive; ; parent = path.dirname(parent)) {
      if (fs.lstatSync(parent).isSymbolicLink()) throw Error('Suite archive cannot follow links.');
      if (path.dirname(parent) === parent) break;
    }
    const info = fs.statSync(suiteArchive);
    if (!info.isFile() || !info.size || info.size > MAX_ONLINE_INSTALLER_BYTES) throw Error('Invalid suite archive.');
  }
  else if (arg === '--private-workbench' && privateWorkbench === undefined && args[index + 1] && !args[index + 1].startsWith('--')) {
    privateWorkbench = path.resolve(args[++index]);
    for (let parent = privateWorkbench; ; parent = path.dirname(parent)) {
      if (fs.lstatSync(parent).isSymbolicLink()) throw Error('Private workbench archive cannot follow links.');
      if (path.dirname(parent) === parent) break;
    }
    const info = fs.statSync(privateWorkbench);
    if (!info.isFile() || info.size > 32 * 1024 * 1024) throw Error('Invalid private workbench archive.');
  } else throw Error('Usage: node scripts/package-online-installer.mjs [--self-sign] [--private-workbench <prepared archive>] [--suite-archive <metaclaw-suite.zip> | --suite-download <suite-download.json>]');
}
if (suiteArchive !== undefined && suiteDownload !== undefined) throw Error('Choose one suite source: --suite-archive or --suite-download.');
const publishedSuite = publishedSuiteDefault && suiteArchive === undefined && suiteDownload === undefined
  ? await preparePublishedOnlineSuite(root) : null;
if (publishedSuite) {
  suiteDownload = publishedSuite.file;
  suiteDescriptor = publishedSuite.descriptor;
}
const windowsX64Crt = selectWindowsX64Crt();
const releaseVersion = readReleaseData(path.join(root,'python/simulation/runtime-release.yaml')).version;
const runtimeIdentity = onlineReleaseIdentity(releaseVersion, publishedSuite ? null : suiteDescriptor?.version ?? null);
const version = publishedSuite?.version ?? runtimeIdentity.version;
const buildStartedAt = new Date().toISOString();
const executionPolicy = Object.freeze({ deadline: Object.freeze({ mode: 'unbounded' }) });
const output = path.join(root, 'output', 'online-installer');
fs.mkdirSync(output, { recursive: true });
fs.mkdirSync(path.join(root, 'tmp'), { recursive: true });
const stage = fs.mkdtempSync(path.join(root, 'tmp', 'online-installer-build-'));
const source = path.join(root, 'src', 'installer', 'online');
const pins = readReleaseData(path.join(source, 'runtime-pins.yaml'));
const sha = file => createHash('sha256').update(fs.readFileSync(file)).digest('hex');
const csc = path.join(process.env.WINDIR ?? 'C:/Windows', 'Microsoft.NET', 'Framework64', 'v4.0.30319', 'csc.exe');
function run(exe, args) {
  // Completion-based engineering: omit timeout, rather than using a sentinel.
  // Children inherit the supervising campaign's Windows Job; no detachment or
  // breakaway changes its memory, cancellation or descendant-closure contract.
  const p = spawnSync(exe, args, { cwd: root, encoding: 'utf8', windowsHide: true });
  if (p.error || p.status !== 0) throw Error(p.error?.message ?? p.stdout + p.stderr);
}
run(process.execPath, [path.join(root, 'scripts/sync-runtime-release.mjs'), '--check']);
run(process.execPath, [path.join(root, 'scripts/generate-installer-data.mjs'), '--check']);
run(process.execPath, [path.join(root, 'scripts/run-python311.js'), 'scripts/generate-hfss-yaml-bootstrap.py', '--check']);
run(process.execPath, [path.join(root, 'scripts/run-python311.js'), path.join(root, 'scripts/sync-python-torch-locks.py'), '--check']);
writePythonAssets({ root });
verifyPythonAssetsParity({ root });
const inputs = new Set();
for (const [entry, target] of [['install.ts','install.cjs'], ['app-entry.ts','app.cjs']]) {
  const result = await build({ absWorkingDir: root, entryPoints: [path.join(source, entry)], outfile: path.join(stage, target),
    bundle: true, minify: true, platform: 'node', target: 'node22', format: 'cjs', metafile: true,
    define: windowsX64CrtDefines(entry, windowsX64Crt.payload),
    external: ['@aws-sdk/client-s3'], // Existing optional unzipper S3 route; never used by local setup.
    logLevel: 'warning' });
  for (const input of Object.keys(result.metafile.inputs)) {
    if (input !== WINDOWS_X64_CRT_DEFINE_INPUT) inputs.add(input);
  }
}
run(csc, ['/nologo','/target:winexe', '/platform:x64', '/reference:System.Windows.Forms.dll',
  '/reference:System.Drawing.dll', '/reference:System.Web.Extensions.dll',
  `/out:${path.join(stage, 'launcher.exe')}`, path.join(source, 'Launcher.cs'), path.join(source, 'SuiteTray.cs')]);
if (selfSign) signWindowsArtifact(path.join(stage, 'launcher.exe'));
fs.copyFileSync(path.join(root, 'imgs/Logo_NoText.ico'), path.join(stage, 'icon.ico'));
fs.copyFileSync(path.join(root, 'python/simulation/whatsapp_helper_bundled.cjs'), path.join(stage, 'whatsapp_helper_bundled.cjs'));
fs.copyFileSync(path.join(root, 'papers/references.yaml'), path.join(stage, 'references.yaml'));
fs.copyFileSync(path.join(source, 'torch-builds.yaml'), path.join(stage, 'torch-builds.yaml'));
const payload = path.join(stage, 'application.zip');
const members = ['install.cjs','app.cjs','launcher.exe','icon.ico','whatsapp_helper_bundled.cjs','references.yaml','torch-builds.yaml'];
if (privateWorkbench !== undefined) {
  fs.copyFileSync(privateWorkbench, path.join(stage, 'private-workbench.zip'));
  members.push('private-workbench.zip');
}
if (suiteArchive !== undefined) {
  fs.copyFileSync(suiteArchive, path.join(stage, 'metaclaw-suite.zip'));
  members.push('metaclaw-suite.zip'); // Flat member; the existing 20 MB EXE guard below still applies.
}
if (suiteDownload !== undefined) {
  fs.copyFileSync(suiteDownload, path.join(stage, SUITE_DOWNLOAD_NAME));
  members.push(SUITE_DOWNLOAD_NAME); // Flat member of a few KiB; the suite itself is not embedded.
}
// HARP-033: the Rust HARP solver ships in the suite; no Python HARP native DLLs are built or packaged here.
const zipScript = 'import sys,zipfile,pathlib\np=pathlib.Path(sys.argv[1])\nwith zipfile.ZipFile(p/"application.zip","x",compression=zipfile.ZIP_DEFLATED,compresslevel=9) as z:\n for n in sys.argv[2:]:\n  i=zipfile.ZipInfo(n,date_time=(2026,1,1,0,0,0)); i.compress_type=zipfile.ZIP_DEFLATED; z.writestr(i,(p/n).read_bytes(),compresslevel=9)';
run(process.execPath, [path.join(root, 'scripts/run-python311.js'), '-c',zipScript,stage,...members]);
let bootstrap = fs.readFileSync(path.join(source, 'Bootstrap.cs'), 'utf8');
for (const [key,value] of Object.entries({ NODE_URL:pins.node.url, NODE_SHA256:pins.node.sha256, PAYLOAD_SHA256:sha(payload) })) bootstrap = bootstrap.replaceAll(`@${key}@`,value);
fs.writeFileSync(path.join(stage, 'Bootstrap.cs'),bootstrap);
const executable = path.join(stage, 'MetaClaw-Setup-Online.exe');
run(csc, ['/nologo','/target:exe','/platform:x64', '/reference:System.IO.Compression.dll','/reference:System.IO.Compression.FileSystem.dll',
  `/resource:${payload},application.zip`, `/out:${executable}`, path.join(stage, 'Bootstrap.cs')]);
if (fs.statSync(executable).size > MAX_ONLINE_INSTALLER_BYTES) throw Error('Online installer exceeds 20 MB budget');
const signature = selfSign ? signWindowsArtifact(executable, {
  publicCertificatePath: path.join(output, 'MetaClaw-Self-Signed.cer'),
  reportPath: path.join(stage, 'signature.yaml'),
}) : null;
if (fs.statSync(executable).size > MAX_ONLINE_INSTALLER_BYTES) throw Error('Signed online installer exceeds 20 MB budget');
const applicationVersion = JSON.parse(fs.readFileSync(path.join(root,'package.json'))).version;
const manifest = { schema:'metaclaw.online-installer-build/1', version, releaseVersion, applicationVersion,
  buildStartedAt, buildCompletedAt: new Date().toISOString(), executionPolicy,
  sourceProvenance: 'Separate retained source-freeze receipt; this manifest does not attest Git cleanliness or synchronization.',
  artifact:{name:path.basename(executable),bytes:fs.statSync(executable).size,sha256:sha(executable)},
  payload:{bytes:fs.statSync(payload).size,sha256:sha(payload),members:members.map(name=>({name,bytes:fs.statSync(path.join(stage,name)).size,sha256:sha(path.join(stage,name))}))},
  pins, embedded:{node:false,python:false,pythonWheels:false,hfssEnvironment:false,pdfs:false,suite:suiteArchive !== undefined},
  windowsX64Crt: windowsX64Crt.provenance,
  ...(suiteDescriptor ? { suiteDownload: { version: suiteDescriptor.version, archiveBytes: suiteDescriptor.archive.bytes,
    chunkBytes: suiteDescriptor.chunk_bytes, chunks: suiteDescriptor.chunks.map(({ name, bytes }) => ({ name, bytes })),
    publicBase: `https://metahz.ai/runtime-suite/${suiteDescriptor.version}/` } } : {}),
  pythonDependencies:{unified:true,pyaedtDefault:true,witwinDefault:true,torchvisionDefault:true,gpuReference:'torch-builds.yaml'},
  inputs:[...inputs].sort().map(name=>({path:name,sha256:sha(path.resolve(root,name))})),
  status:'local-candidate-not-published', signed:Boolean(signature),
  ...(signature ? { signing: signature.signing, signedAtUtc: signature.verifiedAtUtc,
    signatureScope: 'Installer EXE and embedded MetaClaw launcher.' } : {}) };
fs.copyFileSync(executable,path.join(output,path.basename(executable)));
writeReleaseData(path.join(output,'build-manifest.yaml'),manifest);
console.log(dumps({output:path.join(output,path.basename(executable)),bytes:manifest.artifact.bytes,stage}));
