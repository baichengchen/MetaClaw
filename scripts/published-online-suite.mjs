import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath, pathToFileURL } from 'node:url';
import { spawnSync } from 'node:child_process';
import { readReleaseData } from '../sites/metahz/release-data.mjs';
import { CATALOG } from '../sites/metahz/runtime-suite-assets.mjs';
import { MAX_ONLINE_INSTALLER_BYTES, validateInstallerRelease } from '../sites/metahz/prepare-runtime-setup.mjs';
import { checkSuiteDownloadDescriptor, SUITE_DOWNLOAD_NAME } from './package-rust-suite-download.mjs';
import { onlineReleaseIdentity } from './online-release-identity.mjs';

const pointerPath = 'sites/metahz/runtime-installer.yaml';
const verificationPath = 'sites/metahz/installer-r2-release-verification.yaml';

function boundedRecord(root, relative, allowMissing = false) {
  let file = path.resolve(root);
  for (const part of relative.split('/')) {
    file = path.join(file, part);
    const info = fs.lstatSync(file, { throwIfNoEntry: false });
    if (!info && allowMissing) return null;
    if (!info) throw Error(`Missing ${relative}`);
    if (info.isSymbolicLink()) throw Error(`Release input cannot follow links: ${relative}`);
  }
  const info = fs.lstatSync(file);
  if (!info.isFile() || info.size === 0 || info.size > 65536) {
    throw Error(`Release input must be a bounded file: ${relative}`);
  }
  return file;
}

function publishedBinding(root) {
  for (let current = path.resolve(root); ; current = path.dirname(current)) {
    if (fs.lstatSync(current).isSymbolicLink()) throw Error('Release root cannot follow links');
    if (path.dirname(current) === current) break;
  }
  const pointer = validateInstallerRelease(readReleaseData(boundedRecord(root, pointerPath)));
  const published = readReleaseData(boundedRecord(root, verificationPath));
  const stamp = typeof pointer?.version === 'string' &&
    /^(\d{4})(\d{2})(\d{2})T(\d{2})(\d{2})(\d{2}\.\d{3}Z)$/.exec(pointer.version);
  if (!stamp || pointer.schema !== 'metahz.windows-installer/1') {
    throw Error('Current installer record lacks a suite release timestamp');
  }
  const [, year, month, day, hour, minute, second] = stamp;
  const { version } = onlineReleaseIdentity(`${year}-${month}-${day}T${hour}:${minute}:${second}`);
  const key = `metaclaw-installer-${version}.exe`;
  const url = `https://downloads.metahz.ai/${key}`;
  if (pointer.url !== url || published?.schema !== 'metahz.installer-public-download/1'
      || published.canonicalUrl !== url || published.objectKey !== key || published.status !== 200
      || published.authenticated !== false || published.bytes !== pointer.bytes
      || !pointer.signed || published.signed !== true) {
    throw Error('Current installer and anonymous download verification do not agree');
  }

  const suiteVersion = `suite-${version}`;
  const deliveryRoot = `tmp/runtime-suite-public/${suiteVersion}`;
  const descriptorPath = `${deliveryRoot}/${SUITE_DOWNLOAD_NAME}`;
  const catalog = readReleaseData(boundedRecord(root, CATALOG));
  if (catalog?.schema !== 'metahz.runtime-suite-delivery/1' || !Array.isArray(catalog.deliveries)) {
    throw Error('Runtime suite delivery catalog is invalid');
  }
  const matches = catalog.deliveries.filter(entry => entry?.descriptor === descriptorPath);
  if (matches.length !== 1 || matches[0].public_root !== `${deliveryRoot}/public`) {
    throw Error(`The verified installer has no unique canonical delivery for ${suiteVersion}`);
  }
  return { descriptorPath, version, suiteVersion, url, bytes: pointer.bytes };
}

function bindingError(error) {
  return Error(`Cannot bind the Windows installer to the current public suite. ${error.message}. Prepare the exact recorded suite delivery or supply an explicit suite input to npm run package:online.`, { cause: error });
}

function validateDescriptor(value, binding) {
  const descriptor = checkSuiteDownloadDescriptor(value);
  if (descriptor.version !== binding.suiteVersion) throw Error('Suite descriptor differs from the verified installer version');
  return descriptor;
}

function existingSuite(root, binding, allowMissing = false) {
  const file = boundedRecord(root, binding.descriptorPath, allowMissing);
  return file ? {
    file,
    descriptor: validateDescriptor(readReleaseData(file), binding),
    version: binding.version,
  } : null;
}

export function resolvePublishedOnlineSuite(root) {
  try {
    return existingSuite(root, publishedBinding(root));
  } catch (error) {
    throw bindingError(error);
  }
}

const extractDescriptor = `
import sys, zipfile
with zipfile.ZipFile(sys.argv[1], "r") as payload:
    entries = [item for item in payload.infolist() if item.filename == "suite-download.json"]
    if len(entries) != 1 or not 0 < entries[0].file_size <= 65536:
        raise ValueError("Installer lacks one bounded suite download descriptor")
    with payload.open(entries[0], "r") as member:
        data = member.read(65537)
    if len(data) != entries[0].file_size:
        raise ValueError("Installer suite descriptor length differs")
    sys.stdout.buffer.write(data)
`;

async function downloadInstaller(binding, fetchImpl) {
  if (!Number.isSafeInteger(binding.bytes) || binding.bytes <= 0 || binding.bytes > MAX_ONLINE_INSTALLER_BYTES) {
    throw Error('Verified installer byte count is invalid');
  }
  const response = await fetchImpl(binding.url, {
    redirect: 'error', cache: 'no-store', signal: AbortSignal.timeout(60000),
  });
  if (response.status !== 200 || response.url !== binding.url || !response.body) {
    if (response.body) await response.body.cancel().catch(() => {});
    throw Error('The verified installer URL did not return a direct download');
  }
  const reader = response.body.getReader();
  const chunks = [];
  let length = 0;
  try {
    for (;;) {
      const { done, value } = await reader.read();
      if (done) break;
      length += value.byteLength;
      if (length > binding.bytes) throw Error('Downloaded installer exceeds the verified byte count');
      chunks.push(value);
    }
  } finally {
    await reader.cancel().catch(() => {});
    reader.releaseLock();
  }
  if (length !== binding.bytes) throw Error('Downloaded installer differs from the verified byte count');
  const installer = Buffer.concat(chunks, length);
  if (installer[0] !== 0x4d || installer[1] !== 0x5a) throw Error('Verified download is not a Windows executable');
  return installer;
}

/** Recover only an absent descriptor from the recorded public artifact, without running it. */
export async function preparePublishedOnlineSuite(root, fetchImpl = fetch) {
  try {
    const binding = publishedBinding(root);
    const current = existingSuite(root, binding, true);
    if (current) return current;
    const installer = await downloadInstaller(binding, fetchImpl);
    const afterDownload = publishedBinding(root);
    if (afterDownload.version !== binding.version || afterDownload.bytes !== binding.bytes) {
      throw Error('Current public installer changed while preparing the suite descriptor');
    }
    // Recheck leading directories after the download before writing any scratch.
    const concurrent = existingSuite(root, binding, true);
    if (concurrent) return concurrent;
    const file = path.join(root, binding.descriptorPath);
    fs.mkdirSync(path.dirname(file), { recursive: true });
    const scratch = fs.mkdtempSync(path.join(root, 'tmp', 'published-installer-'));
    const archive = path.join(scratch, 'installer.exe');
    try {
      fs.writeFileSync(archive, installer, { flag: 'wx' });
      const unpacked = spawnSync(process.execPath, [path.join(root, 'scripts/run-python311.js'),
        '-I', '-B', '-c', extractDescriptor, archive], {
        cwd: root, windowsHide: true, timeout: 30000, maxBuffer: 65536,
      });
      if (unpacked.error || unpacked.status !== 0) {
        throw Error('Cannot read a bounded suite descriptor from the verified installer with managed Python');
      }
      const data = new TextDecoder('utf-8', { fatal: true }).decode(unpacked.stdout);
      const descriptor = validateDescriptor(JSON.parse(data), binding);
      fs.writeFileSync(file, data, { flag: 'wx' });
      return { file, descriptor, version: binding.version };
    } finally {
      if (fs.existsSync(archive)) fs.unlinkSync(archive);
      fs.rmdirSync(scratch);
    }
  } catch (error) {
    throw bindingError(error);
  }
}

if (process.argv[1] && import.meta.url === pathToFileURL(process.argv[1]).href) {
  try {
    if (process.argv.length !== 2) throw Error('Usage: node scripts/published-online-suite.mjs');
    const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');
    const { descriptor } = await preparePublishedOnlineSuite(root);
    console.log(`Bound current verified public suite ${descriptor.version}`);
  } catch (error) {
    console.error(error.message);
    process.exitCode = 1;
  }
}
