/** Split an existing suite archive (scripts/package-rust-suite.mjs) into
 * versioned public chunks and the small descriptor bundled by the online
 * installer. Nothing is uploaded or published. */
import fs from 'node:fs';
import path from 'node:path';
import zlib from 'node:zlib';
import { createHash } from 'node:crypto';
import { pathToFileURL } from 'node:url';

export const SUITE_DOWNLOAD_NAME = 'suite-download.json';
export const SUITE_DOWNLOAD_ORIGIN = 'https://metahz.ai';
/** Below the Cloudflare static asset cap of 25 MiB per file. */
export const SUITE_CHUNK_MAX_BYTES = 8 * 1024 * 1024;
const CHUNK_MIN = 1024, MAX_CHUNKS = 256, ARCHIVE_MAX = 200 * 1024 * 1024, DESCRIPTOR_MAX = 64 * 1024;
const ARCHIVE = 'metaclaw-suite.zip';
const VERSION = /^[A-Za-z0-9][A-Za-z0-9._-]{0,79}$/;
const isRecord = value => !!value && typeof value === 'object' && !Array.isArray(value);

export const suitePublicBase = version => `${SUITE_DOWNLOAD_ORIGIN}/runtime-suite/${version}/`;

function plainAncestors(target) {
  for (let parent = path.resolve(target); ; parent = path.dirname(parent)) {
    if (fs.existsSync(parent) && fs.lstatSync(parent).isSymbolicLink()) throw Error(`Suite download paths cannot follow links: ${parent}`);
    if (path.dirname(parent) === parent) break;
  }
}
/** Version binding only: read SUITE_PACKAGE.json from the central directory.
 * The installer performs the complete archive, package and acceptance checks. */
function packageDeclaration(zip) {
  const end = zip.length - 22;
  if (end < 0 || zip.readUInt32LE(end) !== 0x06054b50 || zip.readUInt16LE(end + 20)) throw Error('Not a plain suite archive');
  const count = zip.readUInt16LE(end + 10);
  for (let index = 0, at = zip.readUInt32LE(end + 16); index < count; index++) {
    if (at + 46 > end || zip.readUInt32LE(at) !== 0x02014b50) throw Error('Not a plain suite archive');
    const method = zip.readUInt16LE(at + 10), compressed = zip.readUInt32LE(at + 20), size = zip.readUInt32LE(at + 24);
    const length = zip.readUInt16LE(at + 28), local = zip.readUInt32LE(at + 42);
    if (zip.toString('latin1', at + 46, at + 46 + length) === 'SUITE_PACKAGE.json') {
      const data = local + 30 + length;
      if (size > 256 * 1024 || data + compressed > end || zip.readUInt32LE(local) !== 0x04034b50) throw Error('Not a plain suite archive');
      const raw = zip.subarray(data, data + compressed);
      try { return JSON.parse((method === 8 ? zlib.inflateRawSync(raw, { maxOutputLength: Math.max(1, size) }) : raw).toString('utf8')); } catch {
        throw Error('Suite package declaration is unreadable');
      }
    }
    at += 46 + length + zip.readUInt16LE(at + 30) + zip.readUInt16LE(at + 32);
  }
  throw Error('Suite archive lacks SUITE_PACKAGE.json');
}

/** Same rules as the installer (src/installer/online/suite.ts checkSuiteDownload). */
export function checkSuiteDownloadDescriptor(value) {
  if (!isRecord(value) || Object.keys(value).sort().join() !== 'archive,chunk_bytes,chunks,product,schema,version') throw Error('Suite download descriptor fields differ');
  if (value.schema !== 'metaclaw.suite-download/1' || value.product !== 'MetaClaw' || typeof value.version !== 'string' || !VERSION.test(value.version)) {
    throw Error('Suite download identity differs');
  }
  const { archive, chunk_bytes: size, chunks } = value;
  if (!isRecord(archive) || Object.keys(archive).sort().join() !== 'bytes,name' || archive.name !== ARCHIVE
      || !Number.isSafeInteger(archive.bytes) || archive.bytes < 22 || archive.bytes > ARCHIVE_MAX) throw Error('Suite download archive declaration differs');
  if (!Number.isSafeInteger(size) || size < CHUNK_MIN || size > SUITE_CHUNK_MAX_BYTES) throw Error('Suite chunk size must be between 1 KiB and 8 MiB');
  const count = Math.ceil(archive.bytes / size);
  if (!Array.isArray(chunks) || count > MAX_CHUNKS || chunks.length !== count) throw Error('Suite chunk roster differs from the archive length');
  const base = suitePublicBase(value.version), names = new Set();
  let total = 0;
  chunks.forEach((chunk, index) => {
    if (!isRecord(chunk) || Object.keys(chunk).sort().join() !== 'bytes,name,sha256,url') throw Error(`Suite chunk ${index} fields differ`);
    if (typeof chunk.name !== 'string' || names.has(chunk.name.toLowerCase())) throw Error(`Duplicate or invalid suite chunk name: ${String(chunk.name)}`);
    names.add(chunk.name.toLowerCase());
    const name = `${ARCHIVE}.part-${String(index).padStart(3, '0')}`;
    if (chunk.name !== name) throw Error(`Suite chunk ${index} must be named ${name}`);
    if (chunk.bytes !== (index < count - 1 ? size : archive.bytes - size * (count - 1))) throw Error(`Suite chunk length differs: ${name}`);
    if (typeof chunk.sha256 !== 'string' || !/^[a-f0-9]{64}$/.test(chunk.sha256)) throw Error(`Suite chunk pin is invalid: ${name}`);
    if (chunk.url !== base + name) throw Error(`Suite chunk must be served from ${base}: ${name}`);
    const url = new URL(chunk.url);
    if (url.href !== chunk.url || url.origin !== SUITE_DOWNLOAD_ORIGIN || url.username || url.password || url.port || url.search || url.hash) {
      throw Error(`Suite chunk must be served from ${base}: ${name}`);
    }
    total += chunk.bytes;
  });
  if (total !== archive.bytes) throw Error('Suite chunk lengths differ from the archive length');
  return value;
}

/** Write <output>/suite-download.json and <output>/public/runtime-suite/<version>/<chunks> into a NEW directory. */
export function writeSuiteDownload({ archive, version, publicBase, output, chunkBytes = SUITE_CHUNK_MAX_BYTES }) {
  if (typeof version !== 'string' || !VERSION.test(version)) throw Error('Suite download version label is invalid');
  if (publicBase !== suitePublicBase(version)) throw Error(`Public base must be exactly ${suitePublicBase(version)}`);
  if (!Number.isSafeInteger(chunkBytes) || chunkBytes < CHUNK_MIN || chunkBytes > SUITE_CHUNK_MAX_BYTES) throw Error('Chunk size must be between 1 KiB and 8 MiB');
  if (typeof archive !== 'string' || typeof output !== 'string') throw Error('Suite archive and output directory are required');
  archive = path.resolve(archive); output = path.resolve(output);
  plainAncestors(archive);
  const info = fs.lstatSync(archive, { throwIfNoEntry: false });
  if (!info?.isFile() || info.size < 22 || info.size > ARCHIVE_MAX) throw Error('Suite archive must be a bounded plain file');
  plainAncestors(path.dirname(output));
  if (!fs.lstatSync(path.dirname(output), { throwIfNoEntry: false })?.isDirectory()) throw Error('Suite download output parent is absent');
  if (fs.existsSync(output)) throw Error('Suite download output already exists');
  const zip = fs.readFileSync(archive);
  if (zip.length !== info.size) throw Error('Suite archive changed while reading');
  const declaration = packageDeclaration(zip);
  if (!isRecord(declaration) || declaration.schema !== 'metaclaw.suite-package/1' || declaration.product !== 'MetaClaw' || declaration.version !== version) {
    throw Error(`Suite archive version ${String(declaration?.version)} differs from ${version}`);
  }
  const count = Math.ceil(zip.length / chunkBytes);
  if (count > MAX_CHUNKS) throw Error('Suite archive needs too many chunks');
  const chunks = [];
  for (let index = 0; index < count; index++) {
    const name = `${ARCHIVE}.part-${String(index).padStart(3, '0')}`, data = zip.subarray(index * chunkBytes, Math.min(zip.length, (index + 1) * chunkBytes));
    chunks.push({ name, url: publicBase + name, bytes: data.length, sha256: createHash('sha256').update(data).digest('hex'), data });
  }
  const descriptor = checkSuiteDownloadDescriptor({ schema: 'metaclaw.suite-download/1', product: 'MetaClaw', version,
    archive: { name: ARCHIVE, bytes: zip.length }, chunk_bytes: chunkBytes, chunks: chunks.map(({ data, ...pin }) => pin) });
  const encoded = `${JSON.stringify(descriptor, null, 2)}\n`;
  if (Buffer.byteLength(encoded) > DESCRIPTOR_MAX) throw Error('Suite download descriptor exceeds its bound');
  const publicDirectory = path.join(output, 'public', 'runtime-suite', version);
  fs.mkdirSync(output);
  fs.mkdirSync(publicDirectory, { recursive: true });
  for (const chunk of chunks) fs.writeFileSync(path.join(publicDirectory, chunk.name), chunk.data, { flag: 'wx' });
  fs.writeFileSync(path.join(output, SUITE_DOWNLOAD_NAME), encoded, { flag: 'wx' });
  return { descriptor: path.join(output, SUITE_DOWNLOAD_NAME), publicRoot: path.join(output, 'public'),
    publicFiles: chunks.map(chunk => `runtime-suite/${version}/${chunk.name}`), version,
    activation: declaration.activation, archiveBytes: zip.length, chunkBytes, chunks: count };
}

function main(argv) {
  const usage = 'Usage: node scripts/package-rust-suite-download.mjs --archive <metaclaw-suite.zip> --version <version> --public-base https://metahz.ai/runtime-suite/<version>/ --output <new directory> [--chunk-bytes <bytes, at most 8 MiB>]';
  const values = {};
  const keys = { '--archive': 'archive', '--version': 'version', '--public-base': 'publicBase', '--output': 'output', '--chunk-bytes': 'chunkBytes' };
  for (let index = 0; index < argv.length; index++) {
    const key = keys[argv[index]];
    if (!key || values[key] !== undefined || !argv[index + 1] || argv[index + 1].startsWith('--')) throw Error(usage);
    values[key] = argv[++index];
  }
  if (!values.archive || !values.version || !values.publicBase || !values.output) throw Error(usage);
  if (values.chunkBytes !== undefined) {
    if (!/^[1-9][0-9]*$/.test(values.chunkBytes)) throw Error(usage);
    values.chunkBytes = Number(values.chunkBytes);
  }
  console.log(JSON.stringify(writeSuiteDownload(values), null, 2));
}
if (process.argv[1] && import.meta.url === pathToFileURL(path.resolve(process.argv[1])).href) {
  try { main(process.argv.slice(2)); } catch (error) { console.error(error.message); process.exitCode = 1; }
}
