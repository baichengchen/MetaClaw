// File uploads (MCW-006): the binary envelope shared by AEDT projects, TOML design files and
// foreign formats, the attachment response, and the structural checks of foreign files.
// The Worker never runs, renders, imports or decompresses an uploaded file.

import { ApiError } from './http.ts';
import {
  KINDS,
  MAX_FILE_BYTES,
  checkTree,
  fileExtension,
  kindRule,
  mergeSummaryFacts,
  validateFileName,
  validateTomlDesign,
  validateUploadMetadata,
  type KindRule,
  type StoredFormat,
  type UploadInput,
} from './validate.ts';

const LENGTH_BYTES = 4;

type Texts = {
  /** Metadata JSON at most this many bytes. */
  maxMetadataBytes: number;
  contentType: string;
  tooLarge: string;
  incomplete: string;
  metadataMissing: string;
  metadataIncomplete: string;
  metadataInvalid: string;
};

/** The AEDT route keeps the sentences it has always answered with. */
const AEDT_TEXTS: Texts = {
  /** Room for a base64 thumbnail of at most 256 KiB besides the other fields. */
  maxMetadataBytes: 384 * 1024,
  contentType: 'The AEDT upload must use application/octet-stream.',
  tooLarge: 'The AEDT upload is larger than 32 MiB plus metadata.',
  incomplete: 'The AEDT upload was incomplete.',
  metadataMissing: 'The AEDT upload metadata is missing.',
  metadataIncomplete: 'The AEDT upload metadata or project data is incomplete.',
  metadataInvalid: 'The AEDT upload metadata must be valid UTF-8 JSON.',
};

const FILE_TEXTS: Texts = {
  /** Room for a base64 thumbnail of at most 256 KiB besides the other fields. */
  maxMetadataBytes: 384 * 1024,
  contentType: 'A file upload must use application/octet-stream.',
  tooLarge: 'The upload is larger than 32 MiB plus metadata.',
  incomplete: 'The upload was incomplete.',
  metadataMissing: 'The upload metadata is missing.',
  metadataIncomplete: 'The upload metadata or file data is incomplete.',
  metadataInvalid: 'The upload metadata must be valid UTF-8 JSON.',
};

async function readUploadBytes(request: Request, texts: Texts): Promise<Uint8Array<ArrayBuffer>> {
  const MAX_REQUEST_BYTES = LENGTH_BYTES + texts.maxMetadataBytes + MAX_FILE_BYTES;
  const header = request.headers.get('Content-Length');
  const declared = header === null ? null : Number(header);
  if (header !== null && !/^\d{1,15}$/.test(header)) throw new ApiError('invalid', 'The request has an unreadable length.');
  if (declared !== null && declared > MAX_REQUEST_BYTES) throw new ApiError('too_large', texts.tooLarge);
  if (!request.body || request.signal.aborted) throw new ApiError('invalid', texts.incomplete);

  const reader = request.body.getReader();
  const abort = () => { void reader.cancel().catch(() => undefined); };
  request.signal.addEventListener('abort', abort, { once: true });
  let bytes = new Uint8Array(Math.min(declared ?? 64 * 1024, 256 * 1024));
  let length = 0;
  try {
    for (;;) {
      const { done, value } = await reader.read();
      if (done) break;
      const next = length + value.byteLength;
      if (next > MAX_REQUEST_BYTES) throw new ApiError('too_large', texts.tooLarge);
      if (next > bytes.byteLength) {
        const grown = new Uint8Array(Math.min(MAX_REQUEST_BYTES, Math.max(bytes.byteLength * 2, next)));
        grown.set(bytes);
        bytes = grown;
      }
      bytes.set(value, length);
      length = next;
    }
  } catch (error) {
    abort();
    if (error instanceof ApiError) throw error;
    throw new ApiError('invalid', texts.incomplete);
  } finally {
    request.signal.removeEventListener('abort', abort);
    reader.releaseLock();
  }
  if (request.signal.aborted || (declared !== null && declared !== length)) {
    throw new ApiError('invalid', texts.incomplete);
  }
  return bytes.subarray(0, length);
}

/**
 * Reads the envelope (4-byte big-endian metadata length, metadata JSON, file bytes), checks the
 * metadata and the file for its kind, and keeps every byte of the file as received.
 * `fixedKind` is the AEDT route, where the metadata's kind is ignored.
 */
export async function readFileUpload(request: Request, fixedKind?: 'aedt-project'): Promise<UploadInput> {
  const texts = fixedKind ? AEDT_TEXTS : FILE_TEXTS;
  if (request.headers.get('Content-Type')?.split(';', 1)[0].trim().toLowerCase() !== 'application/octet-stream') {
    throw new ApiError('invalid', texts.contentType);
  }
  const envelope = await readUploadBytes(request, texts);
  if (envelope.byteLength < LENGTH_BYTES) throw new ApiError('invalid', texts.metadataMissing);
  const metadataBytes = new DataView(envelope.buffer, envelope.byteOffset, LENGTH_BYTES).getUint32(0);
  if (metadataBytes === 0 || metadataBytes > texts.maxMetadataBytes || metadataBytes + LENGTH_BYTES >= envelope.byteLength) {
    throw new ApiError('invalid', texts.metadataIncomplete);
  }
  const offset = LENGTH_BYTES + metadataBytes;
  let metadata: unknown;
  try { metadata = JSON.parse(new TextDecoder('utf-8', { fatal: true, ignoreBOM: false }).decode(envelope.subarray(LENGTH_BYTES, offset))); }
  catch { throw new ApiError('invalid', texts.metadataInvalid); }
  return checkFileUpload(metadata, envelope.subarray(offset), fixedKind);
}

/** Validates an already unpacked binary upload, including files imported offline. */
export function checkFileUpload(metadata: unknown, bytes: Uint8Array<ArrayBuffer>, fixedKind?: 'aedt-project'): UploadInput {
  checkTree(metadata);

  let rule: KindRule;
  if (fixedKind) {
    rule = KINDS[fixedKind];
  } else {
    const kind = metadata && typeof metadata === 'object' && Object.hasOwn(metadata, 'kind')
      ? (metadata as { kind: unknown }).kind : undefined;
    const found = kindRule(kind);
    if (!found || !found.formats.some((format) => format !== 'json')) {
      throw new ApiError('invalid', 'The kind of design is not supported for a file upload.');
    }
    rule = found;
  }
  if (bytes.byteLength > rule.maxBytes) {
    throw new ApiError('too_large', rule.id === 'aedt-project' ? 'The AEDT project is larger than 32 MiB.' : `The file is larger than ${rule.maxBytes} bytes.`);
  }
  const input = validateUploadMetadata(metadata, rule);
  const fileName = validateFileName(
    metadata && typeof metadata === 'object' && Object.hasOwn(metadata, 'fileName') ? (metadata as { fileName: unknown }).fileName : undefined,
    rule,
  );

  let format: StoredFormat;
  let summary = input.summary;
  if (rule.formats.includes('toml')) {
    validateTomlDesign(bytes, rule);
    format = 'toml';
  } else if (rule.id === 'aedt-project') {
    const prefix = new TextDecoder().decode(bytes.subarray(0, 64));
    if (!/^\$begin 'AnsoftProject'\r?\n/.test(prefix)) {
      throw new ApiError('invalid', 'The file does not start with a supported AEDT project header.');
    }
    format = 'binary';
  } else {
    let facts: Record<string, string | number>;
    try {
      facts = checkForeignFile(rule.id, bytes, fileName);
    } catch (error) {
      if (error instanceof ApiError) throw error;
      throw new ApiError('invalid', error instanceof Error ? error.message : 'The file is not valid.');
    }
    summary = mergeSummaryFacts(input.summary, facts);
    format = 'binary';
  }
  return { ...input, summary, format, payload: { bytes, fileName }, payloadBytes: bytes.byteLength };
}

/** An RFC 8187 filename lets browsers retain the original Unicode basename. */
function encodedAttachmentName(fileName: string): string {
  return encodeURIComponent(fileName).replace(/['()*]/g, character => '%' + character.charCodeAt(0).toString(16));
}

/** The stored file as an attachment; `fallbackName` is the ASCII name for clients without RFC 8187. */
export function fileDownload(bytes: ArrayBuffer, fileName: string, contentType: string, details: unknown, fallbackName: string): Response {
  return new Response(bytes, {
    headers: {
      'Content-Type': contentType,
      'Content-Disposition': `attachment; filename="${fallbackName}"; filename*=UTF-8''${encodedAttachmentName(fileName)}`,
      'Content-Length': String(bytes.byteLength),
      'Cache-Control': 'no-store',
      'Referrer-Policy': 'no-referrer',
      'X-Content-Type-Options': 'nosniff',
      'X-MCWorld-Download': encodeURIComponent(JSON.stringify(details)),
      'Access-Control-Expose-Headers': 'Content-Disposition, X-MCWorld-Download',
    },
  });
}

export function aedtDownload(bytes: ArrayBuffer, fileName: string, details: unknown): Response {
  return fileDownload(bytes, fileName, 'application/octet-stream', details, 'project.aedt');
}

// ---------------------------------------------------------------- foreign files: helpers

type Facts = Record<string, string | number>;

const NUM = /^[+-]?(\d+\.?\d*|\.\d+)([eE][+-]?\d+)?$/;

function refuse(message: string): ApiError {
  return new ApiError('invalid', message);
}

function strictText(bytes: Uint8Array): string {
  try {
    return new TextDecoder('utf-8', { fatal: true, ignoreBOM: false }).decode(bytes);
  } catch {
    throw refuse('The file is not valid UTF-8 text.');
  }
}

function looseText(bytes: Uint8Array): string {
  return new TextDecoder('utf-8').decode(bytes);
}

function isSpaceByte(b: number): boolean {
  return b === 0x20 || b === 0x09 || b === 0x0a || b === 0x0d;
}

/** True when the bytes from `at` spell `ascii`. */
function bytesEqual(bytes: Uint8Array, at: number, ascii: string): boolean {
  if (at < 0 || at + ascii.length > bytes.length) return false;
  for (let i = 0; i < ascii.length; i += 1) if (bytes[at + i] !== ascii.charCodeAt(i)) return false;
  return true;
}

function firstNonSpace(bytes: Uint8Array): number {
  let i = 0;
  while (i < bytes.length && isSpaceByte(bytes[i])) i += 1;
  return i;
}

function lastNonSpaceEnd(bytes: Uint8Array): number {
  let end = bytes.length;
  while (end > 0 && isSpaceByte(bytes[end - 1])) end -= 1;
  return end;
}

function basename(name: string): string {
  return name.slice(name.lastIndexOf('/') + 1);
}

// ---------------------------------------------------------------- Touchstone

const TOUCHSTONE_OPTION = new Set(['HZ', 'KHZ', 'MHZ', 'GHZ', 'S', 'Y', 'Z', 'H', 'G', 'DB', 'MA', 'RI', 'R']);

function touchstoneLines(bytes: Uint8Array): string[] {
  return strictText(bytes)
    .split(/\r?\n/)
    .map((line) => {
      const bang = line.indexOf('!');
      return (bang < 0 ? line : line.slice(0, bang)).trim();
    })
    .filter((line) => line.length > 0);
}

function checkTouchstone(bytes: Uint8Array, fileName: string): Facts {
  const extension = fileExtension(fileName);
  const lines = touchstoneLines(bytes);
  if (extension === 'ts') {
    const bad = () => refuse('A .ts file must be Touchstone 2 with [Version], [Number of Ports], an option line, [Network Data] and [End].');
    if (lines.length === 0 || !/^\[version\]\s+2\.\d+$/i.test(lines[0])) throw bad();
    let ports = 0;
    let points: number | null = null;
    let option = false;
    let network = false;
    let end = false;
    for (const line of lines) {
      const portMatch = /^\[number of ports\]\s+(\d+)$/i.exec(line);
      if (portMatch) ports = Number(portMatch[1]);
      const pointMatch = /^\[number of frequencies\]\s+(\d+)$/i.exec(line);
      if (pointMatch) points = Number(pointMatch[1]);
      if (line.startsWith('#')) option = true;
      if (/^\[network data\]$/i.test(line)) network = true;
      if (/^\[end\]$/i.test(line)) end = true;
    }
    if (ports < 1 || ports > 99 || !option || !network || !end) throw bad();
    const facts: Facts = { 'Touchstone version': 2, Ports: ports };
    if (points !== null) facts['Frequency points'] = points;
    return facts;
  }
  const portMatch = /^s(\d+)p$/.exec(extension);
  const ports = portMatch ? Number(portMatch[1]) : 0;
  if (ports < 1 || ports > 16) throw refuse('Use a Touchstone file name ending in .s1p to .s16p or .ts.');
  if (lines.length === 0 || !lines[0].startsWith('#')) throw refuse('A Touchstone file needs its # option line before the data.');
  for (const token of lines[0].slice(1).trim().split(/\s+/).filter((t) => t.length > 0)) {
    if (!TOUCHSTONE_OPTION.has(token.toUpperCase()) && !NUM.test(token)) throw refuse('The Touchstone option line is not valid.');
  }
  const rows: number[] = [];
  for (const line of lines.slice(1)) {
    if (line.startsWith('#')) continue;
    const tokens = line.split(/\s+/);
    for (const token of tokens) if (!NUM.test(token)) throw refuse('The Touchstone data must be numbers only.');
    rows.push(tokens.length);
  }
  const mismatch = () => refuse(`The data does not match a ${ports}-port Touchstone file.`);
  let points: number;
  if (ports === 1) {
    if (rows.some((n) => n !== 3)) throw mismatch();
    points = rows.length;
  } else if (ports === 2) {
    const noise = rows.indexOf(5);
    const network = noise < 0 ? rows : rows.slice(0, noise);
    if (network.some((n) => n !== 9) || (noise >= 0 && rows.slice(noise).some((n) => n !== 5))) throw mismatch();
    points = network.length;
  } else {
    const total = rows.reduce((sum, n) => sum + n, 0);
    const perPoint = 1 + 2 * ports * ports;
    if (total % perPoint !== 0) throw mismatch();
    points = total / perPoint;
  }
  if (points < 1) throw mismatch();
  return { 'Touchstone version': 1, Ports: ports, 'Frequency points': points };
}

// ---------------------------------------------------------------- ZIP directory

export type ZipEntry = { name: string; compressedSize: number; uncompressedSize: number; directory: boolean };

const NESTED_ARCHIVES = new Set(['zip', '7z', 'rar', 'gz', 'tgz', 'tar', 'bz2', 'xz', 'jar']);

/** Reads the central directory of a ZIP archive without decompressing anything. */
export function readZipDirectory(
  bytes: Uint8Array,
  options: { allowed: (name: string) => boolean; perEntryMax: number; totalMax: number; maxEntries?: number },
): ZipEntry[] {
  const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  const length = bytes.byteLength;
  const damaged = () => refuse('The archive directory is damaged.');
  const u16 = (at: number) => { if (at < 0 || at + 2 > length) throw damaged(); return view.getUint16(at, true); };
  const u32 = (at: number) => { if (at < 0 || at + 4 > length) throw damaged(); return view.getUint32(at, true); };

  let eocd = -1;
  for (let at = length - 22; at >= Math.max(0, length - 22 - 65535); at -= 1) {
    if (view.getUint32(at, true) === 0x06054b50 && at + 22 + view.getUint16(at + 20, true) === length) {
      eocd = at;
      break;
    }
  }
  if (eocd < 0) throw refuse('The file is not a ZIP archive.');
  const diskEntries = u16(eocd + 8);
  const totalEntries = u16(eocd + 10);
  const cdSize = u32(eocd + 12);
  const cdOffset = u32(eocd + 16);
  if (u16(eocd + 4) !== 0 || u16(eocd + 6) !== 0 || diskEntries !== totalEntries || totalEntries === 0xffff
    || cdSize === 0xffffffff || cdOffset === 0xffffffff
    || (eocd >= 20 && view.getUint32(eocd - 20, true) === 0x07064b50)) {
    throw refuse('ZIP64 and split archives are not supported.');
  }
  if (cdOffset + cdSize > eocd) throw damaged();
  const maxEntries = options.maxEntries ?? 256;
  if (totalEntries > maxEntries) throw refuse(`The archive has more than ${maxEntries} entries.`);

  const entries: ZipEntry[] = [];
  const seen = new Set<string>();
  let total = 0;
  let at = cdOffset;
  for (let i = 0; i < totalEntries; i += 1) {
    if (u32(at) !== 0x02014b50) throw damaged();
    const versionMadeBy = u16(at + 4);
    const flags = u16(at + 8);
    const method = u16(at + 10);
    const compressedSize = u32(at + 20);
    const uncompressedSize = u32(at + 24);
    const nameLength = u16(at + 28);
    const extraLength = u16(at + 30);
    const commentLength = u16(at + 32);
    const external = u32(at + 38);
    const localOffset = u32(at + 42);
    const next = at + 46 + nameLength + extraLength + commentLength;
    if (next > cdOffset + cdSize) throw damaged();
    if (flags & 1) throw refuse('Encrypted archive entries are not supported.');
    if (method !== 0 && method !== 8) throw refuse('Archive entries must be stored or deflated.');
    let name: string;
    try {
      name = new TextDecoder('utf-8', { fatal: true, ignoreBOM: false }).decode(bytes.subarray(at + 46, at + 46 + nameLength));
    } catch {
      throw refuse('The archive contains an unsafe path.');
    }
    const directory = name.endsWith('/');
    const segments = (directory ? name.slice(0, -1) : name).split('/');
    if (nameLength === 0 || nameLength > 255 || /[\\:\p{Cc}]/u.test(name) || name.startsWith('/')
      || segments.some((segment) => segment === '' || segment === '.' || segment === '..')) {
      throw refuse('The archive contains an unsafe path.');
    }
    if (seen.has(name)) throw refuse('The archive lists the same path twice.');
    seen.add(name);
    if ((versionMadeBy >> 8) === 3 && ((external >>> 16) & 0o170000) === 0o120000) {
      throw refuse('The archive contains a symbolic link.');
    }
    if (directory) {
      if (uncompressedSize !== 0) throw damaged();
    } else {
      if (NESTED_ARCHIVES.has(fileExtension(name))) throw refuse('The archive contains another archive.');
      if (!options.allowed(name)) {
        throw refuse(`The archive contains a file type that is not admitted: ${[...basename(name)].slice(0, 60).join('')}.`);
      }
    }
    if (uncompressedSize > options.perEntryMax) throw new ApiError('too_large', `An archive entry is larger than ${options.perEntryMax} bytes.`);
    total += uncompressedSize;
    if (total > options.totalMax) throw new ApiError('too_large', `The archive expands to more than ${options.totalMax} bytes.`);
    if (u32(localOffset) !== 0x04034b50) throw damaged();
    const localEnd = localOffset + 30 + u16(localOffset + 26) + u16(localOffset + 28) + compressedSize;
    if (localEnd > cdOffset) throw damaged();
    entries.push({ name, compressedSize, uncompressedSize, directory });
    at = next;
  }
  return entries;
}

// ---------------------------------------------------------------- KiCad, Gerber, 3MF

const KICAD_EXTRA = new Set(['net', 'csv', 'txt', 'md', 'json', 'step', 'stp', 'wrl', 'png', 'jpg', 'jpeg']);

function checkKicad(bytes: Uint8Array, fileName: string): Facts {
  const extension = fileExtension(fileName);
  if (extension === 'kicad_pcb') {
    if (!bytesEqual(bytes, firstNonSpace(bytes), '(kicad_pcb')) throw refuse('A KiCad board must start with (kicad_pcb.');
    const text = strictText(bytes);
    const unbalanced = () => refuse('The KiCad board is not a balanced S-expression.');
    let depth = 0;
    let inString = false;
    for (let i = 0; i < text.length; i += 1) {
      const c = text.charCodeAt(i);
      if (inString) {
        if (c === 0x5c) i += 1;
        else if (c === 0x22) inString = false;
      } else if (c === 0x22) {
        inString = true;
      } else if (c === 0x28) {
        depth += 1;
        if (depth > 256) throw unbalanced();
      } else if (c === 0x29) {
        depth -= 1;
        if (depth < 0) throw unbalanced();
      }
    }
    if (depth !== 0 || inString) throw unbalanced();
    return { 'KiCad file': 'board' };
  }
  if (extension === 'kicad_pro') {
    let value: unknown;
    try {
      value = JSON.parse(strictText(bytes));
    } catch (error) {
      if (error instanceof ApiError) throw error;
      throw refuse('A KiCad project file must be JSON.');
    }
    checkTree(value);
    if (!value || typeof value !== 'object' || Array.isArray(value)) throw refuse('A KiCad project file must be JSON.');
    return { 'KiCad file': 'project' };
  }
  const entries = readZipDirectory(bytes, {
    allowed: (name) => {
      const base = basename(name);
      const ext = fileExtension(name);
      return base === 'fp-lib-table' || base === 'sym-lib-table' || /^kicad_[a-z]+$/.test(ext) || KICAD_EXTRA.has(ext);
    },
    perEntryMax: 16 * 1024 * 1024,
    totalMax: 64 * 1024 * 1024,
  });
  if (!entries.some((e) => !e.directory && (fileExtension(e.name) === 'kicad_pro' || fileExtension(e.name) === 'kicad_pcb'))) {
    throw refuse('The archive holds no KiCad project or board.');
  }
  return { 'KiCad file': 'project archive', 'Archive entries': entries.filter((e) => !e.directory).length };
}

const GERBER_EXTENSION = /^(gbr|gtl|gbl|gts|gbs|gto|gbo|gtp|gbp|gko|gml|gm\d{1,2}|g\d{1,2}|gp\d{1,2}|drl|xln|nc|exc|tap|txt|gbrjob|pho|art|ger|cmp|sol|stc|sts|plc|pls|crc|crs|bor|dri|gpi|rpt|ipc|md)$/;
const DRILL = new Set(['drl', 'xln', 'nc', 'exc', 'tap']);
const NOT_LAYER = new Set([...DRILL, 'txt', 'gbrjob', 'rpt', 'ipc', 'md', 'dri', 'gpi']);

// Gerber and Excellon contents are checked by the browser preview after decompression; the
// Worker never inflates an archive.
function checkGerber(bytes: Uint8Array): Facts {
  const entries = readZipDirectory(bytes, {
    allowed: (name) => GERBER_EXTENSION.test(fileExtension(name)),
    perEntryMax: 16 * 1024 * 1024,
    totalMax: 64 * 1024 * 1024,
  }).filter((e) => !e.directory);
  const layers = entries.filter((e) => !NOT_LAYER.has(fileExtension(e.name))).length;
  const drills = entries.filter((e) => DRILL.has(fileExtension(e.name))).length;
  if (layers < 1) throw refuse('The archive holds no Gerber layer.');
  return { 'Archive entries': entries.length, 'Gerber layers': layers, 'Drill files': drills };
}

const THREE_MF_EXTENSIONS = new Set(['xml', 'rels', 'model', 'png', 'jpg', 'jpeg', 'config', 'json', 'txt']);

function check3mf(bytes: Uint8Array): Facts {
  const entries = readZipDirectory(bytes, {
    allowed: (name) => THREE_MF_EXTENSIONS.has(fileExtension(name)),
    perEntryMax: 32 * 1024 * 1024,
    totalMax: 128 * 1024 * 1024,
  });
  const names = new Set(entries.map((e) => e.name));
  if (!names.has('[Content_Types].xml') || !names.has('_rels/.rels') || !entries.some((e) => /^3D\/[^/]+\.model$/i.test(e.name))) {
    throw refuse('A 3MF package needs [Content_Types].xml, _rels/.rels and a 3D model part.');
  }
  return { 'Archive entries': entries.filter((e) => !e.directory).length };
}

// ---------------------------------------------------------------- GDSII, STEP, STL, DXF

function checkGdsii(bytes: Uint8Array): Facts {
  const bad = () => refuse('The file is not a complete GDSII stream.');
  let at = 0;
  let count = 0;
  for (;;) {
    if (at + 4 > bytes.length) throw bad();
    const length = (bytes[at] << 8) | bytes[at + 1];
    const type = bytes[at + 2];
    if (length < 4 || length % 2 !== 0 || at + length > bytes.length) throw bad();
    if ((count === 0 && type !== 0x00) || (count === 1 && type !== 0x01)) throw bad();
    count += 1;
    at += length;
    if (type === 0x04) break;
  }
  if (count < 3) throw bad();
  for (let i = at; i < bytes.length; i += 1) if (bytes[i] !== 0) throw bad();
  return { 'GDSII records': count };
}

function checkStep(bytes: Uint8Array): Facts {
  const bad = () => refuse('The file is not an ISO 10303-21 STEP file.');
  const end = lastNonSpaceEnd(bytes);
  const tail = 'END-ISO-10303-21;';
  if (!bytesEqual(bytes, firstNonSpace(bytes), 'ISO-10303-21;') || !bytesEqual(bytes, end - tail.length, tail)) throw bad();
  const text = looseText(bytes);
  const header = text.indexOf('HEADER;');
  if (header < 0 || text.indexOf('DATA;', header) < 0) throw bad();
  const facts: Facts = {};
  const schema = /FILE_SCHEMA\s*\(\s*\(\s*'([A-Za-z0-9_ .-]{1,80})'/.exec(text.slice(0, 65536));
  if (schema) facts['STEP schema'] = schema[1];
  return facts;
}

function checkStl(bytes: Uint8Array): Facts {
  if (bytes.length >= 84) {
    const triangles = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength).getUint32(80, true);
    if (triangles >= 1 && 84 + 50 * triangles === bytes.length) return { 'STL encoding': 'binary', Triangles: triangles };
  }
  const bad = () => refuse('The file is not a binary or ASCII STL mesh.');
  let text: string;
  try {
    text = new TextDecoder('utf-8', { fatal: true, ignoreBOM: false }).decode(bytes).trim();
  } catch {
    throw bad();
  }
  const lines = text.split(/\r?\n/).map((line) => line.trim()).filter((line) => line.length > 0);
  const triangles = text.match(/\bendfacet\b/g)?.length ?? 0;
  if (!/^solid\b/.test(text) || lines.length === 0 || !/^endsolid\b/.test(lines[lines.length - 1]) || triangles < 1) throw bad();
  return { 'STL encoding': 'ASCII', Triangles: triangles };
}

function checkDxf(bytes: Uint8Array): Facts {
  if (bytesEqual(bytes, 0, 'AutoCAD Binary DXF')) throw refuse('Binary DXF is not supported; save the drawing as ASCII DXF.');
  const bad = () => refuse('The file is not an ASCII DXF drawing.');
  const lines = looseText(bytes).split(/\r?\n/);
  if (lines.length > 0 && lines[lines.length - 1] === '') lines.pop();
  if (lines.length < 4 || lines.length % 2 !== 0) throw bad();
  let sections = 0;
  for (let i = 0; i < lines.length; i += 2) {
    const code = lines[i].trim();
    if (!/^-?\d{1,4}$/.test(code)) throw bad();
    if (code === '0' && lines[i + 1].trim() === 'SECTION') sections += 1;
  }
  const n = lines.length;
  if (lines[0].trim() !== '0' || lines[1].trim() !== 'SECTION' || lines[n - 2].trim() !== '0' || lines[n - 1].trim() !== 'EOF') throw bad();
  return { 'DXF sections': sections };
}

// ---------------------------------------------------------------- SPICE, CSV

// Recorded so a reader sees them; MCWorld never runs a netlist.
function checkSpice(bytes: Uint8Array): Facts {
  const lines = strictText(bytes).split(/\r?\n/);
  if (lines.length > 0 && lines[lines.length - 1] === '') lines.pop();
  if (lines.length > 100_000) throw refuse('The netlist has more than 100000 lines.');
  if (!lines.some((line) => line.trim() !== '' && !line.trimStart().startsWith('*'))) throw refuse('The netlist is empty.');
  const count = (pattern: RegExp) => lines.filter((line) => pattern.test(line)).length;
  return {
    Lines: lines.length,
    'Control blocks': count(/^\s*\.control\b/i),
    'Include lines': count(/^\s*\.(include|inc|lib)\b/i),
    'Shell lines': count(/^\s*(!|shell\b)/i),
  };
}

function csvFields(line: string): string[] {
  const fields: string[] = [];
  let i = 0;
  for (;;) {
    let field = '';
    if (line[i] === '"') {
      i += 1;
      for (;;) {
        if (i >= line.length) throw refuse('The CSV file has an unterminated quote.');
        if (line[i] === '"') {
          if (line[i + 1] === '"') { field += '"'; i += 2; continue; }
          i += 1;
          break;
        }
        field += line[i];
        i += 1;
      }
      // Text after a closing quote up to the next comma stays part of the field.
      const comma = line.indexOf(',', i);
      field += comma < 0 ? line.slice(i) : line.slice(i, comma);
      i = comma < 0 ? line.length : comma;
    } else {
      const comma = line.indexOf(',', i);
      field = comma < 0 ? line.slice(i) : line.slice(i, comma);
      i = comma < 0 ? line.length : comma;
    }
    fields.push(field);
    if (i >= line.length) return fields;
    i += 1; // the comma
  }
}

function checkCsvPattern(bytes: Uint8Array): Facts {
  let text = strictText(bytes);
  if (text.endsWith('\r\n')) text = text.slice(0, -2);
  else if (text.endsWith('\n')) text = text.slice(0, -1);
  const lines = text.split(/\r?\n/);
  if (lines.length < 2) throw refuse('A CSV pattern needs a header row and at least one row of values.');
  const header = csvFields(lines[0]);
  if (header.length < 2) throw refuse('A CSV pattern needs at least two columns.');
  for (const cell of header) {
    if (/^[=+\-@\t\r]/.test(cell)) throw refuse('A CSV cell must not start with = + - @ or a control character.');
  }
  const columns = header.length;
  if ((lines.length - 1) * columns > 1_000_000) throw refuse('The CSV file has more than 1000000 values.');
  for (const line of lines.slice(1)) {
    const fields = csvFields(line);
    if (fields.length !== columns) throw refuse('Every CSV row must have as many values as the header.');
    for (const field of fields) if (!NUM.test(field.trim())) throw refuse('Every value after the header row must be a number.');
  }
  return { Columns: columns, Rows: lines.length - 1 };
}

// ---------------------------------------------------------------- dispatch

/** Structural check of a foreign file of `kind`; returns the facts the Worker read from it. */
export function checkForeignFile(kind: string, bytes: Uint8Array, fileName: string): Facts {
  switch (kind) {
    case 'foreign-touchstone': return checkTouchstone(bytes, fileName);
    case 'foreign-kicad': return checkKicad(bytes, fileName);
    case 'foreign-gerber': return checkGerber(bytes);
    case 'foreign-gdsii': return checkGdsii(bytes);
    case 'foreign-step': return checkStep(bytes);
    case 'foreign-stl': return checkStl(bytes);
    case 'foreign-3mf': return check3mf(bytes);
    case 'foreign-dxf': return checkDxf(bytes);
    case 'foreign-spice': return checkSpice(bytes);
    case 'foreign-csv-pattern': return checkCsvPattern(bytes);
    default: throw refuse('The kind of design is not supported for a file upload.');
  }
}
