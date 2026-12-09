import { readFileSync, statSync, writeFileSync } from 'node:fs';
import { KINDS } from '../../src/validate.ts';
import { UsageError } from './plan-paths.ts';

type Kind = 'absolute path' | 'UNC path' | 'user profile path' | 'host name' | 'email address';
type Hit = { start: number; end: number; line: number; column: number; kind: Kind; replacement: string };

// Skip only syntactically base64 preview lines. Scan other values, including free text.
const PREVIEW = /(?:Image64|Thumbnail64)='(?:[A-Za-z0-9+/]+\\\r?\n[ \t]*)*[A-Za-z0-9+/=]+'/g;
const HOST_KEY = /(?:[a-z]*(?:HostName|ComputerName|MachineName)|(?:remote|source|local|license)?(?:Host|Server|Machine))/.source;
const HOST_VALUE = /([a-z0-9][a-z0-9_.-]*)(?![a-z0-9_.-])/.source;
const HOST_FIELD = new RegExp('(?<![\\w./\\\\@-])' + HOST_KEY + '(?:[ \\t]*[:=(][ \\t]*[\'"]?|[ \\t]+[\'"])' + HOST_VALUE, 'gi');
const HOST_PROPERTY = new RegExp('\\bTextProp\\(\\s*\'' + HOST_KEY + '\',\\s*\'[^\']*\',\\s*\'[^\']*\',\\s*\'' + HOST_VALUE + '\'', 'gi');
const HOST_URL = /\b[a-z][a-z0-9+.-]*:\/\/([a-z0-9][a-z0-9.-]*)(?=[:/?#\s'"]|$)/gi;
const RELATIVE_EXTENSIONS = /\.(?:aedt|a3dcomp|aedb|aedtresults|ansys|csv|dat|dxf|gds|igs|iges|jpeg|jpg|json|lib|log|mat|mtrl|pdf|png|py|sat|sab|s\d+p|stl|stp|step|tab|tbl|toml|txt|xml|zip)$/i;
const FILE_FIELD = /\b\w*(?:File(?:Name)?|Path|Directory|Folder)\s*=\s*['"]$/i;
const PATH_ROOT = /(?:file:\/{2,3}|\\{2,}|\/{2,}|[A-Za-z]:[\\/]+|[\\/]|~[\\/]|%USERPROFILE%(?:[\\/]+)?|%HOMEDRIVE%%HOMEPATH%(?:[\\/]+)?|(?:\$HOME|\$\{HOME\}|%HOME%)(?:[\\/]+)?|(?:Users|Documents and Settings|home)[\\/]+)/gi;
const PATH_END = /[^\s'"<>|,;()[\]{}]+/y;
const EMAIL = /(?<![\w.!#$%&*+/=?^_{|}~-])[\w.!#$%&*+/=?^_{|}~-]+(?:'[\w.!#$%&*+/=?^_{|}~-]+)*@(?:[a-z0-9-]+\.)*[a-z0-9-]+\b/gi;
const NEUTRAL_EMAIL = '[redacted-email]';

function pathReplacement(value: string): string {
  const suffix = /(\.[a-z0-9]{1,16})$/i.exec(value)?.[0] ?? '';
  const separator = value.includes('\\') && !value.includes('/') ? '\\' : '/';
  const escaped = separator === '\\' && /[^:\\]\\\\[^\\]/.test(value);
  return '.' + (escaped ? '\\\\' : separator) + 'redacted' + suffix;
}

export function readAedtForPrivacy(bytes: Uint8Array): string {
  try {
    return new TextDecoder('utf-8', { fatal: true, ignoreBOM: true }).decode(bytes);
  } catch {
    throw new Error('AEDT privacy check requires readable UTF-8 text.');
  }
}

export function scanAedtPrivacy(text: string): Hit[] {
  const hits: Hit[] = [];
  const masked = text.replace(PREVIEW, value => value.replace(/[^\r\n]/g, ' '));
  let offset = 0;
  let lineNumber = 0;
  for (const [line] of masked.matchAll(/[^\r\n]*(?:\r\n|\r|\n|$)/g)) {
    lineNumber += 1;
    const current: Hit[] = [];
    const add = (start: number, value: string, kind: Kind, replacement: string) => {
      const end = start + value.length;
      if (!current.some(hit => start + offset < hit.end && end + offset > hit.start)) {
        current.push({ start: start + offset, end: end + offset, line: lineNumber, column: start + 1, kind, replacement });
      }
    };

    for (const root of line.matchAll(PATH_ROOT)) {
      const start = root.index;
      const previous = line[start - 1] ?? '';
      // A slash in a relative reference, dollar variable or URL is not a path root.
      if (previous && !/[\s'"=(,;[{]/.test(previous)) continue;
      const prefix = root[0];
      const after = start + prefix.length;
      const network = /^(?:\\\\|\/\/)/.test(prefix) || (/^file:\/\/$/i.test(prefix) && !/^[a-z]:/i.test(line.slice(after)));
      const profile = /^(?:~|%|\$|Users|Documents and Settings|home)/i.test(prefix);
      PATH_END.lastIndex = after;
      let value = prefix + (PATH_END.exec(line)?.[0] ?? '');
      // Quoted paths can contain spaces. Keep scanning separate paths in lists.
      if (previous === "'" || previous === '"') {
        const close = line.indexOf(previous, after);
        if (close > start + value.length) {
          const tail = line.slice(start + value.length, close);
          if (!/[,;]|\s(?:[A-Za-z]:[\\/]|[\\/]{1,2}|~[\\/]|file:\/\/)/i.test(tail)) value += tail;
        }
      }
      if ((prefix === '/' || prefix === '\\') && value === prefix &&
          !((previous === "'" || previous === '"') && line[after] === previous)) continue;
      add(start, value, network ? 'UNC path' : profile ? 'user profile path' : 'absolute path', pathReplacement(value));
    }

    for (const match of line.matchAll(EMAIL)) {
      if (match[0].toLowerCase() !== NEUTRAL_EMAIL) add(match.index, match[0], 'email address', NEUTRAL_EMAIL);
    }

    for (const match of [...line.matchAll(HOST_FIELD), ...line.matchAll(HOST_PROPERTY), ...line.matchAll(HOST_URL)]) {
      const value = match[1];
      const end = match[0].endsWith("'") ? match[0].length - 1 : match[0].length;
      if (value.toLowerCase() !== 'localhost') add(match.index + end - value.length, value, 'host name', 'localhost');
    }
    for (const match of line.matchAll(/(?<![\w./\\$@-])(?:[a-z0-9](?:[a-z0-9-]*[a-z0-9])?\.)+[a-z][a-z0-9-]*\b(?![\w-])/gi)) {
      const name = match[0];
      const before = line.slice(0, match.index);
      const after = line.slice(match.index + name.length);
      const schema = /\bSchema\s+$/i.test(before) && /^\/\d+\b/.test(after);
      const relativeFile = FILE_FIELD.test(before) && after[0] === before.at(-1);
      if (RELATIVE_EXTENSIONS.test(name) || schema || relativeFile) continue;
      add(match.index, name, 'host name', 'localhost');
    }
    hits.push(...current.sort((a, b) => a.start - b.start));
    offset += line.length;
  }
  return hits;
}

export function describeAedtHit(hit: Hit): string {
  return 'line ' + hit.line + ', column ' + hit.column + ': ' + hit.kind;
}

export function readAedtPrivacyFile(file: string): string {
  const info = statSync(file);
  if (!info.isFile() || info.size > KINDS['aedt-project'].maxBytes) throw new Error('Choose an AEDT file of at most 32 MiB.');
  const text = readAedtForPrivacy(readFileSync(file));
  if (!/^\uFEFF?\$begin 'AnsoftProject'\r?\n/.test(text)) throw new Error('The file does not start with a supported AEDT project header.');
  return text;
}

export function scrubAedt(file: string, out: string): string[] {
  if (!file || !out || !/\.aedt$/i.test(out)) throw new UsageError('Give --file and a new .aedt path for --out.');
  const text = readAedtPrivacyFile(file);
  const hits = scanAedtPrivacy(text);
  const sections: string[] = [];
  let offset = 0;
  for (const hit of hits) {
    sections.push(text.slice(offset, hit.start), hit.replacement);
    offset = hit.end;
  }
  sections.push(text.slice(offset));
  const cleaned = sections.join('');
  if (scanAedtPrivacy(cleaned).length) throw new Error('Privacy hits remain after scrubbing. Review the source before publishing.');
  // Exclusive creation protects the source, including when --out is an alias of it.
  writeFileSync(out, cleaned, { encoding: 'utf8', flag: 'wx' });
  return ['scrub-aedt: ' + hits.length + ' changes', ...hits.map(hit => '  ' + describeAedtHit(hit) + ' → ' + hit.replacement)];
}
