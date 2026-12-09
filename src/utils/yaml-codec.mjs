/** Dependency-free, inert YAML 1.2 data subset shared by browsers and Node.
 * See docs/architecture/yaml-data-format.md. This is not a general YAML engine.
 * No JSON codec, object constructors, aliases, tags, evaluation or filesystem I/O.
 */
export class YamlError extends Error {
  constructor(message) { super(message); this.name = 'YamlError'; }
}
export const DEFAULT_LIMITS = Object.freeze({ maxBytes: 16 * 1024 * 1024, maxDepth: 64, maxNodes: 1_000_000 });
const encoder = new TextEncoder();
const integer = /^[-+]?(?:0|[1-9][0-9]*)$/;
const decimal = /^[-+]?(?:(?:0|[1-9][0-9]*)\.[0-9]*|\.[0-9]+|(?:0|[1-9][0-9]*))(?:[eE][-+]?[0-9]+)?$/;
const nonfinite = /^[-+]?(?:\.?(?:inf|nan)|infinity)$/i;
const escapes = Object.freeze({ '0': '\0', a: '\x07', b: '\b', t: '\t', n: '\n', v: '\v', f: '\f', r: '\r', e: '\x1b', ' ': ' ', '"': '"', '/': '/', '\\': '\\', N: '\x85', _: '\xa0', L: '\u2028', P: '\u2029' });
function fail(message) { throw new YamlError(message); }
function limits(options = {}) {
  const result = { ...DEFAULT_LIMITS, ...options };
  for (const key of Object.keys(DEFAULT_LIMITS)) if (!Number.isSafeInteger(result[key]) || result[key] < (key === 'maxDepth' ? 0 : 1)) fail(`Invalid ${key} limit`);
  return result;
}
function unicode(text) {
  for (const ch of text) { const code = ch.codePointAt(0); if (code >= 0xd800 && code <= 0xdfff) fail('Unpaired Unicode surrogate'); }
  return text;
}
function inputText(input, policy) {
  if (input instanceof Uint8Array) {
    if (input.byteLength > policy.maxBytes) fail('YAML byte limit exceeded');
    try { input = new TextDecoder('utf-8', { fatal: true }).decode(input); } catch { fail('UTF-8 data required'); }
  }
  if (typeof input !== 'string') throw new TypeError('YAML input must be text or UTF-8 bytes');
  unicode(input);
  if (encoder.encode(input).byteLength > policy.maxBytes) fail('YAML byte limit exceeded');
  if (/[\x00-\x08\x0b\x0c\x0e-\x1f]/.test(input)) fail('Unescaped control character');
  return input.replace(/^\ufeff/, '').replace(/\r\n?/g, '\n');
}
function budget(policy) {
  let nodes = 0;
  return { tick(depth) { if (++nodes > policy.maxNodes || depth > policy.maxDepth) fail('YAML nesting or item limit exceeded'); } };
}
function scalar(text) {
  if (['null', 'Null', 'NULL', '~', ''].includes(text)) return null;
  if (['true', 'True', 'TRUE'].includes(text)) return true;
  if (['false', 'False', 'FALSE'].includes(text)) return false;
  if (nonfinite.test(text)) fail('Nonfinite numbers are not permitted');
  if (integer.test(text)) {
    if (text === '-0') return -0;
    const value = BigInt(text);
    return value >= BigInt(Number.MIN_SAFE_INTEGER) && value <= BigInt(Number.MAX_SAFE_INTEGER) ? Number(value) : value;
  }
  if (decimal.test(text) && /[.eE]/.test(text)) { const value = Number(text); if (!Number.isFinite(value)) fail('Nonfinite numbers are not permitted'); return value; }
  if (/^[!&*%`@]/.test(text)) fail('Tags, anchors, aliases and directives are not supported');
  return text;
}
/** Comment boundaries do not include URL fragments or hashes inside quoted text. */
function stripComment(text) {
  let quote = '', escaped = false;
  for (let i = 0; i < text.length; i++) {
    const ch = text[i];
    if (quote === '"') { if (escaped) escaped = false; else if (ch === '\\') escaped = true; else if (ch === quote) quote = ''; }
    else if (quote === "'") { if (ch === "'") { if (text[i + 1] === "'") i++; else quote = ''; } }
    else if ((ch === '"' || ch === "'") && (i === 0 || /[\s[{,:-]/.test(text[i - 1]))) quote = ch;
    else if (ch === '#' && (i === 0 || /\s/.test(text[i - 1]))) return text.slice(0, i).trimEnd();
  }
  return text.trimEnd();
}
function mappingColon(text) {
  let quote = '', escaped = false, depth = 0;
  for (let i = 0; i < text.length; i++) {
    const ch = text[i];
    if (quote === '"') { if (escaped) escaped = false; else if (ch === '\\') escaped = true; else if (ch === '"') quote = ''; }
    else if (quote === "'") { if (ch === "'") { if (text[i + 1] === "'") i++; else quote = ''; } }
    else if ((ch === '"' || ch === "'") && (i === 0 || /[\s[{,:-]/.test(text[i - 1]))) quote = ch;
    else if ('[{'.includes(ch)) depth++;
    else if (']}'.includes(ch)) depth--;
    else if (ch === ':' && depth === 0 && (i + 1 === text.length || /\s/.test(text[i + 1]))) return i;
  }
  return -1;
}
function put(mapping, key, value) {
  if (typeof key !== 'string') fail('Mapping keys must be strings; quote numeric keys');
  if (key === '<<') fail('Merge keys are not supported');
  if (Object.hasOwn(mapping, key)) fail(`Duplicate mapping key: ${key}`);
  // __proto__ is data, never a setter or a prototype mutation.
  Object.defineProperty(mapping, key, { value, enumerable: true, configurable: true, writable: true });
}
class Flow {
  constructor(text, owner, depth) { this.text = text; this.owner = owner; this.depth = depth; this.pos = 0; }
  skip() {
    while (this.pos < this.text.length) {
      if (/\s/.test(this.text[this.pos])) this.pos++;
      else if (this.text[this.pos] === '#') { const end = this.text.indexOf('\n', this.pos); this.pos = end < 0 ? this.text.length : end + 1; }
      else break;
    }
  }
  quoted() {
    const quote = this.text[this.pos++]; let out = '';
    while (this.pos < this.text.length) {
      let ch = this.text[this.pos++];
      if (ch === quote) { if (quote === "'" && this.text[this.pos] === "'") { out += "'"; this.pos++; continue; } return unicode(out); }
      if (ch === '\r' || ch === '\n') fail('Use a block scalar for multiline strings');
      if (ch === '\\' && quote === '"') {
        if (this.pos >= this.text.length) fail('Unterminated escape'); ch = this.text[this.pos++];
        if (Object.hasOwn(escapes, ch)) out += escapes[ch];
        else if ('xuU'.includes(ch)) {
          const width = { x: 2, u: 4, U: 8 }[ch], digits = this.text.slice(this.pos, this.pos + width);
          if (digits.length !== width || !/^[0-9a-fA-F]+$/.test(digits)) fail('Invalid Unicode escape');
          this.pos += width; const value = Number.parseInt(digits, 16); if (value > 0x10ffff) fail('Invalid Unicode code point'); out += String.fromCodePoint(value);
        } else fail('Unknown string escape');
      } else { if (ch.charCodeAt(0) < 32 && ch !== '\t') fail('Unescaped control character'); out += ch; }
    }
    fail('Unterminated quoted string');
  }
  value(depth = this.depth, key = false, flow = false) {
    this.owner.tick(depth); this.skip(); if (this.pos >= this.text.length) fail('Missing flow value');
    const ch = this.text[this.pos];
    if (ch === '"' || ch === "'") return this.quoted();
    if (ch === '[' || ch === '{') {
      this.pos++; const mapping = ch === '{', close = mapping ? '}' : ']', result = mapping ? {} : [];
      this.skip(); if (this.text[this.pos] === close) { this.pos++; return result; }
      while (true) {
        const item = this.value(depth + 1, mapping, true);
        if (mapping) {
          this.skip(); if (this.text[this.pos++] !== ':') fail('Expected a mapping colon');
          put(result, item, this.value(depth + 1, false, true));
        } else result.push(item);
        this.skip(); if (this.pos >= this.text.length) fail('Unterminated flow collection');
        const delimiter = this.text[this.pos++]; if (delimiter === close) return result;
        if (delimiter !== ',') fail('Expected flow comma or collection end');
        this.skip(); if (this.text[this.pos] === close) { this.pos++; return result; }
      }
    }
    const start = this.pos;
    while (this.pos < this.text.length) {
      const char = this.text[this.pos];
      if (flow && ',]}'.includes(char) || key && char === ':' || char === '#' && (this.pos === start || /\s/.test(this.text[this.pos - 1]))) break;
      this.pos++;
    }
    const token = this.text.slice(start, this.pos).trim(); if (!token) fail('Missing scalar');
    if (/:\s|[\r\n]/.test(token)) fail('Ambiguous plain scalar; quote it or use a block scalar');
    if (key && token === '<<') fail('Merge keys are not supported');
    return scalar(token);
  }
}
class Reader {
  constructor(text, owner) { this.lines = text.split('\n'); this.index = 0; this.owner = owner; }
  tick(depth) { this.owner.tick(depth); }
  peek() {
    while (this.index < this.lines.length) {
      const raw = this.lines[this.index], indentation = raw.match(/^ */)[0].length;
      if (/\t/.test(raw.match(/^\s*/)[0])) fail(`Line ${this.index + 1}: tabs cannot indent YAML`);
      const content = stripComment(raw.slice(indentation)); if (!content) { this.index++; continue; }
      return [indentation, content];
    }
    return null;
  }
  inline(text, depth) {
    // Empty collections are complete on this line. Avoid copying the remaining
    // document for every empty field in a large catalog.
    if (/^[\[{]/.test(text) && text !== '[]' && text !== '{}') {
      const source = [text, ...this.lines.slice(this.index)].join('\n'), parser = new Flow(source, this, depth), value = parser.value();
      const used = source.slice(0, parser.pos).split('\n').length - 1, tail = source.slice(parser.pos).split('\n', 1)[0];
      if (stripComment(tail).trim()) fail('Unexpected text after flow value'); this.index += used; return value;
    }
    const parser = new Flow(text, this, depth), value = parser.value(); parser.skip();
    if (parser.pos !== text.length) fail('Unexpected text after scalar'); return value;
  }
  blockString(header, indent) {
    if (!/^(?:[|>][1-9]?[+-]?|[|>][+-][1-9]?)$/.test(header)) fail('Invalid block scalar header');
    const digit = header.match(/[1-9]/)?.[0], chomp = header.includes('+') ? '+' : header.includes('-') ? '-' : '';
    let contentIndent = digit ? indent + Number(digit) : null, cursor = this.index;
    while (cursor < this.lines.length) {
      const raw = this.lines[cursor];
      if (raw.trim()) { const current = raw.match(/^ */)[0].length; if (current <= indent) break; contentIndent ??= current; if (current < contentIndent) break; }
      cursor++;
    }
    contentIndent ??= indent + 2;
    const rows = this.lines.slice(this.index, cursor).map(raw => raw.slice(contentIndent));
    if (cursor === this.lines.length && rows.length && this.lines.at(-1) === '') rows.pop(); this.index = cursor;
    let text = '';
    if (header[0] === '|') text = rows.join('\n') + (rows.length ? '\n' : '');
    else for (let i = 0; i < rows.length; i++) {
      const row = rows[i], next = rows[i + 1]; text += row;
      if (i + 1 === rows.length) text += '\n';
      else if (row && next && !row.startsWith(' ') && !next.startsWith(' ')) text += ' ';
      else if (!row && next && i > 0 && rows[i - 1] && !rows[i - 1].startsWith(' ')) { /* Fold one paragraph break once. */ }
      else text += '\n';
    }
    return chomp === '+' ? text : text.replace(/\n+$/, '') + (chomp !== '-' && rows.some(row => row.length) ? '\n' : '');
  }
  child(rest, indent, depth) {
    if (/^[|>]/.test(rest)) { this.tick(depth); return this.blockString(rest, indent); }
    if (rest) return this.inline(rest, depth);
    const following = this.peek();
    if (following && (following[0] > indent || following[0] === indent && /^-(?: |$)/.test(following[1]))) return this.block(following[0], depth);
    this.tick(depth); return null;
  }
  mapping(indent, depth, first = null) {
    const result = {};
    while (true) {
      let text;
      if (first !== null) { text = first; first = null; }
      else {
        const row = this.peek(); if (!row || row[0] < indent || row[0] === 0 && ['---', '...'].includes(row[1])) break;
        if (row[0] !== indent) fail(`Line ${this.index + 1}: unexpected indentation`);
        text = row[1]; if (/^-(?: |$)/.test(text)) break; this.index++;
      }
      const position = mappingColon(text); if (position < 0) fail(`Line ${this.index}: expected a mapping entry`);
      const key = this.inline(text.slice(0, position).trim(), depth + 1);
      put(result, key, this.child(text.slice(position + 1).trim(), indent, depth + 1));
    }
    return result;
  }
  block(indent, depth) {
    let row = this.peek(); if (!row) { this.tick(depth); return null; } const text = row[1];
    if (/^-(?: |$)/.test(text)) {
      this.tick(depth);
      const result = [];
      while ((row = this.peek())) {
        if (row[0] < indent) break;
        if (row[0] !== indent || !/^-(?: |$)/.test(row[1])) { if (row[0] > indent) fail(`Line ${this.index + 1}: unexpected list indentation`); break; }
        const rest = row[1].slice(1).trim(); this.index++;
        if (mappingColon(rest) >= 0) { this.tick(depth + 1); result.push(this.mapping(indent + 2, depth + 1, rest)); }
        else result.push(this.child(rest, indent, depth + 1));
      }
      return result;
    }
    if (mappingColon(text) >= 0) { this.tick(depth); return this.mapping(indent, depth); }
    this.index++; return this.child(text, indent, depth);
  }
}
function readDocument(text, owner) {
  const reader = new Reader(text, owner); let first = reader.peek();
  if (first?.[0] === 0 && first[1] === '---') { reader.index++; first = reader.peek(); }
  if (!first) { owner.tick(0); return null; }
  if (first[0] !== 0) fail('Root document must start without indentation');
  if (first[1] === '---') fail('Multiple documents are not permitted in loads');
  if (first[1] === '...') owner.tick(0);
  const value = first[1] === '...' ? null : reader.block(0, 0);
  let tail = reader.peek(); if (tail?.[0] === 0 && tail[1] === '...') { reader.index++; tail = reader.peek(); }
  if (tail !== null) fail(`Line ${reader.index + 1}: unexpected trailing document content`);
  return value;
}
export function loads(input, options = {}) { const policy = limits(options); return readDocument(inputText(input, policy), budget(policy)); }
export function loadAll(input, options = {}) {
  const policy = limits(options), text = inputText(input, policy), owner = budget(policy), documents = []; let rows = [], marked = false;
  const lines = text.split('\n');
  for (let i = 0; i < lines.length; i++) {
    const line = lines[i];
    if (stripComment(line) === '---') { if (marked || rows.some(row => stripComment(row).trim())) documents.push(readDocument(rows.join(''), owner)); rows = []; marked = true; }
    else rows.push(line + (i < lines.length - 1 ? '\n' : ''));
  }
  if (marked || rows.some(row => stripComment(row).trim())) documents.push(readDocument(rows.join(''), owner));
  return documents;
}
function quote(text) {
  if (/[\x00-\x1f\x7f\x85\u2028\u2029]/.test(text)) {
    const escaped = { '"': '\\"', '\\': '\\\\', '\n': '\\n', '\r': '\\r', '\t': '\\t' };
    return '"' + [...text].map(ch => escaped[ch] ?? (/[\x00-\x1f\x7f\x85\u2028\u2029]/.test(ch) ? '\\u' + ch.codePointAt(0).toString(16).padStart(4, '0') : ch)).join('') + '"';
  }
  return "'" + text.replaceAll("'", "''") + "'";
}
function stringScalar(text) {
  unicode(text);
  let plain = !!text && text === text.trim() && !['---', '...', '<<'].includes(text) && !/^[-?:,\[\]{}#&*!|>'"%@`]/.test(text) && !/[\x00-\x1f\x7f\x85\u2028\u2029#\[\]{}]/.test(text) && !text.includes(': ') && !text.endsWith(':');
  if (/^(?:yes|no|on|off|y|n)$/i.test(text) || /^[-+]?(?:[0-9]|\.[0-9])/.test(text)) plain = false;
  if (plain) { try { plain = typeof scalar(text) === 'string'; } catch { plain = false; } }
  return plain ? text : quote(text);
}
function compareCodePoints(a, b) {
  const left = [...a], right = [...b];
  for (let i = 0; i < Math.min(left.length, right.length); i++) {
    const order = left[i].codePointAt(0) - right[i].codePointAt(0); if (order) return order;
  }
  return left.length - right.length;
}
function renderDocument(value, options, owner) {
  const width = options.indent ?? 2; if (!Number.isInteger(width) || width < 1 || width > 8) fail('Indent width must be 1..8');
  const active = new Set(); let scalarBytes = 0;
  const checkedString = text => { unicode(text); scalarBytes += encoder.encode(text).byteLength; if (scalarBytes > options.maxBytes) fail('YAML byte limit exceeded'); return text; };
  function render(item, level, depth) {
    owner.tick(depth); const prefix = ' '.repeat(level);
    if (item === null) return [prefix + 'null'];
    if (typeof item === 'boolean') return [prefix + String(item)];
    if (typeof item === 'bigint') return [prefix + item.toString()];
    if (typeof item === 'number') {
      if (!Number.isFinite(item)) fail('Nonfinite numbers are not permitted');
      let token = Object.is(item, -0) ? '-0.0' : Number.isInteger(item) && !Number.isSafeInteger(item) ? item.toExponential() : String(item);
      token = token.replace(/^([-+]?\d+)(e[-+]?\d+)$/i, '$1.0$2');
      return [prefix + token];
    }
    if (typeof item === 'string') {
      checkedString(item);
      if (depth > 0 && item.includes('\n') && !item.includes('\r') && !/[\x00-\x08\x0b\x0c\x0e-\x1f\x7f\x85\u2028\u2029]/.test(item)) {
        const suffix = item.endsWith('\n\n') || /^\n+$/.test(item) ? '+' : item.endsWith('\n') ? '' : '-', rows = item.split('\n'); if (item.endsWith('\n')) rows.pop();
        return [prefix + '|' + width + suffix, ...rows.map(row => ' '.repeat(level + width) + row)];
      }
      return [prefix + stringScalar(item)];
    }
    if (!item || typeof item !== 'object' || !Array.isArray(item) && ![Object.prototype, null].includes(Object.getPrototypeOf(item))) fail('Unsupported YAML data type');
    if (Object.getOwnPropertySymbols(item).length) fail('Symbol keys are not supported');
    if (active.has(item)) fail('Cyclic data is not permitted'); active.add(item);
    try {
      if (Array.isArray(item)) {
        if (Object.keys(item).length !== item.length) fail('Sparse or decorated arrays are not supported');
        if (!item.length) return [prefix + '[]']; const lines = [];
        for (let i = 0; i < item.length; i++) {
          const descriptor = Object.getOwnPropertyDescriptor(item, String(i)); if (!descriptor || !Object.hasOwn(descriptor, 'value')) fail('Accessors are not YAML data');
          const child = descriptor.value, rows = render(child, level + width, depth + 1);
          // A valid wide document can contain more lines than an engine permits
          // as function arguments. Append iteratively; depth/item/byte limits
          // still apply, independently of the host's argument-count ceiling.
          if (child && typeof child === 'object' && Object.keys(child).length && (Array.isArray(child) || width !== 2)) {
            lines.push(prefix + '-'); for (const row of rows) lines.push(row);
          } else {
            lines.push(prefix + '- ' + rows[0].slice(level + width));
            for (let j = 1; j < rows.length; j++) lines.push(typeof child === 'string' ? rows[j].slice(width) : rows[j]);
          }
        }
        return lines;
      }
      let keys = Object.keys(item); if (options.sortKeys) keys = keys.sort(compareCodePoints); if (!keys.length) return [prefix + '{}']; const lines = [];
      for (const key of keys) {
        owner.tick(depth + 1); if (key === '<<') fail('Merge keys are not supported'); checkedString(key);
        const descriptor = Object.getOwnPropertyDescriptor(item, key); if (!descriptor || !Object.hasOwn(descriptor, 'value')) fail('Accessors are not YAML data');
        const child = descriptor.value, rows = render(child, level + width, depth + 1), renderedKey = stringScalar(key);
        if (child && typeof child === 'object' && Object.keys(child).length) {
          lines.push(prefix + renderedKey + ':'); for (const row of rows) lines.push(row);
        } else {
          lines.push(prefix + renderedKey + ': ' + rows[0].slice(level + width));
          for (let j = 1; j < rows.length; j++) lines.push(rows[j].slice(width));
        }
      }
      return lines;
    } finally { active.delete(item); }
  }
  const text = render(value, 0, 0).join('\n') + '\n'; if (encoder.encode(text).byteLength > options.maxBytes) fail('YAML byte limit exceeded'); return text;
}
export function dumps(value, options = {}) { const policy = limits(options); return renderDocument(value, policy, budget(policy)); }
export function dumpAll(values, options = {}) {
  const policy = limits(options), owner = budget(policy); if (!Array.isArray(values)) throw new TypeError('YAML stream values must be an array');
  let bytes = 0; const documents = values.map(value => { const text = '---\n' + renderDocument(value, policy, owner); bytes += encoder.encode(text).byteLength; if (bytes > policy.maxBytes) fail('YAML byte limit exceeded'); return text; });
  return documents.join('');
}
