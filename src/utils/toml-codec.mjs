// Bounded TOML 1.0 data subset shared by browsers and Node. Never evaluates input.
export class TomlError extends Error {
  constructor(message, options) {
    super(message, options);
    this.name = 'TomlError';
  }
}

export const DEFAULT_LIMITS = Object.freeze({ maxBytes: 4194304, maxDepth: 32, maxNodes: 200000 });
const encoder = new TextEncoder();
const forbiddenKeys = new Set(['__proto__', 'constructor', 'prototype']);
const decimalInteger = /^[+-]?(?:0|[1-9](?:_?[0-9])*)$/;
const radixInteger = /^(?:0x[0-9a-fA-F](?:_?[0-9a-fA-F])*|0o[0-7](?:_?[0-7])*|0b[01](?:_?[01])*)$/;
const float = /^[+-]?(?:0|[1-9](?:_?[0-9])*)(?:\.[0-9](?:_?[0-9])*(?:[eE][+-]?[0-9](?:_?[0-9])*)?|[eE][+-]?[0-9](?:_?[0-9])*)$/;
const dateOrTime = /^(?:[0-9]{4}-[0-9]{2}-[0-9]{2}(?:[Tt ][0-9]{2}:[0-9]{2}:[0-9]{2}(?:\.[0-9]+)?(?:[Zz]|[+-][0-9]{2}:[0-9]{2})?)?|[0-9]{2}:[0-9]{2}:[0-9]{2}(?:\.[0-9]+)?)$/;
const escapes = { b: '\b', t: '\t', n: '\n', f: '\f', r: '\r', '"': '"', '\\': '\\' };

function fail(message) {
  throw new TomlError(message);
}

function limits(options) {
  const result = {};
  for (const [key, fallback] of Object.entries(DEFAULT_LIMITS)) {
    const value = options?.[key] === undefined ? fallback : options[key];
    if (!Number.isSafeInteger(value) || value < 0) fail('Invalid ' + key + ' limit');
    result[key] = value;
  }
  return result;
}

function budget(policy) {
  let nodes = 0;
  return (depth) => {
    if (depth > policy.maxDepth) fail('TOML depth limit exceeded');
    if (++nodes > policy.maxNodes) fail('TOML node limit exceeded');
  };
}

function checkUnicode(text) {
  if (/\p{Surrogate}/u.test(text)) fail('Unpaired Unicode surrogate');
}

function checkKey(key) {
  checkUnicode(key);
  if (forbiddenKeys.has(key)) fail('Forbidden TOML key: ' + key);
}

function checkBytes(text, maxBytes) {
  if (text.length > maxBytes || encoder.encode(text).length > maxBytes) fail('TOML byte limit exceeded');
}

function inputText(input, policy) {
  if (input instanceof Uint8Array) {
    if (input.byteLength > policy.maxBytes) fail('TOML byte limit exceeded');
    try {
      input = new TextDecoder('utf-8', { fatal: true, ignoreBOM: true }).decode(input);
    } catch {
      fail('Invalid UTF-8');
    }
  }
  if (typeof input !== 'string') fail('TOML input must be text or UTF-8 bytes');
  checkBytes(input, policy.maxBytes);
  checkUnicode(input);
  if (input.startsWith('\ufeff')) fail('A leading BOM is not supported');
  if (/\r(?!\n)/.test(input)) fail('Lone carriage return');
  if (/[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]/.test(input)) fail('Unescaped control character');
  return input.replace(/\r\n/g, '\n');
}

function scalar(token) {
  if (token === 'true' || token === 'false') return token === 'true';
  if (/^[+-]?(?:nan|inf)$/.test(token)) fail('TOML non-finite numbers are not supported');
  if (dateOrTime.test(token)) fail('TOML date and time values are not supported');
  if (decimalInteger.test(token) || radixInteger.test(token)) {
    const number = Number(token.replaceAll('_', ''));
    if (!Number.isSafeInteger(number)) fail('TOML integer exceeds the 2^53 safe range');
    return number === 0 ? 0 : number;
  }
  if (float.test(token)) {
    const number = Number(token.replaceAll('_', ''));
    if (!Number.isFinite(number)) fail('TOML non-finite numbers are not supported');
    return number;
  }
  fail('Invalid TOML value');
}

class Reader {
  constructor(text, policy) {
    this.text = text;
    this.pos = 0;
    this.tick = budget(policy);
    this.namespaces = new WeakMap();
    this.root = this.table(1, 'root');
  }

  take(token) {
    if (!this.text.startsWith(token, this.pos)) return false;
    this.pos += token.length;
    return true;
  }

  expect(token) {
    if (!this.take(token)) fail('Expected ' + token + ' in TOML');
  }

  space() {
    while (this.text[this.pos] === ' ' || this.text[this.pos] === '\t') this.pos++;
  }

  comment() {
    if (this.text[this.pos] === '#') {
      const end = this.text.indexOf('\n', this.pos);
      this.pos = end < 0 ? this.text.length : end;
    }
  }

  trivia() {
    do {
      this.space();
      this.comment();
    } while (this.take('\n'));
  }

  escape(multiline) {
    const ch = this.text[this.pos++];
    if (Object.hasOwn(escapes, ch)) return escapes[ch];
    if (ch === 'u' || ch === 'U') {
      const width = ch === 'u' ? 4 : 8;
      const digits = this.text.slice(this.pos, this.pos + width);
      if (digits.length !== width || !/^[0-9a-fA-F]+$/.test(digits)) fail('Invalid Unicode escape');
      this.pos += width;
      const code = Number.parseInt(digits, 16);
      if (code > 0x10ffff || (code >= 0xd800 && code <= 0xdfff)) fail('Invalid Unicode scalar value');
      return String.fromCodePoint(code);
    }
    if (multiline && (ch === '\n' || ch === ' ' || ch === '\t')) {
      if (ch !== '\n') {
        this.space();
        this.expect('\n');
      }
      do { this.space(); } while (this.take('\n'));
      return '';
    }
    fail('Invalid TOML string escape');
  }

  quoted(allowMultiline) {
    const quote = this.text[this.pos++];
    const multiline = allowMultiline && this.take(quote.repeat(2));
    if (multiline) this.take('\n');
    let out = '';
    let start = this.pos;
    while (this.pos < this.text.length) {
      const ch = this.text[this.pos++];
      if (ch === quote) {
        if (!multiline) return out + this.text.slice(start, this.pos - 1);
        const end = this.pos - 1;
        if (this.take(quote.repeat(2))) {
          if (this.take(quote)) this.take(quote);
          return out + this.text.slice(start, end) + quote.repeat(this.pos - end - 3);
        }
      } else if (ch === '\\' && quote === '"') {
        out += this.text.slice(start, this.pos - 1) + this.escape(multiline);
        start = this.pos;
      } else if (ch === '\n' && !multiline) {
        fail('Newline in a single-line TOML string');
      }
    }
    fail('Unterminated TOML string');
  }

  keyPath(maxSegments) {
    const path = [];
    do {
      this.space();
      const ch = this.text[this.pos];
      let key;
      if (ch === '"' || ch === "'") {
        key = this.quoted(false);
      } else {
        const start = this.pos;
        while (this.pos < this.text.length && /[A-Za-z0-9_-]/.test(this.text[this.pos])) this.pos++;
        if (this.pos === start) fail('Expected TOML key');
        key = this.text.slice(start, this.pos);
      }
      checkKey(key);
      path.push(key);
      if (path.length > maxSegments) fail('TOML depth limit exceeded');
      this.space();
    } while (this.take('.'));
    return path;
  }

  table(depth, kind) {
    this.tick(depth);
    const table = {};
    this.namespaces.set(table, { depth, kind });
    return table;
  }

  insert(parent, key, value) {
    Object.defineProperty(parent, key, { value, writable: true, enumerable: true, configurable: true });
    return value;
  }

  parent(table, path, mode) {
    for (let i = 0; i < path.length - 1; i++) {
      const key = path[i];
      if (!Object.hasOwn(table, key)) {
        const kind = mode === 'header' ? 'implicit' : 'dotted';
        this.insert(table, key, this.table(this.namespaces.get(table).depth + 1, kind));
      }
      let child = table[key];
      const kind = this.namespaces.get(child)?.kind;
      if (mode === 'header' && kind === 'array-of-tables') {
        child = child.at(-1);
      } else {
        if (kind === undefined || kind === 'inline' || kind === 'array-of-tables'
          || (mode === 'assignment' && kind === 'explicit')) fail('Cannot extend TOML key: ' + key);
        if (mode === 'assignment') this.namespaces.get(child).kind = 'dotted';
      }
      table = child;
    }
    return table;
  }

  header() {
    this.expect('[');
    const array = this.take('[');
    const path = this.keyPath(this.maxDepth);
    this.expect(array ? ']]' : ']');
    const parent = this.parent(this.root, path, 'header');
    const key = path.at(-1);
    const depth = this.namespaces.get(parent).depth + 1;
    let value = Object.hasOwn(parent, key) ? parent[key] : undefined;
    if (array) {
      if (value === undefined) {
        this.tick(depth);
        value = this.insert(parent, key, []);
        this.namespaces.set(value, { kind: 'array-of-tables' });
      }
      if (this.namespaces.get(value)?.kind !== 'array-of-tables') fail('Cannot redefine TOML key: ' + key);
      const item = this.table(depth + 1, 'explicit');
      value.push(item);
      return item;
    }
    if (value === undefined) return this.insert(parent, key, this.table(depth, 'explicit'));
    const namespace = this.namespaces.get(value);
    if (namespace?.kind !== 'implicit') fail('Cannot redefine TOML key: ' + key);
    namespace.kind = 'explicit';
    return value;
  }

  assignment(table) {
    const depth = this.namespaces.get(table).depth;
    const path = this.keyPath(this.maxDepth - depth + 1);
    this.expect('=');
    this.space();
    const parent = this.parent(table, path, 'assignment');
    const key = path.at(-1);
    if (Object.hasOwn(parent, key)) fail('Duplicate TOML key: ' + key);
    this.insert(parent, key, this.value(this.namespaces.get(parent).depth));
  }

  array(depth) {
    const result = [];
    this.trivia();
    while (!this.take(']')) {
      result.push(this.value(depth));
      this.trivia();
      if (this.take(']')) break;
      this.expect(',');
      this.trivia();
    }
    return result;
  }

  inline(depth) {
    const result = this.table(depth, 'inline');
    this.space();
    if (this.take('}')) return result;
    do {
      this.assignment(result);
      this.space();
      if (this.take('}')) return result;
      this.expect(',');
      this.space();
    } while (this.pos < this.text.length);
    fail('Unterminated inline table');
  }

  token() {
    const start = this.pos;
    const scan = () => {
      while (this.pos < this.text.length && !' \t\n,#]}'.includes(this.text[this.pos])) this.pos++;
    };
    scan();
    // A single ASCII space may separate the date and time in a date-time value.
    if (this.text[this.pos] === ' ' && /^[0-9]{4}-[0-9]{2}-[0-9]{2}$/.test(this.text.slice(start, this.pos))
      && /^[0-9]{2}:/.test(this.text.slice(this.pos + 1, this.pos + 4))) {
      this.pos++;
      scan();
    }
    return this.text.slice(start, this.pos);
  }

  value(depth) {
    if (this.take('{')) return this.inline(depth + 1);
    if (this.take('[')) {
      this.tick(depth + 1);
      return this.array(depth + 1);
    }
    this.tick(depth);
    const ch = this.text[this.pos];
    if (ch === '"' || ch === "'") return this.quoted(true);
    return scalar(this.token());
  }

  read(maxDepth) {
    this.maxDepth = maxDepth;
    let table = this.root;
    this.trivia();
    while (this.pos < this.text.length) {
      if (this.text[this.pos] === '[') table = this.header();
      else this.assignment(table);
      this.space();
      this.comment();
      if (this.pos === this.text.length) break;
      this.expect('\n');
      this.trivia();
    }
    return this.root;
  }
}

function plainTable(value) {
  if (!value || typeof value !== 'object' || Array.isArray(value)) return false;
  const prototype = Object.getPrototypeOf(value);
  return prototype === Object.prototype || prototype === null;
}

function dataProperty(value, key) {
  const descriptor = Object.getOwnPropertyDescriptor(value, key);
  if (!descriptor || !Object.hasOwn(descriptor, 'value')) fail('Sparse arrays and accessor properties are not supported');
  return descriptor.value;
}

function numberText(value) {
  if (!Number.isFinite(value)) fail('TOML non-finite numbers are not supported');
  if (Object.is(value, -0)) return '-0.0';
  if (Number.isSafeInteger(value)) return String(value);
  const text = String(value);
  return /[.eE]/.test(text) ? text : text + '.0';
}

function normalized(value, policy) {
  if (!plainTable(value)) fail('TOML root must be a plain object');
  const tick = budget(policy);
  const active = new Set();
  function visit(item, depth) {
    const array = Array.isArray(item);
    const table = plainTable(item);
    tick(array || table ? depth + 1 : depth);
    if (typeof item === 'string') {
      checkUnicode(item);
      checkBytes(item, policy.maxBytes);
      return item;
    }
    if (typeof item === 'number' || typeof item === 'boolean') return item;
    if (item === null || item === undefined) fail('TOML arrays cannot contain null or undefined');
    if ((!table && !array) || (array && Object.getPrototypeOf(item) !== Array.prototype)) {
      fail('Unsupported TOML data type');
    }
    if (active.has(item)) fail('Cyclic TOML data is not supported');
    active.add(item);
    try {
      const keys = Reflect.ownKeys(item);
      if (keys.some(key => typeof key === 'symbol')) fail('Symbol keys are not supported');
      if (array) {
        if (keys.length !== item.length + 1) fail('Sparse or decorated arrays are not supported');
        if (item.length >= policy.maxNodes) fail('TOML node limit exceeded');
        return Array.from({ length: item.length }, (_, index) => visit(dataProperty(item, String(index)), depth + 1));
      }
      const pairs = new Map();
      for (const key of keys) {
        checkKey(key);
        const child = dataProperty(item, key);
        if (child !== null && child !== undefined) {
          checkBytes(key, policy.maxBytes);
          pairs.set(key, visit(child, depth + 1));
        }
      }
      return pairs;
    } finally {
      active.delete(item);
    }
  }
  return visit(value, 0);
}

function quote(text, multiline = false) {
  const content = text.replace(/["\\\x00-\x1f\x7f]/g, (ch) => {
    if (ch === '"' || ch === '\\') return '\\' + ch;
    if (multiline && ch === '\n') return ch;
    return '\\u' + ch.charCodeAt(0).toString(16).toUpperCase().padStart(4, '0');
  });
  return multiline ? '"""\n' + content + '"""' : '"' + content + '"';
}

function keyText(key) {
  return key && !/[^A-Za-z0-9_-]/.test(key) ? key : quote(key);
}

function render(root, maxBytes) {
  const chunks = [];
  let bytes = 0;
  function emit(text) {
    bytes += encoder.encode(text).length;
    if (bytes > maxBytes) fail('TOML byte limit exceeded');
    chunks.push(text);
  }

  function inline(item) {
    if (item instanceof Map) {
      if (item.size === 0) {
        emit('{}');
        return;
      }
      let separator = '{ ';
      for (const [key, value] of item) {
        emit(separator + keyText(key) + ' = ');
        inline(value);
        separator = ', ';
      }
      emit(' }');
    } else if (Array.isArray(item)) {
      emit('[');
      for (let i = 0; i < item.length; i++) {
        if (i > 0) emit(', ');
        inline(item[i]);
      }
      emit(']');
    } else if (typeof item === 'string') {
      emit(quote(item, item.includes('\n')));
    } else {
      emit(typeof item === 'number' ? numberText(item) : String(item));
    }
  }

  function header(text) {
    if (chunks.length > 0) emit('\n');
    emit(text + '\n');
  }

  function table(entries, path) {
    const tables = [];
    const arrays = [];
    for (const [key, item] of entries) {
      const segment = keyText(key);
      if (item instanceof Map && item.size > 0) tables.push([segment, item]);
      else if (Array.isArray(item) && item.length > 0 && item.every(value => value instanceof Map)) {
        arrays.push([segment, item]);
      } else {
        emit(segment + ' = ');
        inline(item);
        emit('\n');
      }
    }
    for (const [segment, item] of tables) {
      const dotted = path ? path + '.' + segment : segment;
      header('[' + dotted + ']');
      table(item, dotted);
    }
    for (const [segment, items] of arrays) {
      const dotted = path ? path + '.' + segment : segment;
      for (const item of items) {
        header('[[' + dotted + ']]');
        table(item, dotted);
      }
    }
  }

  table(root, '');
  return chunks.join('');
}

export function loads(input, options) {
  try {
    const policy = limits(options);
    return new Reader(inputText(input, policy), policy).read(policy.maxDepth);
  } catch (error) {
    if (error instanceof TomlError) throw error;
    throw new TomlError('Unable to read TOML data', { cause: error });
  }
}

export function dumps(value, options) {
  try {
    const policy = limits(options);
    return render(normalized(value, policy), policy.maxBytes);
  } catch (error) {
    if (error instanceof TomlError) throw error;
    throw new TomlError('Unable to write TOML data', { cause: error });
  }
}
