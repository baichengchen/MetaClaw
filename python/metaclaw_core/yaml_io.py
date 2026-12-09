"""Dependency-free YAML data reader/writer and atomic file import/export.

Implements the explicitly bounded data subset in docs/architecture/yaml-data-format.md.
No object construction, aliases, tags, duplicate keys or nonfinite numbers.
"""
from __future__ import annotations

import math
import json
import os
from pathlib import Path
import re
import tempfile

MAX_BYTES = 16 * 1024 * 1024
MAX_DEPTH = 64
MAX_NODES = 1_000_000
_INT = re.compile(r'[-+]?(?:0|[1-9][0-9]*)\Z')
_FLOAT = re.compile(r'[-+]?(?:(?:0|[1-9][0-9]*)\.[0-9]*|\.[0-9]+|(?:0|[1-9][0-9]*))(?:[eE][-+]?[0-9]+)?\Z')
_NONFINITE = re.compile(r'[-+]?(?:\.?(?:inf|nan)|infinity)\Z', re.I)
_SURROGATE = re.compile('[\ud800-\udfff]')
_NOT_JSON_FLOW = object()
_ESCAPES = {'0': '\0', 'a': '\a', 'b': '\b', 't': '\t', 'n': '\n', 'v': '\v',
            'f': '\f', 'r': '\r', 'e': '\x1b', ' ': ' ', '"': '"', '/': '/', '\\': '\\',
            'N': '\x85', '_': '\xa0', 'L': '\u2028', 'P': '\u2029'}


class YamlError(ValueError):
    """Malformed, ambiguous or out-of-policy YAML data."""


def _scalar(text):
    if text in ('null', 'Null', 'NULL', '~', ''):
        return None
    if text in ('true', 'True', 'TRUE'):
        return True
    if text in ('false', 'False', 'FALSE'):
        return False
    if _NONFINITE.fullmatch(text):
        raise YamlError('Nonfinite numbers are not permitted')
    if _INT.fullmatch(text):
        if text == '-0':
            return -0.0
        try:
            return int(text)
        except ValueError as exc:
            raise YamlError('Integer exceeds parser limits') from exc
    if _FLOAT.fullmatch(text) and any(c in text for c in '.eE'):
        result = float(text)
        if not math.isfinite(result):
            raise YamlError('Nonfinite numbers are not permitted')
        return result
    if text.startswith(('!', '&', '*', '%', '`', '@')):
        raise YamlError('Tags, anchors, aliases and directives are not supported')
    return text


# Exact fast paths for the character scanners below (identical results/errors).
_CONTROL = re.compile(r'[\x00-\x08\x0b\x0c\x0e-\x1f]')
_COLON_CANDIDATE = re.compile(r':(?:\s|\Z)')
_RUNS = {'"': re.compile(r'[^"\\\x00-\x08\x0a-\x1f]+'), "'": re.compile(r"[^'\x00-\x08\x0a-\x1f]+")}


def _comment(text):
    """Strip only comments outside quotes; # in a URL/string is preserved."""
    if '#' not in text:
        return text.rstrip()
    quote, escaped, index = None, False, 0
    while index < len(text):
        char = text[index]
        if quote == '"':
            if escaped:
                escaped = False
            elif char == '\\':
                escaped = True
            elif char == quote:
                quote = None
        elif quote == "'":
            if char == "'":
                if index+1 < len(text) and text[index+1] == "'":
                    index += 1
                else:
                    quote = None
        elif char in ('"', "'") and (index == 0 or text[index-1].isspace() or text[index-1] in '[{,:-'):
            quote = char
        elif char == '#' and (index == 0 or text[index-1].isspace()):
            return text[:index].rstrip()
        index += 1
    return text.rstrip()


def _colon(text):
    if not _COLON_CANDIDATE.search(text):
        return -1
    quote, escaped, depth, index = None, False, 0, 0
    while index < len(text):
        char = text[index]
        if quote == '"':
            if escaped:
                escaped = False
            elif char == '\\':
                escaped = True
            elif char == '"':
                quote = None
        elif quote == "'":
            if char == "'":
                if index+1 < len(text) and text[index+1] == "'":
                    index += 1
                else:
                    quote = None
        elif char in ('"', "'") and (index == 0 or text[index-1].isspace() or text[index-1] in '[{,:-'):
            quote = char
        elif char in '[{':
            depth += 1
        elif char in ']}':
            depth -= 1
        elif char == ':' and depth == 0 and (index+1 == len(text) or text[index+1].isspace()):
            return index
        index += 1
    return -1


class _Flow:
    def __init__(self, text, owner, depth):
        self.text, self.owner, self.depth, self.pos = text, owner, depth, 0

    def skip(self):
        while self.pos < len(self.text):
            if self.text[self.pos].isspace():
                self.pos += 1
            elif self.text[self.pos] == '#':
                end = self.text.find('\n', self.pos)
                self.pos = len(self.text) if end < 0 else end+1
            else:
                break

    def quoted(self):
        quote = self.text[self.pos]
        self.pos += 1
        out = []
        run = _RUNS[quote].match
        while self.pos < len(self.text):
            ordinary = run(self.text, self.pos)
            if ordinary:
                out.append(ordinary.group())
                self.pos = ordinary.end()
                continue
            char = self.text[self.pos]
            self.pos += 1
            if char == quote:
                if quote == "'" and self.pos < len(self.text) and self.text[self.pos] == "'":
                    out.append("'")
                    self.pos += 1
                    continue
                value = ''.join(out)
                # Escaped surrogate pairs from legacy flow documents become one
                # Unicode scalar; an unmatched surrogate is never retained.
                try:
                    return value.encode('utf-16-le', 'surrogatepass').decode('utf-16-le')
                except UnicodeError as exc:
                    raise YamlError('Unpaired Unicode surrogate') from exc
            if char in '\r\n':
                raise YamlError('Use a block scalar for multiline strings')
            if char == '\\' and quote == '"':
                if self.pos >= len(self.text):
                    raise YamlError('Unterminated escape')
                char = self.text[self.pos]
                self.pos += 1
                if char in _ESCAPES:
                    out.append(_ESCAPES[char])
                elif char in 'xuU':
                    width = {'x': 2, 'u': 4, 'U': 8}[char]
                    digits = self.text[self.pos:self.pos+width]
                    if len(digits) != width or not re.fullmatch('[0-9a-fA-F]+', digits):
                        raise YamlError('Invalid Unicode escape')
                    self.pos += width
                    try:
                        out.append(chr(int(digits, 16)))
                    except ValueError as exc:
                        raise YamlError('Invalid Unicode code point') from exc
                else:
                    raise YamlError('Unknown string escape')
            else:
                if ord(char) < 32 and char != '\t':
                    raise YamlError('Unescaped control character')
                out.append(char)
        raise YamlError('Unterminated quoted string')

    def value(self, depth=None, *, key=False, flow=False):
        depth = self.depth if depth is None else depth
        self.owner.tick(depth)
        self.skip()
        if self.pos >= len(self.text):
            raise YamlError('Missing flow value')
        char = self.text[self.pos]
        if char in ('"', "'"):
            return self.quoted()
        if char in '[{':
            self.pos += 1
            mapping = char == '{'
            close = '}' if mapping else ']'
            result = {} if mapping else []
            self.skip()
            if self.pos < len(self.text) and self.text[self.pos] == close:
                self.pos += 1
                return result
            while True:
                item = self.value(depth+1, key=mapping, flow=True)
                if mapping:
                    if not isinstance(item, str):
                        raise YamlError('Mapping keys must be strings')
                    self.skip()
                    if self.pos >= len(self.text) or self.text[self.pos] != ':':
                        raise YamlError('Expected a mapping colon')
                    self.pos += 1
                    if item in result:
                        raise YamlError('Duplicate mapping key: '+item)
                    result[item] = self.value(depth+1, flow=True)
                else:
                    result.append(item)
                self.skip()
                if self.pos >= len(self.text):
                    raise YamlError('Unterminated flow collection')
                delimiter = self.text[self.pos]
                self.pos += 1
                if delimiter == close:
                    return result
                if delimiter != ',':
                    raise YamlError('Expected flow comma or collection end')
                self.skip()
                if self.pos < len(self.text) and self.text[self.pos] == close:
                    self.pos += 1
                    return result
        start = self.pos
        while self.pos < len(self.text):
            char = self.text[self.pos]
            if flow and char in ',]}' or key and char == ':' or char == '#' and (self.pos == start or self.text[self.pos-1].isspace()):
                break
            self.pos += 1
        token = self.text[start:self.pos].strip()
        if not token:
            raise YamlError('Missing scalar')
        if ': ' in token or '\n' in token or '\r' in token:
            raise YamlError('Ambiguous plain scalar; quote it or use a block scalar')
        if token == '<<' and key:
            raise YamlError('Merge keys are not supported')
        return _scalar(token)


class _Reader:
    def __init__(self, text, max_depth, max_nodes):
        self.lines = text.replace('\r\n', '\n').replace('\r', '\n').split('\n')
        self.index, self.nodes, self.max_depth, self.max_nodes = 0, 0, max_depth, max_nodes

    def tick(self, depth):
        self.nodes += 1
        if depth > self.max_depth or self.nodes > self.max_nodes:
            raise YamlError('YAML nesting or item limit exceeded')

    def peek(self):
        while self.index < len(self.lines):
            raw = self.lines[self.index]
            indentation = len(raw)-len(raw.lstrip(' '))
            if '\t' in raw[:len(raw)-len(raw.lstrip())]:
                raise YamlError(f'Line {self.index+1}: tabs cannot indent YAML')
            content = _comment(raw[indentation:])
            if not content:
                self.index += 1
                continue
            return indentation, content
        return None

    def inline(self, text, depth):
        # Empty collections do not need a copy of the remaining document.
        if text.startswith(('[', '{')) and text not in ('[]', '{}'):
            # Flow data may span lines; the lexer consumes the complete value.
            source = '\n'.join([text, *self.lines[self.index:]])
            parser = _Flow(source, self, depth)
            value = parser.value()
            used = source[:parser.pos].count('\n')
            tail = source[parser.pos:].split('\n', 1)[0]
            if _comment(tail).strip():
                raise YamlError('Unexpected text after flow value')
            self.index += used
            return value
        parser = _Flow(text, self, depth)
        value = parser.value()
        parser.skip()
        if parser.pos != len(text):
            raise YamlError('Unexpected text after scalar')
        return value

    def block_string(self, header, indent):
        match = re.fullmatch(r'([|>])([1-9]?)([+-]?)|([|>])([+-])([1-9]?)', header)
        if not match:
            raise YamlError('Invalid block scalar header')
        style = header[0]
        chomp = '+' if '+' in header else '-' if '-' in header else ''
        digit = next((int(c) for c in header if c.isdigit()), None)
        content_indent = indent+digit if digit else None
        cursor = self.index
        while cursor < len(self.lines):
            raw = self.lines[cursor]
            if raw.strip():
                current = len(raw)-len(raw.lstrip(' '))
                if current <= indent:
                    break
                if content_indent is None:
                    content_indent = current
                if current < content_indent:
                    break
            cursor += 1
        content_indent = content_indent or indent+2
        rows = [raw[content_indent:] for raw in self.lines[self.index:cursor]]
        # split('\n') produces a final sentinel, not an extra physical line.
        if cursor == len(self.lines) and rows and self.lines[-1] == '':
            rows.pop()
        self.index = cursor
        if style == '|':
            text = '\n'.join(rows)+('\n' if rows else '')
        else:
            pieces = []
            for i, row in enumerate(rows):
                pieces.append(row)
                if i+1 == len(rows):
                    pieces.append('\n')
                elif row and rows[i+1] and not row.startswith(' ') and not rows[i+1].startswith(' '):
                    pieces.append(' ')
                elif not row and rows[i+1] and i > 0 and rows[i-1] and not rows[i-1].startswith(' '):
                    # One empty line contributes one paragraph break, not two.
                    pass
                else:
                    pieces.append('\n')
            text = ''.join(pieces)
        return text if chomp == '+' else text.rstrip('\n')+('\n' if chomp != '-' and rows else '')

    def child(self, rest, indent, depth):
        if rest.startswith(('|', '>')):
            self.tick(depth)
            return self.block_string(rest, indent)
        if rest:
            return self.inline(rest, depth)
        following = self.peek()
        if following and (following[0] > indent or following[0] == indent and (following[1] == '-' or following[1].startswith('- '))):
            return self.block(following[0], depth)
        self.tick(depth)
        return None

    def mapping(self, indent, depth, first=None):
        result = {}
        while True:
            if first is not None:
                text, first = first, None
            else:
                row = self.peek()
                if row is None or row[0] < indent:
                    break
                if row[0] != indent:
                    raise YamlError(f'Line {self.index+1}: unexpected indentation')
                text = row[1]
                if indent == 0 and text in ('---', '...'):
                    break
                if text == '-' or text.startswith('- '):
                    break
                self.index += 1
            position = _colon(text)
            if position < 0:
                raise YamlError(f'Line {self.index}: expected a mapping entry')
            raw_key = text[:position].strip()
            if raw_key == '<<':
                raise YamlError('Merge keys are not supported')
            key = self.inline(raw_key, depth+1)
            if not isinstance(key, str):
                raise YamlError('Mapping keys must be strings; quote numeric keys')
            if key in result:
                raise YamlError('Duplicate mapping key: '+key)
            result[key] = self.child(text[position+1:].strip(), indent, depth+1)
        return result

    def block(self, indent, depth):
        row = self.peek()
        if row is None:
            return None
        text = row[1]
        if text == '-' or text.startswith('- '):
            self.tick(depth)
            result = []
            while True:
                row = self.peek()
                if row is None or row[0] < indent:
                    break
                if row[0] != indent or not (row[1] == '-' or row[1].startswith('- ')):
                    if row[0] > indent:
                        raise YamlError(f'Line {self.index+1}: unexpected list indentation')
                    break
                rest = row[1][1:].strip()
                self.index += 1
                if _colon(rest) >= 0:
                    self.tick(depth+1)
                    result.append(self.mapping(indent+2, depth+1, first=rest))
                else:
                    result.append(self.child(rest, indent, depth+1))
            return result
        if _colon(text) >= 0:
            self.tick(depth)
            return self.mapping(indent, depth)
        self.index += 1
        return self.child(text, indent, depth)


def _json_flow(text, max_depth, max_nodes):
    """Accelerate only the JSON-compatible subset of legacy YAML flow data.

    This is an internal reader implementation, never an output format or an
    external-interface exemption. Unsupported JSON syntax falls back to the
    YAML lexer; successfully parsed values retain the same YAML data guards.
    """
    candidate=text.lstrip('\r\n')
    if not candidate.startswith(('{','[')):
        return _NOT_JSON_FLOW
    def mapping(pairs):
        result={}
        for key,value in pairs:
            if key in result:raise YamlError('Duplicate mapping key: '+key)
            result[key]=value
        return result
    # YAML's supported decimal -0 spelling preserves the sign bit.
    def integer(value):return -0.0 if value=='-0' else int(value)
    try:
        value,end=json.JSONDecoder(object_pairs_hook=mapping,parse_int=integer).raw_decode(candidate)
    except (json.JSONDecodeError, ValueError) as exc:
        if isinstance(exc,YamlError):raise
        # A too-long integer can also be a valid YAML plain string when its
        # trailing characters are not decimal. Let the YAML lexer distinguish.
        return _NOT_JSON_FLOW
    except RecursionError as exc:
        raise YamlError('YAML nesting or item limit exceeded') from exc
    tail=candidate[end:]
    if re.fullmatch(r'[ \t\r\n]*',tail) is None:
        return _NOT_JSON_FLOW
    # Tabs inside a flow collection are whitespace, but a later document line
    # cannot use tabs as indentation (including an otherwise empty final line).
    if any('\t' in line for line in tail.replace('\r\n','\n').replace('\r','\n').split('\n')[1:]):
        raise YamlError('Tabs cannot indent YAML')
    nodes=0
    def visit(item,depth):
        nonlocal nodes
        nodes+=1
        if depth>max_depth or nodes>max_nodes:
            raise YamlError('YAML nesting or item limit exceeded')
        if isinstance(item,str):
            if _SURROGATE.search(item):raise YamlError('Unpaired Unicode surrogate')
        elif type(item) is float:
            if not math.isfinite(item):raise YamlError('Nonfinite numbers are not permitted')
        elif isinstance(item,dict):
            for key,child in item.items():
                visit(key,depth+1)
                visit(child,depth+1)
        elif isinstance(item,list):
            for child in item:visit(child,depth+1)
    visit(value,0)
    return value


def loads(text, *, max_bytes=MAX_BYTES, max_depth=MAX_DEPTH, max_nodes=MAX_NODES):
    """Read one inert YAML data document; trailing/multiple documents reject."""
    if isinstance(text, bytes):
        try:
            text = text.decode('utf-8-sig')
        except UnicodeError as exc:
            raise YamlError('UTF-8 data required') from exc
    if not isinstance(text, str):
        raise TypeError('YAML input must be text or UTF-8 bytes')
    try:
        if len(text.encode('utf-8')) > max_bytes:
            raise YamlError('YAML byte limit exceeded')
    except UnicodeError as exc:
        raise YamlError('Unpaired Unicode surrogate') from exc
    text = text.removeprefix('\ufeff')
    if _CONTROL.search(text):
        raise YamlError('Unescaped control character')
    value=_json_flow(text,max_depth,max_nodes)
    if value is not _NOT_JSON_FLOW:
        return value
    reader = _Reader(text, max_depth, max_nodes)
    first = reader.peek()
    if first == (0, '---'):
        reader.index += 1
        first = reader.peek()
    if first is None:
        reader.tick(0)
        return None
    if first == (0, '...'):
        reader.tick(0)
        reader.index += 1
        if reader.peek() is not None:
            raise YamlError('Unexpected content after document end')
        return None
    if first[0] != 0:
        raise YamlError('Root document must start without indentation')
    value = reader.block(0, 0)
    tail = reader.peek()
    if tail == (0, '...'):
        reader.index += 1
        tail = reader.peek()
    if tail is not None:
        raise YamlError(f'Line {reader.index+1}: unexpected trailing document content')
    return value


def _quote(text):
    if any(ord(c) < 32 or c in '\x7f\x85\u2028\u2029' for c in text):
        escapes = {'"': '\\"', '\\': '\\\\', '\n': '\\n', '\r': '\\r', '\t': '\\t'}
        return '"'+''.join(escapes.get(c, '\\u'+format(ord(c), '04x') if ord(c) < 32 or c in '\x7f\x85\u2028\u2029' else c) for c in text)+'"'
    return "'"+text.replace("'", "''")+"'"


def _string(text, *, key=False):
    try:
        text.encode('utf-8')
    except UnicodeError as exc:
        raise YamlError('Unpaired Unicode surrogate') from exc
    plain = (bool(text) and text == text.strip() and text not in ('---', '...', '<<')
             and not text.startswith(tuple('-?:,[]{}#&*!|>\'"%@`'))
             and not any(c in text for c in '\n\r\t#[]{}') and ': ' not in text and not text.endswith(':')
             and not any(ord(c) < 32 or c in '\x7f\x85\u2028\u2029' for c in text)
             and text.lower() not in ('yes', 'no', 'on', 'off', 'y', 'n')
             and re.match(r'[-+]?(?:[0-9]|\.[0-9])', text) is None)
    if plain:
        try:
            plain = isinstance(_scalar(text), str)
        except YamlError:
            plain = False
    return text if plain else _quote(text)


def dumps(value, *, sort_keys=False, indent=2, max_bytes=MAX_BYTES, max_depth=MAX_DEPTH, max_nodes=MAX_NODES):
    """Write readable block YAML; never delegate to a JSON encoder."""
    if type(indent) is not int or not 1 <= indent <= 8:
        raise YamlError('Indent width must be 1..8')
    active, count = set(), 0
    # Repeated field names dominate retained-record serialization. This small
    # table lives for one dump only and stores only pure built-in-str output.
    # Subclasses, traversal/limit checks and final UTF-8 size remain unchanged.
    scalar_text = {}
    def string(text, *, key=False):
        if type(text) is not str or len(text) > 1024:
            return _string(text, key=key)
        identity = (text, key)
        if identity in scalar_text:
            return scalar_text[identity]
        rendered = _string(text, key=key)
        if len(scalar_text) < 128:
            scalar_text[identity] = rendered
        return rendered
    def render(item, level, depth):
        nonlocal count
        count += 1
        if depth > max_depth or count > max_nodes:
            raise YamlError('YAML nesting or item limit exceeded')
        prefix = ' '*level
        if item is None:
            return [prefix+'null']
        if type(item) is bool:
            return [prefix+('true' if item else 'false')]
        if type(item) is int:
            return [prefix+str(item)]
        if type(item) is float:
            if not math.isfinite(item):
                raise YamlError('Nonfinite numbers are not permitted')
            number = repr(item)
            if 'e' in number and '.' not in number.split('e')[0]:
                number = number.replace('e', '.0e', 1)
            return [prefix+number]
        if isinstance(item, str):
            if depth > 0 and '\n' in item and '\r' not in item and not any(ord(c) < 32 and c not in '\n\t' for c in item):
                suffix = '+' if item.endswith('\n\n') or not item.strip('\n') else '' if item.endswith('\n') else '-'
                # Explicit indent handles leading whitespace/blank lines.
                lines = item.split('\n')
                if item.endswith('\n'):
                    lines.pop()
                return [prefix+'|'+str(indent)+suffix, *(' '*(level+indent)+line for line in lines)]
            return [prefix+string(item)]
        if type(item) not in (list, dict):
            raise YamlError('Unsupported YAML data type: '+type(item).__name__)
        if id(item) in active:
            raise YamlError('Cyclic data is not permitted')
        active.add(id(item))
        try:
            if isinstance(item, list):
                if not item:
                    return [prefix+'[]']
                lines = []
                for child in item:
                    rows = render(child, level+indent, depth+1)
                    if child and (isinstance(child, list) or isinstance(child, dict) and indent != 2):
                        lines.append(prefix+'-')
                        lines.extend(rows)
                        continue
                    # Compact mapping/list first lines remain standard block YAML.
                    lines.append(prefix+'- '+rows[0][level+indent:])
                    if isinstance(child, str):
                        lines.extend(row[indent:] for row in rows[1:])
                    else:
                        lines.extend(rows[1:])
                return lines
            if not item:
                return [prefix+'{}']
            if any(not isinstance(key, str) for key in item):
                raise YamlError('Mapping keys must be strings')
            lines = []
            for key in sorted(item) if sort_keys else item:
                count += 1
                if count > max_nodes:
                    raise YamlError('YAML item limit exceeded')
                rendered_key = string(key, key=True)
                child = item[key]
                rows = render(child, level+indent, depth+1)
                if type(child) in (dict, list) and child:
                    lines.append(prefix+rendered_key+':')
                    lines.extend(rows)
                else:
                    lines.append(prefix+rendered_key+': '+rows[0][level+indent:])
                    # A block scalar is indented relative to the mapping entry,
                    # so remove the extra level used for scalar rendering.
                    lines.extend(row[indent:] for row in rows[1:])
            return lines
        finally:
            active.remove(id(item))
    text = '\n'.join(render(value, 0, 0))+'\n'
    if len(text.encode('utf-8')) > max_bytes:
        raise YamlError('YAML byte limit exceeded')
    return text


def load_all(text, **limits):
    """Read explicitly separated documents without treating indented --- as separators."""
    if isinstance(text, bytes):
        text = text.decode('utf-8-sig')
    if len(text.encode('utf-8')) > limits.get('max_bytes', MAX_BYTES):
        raise YamlError('YAML byte limit exceeded')
    documents, rows, started = [], [], False
    for line in text.splitlines(keepends=True):
        if _comment(line.rstrip('\r\n')) == '---':
            if started or rows and any(_comment(row).strip() for row in rows):
                documents.append(loads(''.join(rows), **limits))
            rows = []
            started = True
        else:
            rows.append(line)
    if started or rows and any(_comment(row).strip() for row in rows):
        documents.append(loads(''.join(rows), **limits))
    return documents


def dump_all(values, **options):
    text = ''.join('---\n'+dumps(value, **options) for value in values)
    if len(text.encode('utf-8')) > options.get('max_bytes', MAX_BYTES):
        raise YamlError('YAML byte limit exceeded')
    return text


def read_yaml(path, *, max_bytes=MAX_BYTES, **limits):
    path = Path(path)
    if path.is_symlink() or not path.is_file() or path.stat().st_size > max_bytes:
        raise YamlError('Input must be a bounded regular file, not a symbolic link')
    with path.open('rb') as stream:
        raw = stream.read(max_bytes+1)
    return loads(raw, max_bytes=max_bytes, **limits)


def write_yaml(path, value, *, overwrite=False, **options):
    """Validate, stage and atomically publish; existing files require opt-in."""
    path = Path(path)
    if path.suffix.lower() not in ('.yaml', '.yml'):
        raise YamlError('YAML exports require a .yaml or .yml extension')
    if path.is_symlink() or path.exists() and not overwrite:
        raise FileExistsError('Destination already exists or is a symbolic link')
    text = dumps(value, **options)
    limits = {key: item for key, item in options.items() if key in ('max_bytes', 'max_depth', 'max_nodes')}
    if loads(text, **limits) != value:
        raise YamlError('Export verification changed the supplied data')
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix='.'+path.name+'.', suffix='.partial', dir=path.parent)
    try:
        with os.fdopen(fd, 'wb') as stream:
            stream.write(text.encode('utf-8'))
            stream.flush()
            os.fsync(stream.fileno())
        if overwrite:
            os.replace(temporary, path)
        else:
            # Hard-link publication is atomic and does not replace a concurrent
            # creator; staging and target are on the same filesystem.
            os.link(temporary, path)
        return path
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)
