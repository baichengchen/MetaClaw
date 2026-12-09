"""Lossless S-expression tree for KiCad files: dumps(*parse(text)) == text, byte for byte."""
import re

TOK = re.compile(r'(\s+)|(\()|(\))|("(?:\\.|[^"\\])*")|([^\s()"]+)')

class Atom:
    __slots__ = ("text", "ws")

    def __init__(self, text, ws=""):
        self.text, self.ws = text, ws      # exact source text, whitespace before it

class Node:
    __slots__ = ("items", "ws", "ws_close")

    def __init__(self, items=None, ws="", ws_close=""):
        self.items, self.ws, self.ws_close = items or [], ws, ws_close

def parse(text):
    root, stack, ws, pos = None, [], "", 0
    # KiCad repeats indentation, node names and short numeric literals hundreds
    # of thousands of times. Pool only small strings and bound the table per file.
    small = {}
    def pooled(token):
        if len(token) > 16:
            return token
        if len(small) < 4096:
            return small.setdefault(token, token)
        return small.get(token, token)

    for m in TOK.finditer(text):
        if m.start() != pos:
            raise ValueError(f"bad token at offset {pos}")
        pos = m.end()
        space, open_, close, string, bare = m.groups()
        if space is not None:
            ws = pooled(space)
        elif open_:
            node = Node(ws=ws); ws = ""
            if stack: stack[-1].items.append(node)
            else: root = node
            stack.append(node)
        elif close:
            stack.pop().ws_close = ws; ws = ""
        else:
            stack[-1].items.append(Atom(pooled(string if string is not None else bare), ws)); ws = ""
    if stack or pos != len(text):
        raise ValueError("unbalanced parentheses")
    return root, ws                         # ws = whitespace after the last ")"

def dumps(root, tail=""):
    out = []
    def walk(x):
        out.append(x.ws)
        if isinstance(x, Atom):
            out.append(x.text)
        else:
            out.append("(")
            for child in x.items: walk(child)
            out.append(x.ws_close); out.append(")")
    walk(root); out.append(tail)
    return "".join(out)


def clone(x):
    """A private copy of a node or atom (same text and whitespace)."""
    if isinstance(x, Atom):
        return Atom(x.text, x.ws)
    return Node([clone(c) for c in x.items], x.ws, x.ws_close)


_SCAN = re.compile(r'"(?:\\.|[^"\\])*"|[()]')
_HEAD = re.compile(r'\(\s*([^\s()"]+)')


def top_level_spans(text):
    """(head, start, end) of each child node of the root of ``text``; ``text[start:end]`` is that node's "(...)".

    Only parentheses and quoted strings are scanned, so the blocks of a large
    file are found without building its tree. ``head`` is None for a child
    whose first item is not a bare word.
    """
    spans, depth, start = [], 0, 0
    for m in _SCAN.finditer(text):
        c = text[m.start()]
        if c == "(":
            depth += 1
            if depth == 2:
                start = m.start()
        elif c == ")":
            if depth == 2:
                head = _HEAD.match(text, start)
                spans.append((head.group(1) if head else None, start, m.end()))
            depth -= 1
            if depth < 0:
                raise ValueError("unbalanced parentheses")
    if depth != 0:
        raise ValueError("unbalanced parentheses")
    return spans


def _unescape(text):
    return re.sub(r'\\(.)', lambda m: {'n': '\n', 't': '\t'}.get(m.group(1), m.group(1)), text[1:-1])

Atom.quoted = property(lambda self: self.text.startswith('"'))
Atom.value = property(lambda self: _unescape(self.text) if self.text.startswith('"') else self.text)
Node.head = property(lambda self: self.items[0].text if self.items and isinstance(self.items[0], Atom) else None)
Node.find_all = lambda self, head: [c for c in self.items if isinstance(c, Node) and c.head == head]
Node.find = lambda self, head: next((c for c in self.items if isinstance(c, Node) and c.head == head), None)
Node.vals = lambda self: [c.value for c in self.items[1:] if isinstance(c, Atom)]


def quote(s):
    """Return s as a quoted S-expression string atom."""
    return '"' + str(s).replace('\\', '\\\\').replace('"', '\\"') + '"'
