//! The document: the source text kept once, an arena of nodes addressed by stable ids, and spans into the
//! text instead of copies. Every node owns the whitespace before it; a list also owns the whitespace before
//! its closing parenthesis. A list read from source starts lazy: it keeps only its span and prints that span
//! verbatim; asking for its children materialises one level (its child lists are lazy in turn). A list keeps
//! printing its span until something inside it changes.
//!
//! Reads take `&self`. Materialising a lazy list on a read changes only the arena behind a `RefCell`; it never
//! changes the printed text, and no read hands out a borrow of the arena, so reads can be freely mixed.

use std::borrow::Cow;
use std::cell::RefCell;
use std::collections::{BTreeMap, HashMap};
use std::sync::atomic::{AtomicU64, Ordering};

use crate::error::{EditError, ParseError};
use crate::escape::{decode_kicad_string, is_bare_symbol, quote_kicad_string};
use crate::journal::Journal;
use crate::number::{BOARD_DECIMALS, format_kicad_number};
use crate::scan::{
    CLOSE, OPEN, QUOTE, bare_end, head_range, is_atom_token, match_close, skip_ws, string_end,
};

/// A node of one document. Ids are never reused: a node removed by an edit keeps its id (and its subtree),
/// so undo puts back the same node and ids held by models stay valid through edits elsewhere. An id also
/// names its document: given to another document it names no node there (reads return `None` or nothing,
/// edits `EditError::UnknownNode`), so ids of two open documents cannot be mixed up silently.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct NodeId(pub(crate) u32, pub(crate) u32);

impl NodeId {
    /// The node's index in its document's arena (unique within one document, for dense maps).
    pub fn as_u32(self) -> u32 {
        self.0
    }
}

pub(crate) const NONE: u32 = u32::MAX;
const POOL_BIT: u32 = 1 << 31;
const BOM: &[u8] = b"\xef\xbb\xbf";

/// A run of text in the source (`src`) or in the document's append-only pool of edited text.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default, Hash)]
pub(crate) struct Text {
    start: u32,
    len: u32,
}

impl Text {
    pub(crate) const EMPTY: Text = Text { start: 0, len: 0 };

    fn new(in_pool: bool, start: usize, end: usize) -> Text {
        Text {
            start: start as u32,
            len: (end - start) as u32 | if in_pool { POOL_BIT } else { 0 },
        }
    }
    pub(crate) fn in_pool(self) -> bool {
        self.len & POOL_BIT != 0
    }
    pub(crate) fn len(self) -> usize {
        (self.len & !POOL_BIT) as usize
    }
    pub(crate) fn start(self) -> usize {
        self.start as usize
    }
    pub(crate) fn end(self) -> usize {
        self.start() + self.len()
    }
}

#[derive(Clone, Copy, Debug)]
pub(crate) enum Kind {
    Atom(Text),
    List(u32),
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct Node {
    pub(crate) parent: u32,
    pub(crate) index: u32,
    pub(crate) ws: Text,
    pub(crate) kind: Kind,
}

#[derive(Debug)]
pub(crate) struct ListData {
    pub(crate) children: Vec<NodeId>,
    /// The children have not been read yet (implies `pristine`).
    pub(crate) lazy: bool,
    /// The list still prints `span` verbatim.
    pub(crate) pristine: bool,
    /// '(' .. ')' inclusive, valid while pristine.
    pub(crate) span: Text,
    pub(crate) close_ws: Text,
}

#[derive(Debug, Default)]
pub(crate) struct Arena {
    pub(crate) nodes: Vec<Node>,
    pub(crate) lists: Vec<ListData>,
    /// The document's tag, carried by every `NodeId` of it.
    pub(crate) tag: u32,
}

/// Whether a node is an atom or a list.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum NodeKind {
    Atom,
    List,
}

/// A detached node description used to build new nodes (`Document::build`). Atoms carry their source text;
/// `Sx::Node` puts an existing detached node of the same document (a clone, a removed node) in place.
#[derive(Clone, Debug, PartialEq)]
pub enum Sx {
    Atom(String),
    List(Vec<Sx>),
    Node(NodeId),
}

impl Sx {
    /// A bare symbol such as `yes`, `smd` or a list head (checked when built).
    pub fn sym(name: &str) -> Sx {
        Sx::Atom(name.to_string())
    }
    /// A quoted string, escaped as KiCad escapes it.
    pub fn str(value: &str) -> Sx {
        Sx::Atom(quote_kicad_string(value))
    }
    /// A number as KiCad writes a board length (rounded to 1 nm). A non-finite value is refused when built.
    pub fn num(value: f64) -> Sx {
        Sx::num_with(value, Some(BOARD_DECIMALS))
    }
    /// A number rounded to `decimals` places (`None`: not rounded, for angles and plain numbers).
    pub fn num_with(value: f64, decimals: Option<u32>) -> Sx {
        Sx::Atom(format_kicad_number(value, decimals).unwrap_or_default())
    }
    /// An integer as KiCad writes it.
    pub fn int(value: i64) -> Sx {
        Sx::Atom(value.to_string())
    }
    /// An atom with exactly this source text (checked to be one token when built).
    pub fn raw(raw: &str) -> Sx {
        Sx::Atom(raw.to_string())
    }
    /// A list `(head items...)`.
    pub fn list(head: &str, items: impl IntoIterator<Item = Sx>) -> Sx {
        let mut all = vec![Sx::sym(head)];
        all.extend(items);
        Sx::List(all)
    }
}

static NEXT_DOCUMENT: AtomicU64 = AtomicU64::new(1);

/// A parsed KiCad s-expression file.
pub struct Document {
    pub(crate) id: u64,
    pub(crate) src: String,
    pub(crate) pool: String,
    interned: HashMap<String, Text>,
    pub(crate) arena: RefCell<Arena>,
    pub(crate) root: NodeId,
    tail: Text,
    newline: &'static str,
    /// Identity of the current text state: 0 is the parsed text; every applied change moves to a new state
    /// and its revert moves back.
    pub(crate) state: u64,
    pub(crate) next_state: u64,
    pub(crate) saved_state: u64,
    pub(crate) journal: Journal,
}

impl std::fmt::Debug for Document {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Document")
            .field("bytes", &self.src.len())
            .field("nodes", &self.arena.borrow().nodes.len())
            .field("state", &self.state)
            .finish()
    }
}

enum RawItem {
    Atom {
        ws: (usize, usize),
        raw: (usize, usize),
    },
    List {
        ws: (usize, usize),
        span: (usize, usize),
    },
}

/// Tokens of `b[from..to)` (the inside of a list, or a fragment). Child lists are found by their closing
/// parenthesis and not read further.
fn read_items(
    b: &[u8],
    from: usize,
    to: usize,
) -> Result<(Vec<RawItem>, (usize, usize)), ParseError> {
    let mut items = Vec::new();
    let mut i = from;
    loop {
        let ws_start = i;
        i = skip_ws(b, i, to);
        if i >= to {
            return Ok((items, (ws_start, to)));
        }
        let ws = (ws_start, i);
        match b[i] {
            OPEN => {
                let close = match_close(b, i, to)?;
                items.push(RawItem::List {
                    ws,
                    span: (i, close + 1),
                });
                i = close + 1;
            }
            CLOSE => {
                return Err(ParseError::at(
                    "Closing parenthesis without an open list",
                    b,
                    i,
                ));
            }
            QUOTE => {
                let end = string_end(b, i, to)
                    .ok_or_else(|| ParseError::at("Quoted string is not closed", b, i))?;
                items.push(RawItem::Atom { ws, raw: (i, end) });
                i = end;
            }
            _ => {
                let end = bare_end(b, i, to);
                items.push(RawItem::Atom { ws, raw: (i, end) });
                i = end;
            }
        }
    }
}

/// Read the children of a lazy list into the arena. A list that fails to read (impossible after a
/// successful parse) stays lazy and keeps printing its span.
pub(crate) fn materialise(arena: &mut Arena, src: &[u8], pool: &[u8], id: NodeId) {
    if id.1 != arena.tag {
        return;
    }
    let Some(node) = arena.nodes.get(id.0 as usize).copied() else {
        return;
    };
    let Kind::List(slot) = node.kind else {
        return;
    };
    let slot = slot as usize;
    if !arena.lists[slot].lazy {
        return;
    }
    let span = arena.lists[slot].span;
    let in_pool = span.in_pool();
    let b = if in_pool { pool } else { src };
    let Ok((items, close_ws)) = read_items(b, span.start() + 1, span.end() - 1) else {
        return;
    };
    let mut children = Vec::with_capacity(items.len());
    for (k, item) in items.into_iter().enumerate() {
        let child = NodeId(arena.nodes.len() as u32, arena.tag);
        let (ws, kind) = match item {
            RawItem::Atom { ws, raw } => (ws, Kind::Atom(Text::new(in_pool, raw.0, raw.1))),
            RawItem::List { ws, span } => {
                let s = arena.lists.len() as u32;
                arena.lists.push(ListData {
                    children: Vec::new(),
                    lazy: true,
                    pristine: true,
                    span: Text::new(in_pool, span.0, span.1),
                    close_ws: Text::EMPTY,
                });
                (ws, Kind::List(s))
            }
        };
        arena.nodes.push(Node {
            parent: id.0,
            index: k as u32,
            ws: Text::new(in_pool, ws.0, ws.1),
            kind,
        });
        children.push(child);
    }
    let list = &mut arena.lists[slot];
    list.children = children;
    list.close_ws = Text::new(in_pool, close_ws.0, close_ws.1);
    list.lazy = false;
}

/// Read a KiCad s-expression file. One pass over the root list checks that every list and string in it is
/// closed; the root's children are read and stay lazy. Before the root, a byte-order mark, whitespace and
/// `#` comment lines are accepted (KiCad's lexer skips them); after it, everything is kept verbatim as the
/// tail, because KiCad stops reading there too. `print(parse(text)) == text` for any text this accepts.
pub fn parse(text: impl Into<String>) -> Result<Document, ParseError> {
    Document::parse(text.into())
}

/// `parse` for bytes: text that is not UTF-8 is refused with the offset of the first bad byte.
pub fn parse_bytes(bytes: &[u8]) -> Result<Document, ParseError> {
    match std::str::from_utf8(bytes) {
        Ok(text) => Document::parse(text.to_string()),
        Err(e) => Err(ParseError::at("Text is not UTF-8", bytes, e.valid_up_to())),
    }
}

impl Document {
    fn parse(src: String) -> Result<Document, ParseError> {
        let b = src.as_bytes();
        let length = b.len();
        if length >= POOL_BIT as usize {
            return Err(ParseError::at("File is larger than 2 GiB", b, 0));
        }
        let mut i = 0;
        loop {
            i = skip_ws(b, i, length);
            if i == 0 && b.starts_with(BOM) {
                i = BOM.len();
                continue;
            }
            if i < length && b[i] == b'#' {
                i = match b[i..].iter().position(|&c| c == b'\n') {
                    Some(k) => i + k + 1,
                    None => length,
                };
                continue;
            }
            break;
        }
        if i >= length || b[i] != OPEN {
            return Err(ParseError::at(
                "Expected the opening parenthesis of the file",
                b,
                i,
            ));
        }
        let close = match_close(b, i, length)?;
        let newline = match b[i..].iter().position(|&c| c == b'\n') {
            Some(k) if k > 0 && b[i + k - 1] == b'\r' => "\r\n",
            _ => "\n",
        };
        let id = NEXT_DOCUMENT.fetch_add(1, Ordering::Relaxed);
        let tag = id as u32;
        let arena = Arena {
            tag,
            nodes: vec![Node {
                parent: NONE,
                index: 0,
                ws: Text::new(false, 0, i),
                kind: Kind::List(0),
            }],
            lists: vec![ListData {
                children: Vec::new(),
                lazy: true,
                pristine: true,
                span: Text::new(false, i, close + 1),
                close_ws: Text::EMPTY,
            }],
        };
        let doc = Document {
            id,
            tail: Text::new(false, close + 1, length),
            src,
            pool: String::new(),
            interned: HashMap::new(),
            arena: RefCell::new(arena),
            root: NodeId(0, tag),
            newline,
            state: 0,
            next_state: 1,
            saved_state: 0,
            journal: Journal::default(),
        };
        doc.ensure(doc.root);
        Ok(doc)
    }

    // ------------------------------------------------------------------------------------- internals

    pub(crate) fn text(&self, t: Text) -> &str {
        let buf = if t.in_pool() { &self.pool } else { &self.src };
        buf.get(t.start()..t.end()).unwrap_or("")
    }

    /// The id of arena entry `index` of this document.
    pub(crate) fn nid(&self, index: u32) -> NodeId {
        NodeId(index, self.root.1)
    }

    /// Whether the id was made by this document.
    pub(crate) fn owns(&self, id: NodeId) -> bool {
        id.1 == self.root.1
    }

    pub(crate) fn node(&self, id: NodeId) -> Option<Node> {
        if !self.owns(id) {
            return None;
        }
        self.arena.borrow().nodes.get(id.0 as usize).copied()
    }

    pub(crate) fn slot(&self, id: NodeId) -> Option<usize> {
        match self.node(id)?.kind {
            Kind::List(s) => Some(s as usize),
            Kind::Atom(_) => None,
        }
    }

    /// Materialise `id` when it is a lazy list.
    pub(crate) fn ensure(&self, id: NodeId) {
        if !self.owns(id) {
            return;
        }
        let lazy = {
            let a = self.arena.borrow();
            match a.nodes.get(id.0 as usize).map(|n| n.kind) {
                Some(Kind::List(s)) => a.lists[s as usize].lazy,
                _ => false,
            }
        };
        if lazy {
            let mut a = self.arena.borrow_mut();
            materialise(&mut a, self.src.as_bytes(), self.pool.as_bytes(), id);
        }
    }

    /// Append text to the pool (edited atoms, whitespace, parsed fragments).
    pub(crate) fn add_text(&mut self, s: &str) -> Result<Text, EditError> {
        let start = self.pool.len();
        if start + s.len() >= POOL_BIT as usize {
            return Err(EditError::TooLarge);
        }
        self.pool.push_str(s);
        Ok(Text::new(true, start, start + s.len()))
    }

    /// Short texts (whitespace, symbols) repeat endlessly; keep one copy of each.
    pub(crate) fn intern(&mut self, s: &str) -> Result<Text, EditError> {
        if s.is_empty() {
            return Ok(Text::EMPTY);
        }
        if s.len() > 32 {
            return self.add_text(s);
        }
        if let Some(&t) = self.interned.get(s) {
            return Ok(t);
        }
        let t = self.add_text(s)?;
        self.interned.insert(s.to_string(), t);
        Ok(t)
    }

    pub(crate) fn alloc_atom(&mut self, raw: Text, ws: Text) -> NodeId {
        let a = self.arena.get_mut();
        let id = NodeId(a.nodes.len() as u32, a.tag);
        a.nodes.push(Node {
            parent: NONE,
            index: 0,
            ws,
            kind: Kind::Atom(raw),
        });
        id
    }

    fn alloc_lazy_list(&mut self, span: Text, ws: Text) -> NodeId {
        let a = self.arena.get_mut();
        let id = NodeId(a.nodes.len() as u32, a.tag);
        let slot = a.lists.len() as u32;
        a.lists.push(ListData {
            children: Vec::new(),
            lazy: true,
            pristine: true,
            span,
            close_ws: Text::EMPTY,
        });
        a.nodes.push(Node {
            parent: NONE,
            index: 0,
            ws,
            kind: Kind::List(slot),
        });
        id
    }

    /// A materialised, non-pristine list over detached children (their parents are set here).
    pub(crate) fn alloc_list(&mut self, children: Vec<NodeId>, ws: Text, close_ws: Text) -> NodeId {
        let a = self.arena.get_mut();
        let id = NodeId(a.nodes.len() as u32, a.tag);
        for (k, c) in children.iter().enumerate() {
            let n = &mut a.nodes[c.0 as usize];
            n.parent = id.0;
            n.index = k as u32;
        }
        let slot = a.lists.len() as u32;
        a.lists.push(ListData {
            children,
            lazy: false,
            pristine: false,
            span: Text::EMPTY,
            close_ws,
        });
        a.nodes.push(Node {
            parent: NONE,
            index: 0,
            ws,
            kind: Kind::List(slot),
        });
        id
    }

    pub(crate) fn check_node(&self, id: NodeId) -> Result<Node, EditError> {
        self.node(id).ok_or(EditError::UnknownNode)
    }

    // ------------------------------------------------------------------------------------- the file

    /// This document's identity (changes record it; a change refuses to apply to another document).
    pub fn id(&self) -> u64 {
        self.id
    }

    /// The root list (`kicad_pcb`, `kicad_sch`, `fp_lib_table`, ...).
    pub fn root(&self) -> NodeId {
        self.root
    }

    /// The original text as it was parsed.
    pub fn source(&self) -> &str {
        &self.src
    }

    /// Byte-order mark, comment lines and whitespace before the root list (the root's leading whitespace).
    pub fn lead(&self) -> &str {
        self.ws(self.root)
    }

    /// Text after the root list, kept verbatim (in a well-formed file, the final newline).
    pub fn tail(&self) -> &str {
        self.text(self.tail)
    }

    /// Whether the tail holds anything but whitespace (KiCad ignores it; so does every reader here).
    pub fn has_trailing_text(&self) -> bool {
        self.tail().bytes().any(|c| !crate::scan::is_ws(c))
    }

    /// The line end new lines get: "\r\n" when the file's first line break is CRLF, else "\n".
    pub fn newline(&self) -> &'static str {
        self.newline
    }

    /// Number of nodes in the arena (materialised, built and removed ones).
    pub fn node_count(&self) -> usize {
        self.arena.borrow().nodes.len()
    }

    /// Bytes held by this document: the source, the pool of edited text, the arena and child vectors.
    pub fn heap_bytes(&self) -> usize {
        let a = self.arena.borrow();
        let children: usize = a.lists.iter().map(|l| l.children.capacity() * 4).sum();
        self.src.capacity()
            + self.pool.capacity()
            + a.nodes.capacity() * std::mem::size_of::<Node>()
            + a.lists.capacity() * std::mem::size_of::<ListData>()
            + children
            + self.interned.capacity() * (std::mem::size_of::<(String, Text)>() + 16)
            + self.journal.heap_bytes()
    }

    // ------------------------------------------------------------------------------------- printing

    fn print_into(&self, id: NodeId, with_ws: bool, out: &mut String) {
        if !self.owns(id) {
            return;
        }
        let a = self.arena.borrow();
        let Some(node) = a.nodes.get(id.0 as usize) else {
            return;
        };
        // Iterative so deeply nested files cannot overflow the stack.
        let mut stack: Vec<(usize, usize)> = Vec::new();
        let open = |n: &Node, with_ws: bool, out: &mut String, stack: &mut Vec<(usize, usize)>| {
            if with_ws {
                out.push_str(self.text(n.ws));
            }
            match n.kind {
                Kind::Atom(t) => out.push_str(self.text(t)),
                Kind::List(s) => {
                    let l = &a.lists[s as usize];
                    if l.pristine {
                        out.push_str(self.text(l.span));
                    } else {
                        out.push('(');
                        stack.push((s as usize, 0));
                    }
                }
            }
        };
        open(node, with_ws, out, &mut stack);
        while let Some(top) = stack.last_mut() {
            let (slot, k) = *top;
            let l = &a.lists[slot];
            if k < l.children.len() {
                top.1 += 1;
                let child = &a.nodes[l.children[k].0 as usize];
                open(child, true, out, &mut stack);
            } else {
                out.push_str(self.text(l.close_ws));
                out.push(')');
                stack.pop();
            }
        }
    }

    /// The whole file's text.
    pub fn print(&self) -> String {
        let mut out = String::with_capacity(self.src.len() + self.pool.len().min(1 << 20));
        self.print_into(self.root, true, &mut out);
        out.push_str(self.tail());
        out
    }

    /// The file's bytes. A document with no applied edit (or with all of them reverted) returns its original
    /// bytes without printing.
    pub fn serialize(&self) -> Vec<u8> {
        if self.state == 0 {
            return self.src.as_bytes().to_vec();
        }
        self.print().into_bytes()
    }

    /// Text of a node with its leading whitespace.
    pub fn print_node(&self, id: NodeId) -> String {
        let mut out = String::new();
        self.print_into(id, true, &mut out);
        out
    }

    /// Text of a node without its leading whitespace.
    pub fn print_bare(&self, id: NodeId) -> String {
        let mut out = String::new();
        self.print_into(id, false, &mut out);
        out
    }

    // ------------------------------------------------------------------------------------- nodes

    /// Atom or list; `None` for an id that is not of this document.
    pub fn kind(&self, id: NodeId) -> Option<NodeKind> {
        self.node(id).map(|n| match n.kind {
            Kind::Atom(_) => NodeKind::Atom,
            Kind::List(_) => NodeKind::List,
        })
    }

    pub fn is_list(&self, id: NodeId) -> bool {
        self.kind(id) == Some(NodeKind::List)
    }

    pub fn is_atom(&self, id: NodeId) -> bool {
        self.kind(id) == Some(NodeKind::Atom)
    }

    /// The list that holds the node; `None` for the root and for detached nodes.
    pub fn parent(&self, id: NodeId) -> Option<NodeId> {
        self.node(id)
            .and_then(|n| (n.parent != NONE).then_some(self.nid(n.parent)))
    }

    /// The node's index in its parent (constant time).
    pub fn index_of(&self, id: NodeId) -> Option<usize> {
        self.node(id)
            .and_then(|n| (n.parent != NONE).then_some(n.index as usize))
    }

    /// Whether the node is the root or inside it (not removed, not a detached new node).
    pub fn is_attached(&self, id: NodeId) -> bool {
        if !self.owns(id) {
            return false;
        }
        let a = self.arena.borrow();
        let mut at = id.0;
        loop {
            if at == self.root.0 {
                return true;
            }
            match a.nodes.get(at as usize) {
                Some(n) if n.parent != NONE => at = n.parent,
                _ => return false,
            }
        }
    }

    /// Number of lists that contain the node.
    pub fn depth_of(&self, id: NodeId) -> usize {
        if !self.owns(id) {
            return 0;
        }
        let a = self.arena.borrow();
        let mut depth = 0;
        let mut at = id.0;
        while let Some(n) = a.nodes.get(at as usize) {
            if n.parent == NONE {
                break;
            }
            depth += 1;
            at = n.parent;
        }
        depth
    }

    /// Whitespace before the node.
    pub fn ws(&self, id: NodeId) -> &str {
        match self.node(id) {
            Some(n) => self.text(n.ws),
            None => "",
        }
    }

    /// Whitespace before a list's closing parenthesis (materialises the list).
    pub fn close_ws(&self, list: NodeId) -> &str {
        self.ensure(list);
        match self.slot(list) {
            Some(s) => {
                let t = self.arena.borrow().lists[s].close_ws;
                self.text(t)
            }
            None => "",
        }
    }

    /// Exact source text of an atom (with quotes and escapes when quoted).
    pub fn raw(&self, atom: NodeId) -> Option<&str> {
        match self.node(atom)?.kind {
            Kind::Atom(t) => Some(self.text(t)),
            Kind::List(_) => None,
        }
    }

    /// Whether an atom is a quoted string.
    pub fn is_quoted(&self, atom: NodeId) -> bool {
        self.raw(atom).is_some_and(|r| r.starts_with('"'))
    }

    /// An atom's value: the decoded string of a quoted atom (KiCad escapes), the text of a bare one.
    pub fn value(&self, atom: NodeId) -> Option<Cow<'_, str>> {
        let raw = self.raw(atom)?;
        Some(if raw.starts_with('"') {
            decode_kicad_string(raw)
        } else {
            Cow::Borrowed(raw)
        })
    }

    /// Whether a list has not been read yet (it holds only its source span).
    pub fn is_lazy(&self, list: NodeId) -> bool {
        self.slot(list)
            .is_some_and(|s| self.arena.borrow().lists[s].lazy)
    }

    /// Whether a list still prints its source span verbatim.
    pub fn is_pristine(&self, list: NodeId) -> bool {
        self.slot(list)
            .is_some_and(|s| self.arena.borrow().lists[s].pristine)
    }

    /// The text of a pristine list ('(' .. ')'), without reading it; `None` once something inside changed.
    pub fn span_text(&self, list: NodeId) -> Option<&str> {
        let s = self.slot(list)?;
        let (pristine, span) = {
            let a = self.arena.borrow();
            (a.lists[s].pristine, a.lists[s].span)
        };
        pristine.then(|| self.text(span))
    }

    /// Byte range of a pristine list in `source()`, when it lies in the parsed text.
    pub fn source_range(&self, list: NodeId) -> Option<std::ops::Range<usize>> {
        let s = self.slot(list)?;
        let (pristine, span) = {
            let a = self.arena.borrow();
            (a.lists[s].pristine, a.lists[s].span)
        };
        (pristine && !span.in_pool()).then(|| span.start()..span.end())
    }

    /// The head symbol (the first child when it is a bare atom). Does not materialise a lazy list.
    pub fn head(&self, list: NodeId) -> Option<&str> {
        let slot = self.slot(list)?;
        let (lazy, span, first) = {
            let a = self.arena.borrow();
            let l = &a.lists[slot];
            let first = l.children.first().map(|c| a.nodes[c.0 as usize].kind);
            (l.lazy, l.span, first)
        };
        if lazy {
            let buf = if span.in_pool() {
                &self.pool
            } else {
                &self.src
            };
            let (s, e) = head_range(buf.as_bytes(), span.start(), span.end() - 1)?;
            return buf.get(s..e);
        }
        match first {
            Some(Kind::Atom(t)) => {
                let raw = self.text(t);
                (!raw.starts_with('"')).then_some(raw)
            }
            _ => None,
        }
    }

    /// Whether the head is `name`, without materialising.
    pub fn has_head(&self, list: NodeId, name: &str) -> bool {
        self.head(list) == Some(name)
    }

    /// Number of children (the head included). Materialises the list.
    pub fn len(&self, list: NodeId) -> usize {
        self.ensure(list);
        self.slot(list)
            .map_or(0, |s| self.arena.borrow().lists[s].children.len())
    }

    /// Whether a list has no children (or the id is not a list).
    pub fn is_empty(&self, list: NodeId) -> bool {
        self.len(list) == 0
    }

    /// Child `index` of a list (index 0 is normally the head). Materialises the list, not the child.
    pub fn child(&self, list: NodeId, index: usize) -> Option<NodeId> {
        self.ensure(list);
        let s = self.slot(list)?;
        self.arena.borrow().lists[s].children.get(index).copied()
    }

    /// The children of a list, copied out.
    pub fn children(&self, list: NodeId) -> Vec<NodeId> {
        self.ensure(list);
        match self.slot(list) {
            Some(s) => self.arena.borrow().lists[s].children.clone(),
            None => Vec::new(),
        }
    }

    /// The children of a list one at a time.
    pub fn iter_children(&self, list: NodeId) -> Children<'_> {
        let len = self.len(list);
        Children {
            doc: self,
            list,
            next: 0,
            len,
        }
    }

    // ------------------------------------------------------------------------------------- queries

    /// Child lists with head `head`, one at a time; siblings with other heads are tested on their text and
    /// stay lazy. This is how to walk the `zone`s or `segment`s of a large board.
    pub fn lists_with_head<'a>(
        &'a self,
        list: NodeId,
        head: &'a str,
    ) -> impl Iterator<Item = NodeId> + 'a {
        self.iter_children(list)
            .filter(move |&c| self.is_list(c) && self.has_head(c, head))
    }

    /// Child lists (any head), one at a time.
    pub fn child_lists(&self, list: NodeId) -> impl Iterator<Item = NodeId> + '_ {
        self.iter_children(list).filter(move |&c| self.is_list(c))
    }

    /// First child list with head `head`.
    pub fn find_list(&self, list: NodeId, head: &str) -> Option<NodeId> {
        self.lists_with_head(list, head).next()
    }

    /// All child lists with head `head`, in order.
    pub fn find_lists(&self, list: NodeId, head: &str) -> Vec<NodeId> {
        self.lists_with_head(list, head).collect()
    }

    /// Number of child lists of each head (heads of lazy children read from their text; "" for none).
    pub fn count_heads(&self, list: NodeId) -> BTreeMap<String, usize> {
        let mut counts = BTreeMap::new();
        for c in self.child_lists(list) {
            *counts
                .entry(self.head(c).unwrap_or("").to_string())
                .or_insert(0) += 1;
        }
        counts
    }

    /// Child `index` of `list` when it is an atom.
    pub fn atom_at(&self, list: NodeId, index: usize) -> Option<NodeId> {
        self.child(list, index).filter(|&c| self.is_atom(c))
    }

    /// Decoded value of the atom at `index` (quoted or bare).
    pub fn str_at(&self, list: NodeId, index: usize) -> Option<Cow<'_, str>> {
        self.value(self.atom_at(list, index)?)
    }

    /// The number at `index`; `None` when that child is absent, quoted, a list or not a finite number.
    pub fn f64_at(&self, list: NodeId, index: usize) -> Option<f64> {
        let a = self.atom_at(list, index)?;
        let raw = self.raw(a)?;
        if raw.starts_with('"') {
            return None;
        }
        raw.parse::<f64>().ok().filter(|v| v.is_finite())
    }

    /// The integer at `index`; `None` when absent, quoted, a list or not an integer.
    pub fn i64_at(&self, list: NodeId, index: usize) -> Option<i64> {
        let a = self.atom_at(list, index)?;
        self.raw(a)?.parse::<i64>().ok()
    }

    /// Decoded values of the atoms after the head, e.g. `(at 1 2 90)` gives "1", "2", "90".
    pub fn atom_values(&self, list: NodeId) -> Vec<Cow<'_, str>> {
        self.iter_children(list)
            .skip(1)
            .filter_map(|c| self.value(c))
            .collect()
    }

    /// Child indices from the root (or the top of a detached tree) down to `node`.
    pub fn path_of(&self, node: NodeId) -> Vec<usize> {
        let mut path = Vec::new();
        if !self.owns(node) {
            return path;
        }
        let a = self.arena.borrow();
        let mut at = node.0;
        while let Some(n) = a.nodes.get(at as usize) {
            if n.parent == NONE {
                break;
            }
            path.push(n.index as usize);
            at = n.parent;
        }
        path.reverse();
        path
    }

    /// The node at `path` (from `path_of`) below `top`.
    pub fn node_at(&self, top: NodeId, path: &[usize]) -> Option<NodeId> {
        let mut at = top;
        for &k in path {
            at = self.child(at, k)?;
        }
        Some(at)
    }

    /// A readable path such as `kicad_pcb/footprint[12]/pad[3]/at`, where `[k]` counts earlier siblings with
    /// the same head (left out when it is the only one). Atoms appear as `#index`.
    pub fn describe_path(&self, node: NodeId) -> String {
        let mut parts: Vec<String> = Vec::new();
        let mut at = node;
        while let Some(parent) = self.parent(at) {
            let index = self.index_of(at).unwrap_or(0);
            if self.is_atom(at) {
                parts.push(format!("#{index}"));
            } else {
                let head = self.head(at).unwrap_or("");
                let mut before = 0;
                let mut total = 0;
                for s in self.child_lists(parent) {
                    if self.head(s).unwrap_or("") != head {
                        continue;
                    }
                    if s == at {
                        before = total;
                    }
                    total += 1;
                }
                parts.push(if total > 1 {
                    format!("{head}[{before}]")
                } else {
                    head.to_string()
                });
            }
            at = parent;
        }
        parts.push(match self.kind(at) {
            Some(NodeKind::List) => self.head(at).unwrap_or("").to_string(),
            _ => self.raw(at).unwrap_or("").to_string(),
        });
        parts.reverse();
        parts.join("/")
    }

    // ------------------------------------------------------------------------------------- building

    /// A detached atom with exactly this source text.
    pub fn new_atom(&mut self, raw: &str) -> Result<NodeId, EditError> {
        if !is_atom_token(raw) {
            return Err(EditError::NotOneAtom(raw.to_string()));
        }
        let t = self.intern(raw)?;
        Ok(self.alloc_atom(t, Text::EMPTY))
    }

    /// A detached bare symbol.
    pub fn new_symbol(&mut self, name: &str) -> Result<NodeId, EditError> {
        if !is_bare_symbol(name) {
            return Err(EditError::NotBareSymbol(name.to_string()));
        }
        self.new_atom(name)
    }

    /// A detached quoted string with KiCad's escaping.
    pub fn new_string(&mut self, value: &str) -> Result<NodeId, EditError> {
        self.new_atom(&quote_kicad_string(value))
    }

    /// A detached number as KiCad writes it (see `format_kicad_number`).
    pub fn new_number(&mut self, value: f64, decimals: Option<u32>) -> Result<NodeId, EditError> {
        let raw = format_kicad_number(value, decimals).ok_or(EditError::NotFinite(value))?;
        self.new_atom(&raw)
    }

    /// Build detached nodes from a description. Atoms after the first of a list are one space apart, so
    /// the node prints validly on its own; inserting it with `Layout::Kicad` lays it out as KiCad would.
    /// Nothing is created when the description is refused.
    pub fn build(&mut self, sx: &Sx) -> Result<NodeId, EditError> {
        let mut used = Vec::new();
        self.check_sx(sx, &mut used)?;
        let space = self.intern(" ")?;
        self.build_checked(sx, false, space)
    }

    fn check_sx(&self, sx: &Sx, used: &mut Vec<NodeId>) -> Result<(), EditError> {
        match sx {
            Sx::Atom(raw) if raw.is_empty() => Err(EditError::NotOneAtom(
                "(an empty atom: a non-finite number?)".to_string(),
            )),
            Sx::Atom(raw) if !is_atom_token(raw) => Err(EditError::NotOneAtom(raw.clone())),
            Sx::Atom(_) => Ok(()),
            Sx::List(items) => items.iter().try_for_each(|i| self.check_sx(i, used)),
            Sx::Node(id) => {
                let n = self.check_node(*id)?;
                if n.parent != NONE || *id == self.root || used.contains(id) {
                    return Err(EditError::AlreadyAttached);
                }
                used.push(*id);
                Ok(())
            }
        }
    }

    fn build_checked(&mut self, sx: &Sx, spaced: bool, space: Text) -> Result<NodeId, EditError> {
        match sx {
            Sx::Atom(raw) => {
                let t = self.intern(raw)?;
                Ok(self.alloc_atom(t, if spaced { space } else { Text::EMPTY }))
            }
            Sx::Node(id) => {
                let a = self.arena.get_mut();
                let n = &mut a.nodes[id.0 as usize];
                if spaced && matches!(n.kind, Kind::Atom(_)) && n.ws.len() == 0 {
                    n.ws = space;
                }
                Ok(*id)
            }
            Sx::List(items) => {
                let mut children = Vec::with_capacity(items.len());
                for (k, item) in items.iter().enumerate() {
                    children.push(self.build_checked(item, k > 0, space)?);
                }
                Ok(self.alloc_list(children, Text::EMPTY, Text::EMPTY))
            }
        }
    }

    /// Read one detached node from text, e.g. a `(segment ...)` built as a string. Leading whitespace
    /// becomes the node's own; a list comes back lazy, printing the text as given.
    pub fn parse_node(&mut self, text: &str) -> Result<NodeId, EditError> {
        let b = text.as_bytes();
        let (items, close_ws) = read_items(b, 0, b.len())?;
        if items.len() != 1 {
            return Err(
                ParseError::at(format!("Expected one node, found {}", items.len()), b, 0).into(),
            );
        }
        if close_ws.1 > close_ws.0 {
            return Err(ParseError::at("Text after the node", b, close_ws.0).into());
        }
        let base = self.add_text(text)?.start();
        let shift = |(s, e): (usize, usize)| Text::new(true, base + s, base + e);
        Ok(match items.into_iter().next() {
            Some(RawItem::Atom { ws, raw }) => self.alloc_atom(shift(raw), shift(ws)),
            Some(RawItem::List { ws, span }) => self.alloc_lazy_list(shift(span), shift(ws)),
            None => return Err(EditError::UnknownNode),
        })
    }

    /// A detached copy of a node with the same text. A pristine list is copied without being read.
    pub fn clone_node(&mut self, id: NodeId) -> Result<NodeId, EditError> {
        self.check_node(id)?;
        // Iterative (post-order) so that deeply nested edited trees cannot overflow the stack.
        enum Frame {
            Enter(NodeId),
            Exit {
                ws: Text,
                close_ws: Text,
                count: usize,
            },
        }
        let mut frames = vec![Frame::Enter(id)];
        let mut done: Vec<NodeId> = Vec::new();
        while let Some(frame) = frames.pop() {
            match frame {
                Frame::Enter(at) => {
                    let n = self.arena.get_mut().nodes[at.0 as usize];
                    match n.kind {
                        Kind::Atom(t) => done.push(self.alloc_atom(t, n.ws)),
                        Kind::List(s) => {
                            let l = &self.arena.get_mut().lists[s as usize];
                            if l.pristine {
                                let span = l.span;
                                done.push(self.alloc_lazy_list(span, n.ws));
                            } else {
                                frames.push(Frame::Exit {
                                    ws: n.ws,
                                    close_ws: l.close_ws,
                                    count: l.children.len(),
                                });
                                frames.extend(l.children.iter().rev().map(|&c| Frame::Enter(c)));
                            }
                        }
                    }
                }
                Frame::Exit {
                    ws,
                    close_ws,
                    count,
                } => {
                    let copies = done.split_off(done.len() - count);
                    done.push(self.alloc_list(copies, ws, close_ws));
                }
            }
        }
        done.pop().ok_or(EditError::UnknownNode)
    }

    /// A detached copy of a node of another document (e.g. a footprint from a library into a board).
    pub fn import_node(&mut self, other: &Document, id: NodeId) -> Result<NodeId, EditError> {
        other.check_node(id)?;
        self.parse_node(&other.print_node(id))
    }
}

/// Children of a list, one at a time (see `Document::iter_children`).
pub struct Children<'a> {
    doc: &'a Document,
    list: NodeId,
    next: usize,
    len: usize,
}

impl Iterator for Children<'_> {
    type Item = NodeId;
    fn next(&mut self) -> Option<NodeId> {
        if self.next >= self.len {
            return None;
        }
        let c = self.doc.child(self.list, self.next);
        self.next += 1;
        c
    }
    fn size_hint(&self) -> (usize, Option<usize>) {
        let n = self.len - self.next;
        (n, Some(n))
    }
}
