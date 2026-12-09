//! The workspace behind the WebAssembly class: open documents by path, one undo history, reads that return
//! JSON-ready structs or flat numeric buffers. Pure Rust and testable natively; `wasm.rs` only converts.

use std::collections::BTreeMap;
use std::panic::{AssertUnwindSafe, catch_unwind};

use metaclaw_kicad::{Document, NodeId, NodeKind, PointList, Session, Step, parse_bytes};
use serde::Serialize;

use crate::command::CommandSpec;
use crate::error::{ApiError, ErrorKind};
use crate::panic::{payload_text, take_last_panic};

/// One open document as the site sees it.
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct DocumentInfo {
    pub path: String,
    /// Length of the bytes `serialize` gives now.
    pub bytes: usize,
    /// Head of the root list (`kicad_pcb`, `kicad_sch`, `kicad_symbol_lib`, `footprint`, `fp_lib_table` ...).
    pub root_head: String,
    /// Children of the root, its head and version atoms included.
    pub top_level_items: usize,
    pub dirty: bool,
    /// `"\n"` or `"\r\n"`, as the file was written.
    pub newline: String,
}

/// Counts of the root's children by head (`stats`).
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct Stats {
    pub path: String,
    pub bytes: usize,
    pub root_head: String,
    /// Root children that are lists, by head.
    pub top_level: BTreeMap<String, usize>,
    /// Root children that are atoms (the head itself counts).
    pub top_level_atoms: usize,
}

/// A node addressed by a path of child indices from the root.
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct NodeInfo {
    pub node_path: Vec<u32>,
    /// `"atom"` or `"list"`.
    pub kind: String,
    /// Human-readable location, for messages only (`kicad_pcb/zone[3]/filled_polygon[1]`).
    pub location: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub head: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub len: Option<usize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub raw: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub value: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub quoted: Option<bool>,
}

/// The undo / redo state after a step.
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct HistoryState {
    pub can_undo: bool,
    pub can_redo: bool,
    pub undo_label: Option<String>,
    pub redo_label: Option<String>,
    pub undo_len: usize,
    pub redo_len: usize,
    /// Paths of documents whose bytes differ from their last `mark_saved` (or from the bytes they were added
    /// with).
    pub dirty: Vec<String>,
}

/// What `execute`, `undo` and `redo` report: the step's label, the documents it touched (re-read these), and
/// the history after it.
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct StepInfo {
    pub label: String,
    pub documents: Vec<String>,
    pub history: HistoryState,
}

/// Documents by path plus one history. Not `Sync`: the site uses one workspace from one Web Worker.
#[derive(Default)]
pub struct Workspace {
    session: Session,
    order: Vec<String>,
    poisoned: Option<String>,
}

fn to_usize_path(path: &[u32]) -> Vec<usize> {
    path.iter().map(|&k| k as usize).collect()
}

impl Workspace {
    pub fn new() -> Self {
        Self::default()
    }

    /// Run `f` with panics turned into `ErrorKind::Panic`. After a panic the workspace is poisoned (its
    /// documents may be half edited) and every later guarded call returns `ErrorKind::Poisoned`. Every
    /// method of the WebAssembly class runs through this.
    pub fn guard<T>(
        &mut self,
        f: impl FnOnce(&mut Workspace) -> Result<T, ApiError>,
    ) -> Result<T, ApiError> {
        if let Some(why) = &self.poisoned {
            return Err(ApiError::new(
                ErrorKind::Poisoned,
                format!("the workspace stopped after a panic ({why}); open a new one"),
            ));
        }
        match catch_unwind(AssertUnwindSafe(|| f(self))) {
            Ok(result) => result,
            Err(payload) => {
                let message = take_last_panic()
                    .or_else(|| payload_text(payload.as_ref()))
                    .unwrap_or_else(|| "panic without a message".to_string());
                self.poisoned = Some(message.clone());
                Err(ApiError::new(ErrorKind::Panic, message))
            }
        }
    }

    pub fn is_poisoned(&self) -> bool {
        self.poisoned.is_some()
    }

    /// Parse `bytes` and open them under `path`. On a parse error nothing is opened.
    pub fn add_document(&mut self, path: &str, bytes: &[u8]) -> Result<DocumentInfo, ApiError> {
        if self.session.document(path).is_some() {
            return Err(ApiError::new(
                ErrorKind::DuplicateDocument,
                "a document with this path is open",
            )
            .with_path(path));
        }
        let doc = parse_bytes(bytes).map_err(|e| ApiError::parse(path, &e))?;
        self.session
            .open(path, doc)
            .map_err(|e| ApiError::edit(&e).with_path(path))?;
        self.order.push(path.to_string());
        self.info(path)
    }

    /// Close a document. The history is cleared (its steps may refer to the closed document).
    pub fn remove_document(&mut self, path: &str) -> Result<(), ApiError> {
        self.session
            .close(path)
            .ok_or_else(|| unknown(path))
            .map(|_| ())?;
        self.order.retain(|p| p != path);
        Ok(())
    }

    fn doc(&self, path: &str) -> Result<&Document, ApiError> {
        self.session.document(path).ok_or_else(|| unknown(path))
    }

    /// Documents in the order they were added.
    pub fn documents(&self) -> Vec<DocumentInfo> {
        self.order
            .iter()
            .filter_map(|p| self.info(p).ok())
            .collect()
    }

    pub fn info(&self, path: &str) -> Result<DocumentInfo, ApiError> {
        let doc = self.doc(path)?;
        let root = doc.root();
        Ok(DocumentInfo {
            path: path.to_string(),
            bytes: byte_len(doc),
            root_head: doc.head(root).unwrap_or("").to_string(),
            top_level_items: doc.len(root),
            dirty: doc.is_dirty(),
            newline: doc.newline().to_string(),
        })
    }

    /// The document's bytes now (its original bytes while it was never edited).
    pub fn serialize(&self, path: &str) -> Result<Vec<u8>, ApiError> {
        Ok(self.doc(path)?.serialize())
    }

    /// Record that the document's current bytes were stored; `dirty` becomes false.
    pub fn mark_saved(&mut self, path: &str) -> Result<(), ApiError> {
        self.session
            .mark_saved(path)
            .map_err(|e| ApiError::edit(&e).with_path(path))
    }

    pub fn stats(&self, path: &str) -> Result<Stats, ApiError> {
        let doc = self.doc(path)?;
        Ok(stats_of(path, doc))
    }

    fn resolve(&self, path: &str, node_path: &[u32]) -> Result<(&Document, NodeId), ApiError> {
        let doc = self.doc(path)?;
        let node = doc
            .node_at(doc.root(), &to_usize_path(node_path))
            .ok_or_else(|| {
                ApiError::new(ErrorKind::BadPath, "no node at this path")
                    .with_path(path)
                    .with_node_path(node_path)
            })?;
        Ok((doc, node))
    }

    fn resolve_list(&self, path: &str, node_path: &[u32]) -> Result<(&Document, NodeId), ApiError> {
        let (doc, node) = self.resolve(path, node_path)?;
        if !doc.is_list(node) {
            return Err(
                ApiError::new(ErrorKind::BadPath, "the node is an atom, a list is needed")
                    .with_path(path)
                    .with_node_path(node_path),
            );
        }
        Ok((doc, node))
    }

    /// The node at `node_path` (child indices from the root; `[]` is the root).
    pub fn node(&self, path: &str, node_path: &[u32]) -> Result<NodeInfo, ApiError> {
        let (doc, node) = self.resolve(path, node_path)?;
        let list = doc.kind(node) == Some(NodeKind::List);
        Ok(NodeInfo {
            node_path: node_path.to_vec(),
            kind: if list { "list" } else { "atom" }.to_string(),
            location: doc.describe_path(node),
            head: if list {
                doc.head(node).map(str::to_string)
            } else {
                None
            },
            len: list.then(|| doc.len(node)),
            raw: if list {
                None
            } else {
                doc.raw(node).map(str::to_string)
            },
            value: if list {
                None
            } else {
                doc.value(node).map(|v| v.into_owned())
            },
            quoted: (!list).then(|| doc.is_quoted(node)),
        })
    }

    /// The node's text as the file has it (without its leading whitespace).
    pub fn node_text(&self, path: &str, node_path: &[u32]) -> Result<String, ApiError> {
        let (doc, node) = self.resolve(path, node_path)?;
        Ok(doc.print_bare(node))
    }

    /// Indices of the children of the list at `node_path` that are lists with this head (all child lists when
    /// `head` is empty). Reads heads from the text: walking the root of a large board builds nothing else.
    pub fn child_indices(
        &self,
        path: &str,
        node_path: &[u32],
        head: &str,
    ) -> Result<Vec<u32>, ApiError> {
        let (doc, list) = self.resolve_list(path, node_path)?;
        let mut out = Vec::new();
        for (i, child) in doc.iter_children(list).enumerate() {
            if doc.is_list(child) && (head.is_empty() || doc.has_head(child, head)) {
                out.push(i as u32);
            }
        }
        Ok(out)
    }

    /// Decode the `(pts ...)` list at `node_path` without building a node per number.
    pub fn read_points(&self, path: &str, node_path: &[u32]) -> Result<PointList, ApiError> {
        let (doc, list) = self.resolve_list(path, node_path)?;
        doc.read_points(list)
            .map_err(|e| ApiError::parse(path, &e).with_node_path(node_path))
    }

    /// Run one command as one undoable step.
    pub fn execute(&mut self, spec: CommandSpec) -> Result<StepInfo, ApiError> {
        let crate::command::Prepared {
            document,
            node_path,
            command,
            ..
        } = crate::command::prepare(&self.session, spec)?;
        let step = self.session.execute(Box::new(command)).map_err(|e| {
            ApiError::edit(&e)
                .with_path(&document)
                .with_node_path(&node_path)
        })?;
        Ok(self.step_info(step))
    }

    /// `execute` with the command as JSON text.
    pub fn execute_json(&mut self, json: &str) -> Result<StepInfo, ApiError> {
        let spec: CommandSpec = serde_json::from_str(json)
            .map_err(|e| ApiError::new(ErrorKind::BadCommand, e.to_string()))?;
        self.execute(spec)
    }

    pub fn undo(&mut self) -> Result<StepInfo, ApiError> {
        let step = self.session.undo().map_err(|e| ApiError::edit(&e))?;
        Ok(self.step_info(step))
    }

    pub fn redo(&mut self) -> Result<StepInfo, ApiError> {
        let step = self.session.redo().map_err(|e| ApiError::edit(&e))?;
        Ok(self.step_info(step))
    }

    pub fn history(&self) -> HistoryState {
        let h = self.session.history();
        let dirty = self
            .order
            .iter()
            .filter(|p| self.session.is_dirty(p))
            .cloned()
            .collect();
        HistoryState {
            can_undo: h.can_undo(),
            can_redo: h.can_redo(),
            undo_label: h.undo_label().map(str::to_string),
            redo_label: h.redo_label().map(str::to_string),
            undo_len: h.undo_len(),
            redo_len: h.redo_len(),
            dirty,
        }
    }

    fn step_info(&self, step: Step) -> StepInfo {
        StepInfo {
            label: step.label,
            documents: step.documents,
            history: self.history(),
        }
    }

    /// Panic on purpose inside `guard`, so the site's tests can see a panic arrive as data.
    pub fn probe_panic(&mut self, message: &str) -> Result<(), ApiError> {
        let message = message.to_string();
        self.guard(move |_| -> Result<(), ApiError> { panic!("{message}") })
    }
}

fn unknown(path: &str) -> ApiError {
    ApiError::new(ErrorKind::UnknownDocument, "no open document has this path").with_path(path)
}

/// Length of `serialize()` without copying the bytes of an untouched document.
fn byte_len(doc: &Document) -> usize {
    if doc.is_untouched() {
        doc.source().len()
    } else {
        doc.print().len()
    }
}

/// Counts by top-level head of a parsed document.
pub fn stats_of(path: &str, doc: &Document) -> Stats {
    let root = doc.root();
    let top_level = doc.count_heads(root);
    let lists: usize = top_level.values().sum();
    Stats {
        path: path.to_string(),
        bytes: byte_len(doc),
        root_head: doc.head(root).unwrap_or("").to_string(),
        top_level,
        top_level_atoms: doc.len(root) - lists,
    }
}

/// Result of a parse-print comparison (`roundtrip`).
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct RoundtripReport {
    pub bytes: usize,
    pub identical: bool,
    /// First byte where the printed text differs, when it does.
    pub first_difference: Option<usize>,
    pub printed_bytes: usize,
    /// True when every list was materialised and printed from its nodes rather than from its source span.
    pub expanded: bool,
}

/// Parse `bytes`, print the tree (from its nodes when `expand`), and compare. A parse error is returned as
/// such; a difference is a report with `identical: false`.
pub fn roundtrip(path: &str, bytes: &[u8], expand: bool) -> Result<RoundtripReport, ApiError> {
    let mut doc = parse_bytes(bytes).map_err(|e| ApiError::parse(path, &e))?;
    if expand {
        let root = doc.root();
        doc.expand(root);
    }
    let printed = doc.print();
    let p = printed.as_bytes();
    let first_difference = if p == bytes {
        None
    } else {
        Some(
            p.iter()
                .zip(bytes)
                .position(|(a, b)| a != b)
                .unwrap_or(p.len().min(bytes.len())),
        )
    };
    Ok(RoundtripReport {
        bytes: bytes.len(),
        identical: first_difference.is_none(),
        first_difference,
        printed_bytes: p.len(),
        expanded: expand,
    })
}
