//! The one error type of the API. It crosses the WebAssembly boundary as JSON (see `ApiError::to_json`).

use metaclaw_kicad::{EditError, ParseError};
use serde::{Deserialize, Serialize};

/// What went wrong, as a stable machine-readable word. The site maps it to the text shown next to the control
/// the visitor used.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ErrorKind {
    /// The bytes are not a KiCad s-expression file (`offset`, `line` say where).
    Parse,
    /// No open document has this path.
    UnknownDocument,
    /// A document with this path is already open.
    DuplicateDocument,
    /// A node path names no node, or a node of the wrong kind.
    BadPath,
    /// A command description that does not deserialize, or that names something it may not.
    BadCommand,
    /// An edit the tree refused (the documents are unchanged).
    Edit,
    /// Nothing to undo or redo.
    History,
    /// Code inside the module panicked. The workspace that was running is poisoned: every later call on it
    /// returns `Poisoned`; free it and open a new one from the documents' bytes.
    Panic,
    /// The workspace panicked earlier and refuses further work.
    Poisoned,
    // Words of API versions 2 to 6 (WAVE2.md 2.1; meanings in the site's `types/common.ts`,
    // `KICAD_ERROR_KINDS`). The site already declares all of them; each group uses its own.
    /// The module was built without the crate the method needs (`module_info().crates`).
    Unavailable,
    /// The file set holds no such project, or the project cannot be opened (a `.kicad_pro` that does not read).
    Project,
    /// A limit of the file set would be exceeded; nothing was stored or inflated.
    Limit,
    /// The zip archive is refused (damaged, zip64, encrypted, a link, an escaping name, ...).
    Archive,
    /// The example manifest is malformed, or a fetched file does not match it.
    Manifest,
    /// The schematic model cannot be built from the documents.
    Schematic,
    /// The board model cannot be built from the document.
    Board,
    /// An item id, sheet instance path or schematic item names nothing in the open document.
    UnknownItem,
    /// A step's `expectRevision` (or `markSaved`'s revision) does not match; nothing was changed.
    StaleRevision,
    /// The model declines the edit; `message` is the visitor's sentence.
    Refused,
    /// An export could not be written.
    Export,
}

/// An error with everything the UI may show. `path` is the document's path when the error concerns one;
/// `offset` (bytes) and `line` (from 1) are set for parse errors; `node_path` for path errors.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ApiError {
    pub kind: ErrorKind,
    pub message: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub path: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub offset: Option<usize>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub line: Option<usize>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub node_path: Option<Vec<u32>>,
}

impl ApiError {
    pub fn new(kind: ErrorKind, message: impl Into<String>) -> Self {
        ApiError {
            kind,
            message: message.into(),
            path: None,
            offset: None,
            line: None,
            node_path: None,
        }
    }

    pub fn with_path(mut self, path: &str) -> Self {
        self.path = Some(path.to_string());
        self
    }

    pub fn with_node_path(mut self, node_path: &[u32]) -> Self {
        self.node_path = Some(node_path.to_vec());
        self
    }

    pub fn parse(path: &str, e: &ParseError) -> Self {
        ApiError {
            kind: ErrorKind::Parse,
            message: e.message.clone(),
            path: Some(path.to_string()),
            offset: Some(e.offset),
            line: Some(e.line),
            node_path: None,
        }
    }

    pub fn edit(e: &EditError) -> Self {
        match e {
            EditError::Parse(p) => ApiError {
                kind: ErrorKind::Parse,
                message: p.message.clone(),
                path: None,
                offset: Some(p.offset),
                line: Some(p.line),
                node_path: None,
            },
            EditError::UnknownDocument(k) => {
                ApiError::new(ErrorKind::UnknownDocument, e.to_string()).with_path(k)
            }
            EditError::History(_) => ApiError::new(ErrorKind::History, e.to_string()),
            _ => ApiError::new(ErrorKind::Edit, e.to_string()),
        }
    }

    /// A refusal of the project crate, with its one-sentence reason. `json_kind` is the word for a JSON file
    /// that does not read (`Manifest` while reading a manifest, `Project` for a `.kicad_pro`).
    #[cfg(feature = "project")]
    pub fn project(e: &metaclaw_kicad_project::ProjectError, json_kind: ErrorKind) -> Self {
        use metaclaw_kicad_project::ProjectError as P;
        let kind = match e {
            P::Path { .. } | P::Duplicate { .. } | P::FileIsFolder { .. } => ErrorKind::BadPath,
            P::TooManyFiles { .. }
            | P::FileTooLarge { .. }
            | P::TotalTooLarge { .. }
            | P::ArchiveTooLarge { .. } => ErrorKind::Limit,
            P::NotZip
            | P::Zip64
            | P::MultiDisk
            | P::Encrypted { .. }
            | P::SymbolicLink { .. }
            | P::UnsupportedCompression { .. }
            | P::CorruptArchive { .. } => ErrorKind::Archive,
            P::Manifest { .. } | P::ManifestFileMissing { .. } | P::ManifestFileUnlisted { .. } => {
                ErrorKind::Manifest
            }
            P::UnknownFile { .. } => ErrorKind::UnknownDocument,
            P::UnknownProject { .. } | P::Session { .. } => ErrorKind::Project,
            P::Parse { .. } => ErrorKind::Parse,
            P::Json { .. } => json_kind,
            P::Export { .. } => ErrorKind::Export,
        };
        let mut out = ApiError::new(kind, e.to_string());
        match e {
            P::Parse {
                path, offset, line, ..
            } => {
                out.path = Some(path.clone());
                out.offset = Some(*offset);
                out.line = Some(*line);
            }
            P::Json { path, offset, .. } => {
                out.path = Some(path.clone());
                out.offset = Some(*offset);
            }
            P::Path { path, .. }
            | P::Duplicate { path, .. }
            | P::FileIsFolder { path, .. }
            | P::FileTooLarge { path, .. }
            | P::Encrypted { path }
            | P::SymbolicLink { path }
            | P::UnsupportedCompression { path, .. }
            | P::ManifestFileMissing { path }
            | P::ManifestFileUnlisted { path }
            | P::UnknownFile { path } => out.path = Some(path.clone()),
            _ => {}
        }
        out
    }

    /// The JSON text that crosses the boundary. Serialising this struct cannot fail.
    pub fn to_json(&self) -> String {
        serde_json::to_string(self).unwrap_or_else(|_| {
            r#"{"kind":"panic","message":"error could not be serialised"}"#.to_string()
        })
    }
}

impl std::fmt::Display for ApiError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{:?}: {}", self.kind, self.message)?;
        if let Some(p) = &self.path {
            write!(f, " ({p}")?;
            if let (Some(o), Some(l)) = (self.offset, self.line) {
                write!(f, ", byte {o}, line {l}")?;
            }
            write!(f, ")")?;
        }
        Ok(())
    }
}

impl std::error::Error for ApiError {}
