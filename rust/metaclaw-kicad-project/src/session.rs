//! A project's documents in a `metaclaw_kicad::Session`, and the changed files to save.
//!
//! Session keys are workspace paths, so a document's key says which file it saves to.

use metaclaw_kicad::{Session, parse_bytes};

use crate::discover::{ProjectInfo, Resolution};
use crate::error::ProjectError;
use crate::kind::{FileKind, classify};
use crate::workspace::Workspace;

/// Which documents of a project to open.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct OpenOptions {
    /// The root schematic and every sheet file.
    pub schematics: bool,
    pub board: bool,
    /// `sym-lib-table` and `fp-lib-table`.
    pub library_tables: bool,
    /// The `.kicad_sym` files and the footprints of the `.pretty` folders the tables resolve to in the workspace.
    pub libraries: bool,
}

impl Default for OpenOptions {
    /// Schematics, board and library tables; not the libraries.
    fn default() -> Self {
        OpenOptions {
            schematics: true,
            board: true,
            library_tables: true,
            libraries: false,
        }
    }
}

/// The workspace paths of the documents `options` selects, in a fixed order (schematics in hierarchy order,
/// board, tables, libraries in path order).
pub fn document_paths(ws: &Workspace, project: &ProjectInfo, options: &OpenOptions) -> Vec<String> {
    let mut out: Vec<String> = Vec::new();
    let mut push = |p: &str| {
        if ws.contains(p) && !out.iter().any(|o| o == p) {
            out.push(p.to_string());
        }
    };
    if options.schematics {
        project.schematics().into_iter().for_each(&mut push);
    }
    if options.board
        && let Some(b) = &project.board
    {
        push(b);
    }
    if options.library_tables {
        project
            .symbol_table
            .iter()
            .chain(&project.footprint_table)
            .for_each(|t| push(t));
    }
    if options.libraries {
        let mut libs: Vec<&str> = Vec::new();
        for lib in project
            .symbol_libraries
            .iter()
            .chain(&project.footprint_libraries)
        {
            if let Resolution::Found(p) = &lib.resolution {
                if ws.contains(p) {
                    libs.push(p);
                } else {
                    libs.extend(
                        ws.files_in(p)
                            .map(|(k, _)| k)
                            .filter(|k| classify(k) == FileKind::Footprint),
                    );
                }
            }
        }
        libs.sort_unstable();
        libs.into_iter().for_each(&mut push);
    }
    out
}

/// Parse the selected documents and open them in the session under their workspace paths. Documents already
/// open under the same key are left as they are (a library shared by two projects opens once). Nothing is
/// opened when any document fails to parse. Returns the keys opened by this call.
pub fn open_project(
    ws: &Workspace,
    project: &ProjectInfo,
    options: &OpenOptions,
    session: &mut Session,
) -> Result<Vec<String>, ProjectError> {
    let mut parsed = Vec::new();
    for p in document_paths(ws, project, options) {
        if session.document(&p).is_some() {
            continue;
        }
        let bytes = ws.get(&p).expect("listed from the workspace");
        let doc = parse_bytes(bytes).map_err(|e| ProjectError::Parse {
            path: p.clone(),
            message: e.message,
            offset: e.offset,
            line: e.line,
        })?;
        parsed.push((p, doc));
    }
    let mut keys = Vec::with_capacity(parsed.len());
    for (p, doc) in parsed {
        session
            .open(p.clone(), doc)
            .map_err(|e| ProjectError::Session {
                message: format!("{p}: {e:?}"),
            })?;
        keys.push(p);
    }
    Ok(keys)
}

/// A file to write.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ChangedFile {
    pub path: String,
    pub bytes: Vec<u8>,
}

/// The documents of the session whose bytes differ from the workspace's copy, in key order. A document edited
/// and then undone back to its bytes is not listed. Keys that are not workspace files are refused.
pub fn changed_files(ws: &Workspace, session: &Session) -> Result<Vec<ChangedFile>, ProjectError> {
    let mut out = Vec::new();
    let mut keys = session.dirty_documents();
    keys.sort();
    for key in keys {
        let Some(original) = ws.get(&key) else {
            return Err(ProjectError::UnknownFile { path: key });
        };
        let bytes = session.serialize(&key).map_err(|e| ProjectError::Session {
            message: format!("{key}: {e:?}"),
        })?;
        if bytes != original {
            out.push(ChangedFile { path: key, bytes });
        }
    }
    Ok(out)
}

/// Write the changed documents into the workspace and mark them saved in the session. Returns the paths written.
pub fn save_session(
    ws: &mut Workspace,
    session: &mut Session,
) -> Result<Vec<String>, ProjectError> {
    let changed = changed_files(ws, session)?;
    let mut written = Vec::with_capacity(changed.len());
    for c in changed {
        ws.replace(&c.path, c.bytes)?;
        written.push(c.path);
    }
    for key in session.dirty_documents() {
        session
            .mark_saved(&key)
            .map_err(|e| ProjectError::Session {
                message: format!("{key}: {e:?}"),
            })?;
    }
    Ok(written)
}

impl Workspace {
    /// A copy with the changed files replaced: every untouched file keeps its original bytes.
    pub fn with_changes(&self, changes: &[ChangedFile]) -> Result<Workspace, ProjectError> {
        let mut out = self.clone();
        for c in changes {
            out.replace(&c.path, c.bytes.clone())?;
        }
        Ok(out)
    }
}
