//! Command descriptions: what the site sends to `Workspace::execute` as JSON. Every variant is one undoable
//! history step. Later crates add their own variants here (one `op` each) and dispatch them in `execute`.

use serde::{Deserialize, Serialize};

/// A command as serde JSON, internally tagged by `op`:
///
/// ```json
/// {"op":"set_atom","document":"rx32_board/rx32_board.kicad_pcb","path":[3,1],"raw":"\"new\""}
/// {"op":"set_string","document":"...","path":[3,1],"value":"new"}
/// {"op":"set_number","document":"...","path":[7,2,1],"value":12.7,"decimals":4}
/// ```
///
/// `path` is the list of child indices from the document's root to an atom (see `Workspace::node`). `label`
/// is the history label (a default is made from the op when absent). Unknown fields are refused.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "op", rename_all = "snake_case", deny_unknown_fields)]
pub enum CommandSpec {
    /// Replace the atom's raw text (exactly one bare token or one closed quoted string).
    SetAtom {
        document: String,
        path: Vec<u32>,
        raw: String,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        label: Option<String>,
    },
    /// Write the value as a quoted KiCad string (escapes applied).
    SetString {
        document: String,
        path: Vec<u32>,
        value: String,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        label: Option<String>,
    },
    /// Write a number with KiCad's formatting (`decimals` defaults to the board grid, 6 places).
    SetNumber {
        document: String,
        path: Vec<u32>,
        value: f64,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        decimals: Option<u32>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        label: Option<String>,
    },
}

impl CommandSpec {
    pub fn document(&self) -> &str {
        match self {
            CommandSpec::SetAtom { document, .. }
            | CommandSpec::SetString { document, .. }
            | CommandSpec::SetNumber { document, .. } => document,
        }
    }

    pub fn label(&self) -> String {
        let (given, default) = match self {
            CommandSpec::SetAtom { label, .. } => (label, "Set value"),
            CommandSpec::SetString { label, .. } => (label, "Set text"),
            CommandSpec::SetNumber { label, .. } => (label, "Set number"),
        };
        given.clone().unwrap_or_else(|| default.to_string())
    }
}

/// A validated command, ready for `Session::execute`: the document is open, the path names an atom.
pub(crate) struct Prepared {
    #[cfg_attr(not(feature = "project"), allow(dead_code))]
    pub label: String,
    pub document: String,
    pub node_path: Vec<u32>,
    pub command: metaclaw_kicad::TreeCommand,
}

enum Setter {
    Raw(String),
    Str(String),
    Num(f64, Option<u32>),
}

/// Resolve `spec` against the open documents and build its tree command. Refusals (`unknown_document`,
/// `bad_path`) change nothing; an edit the tree refuses is reported when the command is applied.
pub(crate) fn prepare(
    session: &metaclaw_kicad::Session,
    spec: CommandSpec,
) -> Result<Prepared, crate::error::ApiError> {
    use crate::error::{ApiError, ErrorKind};
    let label = spec.label();
    let document = spec.document().to_string();
    let (node_path, set): (Vec<u32>, Setter) = match spec {
        CommandSpec::SetAtom { path, raw, .. } => (path, Setter::Raw(raw)),
        CommandSpec::SetString { path, value, .. } => (path, Setter::Str(value)),
        CommandSpec::SetNumber {
            path,
            value,
            decimals,
            ..
        } => (path, Setter::Num(value, decimals)),
    };
    let doc = session.document(&document).ok_or_else(|| {
        ApiError::new(ErrorKind::UnknownDocument, "no open document has this path")
            .with_path(&document)
    })?;
    let indices: Vec<usize> = node_path.iter().map(|&k| k as usize).collect();
    let node = doc.node_at(doc.root(), &indices).ok_or_else(|| {
        ApiError::new(ErrorKind::BadPath, "no node at this path")
            .with_path(&document)
            .with_node_path(&node_path)
    })?;
    if !doc.is_atom(node) {
        return Err(
            ApiError::new(ErrorKind::BadPath, "the node is a list, an atom is needed")
                .with_path(&document)
                .with_node_path(&node_path),
        );
    }
    let key = document.clone();
    let command = metaclaw_kicad::TreeCommand::new(&label, &[document.as_str()], move |rec| {
        rec.edit(&key, |d| match &set {
            Setter::Raw(raw) => d.set_atom(node, raw),
            Setter::Str(value) => d.set_string(node, value),
            Setter::Num(value, decimals) => d.set_number(node, *value, *decimals),
        })
    });
    Ok(Prepared {
        label,
        document,
        node_path,
        command,
    })
}
