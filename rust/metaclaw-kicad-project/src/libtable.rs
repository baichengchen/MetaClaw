//! `sym-lib-table` and `fp-lib-table` rows, and the expansion of KiCad path variables.

use std::collections::BTreeMap;

use metaclaw_kicad::{Document, NodeId};

use crate::path;

/// One `(lib ...)` row of a library table.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LibraryRow {
    pub nickname: String,
    /// `KiCad`, `Legacy`, `Eagle`, ... as written.
    pub lib_type: String,
    pub uri: String,
    pub options: String,
    pub description: String,
    /// The row has `(disabled)`.
    pub disabled: bool,
}

/// The rows of a parsed library table, in file order.
pub fn read_rows(doc: &Document) -> Vec<LibraryRow> {
    let root = doc.root();
    doc.lists_with_head(root, "lib")
        .map(|lib| LibraryRow {
            nickname: field(doc, lib, "name"),
            lib_type: field(doc, lib, "type"),
            uri: field(doc, lib, "uri"),
            options: field(doc, lib, "options"),
            description: field(doc, lib, "descr"),
            disabled: doc.find_list(lib, "disabled").is_some(),
        })
        .collect()
}

fn field(doc: &Document, list: NodeId, head: &str) -> String {
    doc.find_list(list, head)
        .and_then(|l| doc.str_at(l, 1))
        .map(|v| v.into_owned())
        .unwrap_or_default()
}

/// Where a path written in a KiCad file points.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Expanded {
    /// A workspace path (normalized).
    Workspace(String),
    /// Outside the workspace: KiCad's own libraries (`${KICAD10_SYMBOL_DIR}`, ...), other environment variables,
    /// absolute paths. The text after the variables this crate knows were replaced.
    External(String),
    /// A path that cannot be resolved inside the workspace (for example `..` above the root).
    Invalid(String),
}

/// Expand `${KIPRJMOD}` / `$(KIPRJMOD)` to the project folder and `${NAME}` of the project's text variables,
/// then resolve the result against the project folder. KiCad resolves relative library and model paths from the
/// project folder; sheet files are resolved from the referencing schematic's folder by the caller (`base`).
pub fn expand(
    text: &str,
    base: &str,
    project_folder: &str,
    vars: &BTreeMap<String, String>,
) -> Expanded {
    let mut s = text.trim().to_string();
    // Text variables may name other variables; a bounded number of rounds stops a cycle.
    for _ in 0..8 {
        let Some((start, end, name)) = find_var(&s) else {
            break;
        };
        if name == "KIPRJMOD" {
            if start != 0 {
                return Expanded::Invalid(format!(
                    "{text:?}: ${{KIPRJMOD}} in the middle of a path"
                ));
            }
            let rest = s[end..].trim_start_matches(['/', '\\']).to_string();
            if rest.is_empty() {
                return Expanded::Invalid(format!("{text:?} names the project folder, not a file"));
            }
            return match path::join(project_folder, &rest) {
                Ok(p) => Expanded::Workspace(p),
                Err(e) => Expanded::Invalid(e.to_string()),
            };
        }
        match vars.get(&name) {
            Some(value) => s.replace_range(start..end, value),
            None => return Expanded::External(s),
        }
    }
    if find_var(&s).is_some() {
        return Expanded::Invalid(format!("{text:?}: variables nested too deeply"));
    }
    if s.is_empty() {
        return Expanded::Invalid("empty path".to_string());
    }
    if path::is_absolute(&s) || s.contains("://") {
        return Expanded::External(s);
    }
    match path::join(base, &s) {
        Ok(p) => Expanded::Workspace(p),
        Err(e) => Expanded::Invalid(e.to_string()),
    }
}

/// The first `${NAME}` or `$(NAME)`: (start, end, NAME).
fn find_var(s: &str) -> Option<(usize, usize, String)> {
    let b = s.as_bytes();
    let mut i = 0;
    while i + 1 < b.len() {
        if b[i] == b'$' && (b[i + 1] == b'{' || b[i + 1] == b'(') {
            let close = if b[i + 1] == b'{' { b'}' } else { b')' };
            if let Some(j) = b[i + 2..].iter().position(|c| *c == close) {
                let name = &s[i + 2..i + 2 + j];
                return Some((i, i + 3 + j, name.to_string()));
            }
            return None;
        }
        i += 1;
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn expands() {
        let vars: BTreeMap<String, String> =
            [("LIBS".to_string(), "${KIPRJMOD}/../lib".to_string())].into();
        let none = BTreeMap::new();
        assert_eq!(
            expand("${KIPRJMOD}/../lib/a.pretty", "board", "board", &none),
            Expanded::Workspace("lib/a.pretty".into())
        );
        assert_eq!(
            expand("$(KIPRJMOD)/x.kicad_sym", "p", "p", &none),
            Expanded::Workspace("p/x.kicad_sym".into())
        );
        assert_eq!(
            expand("${KICAD10_SYMBOL_DIR}/Device.kicad_sym", "p", "p", &none),
            Expanded::External("${KICAD10_SYMBOL_DIR}/Device.kicad_sym".into())
        );
        assert_eq!(
            expand("${LIBS}/s.kicad_sym", "p", "p", &vars),
            Expanded::Workspace("lib/s.kicad_sym".into())
        );
        assert_eq!(
            expand("sub/a.kicad_sch", "p/q", "p", &none),
            Expanded::Workspace("p/q/sub/a.kicad_sch".into())
        );
        assert!(matches!(
            expand("${KIPRJMOD}/../../x", "p", "p", &none),
            Expanded::Invalid(_)
        ));
        assert!(matches!(
            expand("C:/lib/x.kicad_sym", "p", "p", &none),
            Expanded::External(_)
        ));
        assert!(matches!(
            expand("/usr/share/x", "p", "p", &none),
            Expanded::External(_)
        ));
        let cyc: BTreeMap<String, String> = [("A".to_string(), "${A}".to_string())].into();
        assert!(matches!(
            expand("${A}/x", "p", "p", &cyc),
            Expanded::Invalid(_)
        ));
    }
}
