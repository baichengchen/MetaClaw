//! Agreement with a Rust transcription of the Python reference's token rule (`python/metaclaw_board/sexpr.py`)
//! on the reference project files: the same lists, the same atoms with the same raw text and quoting, in the same order. It
//! needs no Python; `tests/references.rs` runs the Python reference and the TypeScript tree themselves.

mod common;

use std::path::PathBuf;

use metaclaw_kicad::{Document, NodeId, parse};

/// The Python reference's token rule: whitespace, "(", ")", a quoted string with backslash escapes, or a run
/// of anything else. Returns (lists, atoms in order).
fn python_tokens(text: &str) -> (usize, Vec<&str>) {
    let b = text.as_bytes();
    let (mut lists, mut atoms) = (0, Vec::new());
    let mut i = 0;
    while i < b.len() {
        match b[i] {
            c if c.is_ascii_whitespace() || c == 0x0b => i += 1,
            b'(' => {
                lists += 1;
                i += 1;
            }
            b')' => i += 1,
            b'"' => {
                let mut j = i + 1;
                while j < b.len() && b[j] != b'"' {
                    j += if b[j] == b'\\' { 2 } else { 1 };
                }
                atoms.push(&text[i..j + 1]);
                i = j + 1;
            }
            _ => {
                let mut j = i;
                while j < b.len()
                    && !(b[j].is_ascii_whitespace()
                        || b[j] == 0x0b
                        || matches!(b[j], b'(' | b')' | b'"'))
                {
                    j += 1;
                }
                atoms.push(&text[i..j]);
                i = j;
            }
        }
    }
    (lists, atoms)
}

fn ours<'a>(doc: &'a Document, node: NodeId, lists: &mut usize, atoms: &mut Vec<&'a str>) {
    match doc.raw(node) {
        Some(raw) => atoms.push(raw),
        None => {
            *lists += 1;
            for c in doc.children(node) {
                ours(doc, c, lists, atoms);
            }
        }
    }
}

#[test]
fn reference_files_tokenise_as_the_python_reference_does() {
    let s = common::corpus();
    let reference = common::reference_dir();
    let files: Vec<PathBuf> = [s.reference_designs, s.reference_libraries, s.tables]
        .concat()
        .into_iter()
        .filter(|f| f.starts_with(&reference))
        .collect();
    if files.is_empty() {
        common::skip("Python parity", "reference project absent");
        return;
    }
    let (mut lists, mut atoms, mut quoted) = (0usize, 0usize, 0usize);
    for f in &files {
        let text = common::read(f);
        let doc = parse(text.as_str()).unwrap();
        let (py_lists, py_atoms) = python_tokens(&text);
        let mut our_lists = 0;
        let mut our_atoms = Vec::new();
        ours(&doc, doc.root(), &mut our_lists, &mut our_atoms);
        assert_eq!(our_lists, py_lists, "{}", f.display());
        assert!(our_atoms == py_atoms, "{}: atoms differ", f.display());
        lists += our_lists;
        atoms += our_atoms.len();
        quoted += our_atoms.iter().filter(|a| a.starts_with('"')).count();
    }
    println!(
        "Python parity: {} reference project files, {lists} lists and {atoms} atoms ({quoted} quoted) equal in order, raw text and quoting",
        files.len()
    );
}
