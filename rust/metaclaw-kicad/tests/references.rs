//! The two reference trees run as themselves on every reference project file: the Python reference
//! (`python/metaclaw_board/sexpr.py`, run by the metaclawsim interpreter) and the TypeScript tree
//! (`demos/metaRayBan_antenna/site/lib/kicad-doc/cst`, bundled by the site's esbuild and run by node). Each
//! prints its lists, atoms and quoted atoms per file, every atom's raw text and decoded values
//! (`tests/refs/*_dump.*`); this tree must agree on all of them. The TypeScript tree's known gap (octal and
//! `\x` escapes decoded as code points instead of UTF-8 bytes) is the only accepted difference, and only on
//! atoms that hold such an escape. Each reference skips with a reason when its runtime or source is absent.

mod common;

use std::path::{Path, PathBuf};
use std::process::Command;

use metaclaw_kicad::{Document, NodeId, parse};

#[derive(Default)]
struct Dump {
    lists: usize,
    atoms: Vec<String>,
    quoted: usize,
    /// (atom index, decoded value) for the atoms the reference decoded.
    values: Vec<(usize, String)>,
    error: Option<String>,
}

fn unhex(s: &str) -> String {
    let bytes: Vec<u8> = (0..s.len() / 2)
        .map(|k| u8::from_str_radix(&s[2 * k..2 * k + 2], 16).expect("hex"))
        .collect();
    String::from_utf8(bytes).expect("UTF-8")
}

fn read_dump(text: &str) -> Vec<Dump> {
    let mut out: Vec<Dump> = Vec::new();
    for line in text.split('\n').filter(|l| !l.is_empty()) {
        let (tag, rest) = line.split_at(2);
        match tag {
            "F " => {
                let n: Vec<usize> = rest.split(' ').map(|x| x.parse().unwrap()).collect();
                out.push(Dump {
                    lists: n[0],
                    quoted: n[2],
                    atoms: Vec::with_capacity(n[1]),
                    ..Dump::default()
                });
            }
            "E " => out.push(Dump {
                error: Some(rest.to_string()),
                ..Dump::default()
            }),
            "R " => out.last_mut().unwrap().atoms.push(rest.to_string()),
            "H " => out.last_mut().unwrap().atoms.push(unhex(rest)),
            "V " => {
                let d = out.last_mut().unwrap();
                let at = d.atoms.len() - 1;
                d.values.push((at, unhex(rest)));
            }
            _ => panic!("unexpected dump line {line:?}"),
        }
    }
    out
}

/// Lists and atoms in document order (pre-order), every list materialised.
fn ours(doc: &Document) -> (usize, Vec<NodeId>) {
    let (mut lists, mut atoms) = (0, Vec::new());
    let mut stack = vec![doc.root()];
    while let Some(n) = stack.pop() {
        if doc.is_atom(n) {
            atoms.push(n);
        } else {
            lists += 1;
            stack.extend(doc.children(n).into_iter().rev());
        }
    }
    (lists, atoms)
}

fn reference_files() -> Vec<PathBuf> {
    let s = common::corpus();
    let reference = common::reference_dir();
    [s.reference_designs, s.reference_libraries, s.tables]
        .concat()
        .into_iter()
        .filter(|f| f.starts_with(&reference))
        .collect()
}

fn has_octal_or_hex_escape(raw: &str) -> bool {
    let b = raw.as_bytes();
    let mut i = 0;
    while i + 1 < b.len() {
        if b[i] == b'\\' {
            if b[i + 1] == b'x' || (b'0'..=b'7').contains(&b[i + 1]) {
                return true;
            }
            i += 2;
        } else {
            i += 1;
        }
    }
    false
}

fn compare(name: &str, files: &[PathBuf], dumps: &[Dump], gap_allowed: bool) {
    assert_eq!(dumps.len(), files.len(), "{name}: one dump per file");
    let (mut lists, mut atoms, mut values, mut gaps) = (0usize, 0usize, 0usize, 0usize);
    let mut sample: Vec<String> = Vec::new();
    for (f, d) in files.iter().zip(dumps) {
        let rel = f
            .strip_prefix(common::reference_dir())
            .unwrap_or(f)
            .display()
            .to_string();
        assert!(d.error.is_none(), "{name} refused {rel}: {:?}", d.error);
        let text = common::read(f);
        let doc = parse(text.as_str()).unwrap();
        let (our_lists, our_atoms) = ours(&doc);
        let quoted = our_atoms.iter().filter(|&&a| doc.is_quoted(a)).count();
        assert_eq!(
            (our_lists, our_atoms.len(), quoted),
            (d.lists, d.atoms.len(), d.quoted),
            "{name}: lists, atoms, quoted atoms of {rel}"
        );
        for (k, (&a, theirs)) in our_atoms.iter().zip(&d.atoms).enumerate() {
            assert_eq!(
                doc.raw(a),
                Some(theirs.as_str()),
                "{name}: atom {k} of {rel}"
            );
        }
        for (k, theirs) in &d.values {
            let a = our_atoms[*k];
            let mine = doc.value(a).unwrap();
            if mine != theirs.as_str() {
                let raw = doc.raw(a).unwrap();
                assert!(
                    gap_allowed && has_octal_or_hex_escape(raw),
                    "{name}: value of atom {k} of {rel}: ours {mine:?}, theirs {theirs:?} (raw {raw:?})"
                );
                gaps += 1;
            }
            if sample.len() < 6 && (k % 4093 == 7 || raw_has_escape(&doc, a)) {
                sample.push(format!("{rel}#{k} {:?} = {mine:?}", doc.raw(a).unwrap()));
            }
        }
        println!(
            "  {name} {rel}: {our_lists} lists, {} atoms ({quoted} quoted), {} values compared",
            our_atoms.len(),
            d.values.len()
        );
        lists += our_lists;
        atoms += our_atoms.len();
        values += d.values.len();
    }
    println!(
        "{name} reference: {} reference project files, {lists} lists and {atoms} atoms equal in order and raw text, \
         {values} decoded values compared, {gaps} differ only by the reference's octal/\\x gap; sample: {}",
        files.len(),
        sample.join("; ")
    );
}

fn raw_has_escape(doc: &Document, a: NodeId) -> bool {
    doc.raw(a).is_some_and(|r| r.contains('\\'))
}

fn run_dump(mut cmd: Command) -> Option<String> {
    let out = cmd.output().ok()?;
    if !out.status.success() {
        panic!(
            "reference dump failed: {}",
            String::from_utf8_lossy(&out.stderr)
        );
    }
    Some(String::from_utf8(out.stdout).expect("UTF-8 dump"))
}

fn refs() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/refs")
}

#[test]
fn the_python_reference_reads_every_reference_project_file_as_this_tree_does() {
    let files = reference_files();
    if files.is_empty() {
        common::skip("Python reference", "reference project absent");
        return;
    }
    let python = std::env::var_os("METACLAW_PYTHON")
        .map(PathBuf::from)
        .or_else(|| {
            std::env::var_os("USERPROFILE")
                .map(|h| PathBuf::from(h).join("anaconda3/envs/metaclawsim/python.exe"))
        })
        .unwrap_or_else(|| PathBuf::from("python"));
    let pkg = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../python");
    if !python.exists() || !pkg.join("metaclaw_board/sexpr.py").exists() {
        common::skip(
            "Python reference",
            "interpreter or python/metaclaw_board absent",
        );
        return;
    }
    let mut cmd = Command::new(&python);
    cmd.env("PYTHONPATH", &pkg)
        .arg(refs().join("py_dump.py"))
        .args(&files);
    let Some(out) = run_dump(cmd) else {
        common::skip("Python reference", "interpreter did not start");
        return;
    };
    compare("Python", &files, &read_dump(&out), false);
}

#[test]
fn the_typescript_tree_reads_every_reference_project_file_as_this_tree_does() {
    let files = reference_files();
    let site = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../demos/metaRayBan_antenna/site");
    if files.is_empty() {
        common::skip("TypeScript reference", "reference project absent");
        return;
    }
    if !site.join("lib/kicad-doc/cst/index.ts").exists()
        || !site.join("node_modules/esbuild/lib/main.js").exists()
    {
        common::skip(
            "TypeScript reference",
            "the TypeScript tree or the site's esbuild is absent",
        );
        return;
    }
    let mut cmd = Command::new("node");
    cmd.arg(refs().join("ts_dump.mjs")).arg(&site).args(&files);
    let Some(out) = run_dump(cmd) else {
        common::skip("TypeScript reference", "node is not on the PATH");
        return;
    };
    compare("TypeScript", &files, &read_dump(&out), true);
}
