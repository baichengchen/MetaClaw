//! Real KiCad files used by the tests. Each set is empty when its folder is absent; tests then skip with a
//! printed reason. Overrides: `METACLAW_REFERENCE_PROJECT` (the reference project's folder: the board folder
//! and its `lib/`; default `demos/metacapsule_rx32/kicad_array`, the MetaCapsule receiver array), `KICAD_ROOT`
//! (a KiCad 10 install with `bin/kicad-cli.exe`, `bin/python.exe` and `share/kicad/demos`; default
//! `%LOCALAPPDATA%/Programs/KiCad/10.0`), `KICAD_DEMOS`.
#![allow(dead_code)]

use std::path::{Path, PathBuf};

use metaclaw_kicad::{Document, NodeId, Sx};

/// The reference project's folder, relative to the repository root. The one place that names it.
pub const REFERENCE_PROJECT: &str = "demos/metacapsule_rx32/kicad_array";

pub fn reference_dir() -> PathBuf {
    match std::env::var_os("METACLAW_REFERENCE_PROJECT") {
        Some(p) => PathBuf::from(p),
        None => Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../..")
            .join(REFERENCE_PROJECT),
    }
}

pub fn kicad_root() -> PathBuf {
    if let Some(p) = std::env::var_os("KICAD_ROOT") {
        return PathBuf::from(p);
    }
    std::env::var_os("LOCALAPPDATA")
        .map(|d| PathBuf::from(d).join("Programs/KiCad/10.0"))
        .unwrap_or_else(|| PathBuf::from("KiCad/10.0"))
}

pub fn demos_dir() -> PathBuf {
    std::env::var_os("KICAD_DEMOS")
        .map(PathBuf::from)
        .unwrap_or_else(|| kicad_root().join("share/kicad/demos"))
}

pub fn kicad_cli() -> PathBuf {
    kicad_root().join("bin/kicad-cli.exe")
}

pub fn kicad_python() -> PathBuf {
    kicad_root().join("bin/python.exe")
}

/// The reference project's boards: every `.kicad_pcb` below `reference_dir()` with a `.kicad_pro` of the same
/// name beside it, sorted by path (empty when the folder is absent).
pub fn reference_boards() -> Vec<PathBuf> {
    let mut all = Vec::new();
    walk(&reference_dir(), &|n| n.ends_with(".kicad_pcb"), &mut all);
    all.retain(|p| p.with_extension("kicad_pro").is_file());
    all
}

/// The reference project's first board (a path that does not exist when the project is absent).
pub fn reference_board() -> PathBuf {
    reference_boards()
        .into_iter()
        .next()
        .unwrap_or_else(|| reference_dir().join("absent.kicad_pcb"))
}

/// A board with zone fills for the point-list tests: the reference project's first board with more than
/// `FILLED_ZONES` filled zones, else the first such board of KiCad's demos `tiny_tapeout`, `cm5_minima`, `video`
/// (the reference board may be unrouted and unfilled). A path that does not exist when none is present.
pub fn filled_board() -> PathBuf {
    let demos = [
        "tiny_tapeout/tinytapeout-demo.kicad_pcb",
        "cm5_minima/CM5_MINIMA_3.kicad_pcb",
        "video/video.kicad_pcb",
    ];
    let mut candidates = reference_boards();
    candidates.extend(demos.iter().map(|d| demos_dir().join(d)));
    candidates
        .into_iter()
        .find(|p| std::fs::read_to_string(p).is_ok_and(|t| filled_zones(&t) > FILLED_ZONES))
        .unwrap_or_else(|| reference_dir().join("absent.kicad_pcb"))
}

/// A point-list test edits this many filled zones and replaces the list of one more.
pub const FILLED_ZONES: usize = 5;

/// Top-level zones of a board text that hold a `filled_polygon`.
fn filled_zones(text: &str) -> usize {
    text.split("\n\t(zone")
        .skip(1)
        .filter(|z| {
            let end = z.find("\n\t(").unwrap_or(z.len());
            z[..end].contains("(filled_polygon")
        })
        .count()
}

pub fn fixtures() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures")
}

/// Print why a test does nothing; the test then returns early (and passes).
pub fn skip(test: &str, reason: &str) {
    println!("SKIPPED {test}: {reason}");
}

pub fn read(path: &Path) -> String {
    match std::fs::read(path) {
        Ok(bytes) => String::from_utf8(bytes)
            .unwrap_or_else(|e| panic!("{} is not UTF-8: {e}", path.display())),
        Err(e) => panic!("cannot read {}: {e}", path.display()),
    }
}

/// Files below `dir` in the order of a sorted recursive walk (entries sorted by name at each level).
fn walk(dir: &Path, accept: &dyn Fn(&str) -> bool, out: &mut Vec<PathBuf>) {
    let Ok(entries) = std::fs::read_dir(dir) else {
        return;
    };
    let mut names: Vec<(String, PathBuf)> = entries
        .filter_map(Result::ok)
        .map(|e| (e.file_name().to_string_lossy().into_owned(), e.path()))
        .collect();
    names.sort();
    for (name, path) in names {
        if path.is_dir() {
            walk(&path, accept, out);
        } else if accept(&name) {
            out.push(path);
        }
    }
}

fn is_design(name: &str) -> bool {
    name.ends_with(".kicad_sch") || name.ends_with(".kicad_pcb")
}
fn is_library(name: &str) -> bool {
    name.ends_with(".kicad_sym") || name.ends_with(".kicad_mod")
}
fn is_table(name: &str) -> bool {
    name == "fp-lib-table" || name == "sym-lib-table"
}

/// The corpus the brief names, by group.
#[derive(Debug, Default)]
pub struct Sets {
    pub reference_designs: Vec<PathBuf>,
    pub reference_libraries: Vec<PathBuf>,
    pub tables: Vec<PathBuf>,
    pub demo_designs: Vec<PathBuf>,
    pub demo_libraries: Vec<PathBuf>,
}

pub fn corpus() -> Sets {
    let reference = reference_dir();
    let mut all = Vec::new();
    walk(
        &reference,
        &|n| is_design(n) || is_library(n) || is_table(n),
        &mut all,
    );
    let lib = reference.join("lib");
    let in_lib = |p: &Path| p.starts_with(&lib);
    let name = |p: &Path| {
        p.file_name()
            .map(|n| n.to_string_lossy().into_owned())
            .unwrap_or_default()
    };
    let mut sets = Sets::default();
    for p in &all {
        let n = name(p);
        if is_design(&n) && !in_lib(p) {
            sets.reference_designs.push(p.clone());
        } else if is_library(&n) && in_lib(p) {
            sets.reference_libraries.push(p.clone());
        } else if is_table(&n) {
            sets.tables.push(p.clone());
        }
    }
    walk(&demos_dir(), &is_table, &mut sets.tables);
    walk(&demos_dir(), &is_design, &mut sets.demo_designs);
    walk(&demos_dir(), &is_library, &mut sets.demo_libraries);
    sets
}

/// Small KiCad files in tests/fixtures (always present).
pub fn fixture_files() -> Vec<PathBuf> {
    let mut out = Vec::new();
    walk(
        &fixtures(),
        &|n| is_design(n) || is_library(n) || is_table(n),
        &mut out,
    );
    out
}

/// Files written by KiCad 8 or later (version 20231120 and newer in the first lines).
pub fn written_by_kicad8(text: &str) -> bool {
    let head = &text[..text.len().min(400)];
    let Some(at) = head.find("(version ") else {
        return false;
    };
    let digits: String = head[at + 9..]
        .chars()
        .take_while(|c| c.is_ascii_digit())
        .collect();
    digits.parse::<u64>().is_ok_and(|v| v >= 20231120)
}

/// A detached copy of `node` with no layout at all: atoms one space apart, nothing next to parentheses.
pub fn compact(doc: &mut Document, node: NodeId) -> NodeId {
    fn describe(doc: &Document, node: NodeId) -> Sx {
        match doc.raw(node) {
            Some(raw) => Sx::raw(raw),
            None => Sx::List(
                doc.children(node)
                    .into_iter()
                    .map(|c| describe(doc, c))
                    .collect(),
            ),
        }
    }
    let sx = describe(doc, node);
    doc.build(&sx).expect("a copy of parsed nodes builds")
}

/// Materialise every list below `node` and print it from its nodes from now on.
pub fn expand_all(doc: &mut Document, node: NodeId) -> usize {
    let mut lists = 0;
    let mut stack = vec![node];
    while let Some(n) = stack.pop() {
        if doc.is_list(n) {
            lists += 1;
            stack.extend(doc.children(n));
        }
    }
    doc.expand(node);
    lists
}

/// A scratch folder under the OS temp folder, removed by `done` when the test passes.
pub fn scratch(name: &str) -> PathBuf {
    let stamp = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    let dir = std::env::temp_dir().join(format!(
        "metaclaw-kicad-{name}-{}-{stamp}",
        std::process::id()
    ));
    std::fs::create_dir_all(&dir).expect("create scratch folder");
    dir
}
