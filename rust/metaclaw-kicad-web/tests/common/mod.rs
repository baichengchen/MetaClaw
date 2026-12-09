//! Real KiCad files used by the tests, named in ONE place. The reference project is
//! `demos/metacapsule_rx32/kicad_array` (`REFERENCE_PROJECT`; override `METACLAW_REFERENCE_PROJECT`: a folder with one
//! sub-folder per KiCad project and a shared `lib/`). Its boards are found in the folder (every `<f>/<f>.kicad_pcb`
//! with a `.kicad_pro` beside it), so no test names one of them, and no test writes a count of one: expected values
//! come from the board crate's model, from pcbnew or from the files. KiCad 10 is found by `KICAD_ROOT` (default
//! `%LOCALAPPDATA%/Programs/KiCad/10.0`); its demos by `KICAD_DEMOS`. A test that needs an absent corpus prints
//! `SKIPPED <test>: <reason>` and passes.
#![allow(dead_code)]

use std::path::{Path, PathBuf};

/// The reference project's folder, relative to the repository root.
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

/// KiCad's python (`METACLAW_KICAD_PYTHON`, else `<KICAD_ROOT>/bin/python.exe`).
pub fn kicad_python() -> PathBuf {
    std::env::var_os("METACLAW_KICAD_PYTHON")
        .map(PathBuf::from)
        .unwrap_or_else(|| kicad_root().join("bin/python.exe"))
}

pub fn kicad_cli() -> PathBuf {
    kicad_root().join("bin/kicad-cli.exe")
}

/// The reference project's KiCad projects: its sub-folders `<f>` holding `<f>.kicad_pro`, sorted (the folder name
/// is the project name the file set discovers).
pub fn reference_projects() -> Vec<String> {
    let base = reference_dir();
    let mut v: Vec<String> = std::fs::read_dir(&base)
        .into_iter()
        .flatten()
        .filter_map(Result::ok)
        .map(|e| e.file_name().to_string_lossy().into_owned())
        .filter(|f| base.join(f).join(format!("{f}.kicad_pro")).is_file())
        .collect();
    v.sort();
    v
}

/// The reference project's first project (empty when absent).
pub fn reference_project() -> String {
    reference_projects().into_iter().next().unwrap_or_default()
}

/// The board of a reference project, relative to the reference folder (`<f>/<f>.kicad_pcb`).
pub fn board_rel(project: &str) -> String {
    format!("{project}/{project}.kicad_pcb")
}

/// The reference project's first board (a path that does not exist when the project is absent).
pub fn reference_board() -> PathBuf {
    let p = reference_project();
    if p.is_empty() {
        return reference_dir().join("absent.kicad_pcb");
    }
    reference_dir().join(board_rel(&p))
}

/// The sub-sheet files of a reference project (every `.kicad_sch` of its folder but the root), as
/// workspace paths, sorted.
pub fn sub_sheet_files(project: &str) -> Vec<String> {
    let root = format!("{project}.kicad_sch");
    let mut v: Vec<String> = std::fs::read_dir(reference_dir().join(project))
        .into_iter()
        .flatten()
        .filter_map(Result::ok)
        .map(|e| e.file_name().to_string_lossy().into_owned())
        .filter(|n| n.ends_with(".kicad_sch") && *n != root)
        .map(|n| format!("{project}/{n}"))
        .collect();
    v.sort();
    v
}

pub fn fixture(name: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures")
        .join(name)
}

pub fn skip(test: &str, reason: &str) {
    println!("SKIPPED {test}: {reason}");
}

pub fn read(path: &Path) -> Vec<u8> {
    std::fs::read(path).unwrap_or_else(|e| panic!("cannot read {}: {e}", path.display()))
}

/// The bytes of `path`, or `None` after printing why the test skips.
pub fn read_or_skip(test: &str, path: &Path) -> Option<Vec<u8>> {
    if path.exists() {
        Some(read(path))
    } else {
        skip(test, &format!("{} is absent", path.display()));
        None
    }
}

fn walk(dir: &Path, out: &mut Vec<PathBuf>) {
    let Ok(entries) = std::fs::read_dir(dir) else {
        return;
    };
    let mut paths: Vec<PathBuf> = entries.filter_map(Result::ok).map(|e| e.path()).collect();
    paths.sort();
    for p in paths {
        let name = p
            .file_name()
            .map(|n| n.to_string_lossy().into_owned())
            .unwrap_or_default();
        if p.is_dir() {
            if name != "gen" {
                walk(&p, out);
            }
        } else if [".kicad_sch", ".kicad_pcb", ".kicad_sym", ".kicad_mod"]
            .iter()
            .any(|s| name.ends_with(s))
            || name == "fp-lib-table"
            || name == "sym-lib-table"
        {
            out.push(p);
        }
    }
}

/// Every KiCad s-expression file of the reference project (empty when absent).
pub fn reference_files() -> Vec<PathBuf> {
    let mut out = Vec::new();
    walk(&reference_dir(), &mut out);
    out
}

/// A board with zone fills for the point-list tests: the reference project's first board with a
/// `filled_polygon`, else the first such board of KiCad's demos `video`, `cm5_minima`, `tiny_tapeout` (the reference
/// board may be unrouted and unfilled). A path that does not exist when none is present.
pub fn filled_board() -> PathBuf {
    let mut candidates = vec![reference_board()];
    for d in [
        "video/video.kicad_pcb",
        "cm5_minima/CM5_MINIMA_3.kicad_pcb",
        "tiny_tapeout/tinytapeout-demo.kicad_pcb",
    ] {
        candidates.push(demos_dir().join(d));
    }
    candidates
        .into_iter()
        .find(|p| std::fs::read(p).is_ok_and(|b| b.windows(14).any(|w| w == b"filled_polygon")))
        .unwrap_or_else(|| reference_dir().join("absent.kicad_pcb"))
}

/// A routed project for the tests that edit existing copper (a track width, a via): the reference project when
/// its board has a segment and a via, else KiCad's `kit-dev-coldfire-xilinx_5213` demo (read in place: routed, four
/// layers, no locked footprint, so a move of the first part is accepted). The file set and the project
/// name, or `None` with a printed skip when neither is present.
#[cfg(feature = "project")]
pub fn routed_project(test: &str) -> Option<(metaclaw_kicad_web::project::FileSet, String)> {
    use metaclaw_kicad_project::fs as wfs;
    use metaclaw_kicad_web::project::{FileSet, file_set_limits};
    let board = reference_board();
    let text = std::fs::read_to_string(&board).unwrap_or_default();
    if text.contains("(segment") && text.contains("(via") {
        return reference_set(test).map(|s| (s, reference_project()));
    }
    let name = "kit-dev-coldfire-xilinx_5213";
    let dir = demos_dir().join(name);
    if !dir.join(format!("{name}.kicad_pro")).is_file() {
        skip(
            test,
            &format!("the reference board is unrouted and KiCad's {name} demo is absent"),
        );
        return None;
    }
    let set = FileSet::new();
    for (p, b) in wfs::read_folder(&dir, &[".git"], &file_set_limits()).unwrap() {
        set.put(&format!("{name}/{p}"), b).unwrap();
    }
    Some((set, name.to_string()))
}

/// The `.kicad_pro` text of a project of the reference folder, else of KiCad's demos (for `routed_project`).
pub fn pro_text(name: &str) -> Option<String> {
    let rel = format!("{name}/{name}.kicad_pro");
    std::fs::read_to_string(reference_dir().join(&rel))
        .or_else(|_| std::fs::read_to_string(demos_dir().join(&rel)))
        .ok()
}

/// Root schematic of a reference project, as a workspace path.
pub fn root_rel(project: &str) -> String {
    format!("{project}/{project}.kicad_sch")
}

/// The sheet file of a reference project that the most sheet symbols name (its `Sheetfile` property), as a
/// workspace path: the repeated sheet of the design. Empty when none is repeated.
pub fn repeated_sheet(project: &str) -> String {
    let mut uses: std::collections::BTreeMap<String, usize> = std::collections::BTreeMap::new();
    for e in std::fs::read_dir(reference_dir().join(project))
        .into_iter()
        .flatten()
        .filter_map(Result::ok)
    {
        let p = e.path();
        if p.extension().is_none_or(|x| x != "kicad_sch") {
            continue;
        }
        let text = std::fs::read_to_string(&p).unwrap_or_default();
        for part in text.split("(property \"Sheetfile\" \"").skip(1) {
            if let Some(end) = part.find('"') {
                *uses.entry(part[..end].to_string()).or_insert(0) += 1;
            }
        }
    }
    uses.into_iter()
        .filter(|(_, n)| *n >= 2)
        .max_by_key(|(_, n)| *n)
        .map(|(f, _)| format!("{project}/{f}"))
        .unwrap_or_default()
}

/// A file set holding every file of the reference folder (as the CLI twin reads it), or `None` with a printed
/// skip.
#[cfg(feature = "project")]
pub fn reference_set(test: &str) -> Option<metaclaw_kicad_web::project::FileSet> {
    use metaclaw_kicad_project::fs as wfs;
    use metaclaw_kicad_web::project::{FileSet, file_set_limits};
    let dir = reference_dir();
    if reference_projects().is_empty() {
        skip(
            test,
            &format!("the reference project is absent at {}", dir.display()),
        );
        return None;
    }
    let set = FileSet::new();
    for (p, b) in wfs::read_folder(&dir, &["__pycache__", ".git"], &file_set_limits()).unwrap() {
        set.put(&p, b).unwrap();
    }
    Some(set)
}
