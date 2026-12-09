//! Corpora and tools used by the tests. A test whose corpus or tool is absent prints `SKIPPED <test>: <reason>`
//! and returns. Overrides: `METACLAW_REFERENCE_PROJECT` (the reference project's folder: one sub-folder per
//! KiCad project and a shared `lib/`; default `demos/metacapsule_rx32/kicad_array`), `KICAD_ROOT` (a KiCad 10
//! install; default `%LOCALAPPDATA%/Programs/KiCad/10.0`), `KICAD_DEMOS`, `METACLAW_PYTHON` (a Python 3 for the
//! zipfile checks). No test names a file, part or count of the reference project: what a test expects is read
//! from the folder.
#![allow(dead_code)]

use std::path::{Path, PathBuf};
use std::process::Command;

use metaclaw_kicad_project::{Limits, Workspace, fs};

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

/// The reference project's KiCad projects: its sub-folders holding a `<folder>.kicad_pro`, sorted.
pub fn reference_projects() -> Vec<String> {
    let mut v: Vec<String> = std::fs::read_dir(reference_dir())
        .into_iter()
        .flatten()
        .filter_map(Result::ok)
        .filter(|e| e.path().is_dir())
        .map(|e| e.file_name().to_string_lossy().into_owned())
        .filter(|f| {
            reference_dir()
                .join(f)
                .join(format!("{f}.kicad_pro"))
                .is_file()
        })
        .collect();
    v.sort();
    v
}

/// The folders read as the reference workspace: the projects, then `lib` when present.
pub fn reference_folders() -> Vec<String> {
    let mut v = reference_projects();
    if reference_dir().join("lib").is_dir() {
        v.push("lib".to_string());
    }
    v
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

pub fn kicad_python() -> PathBuf {
    kicad_root().join("bin/python.exe")
}

pub fn fixtures() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures")
}

pub fn site_examples() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../demos/metaRayBan_antenna/site/public/rfic-examples/rx32")
}

pub fn skip(test: &str, reason: &str) {
    println!("SKIPPED {test}: {reason}");
}

/// The reference workspace (its projects and `lib`), or None with a printed skip.
pub fn reference(test: &str) -> Option<Workspace> {
    let dir = reference_dir();
    if reference_projects().is_empty() {
        skip(
            test,
            &format!("reference project absent at {}", dir.display()),
        );
        return None;
    }
    let folders = reference_folders();
    let folders: Vec<&str> = folders.iter().map(String::as_str).collect();
    Some(
        fs::read_workspace(&dir, &folders, &[], &Limits::default())
            .expect("the reference project reads"),
    )
}

/// The sub-sheet files of a project folder: every `.kicad_sch` but the root `<folder>.kicad_sch`.
pub fn sub_sheet_files(folder: &str) -> Vec<String> {
    let root = format!("{folder}.kicad_sch");
    let mut v: Vec<String> = std::fs::read_dir(reference_dir().join(folder))
        .into_iter()
        .flatten()
        .filter_map(Result::ok)
        .map(|e| e.file_name().to_string_lossy().into_owned())
        .filter(|n| n.ends_with(".kicad_sch") && *n != root)
        .map(|n| format!("{folder}/{n}"))
        .collect();
    v.sort();
    v
}

/// The mini fixture workspace.
pub fn mini() -> Workspace {
    let entries = fs::read_folder(&fixtures().join("mini"), &[], &Limits::default()).unwrap();
    Workspace::from_entries(entries, &Limits::default()).unwrap()
}

/// A Python 3 with `zipfile`: `METACLAW_PYTHON`, then `python`, `python3`, then KiCad's python.
pub fn python() -> Option<PathBuf> {
    let mut candidates: Vec<PathBuf> = Vec::new();
    if let Some(p) = std::env::var_os("METACLAW_PYTHON") {
        candidates.push(PathBuf::from(p));
    }
    candidates.push("python".into());
    candidates.push("python3".into());
    candidates.push(kicad_python());
    candidates.into_iter().find(|c| {
        Command::new(c)
            .args([
                "-I",
                "-c",
                "import sys, zipfile; sys.exit(0 if sys.version_info[0] == 3 else 1)",
            ])
            .output()
            .is_ok_and(|o| o.status.success())
    })
}

/// A fresh folder under the OS temp folder, removed by `TempDir::done`.
pub struct TempDir(pub PathBuf);

impl TempDir {
    pub fn new(label: &str) -> TempDir {
        let nanos = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let p = std::env::temp_dir().join(format!("mkp-{label}-{}-{nanos}", std::process::id()));
        std::fs::create_dir_all(&p).unwrap();
        TempDir(p)
    }

    /// Remove the folder (called when a test passes; a failing test leaves it for inspection).
    pub fn done(self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

/// Every file of a folder tree, relative paths with `/`.
pub fn read_tree(root: &Path) -> Vec<(String, Vec<u8>)> {
    fs::read_folder(root, &[], &Limits::default()).unwrap()
}
