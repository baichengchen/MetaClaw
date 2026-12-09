//! Real KiCad projects used by the tests. A missing corpus or tool makes a test print `SKIPPED <test>: <reason>`
//! and pass. Overrides: `METACLAW_REFERENCE_PROJECT` (the reference project's folder: one sub-folder per KiCad
//! project and a shared `lib/`; default `demos/metacapsule_rx32/kicad_array`), `KICAD_ROOT` (a KiCad 10 install
//! with `bin/kicad-cli.exe` and `share/kicad/demos`; default `%LOCALAPPDATA%/Programs/KiCad/10.0`), `KICAD_DEMOS`. `METACLAW_KICAD_NETLIST_DIR` names a folder of
//! netlists KiCad already wrote (`<relative root path with / and space as _>.net`); without it the referee runs
//! kicad-cli on a copy of each project under the OS temp folder.
#![allow(dead_code)]

use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::Instant;

use metaclaw_kicad::{Document, parse};
use metaclaw_kicad_sch::{Project, ReferenceNetlist, read_kicad_netlist};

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

pub fn fixtures() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures")
}

pub fn skip(test: &str, reason: &str) {
    println!("SKIPPED {test}: {reason}");
}

pub fn read(path: &Path) -> String {
    match std::fs::read(path) {
        Ok(b) => {
            String::from_utf8(b).unwrap_or_else(|e| panic!("{} is not UTF-8: {e}", path.display()))
        }
        Err(e) => panic!("cannot read {}: {e}", path.display()),
    }
}

fn walk(dir: &Path, accept: &dyn Fn(&str) -> bool, out: &mut Vec<PathBuf>) {
    let Ok(entries) = std::fs::read_dir(dir) else {
        return;
    };
    let mut v: Vec<(String, PathBuf)> = entries
        .filter_map(Result::ok)
        .map(|e| (e.file_name().to_string_lossy().into_owned(), e.path()))
        .collect();
    v.sort();
    for (name, path) in v {
        if path.is_dir() {
            walk(&path, accept, out);
        } else if accept(&name) {
            out.push(path);
        }
    }
}

pub fn files_below(dir: &Path, ext: &str) -> Vec<PathBuf> {
    let mut out = Vec::new();
    walk(dir, &|n| n.ends_with(ext), &mut out);
    out
}

/// A project of the corpus: its folder, the root schematic (relative to the folder) and a display name.
#[derive(Clone, Debug)]
pub struct Corpus {
    pub name: String,
    pub dir: PathBuf,
    pub root: String,
    /// Relative path of the root below the corpus folder, used to name cached netlists.
    pub key: String,
}

/// The reference project's KiCad projects: every sub-folder `<f>` with `<f>.kicad_pro` and `<f>.kicad_sch`, sorted
/// (empty when absent).
pub fn reference_projects() -> Vec<Corpus> {
    let base = reference_dir();
    let mut names: Vec<String> = std::fs::read_dir(&base)
        .into_iter()
        .flatten()
        .filter_map(Result::ok)
        .map(|e| e.file_name().to_string_lossy().into_owned())
        .filter(|b| {
            base.join(b).join(format!("{b}.kicad_sch")).is_file()
                && base.join(b).join(format!("{b}.kicad_pro")).is_file()
        })
        .collect();
    names.sort();
    names
        .into_iter()
        .map(|b| Corpus {
            dir: base.join(&b),
            root: format!("{b}.kicad_sch"),
            key: format!("reference/{b}/{b}.kicad_sch"),
            name: b,
        })
        .collect()
}

/// The reference project's first KiCad project, the studio's example (the MetaCapsule receiver array by
/// default). None when absent.
pub fn array_project() -> Option<Corpus> {
    reference_projects().into_iter().next()
}

/// The largest sub-sheet file (by bytes) of a project, if any.
pub fn largest_sub_sheet(c: &Corpus) -> Option<PathBuf> {
    files_below(&c.dir, ".kicad_sch")
        .into_iter()
        .filter(|p| p.file_name().is_some_and(|n| n.to_string_lossy() != c.root))
        .max_by_key(|p| std::fs::metadata(p).map(|m| m.len()).unwrap_or(0))
}

/// Every KiCad demo project whose root schematic exists (`<name>.kicad_pro` next to `<name>.kicad_sch`).
pub fn demo_projects() -> Vec<Corpus> {
    let base = demos_dir();
    let mut out = Vec::new();
    for pro in files_below(&base, ".kicad_pro") {
        let sch = pro.with_extension("kicad_sch");
        if !sch.is_file() {
            continue;
        }
        let dir = pro.parent().unwrap().to_path_buf();
        let root = sch.file_name().unwrap().to_string_lossy().into_owned();
        let key = sch
            .strip_prefix(&base)
            .unwrap()
            .to_string_lossy()
            .replace('\\', "/");
        out.push(Corpus {
            name: key.trim_end_matches(".kicad_sch").to_string(),
            dir,
            root,
            key,
        });
    }
    out
}

/// Parse every `.kicad_sch` below a project folder (relative paths, forward slashes).
pub fn read_documents(dir: &Path) -> Vec<(String, Document)> {
    files_below(dir, ".kicad_sch")
        .into_iter()
        .filter_map(|p| {
            let rel = p
                .strip_prefix(dir)
                .unwrap()
                .to_string_lossy()
                .replace('\\', "/");
            let doc = parse(read(&p)).ok()?;
            Some((rel, doc))
        })
        .collect()
}

pub fn load(
    c: &Corpus,
) -> (
    Vec<(String, Document)>,
    Result<Project, metaclaw_kicad_sch::SchError>,
) {
    let docs = read_documents(&c.dir);
    let project = Project::build(&c.root, docs.iter().map(|(p, d)| (p.as_str(), d)));
    (docs, project)
}

fn copy_tree(from: &Path, to: &Path) {
    for ext in [".kicad_sch", ".kicad_pro"] {
        for f in files_below(from, ext) {
            let rel = f.strip_prefix(from).unwrap();
            let dst = to.join(rel);
            std::fs::create_dir_all(dst.parent().unwrap()).unwrap();
            std::fs::copy(&f, &dst).unwrap();
        }
    }
}

/// KiCad's own netlist of a project, with the seconds kicad-cli took (0 when read from the cache folder).
pub fn kicad_netlist(c: &Corpus) -> Result<(ReferenceNetlist, f64), String> {
    let (text, secs) = kicad_netlist_text(c)?;
    let doc = parse(text).map_err(|e| e.to_string())?;
    Ok((read_kicad_netlist(&doc).map_err(|e| e.to_string())?, secs))
}

/// The text of KiCad's netlist of a project (`kicad-cli sch export netlist --format kicadsexpr` on a copy, or the
/// cache folder's file), with the seconds kicad-cli took.
pub fn kicad_netlist_text(c: &Corpus) -> Result<(String, f64), String> {
    let cached_name = format!("{}.net", c.key.replace(['/', ' '], "_"));
    if let Some(dir) = std::env::var_os("METACLAW_KICAD_NETLIST_DIR") {
        let p = PathBuf::from(dir).join(&cached_name);
        if p.is_file() {
            return Ok((read(&p), 0.0));
        }
    }
    let cli = kicad_cli();
    if !cli.is_file() {
        return Err(format!("kicad-cli is absent ({})", cli.display()));
    }
    let tmp = std::env::temp_dir().join(format!(
        "metaclaw-kicad-sch-{}-{}",
        std::process::id(),
        c.key.replace(['/', ' ', '.'], "_")
    ));
    let _ = std::fs::remove_dir_all(&tmp);
    copy_tree(&c.dir, &tmp);
    let out = tmp.join("out.net");
    let t = Instant::now();
    let status = Command::new(&cli)
        .args(["sch", "export", "netlist", "--format", "kicadsexpr", "-o"])
        .arg(&out)
        .arg(tmp.join(&c.root))
        .output()
        .map_err(|e| format!("kicad-cli could not run: {e}"))?;
    let secs = t.elapsed().as_secs_f64();
    if !status.status.success() || !out.is_file() {
        return Err(format!(
            "kicad-cli failed: {}",
            String::from_utf8_lossy(&status.stderr)
        ));
    }
    let text = read(&out);
    std::fs::remove_dir_all(&tmp).map_err(|e| format!("cannot remove {}: {e}", tmp.display()))?;
    Ok((text, secs))
}
