//! Helpers of the edit tests: opening a project folder in a `SchEditor`, checking the incrementally kept
//! models against models read again from the printed files, and running kicad-cli on the edited files.
#![allow(dead_code)]

pub mod pick;
pub mod random;

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::Instant;

use metaclaw_kicad::{Document, parse};
use metaclaw_kicad_sch::{ReferenceNetlist, SchEditor, Schematic, read_kicad_netlist};

use crate::common;

/// Open the `.kicad_sch` files below `dir` with `root` as the root sheet.
pub fn open_dir(dir: &Path, root: &str) -> SchEditor {
    let docs = common::read_documents(dir);
    SchEditor::open(root, docs).unwrap_or_else(|e| panic!("{}: {e}", dir.display()))
}

/// Every file's bytes as the editor would write them.
pub fn snapshot(ed: &SchEditor) -> BTreeMap<String, Vec<u8>> {
    ed.project()
        .files
        .keys()
        .map(|k| (k.clone(), ed.serialize(k).unwrap()))
        .collect()
}

fn json<T: serde::Serialize>(v: &T) -> String {
    serde_json::to_string(v).unwrap()
}

/// A model compared with one read from scratch: every element list (node ids aside), the text of every
/// element's node, the node -> item map by position in the root.
fn model_diff(
    file: &str,
    ours: &Schematic,
    doc: &Document,
    fresh: &Schematic,
    fdoc: &Document,
) -> Vec<String> {
    let mut d = Vec::new();
    let mut eq = |what: &str, a: String, b: String| {
        if a != b {
            d.push(format!("{file}: {what} differs"));
        }
    };
    eq(
        "header",
        json(&(
            ours.version,
            &ours.generator,
            &ours.generator_version,
            &ours.uuid,
        )),
        json(&(
            fresh.version,
            &fresh.generator,
            &fresh.generator_version,
            &fresh.uuid,
        )),
    );
    eq("paper", json(&ours.paper), json(&fresh.paper));
    eq(
        "title block",
        json(&ours.title_block),
        json(&fresh.title_block),
    );
    eq(
        "lib_symbols",
        json(&ours.lib_symbols),
        json(&fresh.lib_symbols),
    );
    eq("symbols", json(&ours.symbols), json(&fresh.symbols));
    eq("lines", json(&ours.lines), json(&fresh.lines));
    eq(
        "bus entries",
        json(&ours.bus_entries),
        json(&fresh.bus_entries),
    );
    eq("junctions", json(&ours.junctions), json(&fresh.junctions));
    eq(
        "no-connects",
        json(&ours.no_connects),
        json(&fresh.no_connects),
    );
    eq("labels", json(&ours.labels), json(&fresh.labels));
    eq("sheets", json(&ours.sheets), json(&fresh.sheets));
    eq("texts", json(&ours.texts), json(&fresh.texts));
    eq(
        "text boxes",
        json(&ours.text_boxes),
        json(&fresh.text_boxes),
    );
    eq("graphics", json(&ours.graphics), json(&fresh.graphics));
    eq("images", json(&ours.images), json(&fresh.images));
    eq(
        "bus aliases",
        json(&ours.bus_aliases),
        json(&fresh.bus_aliases),
    );
    eq(
        "sheet instances",
        json(&ours.sheet_instances),
        json(&fresh.sheet_instances),
    );
    eq("warnings", json(&ours.warnings), json(&fresh.warnings));
    let heads = |s: &Schematic, doc: &Document| -> Vec<String> {
        s.other
            .iter()
            .map(|(n, h)| format!("{h}:{}", doc.print_bare(*n)))
            .collect()
    };
    eq("other", json(&heads(ours, doc)), json(&heads(fresh, fdoc)));
    let map = |s: &Schematic, doc: &Document| -> BTreeMap<usize, String> {
        s.items()
            .map(|(n, r)| {
                (
                    doc.index_of(n).unwrap_or(usize::MAX),
                    format!("{:?}:{}:{}", r.kind, r.index, doc.print_bare(n)),
                )
            })
            .collect()
    };
    eq("item map", json(&map(ours, doc)), json(&map(fresh, fdoc)));
    let libs = |s: &Schematic, doc: &Document| -> Vec<String> {
        s.lib_symbols
            .iter()
            .map(|l| {
                format!(
                    "{}:{}",
                    s.lib_symbol(&l.id).map_or(0, |x| x.pins.len()),
                    doc.print_bare(l.node)
                )
            })
            .collect()
    };
    eq(
        "lib_symbol nodes",
        json(&libs(ours, doc)),
        json(&libs(fresh, fdoc)),
    );
    d
}

/// The editor's models and hierarchy equal what a fresh read of the printed files gives.
pub fn check_models(ed: &SchEditor) -> Result<(), Vec<String>> {
    let mut diffs = Vec::new();
    let mut fresh_files = BTreeMap::new();
    let mut fresh_docs = BTreeMap::new();
    for (key, ours) in &ed.project().files {
        let doc = ed.document(key).unwrap();
        let fdoc = parse(doc.print()).unwrap();
        let fresh = Schematic::read(&fdoc).unwrap();
        diffs.extend(model_diff(key, ours, doc, &fresh, &fdoc));
        fresh_files.insert(key.clone(), fresh);
        fresh_docs.insert(key.clone(), fdoc);
    }
    let rebuilt =
        metaclaw_kicad_sch::Project::from_schematics(&ed.project().root_file, fresh_files).unwrap();
    if json(&ed.project().instances) != json(&rebuilt.instances) {
        diffs.push("hierarchy differs".into());
    }
    if diffs.is_empty() { Ok(()) } else { Err(diffs) }
}

/// A KiCad project copy in the OS temp folder, removed by `finish` when the test passed.
pub struct TempProject {
    pub dir: PathBuf,
    pub root: PathBuf,
}

/// Write the editor's files and the project file into a fresh folder.
pub fn write_project(ed: &SchEditor, src_dir: &Path, tag: &str) -> TempProject {
    let dir = std::env::temp_dir().join(format!("metaclaw-sch-edit-{}-{tag}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    for key in ed.project().files.keys() {
        let p = dir.join(key);
        std::fs::create_dir_all(p.parent().unwrap()).unwrap();
        std::fs::write(&p, ed.serialize(key).unwrap()).unwrap();
    }
    for pro in common::files_below(src_dir, ".kicad_pro") {
        let rel = pro.strip_prefix(src_dir).unwrap();
        std::fs::copy(&pro, dir.join(rel)).unwrap();
    }
    let root = dir.join(&ed.project().root_file);
    TempProject { dir, root }
}

impl TempProject {
    pub fn finish(self) {
        std::fs::remove_dir_all(&self.dir)
            .unwrap_or_else(|e| panic!("cannot remove {}: {e}", self.dir.display()));
    }
}

/// `kicad-cli sch export netlist` of a written project, with its seconds.
pub fn kicad_netlist_of(t: &TempProject) -> Result<(ReferenceNetlist, f64), String> {
    let cli = common::kicad_cli();
    if !cli.is_file() {
        return Err(format!("kicad-cli is absent ({})", cli.display()));
    }
    let out = t.dir.join("out.net");
    let _ = std::fs::remove_file(&out);
    let clock = Instant::now();
    let r = Command::new(&cli)
        .args(["sch", "export", "netlist", "--format", "kicadsexpr", "-o"])
        .arg(&out)
        .arg(&t.root)
        .output()
        .map_err(|e| format!("kicad-cli could not run: {e}"))?;
    let secs = clock.elapsed().as_secs_f64();
    if !r.status.success() || !out.is_file() {
        return Err(format!(
            "kicad-cli netlist failed: {}{}",
            String::from_utf8_lossy(&r.stdout),
            String::from_utf8_lossy(&r.stderr)
        ));
    }
    let doc = parse(common::read(&out)).map_err(|e| e.to_string())?;
    Ok((read_kicad_netlist(&doc).map_err(|e| e.to_string())?, secs))
}

/// `kicad-cli sch erc` of a written project: (violations counted in the JSON report, seconds).
pub fn kicad_erc_of(t: &TempProject) -> Result<(usize, f64), String> {
    let cli = common::kicad_cli();
    let out = t.dir.join("erc.json");
    let _ = std::fs::remove_file(&out);
    let clock = Instant::now();
    let r = Command::new(&cli)
        .args(["sch", "erc", "--format", "json", "-o"])
        .arg(&out)
        .arg(&t.root)
        .output()
        .map_err(|e| format!("kicad-cli could not run: {e}"))?;
    let secs = clock.elapsed().as_secs_f64();
    if !r.status.success() || !out.is_file() {
        return Err(format!(
            "kicad-cli erc failed: {}{}",
            String::from_utf8_lossy(&r.stdout),
            String::from_utf8_lossy(&r.stderr)
        ));
    }
    let v: serde_json::Value =
        serde_json::from_str(&common::read(&out)).map_err(|e| e.to_string())?;
    let count = v["sheets"]
        .as_array()
        .map(|s| {
            s.iter()
                .map(|x| x["violations"].as_array().map_or(0, |a| a.len()))
                .sum()
        })
        .unwrap_or(0);
    Ok((count, secs))
}
