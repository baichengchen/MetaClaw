//! Small schematics written to settle KiCad's rules (rotation and mirror, multi-unit names, wires meeting
//! mid-segment with and without a junction, labels on wire interiors, sheet pins, buses across the
//! hierarchy, label and power merging, repeated sheets, file-version rules, unannotated names, bus-member ties,
//! no-connect pins, labels inside wires, nets named like several bus members, the component list, references
//! without an instance entry, spaces in pin names). Each folder holds the sheets and
//! the netlist kicad-cli 10.0 wrote for them (`kicad.net`); ours must equal it exactly, and in the fields
//! and flags of every component where the stored netlist holds them (the fixtures of the review of
//! 2026-11-15 do; they also give each component's sheet path). tests/referee.rs regenerates the KiCad
//! side when kicad-cli is present.

mod common;

use std::path::Path;

use common::{fixtures, read};
use metaclaw_kicad::parse;
use metaclaw_kicad_sch::{Project, build_netlist, compare, read_kicad_netlist};

pub fn probe_dirs() -> Vec<std::path::PathBuf> {
    let mut v: Vec<_> = std::fs::read_dir(fixtures().join("probes"))
        .unwrap()
        .filter_map(Result::ok)
        .map(|e| e.path())
        .filter(|p| p.is_dir())
        .collect();
    v.sort();
    v
}

fn check(dir: &Path) -> Result<String, String> {
    let docs = common::read_documents(dir);
    let root = docs
        .iter()
        .find(|(n, _)| n.starts_with("root_"))
        .map(|(n, _)| n.clone())
        .ok_or("no root_*.kicad_sch")?;
    let project = Project::build(&root, docs.iter().map(|(p, d)| (p.as_str(), d)))
        .map_err(|e| e.to_string())?;
    let ours = build_netlist(&project);
    let kicad = read_kicad_netlist(&parse(read(&dir.join("kicad.net"))).unwrap()).unwrap();
    let c = compare(&ours, &kicad, 10);
    let with_fields = kicad.components.iter().any(|k| !k.fields.is_empty());
    if c.exact() && (!with_fields || c.attributes_equal()) {
        Ok(format!(
            "{}: {} nets, {} pins equal{}",
            dir.file_name().unwrap().to_string_lossy(),
            c.nets_kicad,
            c.pins_kicad,
            if with_fields {
                ", fields and flags too"
            } else {
                ""
            }
        ))
    } else {
        Err(format!("{}: {c:#?}", dir.display()))
    }
}

#[test]
fn probe_netlists_equal_kicad() {
    let dirs = probe_dirs();
    assert!(dirs.len() >= 20, "probe fixtures missing");
    let mut failed = Vec::new();
    for d in &dirs {
        match check(d) {
            Ok(line) => println!("{line}"),
            Err(e) => failed.push(e),
        }
    }
    assert!(failed.is_empty(), "{failed:#?}");
}
