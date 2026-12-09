//! KiCad is the referee: our netlist against `kicad-cli sch export netlist --format kicadsexpr` for the reference project
//! projects and every KiCad demo that loads, exact in components, partition, names, node attributes, fields,
//! DNP and BOM flags.

mod common;

use std::time::Instant;

use common::{Corpus, demo_projects, kicad_netlist, load, reference_projects, skip};
use metaclaw_kicad_sch::{build_netlist, compare};

struct Outcome {
    name: String,
    exact: bool,
    partition: bool,
    line: String,
    detail: Vec<String>,
}

fn run(c: &Corpus) -> Result<Outcome, String> {
    let (kicad, cli_s) = kicad_netlist(c)?;
    let t = Instant::now();
    let (_docs, project) = load(c);
    let project = project.map_err(|e| format!("load: {e}"))?;
    let net = build_netlist(&project);
    let ms = t.elapsed().as_secs_f64() * 1e3;
    let cmp = compare(&net, &kicad, 6);
    let line = format!(
        "{}: instances {} components {}/{} nets {}/{} matched {} pins {}/{} names differing {} node attrs differing {} \
         field/flag diffs {} ({:.1} ms from text, kicad-cli {:.1} s)",
        c.name,
        project.instances.len(),
        cmp.components_ours,
        cmp.components_kicad,
        cmp.nets_ours,
        cmp.nets_kicad,
        cmp.nets_matched,
        cmp.pins_ours,
        cmp.pins_kicad,
        cmp.name_diffs.len(),
        cmp.node_diffs.len(),
        cmp.attribute_diffs.len(),
        ms,
        cli_s
    );
    let mut detail = Vec::new();
    for d in cmp.partition_diffs.iter().take(4) {
        detail.push(format!("  partition: {d}"));
    }
    for d in cmp.components_only_kicad.iter().take(4) {
        detail.push(format!("  component only in KiCad: {d}"));
    }
    for d in cmp.components_only_ours.iter().take(4) {
        detail.push(format!("  component only ours: {d}"));
    }
    for d in cmp.value_diffs.iter().chain(&cmp.footprint_diffs).take(4) {
        detail.push(format!("  field {}: ours {:?} KiCad {:?}", d.0, d.1, d.2));
    }
    for d in cmp.name_diffs.iter().take(6) {
        detail.push(format!("  name: ours {:?} KiCad {:?}", d.0, d.1));
    }
    for d in cmp.node_diffs.iter().take(3) {
        detail.push(format!("  node {}: ours {:?} KiCad {:?}", d.0, d.1, d.2));
    }
    for d in cmp.attribute_diffs.iter().take(3) {
        detail.push(format!("  {} {}: ours {} KiCad {}", d.0, d.1, d.2, d.3));
    }
    Ok(Outcome {
        name: c.name.clone(),
        // Fields, DNP and BOM flags of every component too.
        exact: cmp.exact() && cmp.attributes_equal(),
        partition: cmp.partition_equal,
        line,
        detail,
    })
}

#[test]
fn reference_netlists_equal_kicad() {
    let projects = reference_projects();
    if projects.is_empty() {
        return skip(
            "reference_netlists_equal_kicad",
            "the reference project is absent",
        );
    }
    let mut failed = Vec::new();
    for c in &projects {
        match run(c) {
            Err(e) if e.contains("absent") => {
                return skip("reference_netlists_equal_kicad", &e);
            }
            Err(e) => failed.push(format!("{}: {e}", c.name)),
            Ok(o) => {
                println!("{}", o.line);
                for d in &o.detail {
                    println!("{d}");
                }
                if !o.exact {
                    failed.push(o.name.clone());
                }
            }
        }
    }
    assert!(failed.is_empty(), "not equal to KiCad: {failed:?}");
}

#[test]
fn demo_netlists_partition_like_kicad() {
    let projects = demo_projects();
    if projects.is_empty() {
        return skip(
            "demo_netlists_partition_like_kicad",
            "KiCad's demos are absent",
        );
    }
    let mut failed = Vec::new();
    let (mut exact, mut partition, mut total) = (0, 0, 0);
    for c in &projects {
        match run(c) {
            Err(e) if e.contains("absent") => {
                return skip("demo_netlists_partition_like_kicad", &e);
            }
            Err(e) => {
                println!("{}: could not compare: {e}", c.name);
                failed.push(format!("{}: {e}", c.name));
            }
            Ok(o) => {
                total += 1;
                println!("{}", o.line);
                for d in &o.detail {
                    println!("{d}");
                }
                exact += o.exact as usize;
                partition += o.partition as usize;
                if !o.exact {
                    failed.push(o.name.clone());
                }
            }
        }
    }
    println!(
        "demos: {total} compared, {partition} with KiCad's partition, {exact} exact including names, fields and flags"
    );
    assert!(failed.is_empty(), "differ from KiCad: {failed:?}");
}

/// The probe fixtures (tests/probes.rs) against a fresh kicad-cli run, so a stored `kicad.net` cannot drift
/// from what KiCad writes.
#[test]
fn probe_fixtures_equal_fresh_kicad() {
    let base = common::fixtures().join("probes");
    let mut dirs: Vec<_> = std::fs::read_dir(&base)
        .unwrap()
        .filter_map(Result::ok)
        .map(|e| e.path())
        .filter(|p| p.is_dir())
        .collect();
    dirs.sort();
    let mut failed = Vec::new();
    for d in dirs {
        let root = std::fs::read_dir(&d)
            .unwrap()
            .filter_map(Result::ok)
            .map(|e| e.file_name().to_string_lossy().into_owned())
            .find(|n| n.starts_with("root_") && n.ends_with(".kicad_sch"))
            .unwrap();
        let name = d.file_name().unwrap().to_string_lossy().into_owned();
        let c = Corpus {
            name: format!("probe {name}"),
            dir: d.clone(),
            key: format!("probe-fresh/{name}/{root}"),
            root,
        };
        match run(&c) {
            Err(e) if e.contains("absent") => {
                return skip("probe_fixtures_equal_fresh_kicad", &e);
            }
            Err(e) => failed.push(format!("{name}: {e}")),
            Ok(o) => {
                println!("{}", o.line);
                if !o.exact {
                    failed.push(name);
                }
            }
        }
    }
    assert!(failed.is_empty(), "differ from KiCad: {failed:?}");
}
