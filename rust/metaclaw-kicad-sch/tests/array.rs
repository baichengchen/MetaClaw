//! The studio's example, the MetaCapsule RX32 receiver array (2026-11-16): the deepest hierarchy the studio opens
//! (root, host sheets, `group.kicad_sch` used 4 times, each with `element.kicad_sch` used 8 times: 55 instances).
//! KiCad is the referee: the netlist of `kicad-cli sch export netlist` equals ours in every component, net, name
//! and pin; every sheet instance of KiCad's netlist (`(sheet (number) (name))`) is one of ours with the same page
//! and human path; each file is read once however many instances use it; per-instance references differ.
//! SKIPPED with a printed reason when the source folder or kicad-cli is absent.

mod common;

use std::collections::BTreeMap;
use std::time::Instant;

use common::{array_project, kicad_netlist, kicad_netlist_text, load, skip};
use metaclaw_kicad::parse;
use metaclaw_kicad_sch::{build_netlist, compare};

#[test]
fn array_netlist_equals_kicad_in_every_net_and_pin() {
    let Some(c) = array_project() else {
        return skip(
            "array_netlist_equals_kicad_in_every_net_and_pin",
            "the reference project (tests/common REFERENCE_PROJECT) is absent",
        );
    };
    let (kicad, cli_s) = match kicad_netlist(&c) {
        Ok(v) => v,
        Err(e) if e.contains("absent") => {
            return skip("array_netlist_equals_kicad_in_every_net_and_pin", &e);
        }
        Err(e) => panic!("{e}"),
    };
    let t = Instant::now();
    let (_docs, project) = load(&c);
    let project = project.expect("the receiver array loads");
    let net = build_netlist(&project);
    let ms = t.elapsed().as_secs_f64() * 1e3;
    let cmp = compare(&net, &kicad, 8);
    println!(
        "receiver array: instances {} components {}/{} nets {}/{} matched {} pins {}/{} names differing {} \
         node attrs differing {} field/flag diffs {} ({ms:.1} ms from text, kicad-cli {cli_s:.1} s)",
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
    );
    for d in cmp.partition_diffs.iter().take(4) {
        println!("  partition: {d}");
    }
    for d in cmp.name_diffs.iter().take(6) {
        println!("  name: ours {:?} KiCad {:?}", d.0, d.1);
    }
    assert!(cmp.exact(), "the netlist differs from KiCad's");
    assert!(
        cmp.attributes_equal(),
        "fields, DNP or BOM flags differ from KiCad's"
    );
    assert_eq!(cmp.nets_matched, cmp.nets_kicad, "every KiCad net matched");
    assert_eq!(cmp.pins_ours, cmp.pins_kicad, "every pin");
}

#[test]
fn array_sheet_instances_pages_and_one_document_per_file() {
    let Some(c) = array_project() else {
        return skip(
            "array_sheet_instances_pages_and_one_document_per_file",
            "the reference project (tests/common REFERENCE_PROJECT) is absent",
        );
    };
    let (_docs, project) = load(&c);
    let project = project.expect("the receiver array loads");
    // Instances: unique paths; files: one parsed schematic per file.
    let mut per_file: BTreeMap<&str, usize> = BTreeMap::new();
    for i in &project.instances {
        *per_file.entry(i.file.as_str()).or_default() += 1;
    }
    let paths: std::collections::BTreeSet<&str> =
        project.instances.iter().map(|i| i.path.as_str()).collect();
    assert_eq!(
        paths.len(),
        project.instances.len(),
        "instance paths are unique"
    );
    assert_eq!(
        project.files.len(),
        per_file.len(),
        "each file read once: {} files, {} used",
        project.files.len(),
        per_file.len()
    );
    let deepest = project.instances.iter().map(|i| i.depth).max().unwrap_or(0);
    let (most_file, most) = per_file
        .iter()
        .max_by_key(|(_, n)| **n)
        .map(|(f, n)| (*f, *n))
        .unwrap();
    println!(
        "receiver array: {} instances of {} files, deepest {} sheets on a path; {most_file} used {most} times",
        project.instances.len(),
        project.files.len(),
        deepest
    );
    assert_eq!(deepest, 3, "three levels: the root, a group, an element");
    assert!(most >= 32, "one file used by 32 instances");

    // KiCad's sheets: every (number, name) pair is ours.
    // Its own scratch copy (the netlist test runs kicad-cli on the same project in parallel).
    let mut own = c.clone();
    own.key = format!("{}-pages", c.key);
    let (text, _) = match kicad_netlist_text(&own) {
        Ok(v) => v,
        Err(e) if e.contains("absent") => {
            return skip(
                "array_sheet_instances_pages_and_one_document_per_file (KiCad's pages)",
                &e,
            );
        }
        Err(e) => panic!("{e}"),
    };
    let doc = parse(text).expect("KiCad's netlist parses");
    let root = doc.root();
    let design = doc.find_list(root, "design").expect("(design");
    let mut kicad: Vec<(String, String)> = Vec::new();
    for sheet in doc.find_lists(design, "sheet") {
        let number = doc
            .find_list(sheet, "number")
            .and_then(|l| doc.str_at(l, 1))
            .map(|s| s.into_owned())
            .unwrap_or_default();
        let name = doc
            .find_list(sheet, "name")
            .and_then(|l| doc.str_at(l, 1))
            .map(|s| s.into_owned())
            .unwrap_or_default();
        kicad.push((name, number));
    }
    kicad.sort();
    let mut ours: Vec<(String, String)> = project
        .instances
        .iter()
        .map(|i| (i.human_path.clone(), i.page.clone()))
        .collect();
    ours.sort();
    assert_eq!(
        ours.len(),
        kicad.len(),
        "instances: ours {}, KiCad {}",
        ours.len(),
        kicad.len()
    );
    let differ: Vec<_> = ours
        .iter()
        .zip(&kicad)
        .filter(|(a, b)| a != b)
        .take(6)
        .collect();
    assert!(
        differ.is_empty(),
        "human path / page differ from KiCad's: {differ:?}"
    );

    // Per-instance references: the components of two instances of the most-used file share no reference.
    let net = build_netlist(&project);
    let of_file: Vec<&str> = project
        .instances
        .iter()
        .filter(|i| i.file == most_file)
        .map(|i| i.human_path.as_str())
        .collect();
    let refs_of = |human: &str| -> std::collections::BTreeSet<String> {
        net.components
            .iter()
            .filter(|c| c.sheet_names == human)
            .map(|c| c.reference.clone())
            .collect()
    };
    let (a, b) = (refs_of(of_file[0]), refs_of(of_file[of_file.len() - 1]));
    assert!(
        !a.is_empty() && a.is_disjoint(&b),
        "first and last instance of {most_file} have their own references"
    );
    println!(
        "first and last instance of {most_file}: {} references each, e.g. {:?} / {:?}",
        a.len(),
        a.iter().next(),
        b.iter().next()
    );
}
