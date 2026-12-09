//! The typed model on the tree: every element refers to its own top-level list, everything else is kept in
//! the tree, the document prints back unchanged, and an edit made through the tree reads back in the model.

mod common;

use std::collections::BTreeMap;

use common::{demo_projects, files_below, fixtures, read, reference_dir, skip};
use metaclaw_kicad::{Document, parse};
use metaclaw_kicad_sch::Schematic;
use metaclaw_kicad_sch::model::{ItemKind, LabelKind};

/// Heads the model reads as document properties rather than items.
const HEADER: &[&str] = &[
    "version",
    "generator",
    "generator_version",
    "uuid",
    "paper",
    "title_block",
    "lib_symbols",
    "sheet_instances",
    "embedded_fonts",
    "embedded_files",
];

fn expected_heads(kind: ItemKind) -> &'static [&'static str] {
    match kind {
        ItemKind::Symbol => &["symbol"],
        ItemKind::Wire => &["wire"],
        ItemKind::Bus => &["bus"],
        ItemKind::BusEntry => &["bus_entry"],
        ItemKind::Junction => &["junction"],
        ItemKind::NoConnect => &["no_connect"],
        ItemKind::Label => &[
            "label",
            "global_label",
            "hierarchical_label",
            "netclass_flag",
            "directive_label",
        ],
        ItemKind::Sheet => &["sheet"],
        ItemKind::Text => &["text"],
        ItemKind::TextBox => &["text_box"],
        ItemKind::Graphic => &["polyline", "bezier", "rectangle", "circle", "arc"],
        ItemKind::Image => &["image"],
        ItemKind::BusAlias => &["bus_alias"],
        ItemKind::Other => &[],
    }
}

/// Every top-level list is a header, a modelled item with the right head, or kept as `other`.
fn check_coverage(doc: &Document, sch: &Schematic, file: &str) -> BTreeMap<String, usize> {
    let mut counts = BTreeMap::new();
    let root = doc.root();
    let mut items = 0;
    for c in doc.child_lists(root) {
        let head = doc.head(c).unwrap_or("").to_string();
        if HEADER.contains(&head.as_str()) {
            continue;
        }
        let r = sch
            .item(c)
            .unwrap_or_else(|| panic!("{file}: top-level {head} is not in the model"));
        if r.kind == ItemKind::Other {
            assert_eq!(sch.other[r.index].0, c, "{file}");
            *counts.entry(format!("other:{head}")).or_insert(0) += 1;
        } else {
            assert!(
                expected_heads(r.kind).contains(&head.as_str()),
                "{file}: {head} modelled as {:?}",
                r.kind
            );
            *counts.entry(head.clone()).or_insert(0) += 1;
        }
        items += 1;
    }
    assert_eq!(items, sch.items().count(), "{file}");
    // Each list's elements point at their own nodes.
    for (i, s) in sch.symbols.iter().enumerate() {
        assert_eq!(sch.item(s.node).unwrap().index, i);
        for f in &s.fields {
            assert_eq!(doc.parent(f.node), Some(s.node));
            assert_eq!(doc.head(f.node), Some("property"));
        }
        for p in &s.pins {
            assert_eq!(doc.parent(p.node), Some(s.node));
        }
    }
    for (i, l) in sch.lines.iter().enumerate() {
        assert_eq!(sch.item(l.node).unwrap().index, i);
    }
    for (i, l) in sch.labels.iter().enumerate() {
        assert_eq!(sch.item(l.node).unwrap().index, i);
    }
    for (i, s) in sch.sheets.iter().enumerate() {
        assert_eq!(sch.item(s.node).unwrap().index, i);
        for p in &s.pins {
            assert_eq!(doc.parent(p.node), Some(s.node));
            assert_eq!(doc.head(p.node), Some("pin"));
        }
    }
    for l in &sch.lib_symbols {
        assert_eq!(doc.head(l.node), Some("symbol"));
        for p in &l.pins {
            assert_eq!(doc.head(p.node), Some("pin"));
        }
        for g in &l.graphics {
            assert!(doc.head(g.node).is_some());
        }
    }
    counts
}

#[test]
fn usb_sheet_fixture_reads_completely() {
    let path = fixtures().join("usb_sheet.kicad_sch");
    let text = read(&path);
    let doc = parse(text.clone()).unwrap();
    let sch = Schematic::read(&doc).unwrap();
    assert!(sch.warnings.is_empty(), "{:?}", sch.warnings);
    let counts = check_coverage(&doc, &sch, "usb_sheet");
    println!(
        "usb_sheet.kicad_sch: {counts:?}, {} library symbols",
        sch.lib_symbols.len()
    );
    assert!(!sch.symbols.is_empty() && !sch.labels.is_empty() && !sch.lib_symbols.is_empty());
    for s in &sch.symbols {
        let lib = sch.lib_of(s).expect("library symbol");
        assert!(!lib.pins.is_empty() || lib.power.is_some());
        assert!(!s.instances.is_empty(), "per-instance references are read");
    }
    // Reading the model changes nothing in the tree.
    assert_eq!(doc.print(), text);
}

#[test]
fn an_edit_through_the_tree_reads_back_and_keeps_every_other_byte() {
    let text = read(&fixtures().join("usb_sheet.kicad_sch"));
    let mut doc = parse(text.clone()).unwrap();
    let sch = Schematic::read(&doc).unwrap();
    let sym = &sch.symbols[0];
    let value = sym.field("Value").unwrap();
    let atom = doc.atom_at(value.node, 2).unwrap();
    let old = value.value.clone();
    let mut change = doc.set_string(atom, "EDITED \"x\" é").unwrap();
    let again = Schematic::read(&doc).unwrap();
    assert_eq!(again.symbols[0].field_value("Value"), "EDITED \"x\" é");
    assert_eq!(again.symbols.len(), sch.symbols.len());
    let printed = doc.print();
    assert_ne!(printed, text);
    // Only the value's bytes differ.
    let raw_old = metaclaw_kicad::quote_kicad_string(&old);
    assert_eq!(
        printed.replacen("\"EDITED \\\"x\\\" é\"", &raw_old, 1),
        text
    );
    doc.revert(&mut change).unwrap();
    assert_eq!(doc.print(), text);
}

#[test]
fn every_corpus_schematic_reads() {
    let mut files = files_below(&reference_dir(), ".kicad_sch");
    let demos = common::demos_dir();
    files.extend(files_below(&demos, ".kicad_sch"));
    if files.is_empty() {
        return skip("every_corpus_schematic_reads", "no corpus present");
    }
    let mut totals: BTreeMap<String, usize> = BTreeMap::new();
    let mut warnings = 0;
    let (mut demorgan_libs, mut demorgan_placed, mut mirrored, mut rotated, mut multi_unit) =
        (0, 0, 0, 0, 0);
    let mut label_kinds: BTreeMap<String, usize> = BTreeMap::new();
    let mut read_files = 0;
    for f in &files {
        let text = read(f);
        let Ok(doc) = parse(text.clone()) else {
            continue;
        };
        if doc.head(doc.root()) != Some("kicad_sch") {
            continue;
        }
        let sch = Schematic::read(&doc).unwrap_or_else(|e| panic!("{}: {e}", f.display()));
        read_files += 1;
        for (k, v) in check_coverage(&doc, &sch, &f.display().to_string()) {
            *totals.entry(k).or_insert(0) += v;
        }
        warnings += sch.warnings.len();
        demorgan_libs += sch
            .lib_symbols
            .iter()
            .filter(|l| l.has_alternate_body)
            .count();
        demorgan_placed += sch.symbols.iter().filter(|s| s.body_style == 2).count();
        mirrored += sch.symbols.iter().filter(|s| s.mirror.is_some()).count();
        rotated += sch.symbols.iter().filter(|s| s.angle != 0.0).count();
        multi_unit += sch.symbols.iter().filter(|s| sch.unit_count(s) > 1).count();
        for l in &sch.labels {
            *label_kinds.entry(format!("{:?}", l.kind)).or_insert(0) += 1;
        }
        assert_eq!(doc.print(), text, "{}", f.display());
    }
    println!("{read_files} schematics read; top-level items {totals:?}");
    println!(
        "labels {label_kinds:?}; library symbols with a De Morgan body {demorgan_libs}, placed De Morgan \
         {demorgan_placed}, mirrored {mirrored}, rotated {rotated}, multi-unit placements {multi_unit}; \
         warnings {warnings}"
    );
    // The totals are those of the whole corpus; with KiCad's demos absent (the reference project's schematics, no netclass
    // flag) every file present has still been read and printed back above.
    if files_below(&demos, ".kicad_sch").is_empty() {
        return skip(
            "every_corpus_schematic_reads (corpus totals)",
            "KiCad's demos are absent",
        );
    }
    assert!(read_files > 100);
    assert!(label_kinds.contains_key(&format!("{:?}", LabelKind::Directive)));
}

#[test]
fn demo_projects_build_their_hierarchy() {
    let projects = demo_projects();
    if projects.is_empty() {
        return skip(
            "demo_projects_build_their_hierarchy",
            "KiCad's demos are absent",
        );
    }
    for c in &projects {
        let (_docs, p) = common::load(c);
        let p = p.unwrap_or_else(|e| panic!("{}: {e}", c.name));
        assert_eq!(p.instances[0].human_path, "/");
        for (i, inst) in p.instances.iter().enumerate() {
            assert_eq!(p.instance_by_path(&inst.path), Some(i));
            if let Some(par) = inst.parent {
                assert!(par < i, "parents come first");
                assert!(p.instances[par].children.contains(&i));
                assert_eq!(inst.depth, p.instances[par].depth + 1);
            }
        }
    }
}
