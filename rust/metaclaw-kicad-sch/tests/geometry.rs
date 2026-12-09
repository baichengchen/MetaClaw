//! Geometry queries and drawing data. The `rotations` and `dual` probes place rotated and mirrored symbols
//! whose pin ends KiCad itself connected to labels and wires at known points (tests/probes.rs proves the
//! netlist), so the placed pin positions are checked against KiCad, not against a hand formula alone.

mod common;

use common::{fixtures, read, skip};
use metaclaw_kicad::parse;
use metaclaw_kicad_sch::bus::Aliases;
use metaclaw_kicad_sch::query::{SheetQuery, Target};
use metaclaw_kicad_sch::{Conn, Pt, Rect, Schematic, draw_sheet};

fn load(case: &str) -> (metaclaw_kicad::Document, String) {
    let dir = fixtures().join("probes").join(case);
    let f = std::fs::read_dir(&dir)
        .unwrap()
        .filter_map(Result::ok)
        .map(|e| e.path())
        .find(|p| p.to_string_lossy().ends_with(".kicad_sch"))
        .unwrap();
    let t = read(&f);
    (parse(t.clone()).unwrap(), t)
}

fn units(sch: &Schematic) -> Vec<u32> {
    sch.symbols.iter().map(|s| s.unit).collect()
}

#[test]
fn rotated_and_mirrored_pins_meet_their_labels() {
    let (doc, _) = load("rotations");
    let sch = Schematic::read(&doc).unwrap();
    let q = SheetQuery::new(&sch, units(&sch), &Aliases::new());
    // Each resistor's pin 1 sits on a label "A", pin 2 on a label "B" (KiCad's netlist says so).
    for (i, sym) in sch.symbols.iter().enumerate() {
        let lib = sch.lib_of(sym).unwrap();
        for p in q.pins(i) {
            let want = if lib.pins[p.lib_pin].number == "1" {
                "A"
            } else {
                "B"
            };
            let at = q.attached_at(p.end);
            let names: Vec<&str> = at
                .items
                .iter()
                .filter_map(|c| match c {
                    Conn::Label { index } => Some(sch.labels[*index].text.as_str()),
                    _ => None,
                })
                .collect();
            assert_eq!(
                names,
                vec![want],
                "{} pin {}",
                sym.field_value("Reference"),
                lib.pins[p.lib_pin].number
            );
            assert!(at.items.contains(&Conn::Pin {
                symbol: i,
                lib_pin: p.lib_pin
            }));
            assert_eq!(at.groups.len(), 1);
        }
        let bbox = q.symbol_bbox(i);
        for p in q.pins(i) {
            assert!(bbox.contains(p.end) && bbox.contains(p.inner));
        }
    }
    // R1 is rotated by 90: its body lies across the x axis.
    let b = q.symbol_bbox(0);
    assert!(b.max.x - b.min.x > b.max.y - b.min.y);
}

#[test]
fn hits_and_selection() {
    let (doc, _) = load("dual");
    let sch = Schematic::read(&doc).unwrap();
    let q = SheetQuery::new(&sch, units(&sch), &Aliases::new());
    // U1 unit A rotated 90: pin IN ends at (50, 55.08).
    let hits = q.hit_test(Pt::new(50.0, 55.08), 0.5);
    assert!(matches!(hits[0].target, Target::Pin { .. }), "{hits:?}");
    // The wire from (50,55.08) to (50,70): a point in its middle hits the wire.
    let hits = q.hit_test(Pt::new(50.1, 62.0), 0.3);
    assert!(
        hits.iter().any(|h| matches!(h.target, Target::Line { .. })),
        "{hits:?}"
    );
    // The no-connect flag at (84.92, 50).
    let hits = q.hit_test(Pt::new(84.92, 50.0), 0.1);
    assert!(
        hits.iter()
            .any(|h| matches!(h.target, Target::NoConnect { .. }))
    );
    // A point on a wire's interior: the wire passes through without a connection there.
    let at = q.attached_at(Pt::new(70.0, 70.0));
    assert!(at.items.is_empty() && at.on_line_interior.len() == 1);
    // Everything lies inside a big rectangle; nothing inside a far one.
    let all = q.items_in_rect(
        Rect::from_points(Pt::new(0.0, 0.0), Pt::new(300.0, 300.0)),
        false,
    );
    let symbols = all
        .iter()
        .filter(|t| matches!(t, Target::Symbol { .. }))
        .count();
    assert_eq!(symbols, sch.symbols.len());
    assert_eq!(
        all.iter()
            .filter(|t| matches!(t, Target::Line { .. }))
            .count(),
        sch.lines.len()
    );
    assert!(
        q.items_in_rect(
            Rect::from_points(Pt::new(500.0, 500.0), Pt::new(600.0, 600.0)),
            true
        )
        .is_empty()
    );
    // A small rectangle across the U1B body touches it but does not contain it.
    let r = Rect::from_points(Pt::new(89.0, 49.0), Pt::new(91.0, 51.0));
    assert!(
        q.items_in_rect(r, true)
            .contains(&Target::Symbol { index: 1 })
    );
    assert!(
        !q.items_in_rect(r, false)
            .contains(&Target::Symbol { index: 1 })
    );
}

#[test]
fn drawing_data_covers_every_item() {
    let text = read(&fixtures().join("usb_sheet.kicad_sch"));
    let doc = parse(text).unwrap();
    let sch = Schematic::read(&doc).unwrap();
    let d = draw_sheet(&sch, &|i| sch.symbols[i].unit, &|i| {
        sch.symbols[i].field_value("Reference").to_string()
    });
    assert_eq!(d.symbols.len(), sch.symbols.len());
    assert_eq!(d.labels.len(), sch.labels.len());
    assert_eq!(d.lines.len(), sch.lines.len());
    for (i, s) in d.symbols.iter().enumerate() {
        assert_eq!(s.id.index, i);
        assert_eq!(s.id.node, sch.symbols[i].node.as_u32());
        let lib = sch.lib_of(&sch.symbols[i]).unwrap();
        assert!(!s.body.is_empty() || lib.graphics.is_empty());
        assert_eq!(
            s.pins.len(),
            lib.pins_of(s.unit, sch.symbols[i].body_style).count()
        );
        for p in &s.pins {
            assert!(s.bbox.contains(p.end));
        }
    }
    let json = serde_json::to_string(&d).unwrap();
    println!(
        "usb_sheet drawing: {} symbols, {} body primitives, {} pins, {} labels, JSON {} bytes",
        d.symbols.len(),
        d.symbols.iter().map(|s| s.body.len()).sum::<usize>(),
        d.symbols.iter().map(|s| s.pins.len()).sum::<usize>(),
        d.labels.len(),
        json.len()
    );
}

#[test]
fn power_sheet_drawing_and_queries() {
    // The reference project's largest sheet (generator-drawn: one label per pin).
    let Some(path) = common::array_project().and_then(|c| common::largest_sub_sheet(&c)) else {
        return skip(
            "power_sheet_drawing_and_queries",
            "the reference project is absent",
        );
    };
    let doc = parse(read(&path)).unwrap();
    let sch = Schematic::read(&doc).unwrap();
    let q = SheetQuery::new(&sch, units(&sch), &Aliases::new());
    // In the label-per-pin style every label sits on a pin end or a power symbol: a hit at a label's anchor
    // finds the label, and something is attached there.
    for l in &sch.labels {
        let at = q.attached_at(l.at);
        assert!(at.items.len() >= 2, "label {} attaches to nothing", l.text);
        let hits = q.hit_test(l.at, 0.05);
        assert!(
            hits.iter()
                .any(|h| matches!(h.target, Target::Label { .. }))
        );
    }
    let d = draw_sheet(&sch, &|i| sch.symbols[i].unit, &|i| {
        sch.symbols[i].field_value("Reference").to_string()
    });
    let json = serde_json::to_string(&d).unwrap();
    println!(
        "largest sheet drawing: {} symbols, {} primitives, JSON {} bytes",
        d.symbols.len(),
        d.symbols
            .iter()
            .map(|s| s.body.len() + s.pins.len())
            .sum::<usize>(),
        json.len()
    );
}

#[test]
fn instance_queries_and_drawings_use_the_instance_references() {
    let Some(c) = common::array_project() else {
        return skip(
            "instance_queries_and_drawings_use_the_instance_references",
            "the reference project is absent",
        );
    };
    let (_docs, p) = common::load(&c);
    let p = p.unwrap();
    // The sheet file used by the most instances.
    let mut uses: std::collections::BTreeMap<String, usize> = std::collections::BTreeMap::new();
    for inst in &p.instances {
        *uses.entry(inst.file.clone()).or_insert(0) += 1;
    }
    let repeated = uses
        .iter()
        .max_by_key(|(_, n)| **n)
        .map(|(f, _)| f.clone())
        .unwrap();
    assert!(
        uses[&repeated] >= 2,
        "the reference project repeats a sheet"
    );
    let element: Vec<usize> = p.instances_of(&repeated).collect();
    let a = metaclaw_kicad_sch::draw_instance(&p, element[0]);
    let b = metaclaw_kicad_sch::draw_instance(&p, element[1]);
    let ra: Vec<&str> = a
        .symbols
        .iter()
        .map(|s| s.reference.as_str())
        .filter(|r| !r.starts_with('#'))
        .collect();
    let rb: Vec<&str> = b
        .symbols
        .iter()
        .map(|s| s.reference.as_str())
        .filter(|r| !r.starts_with('#'))
        .collect();
    assert_eq!(ra.len(), rb.len());
    assert!(
        ra.iter().zip(&rb).all(|(x, y)| x != y),
        "instances draw their own references"
    );
    let q = SheetQuery::for_instance(&p, element[0]);
    assert_eq!(q.conn.groups.len(), {
        let n = metaclaw_kicad_sch::build_netlist(&p);
        n.connectivity[n.instances[element[0]].connectivity]
            .groups
            .len()
    });
}

/// Parts counted from drawings alone, by the rule stated on `SymbolDrawing::on_board` (what a view that only
/// holds drawings can count).
fn parts_drawn(project: &metaclaw_kicad_sch::Project) -> usize {
    let mut parts = std::collections::BTreeSet::new();
    for instance in 0..project.instances.len() {
        for s in metaclaw_kicad_sch::draw_instance(project, instance).symbols {
            if s.reference.starts_with('#') || !s.on_board {
                continue;
            }
            parts.insert((s.reference, (s.unit_count <= 1).then_some(instance)));
        }
    }
    parts.len()
}

fn probe_project(docs: &[(String, metaclaw_kicad::Document)]) -> metaclaw_kicad_sch::Project {
    let root = docs
        .iter()
        .find(|(n, _)| n.starts_with("root_"))
        .map(|(n, _)| n.clone())
        .unwrap();
    metaclaw_kicad_sch::Project::build(&root, docs.iter().map(|(p, d)| (p.as_str(), d))).unwrap()
}

/// The drawing of a symbol carries what a part count needs (`reference`, `unit_count`, `on_board`): counted
/// from the drawings of every sheet instance, the parts are the components of the netlist, which the probes'
/// stored netlists show to be KiCad's (a multi-unit part once, a reference once per sheet, power symbols not).
#[test]
fn drawn_symbols_count_the_parts_of_the_netlist() {
    let mut dirs: Vec<_> = std::fs::read_dir(fixtures().join("probes"))
        .unwrap()
        .filter_map(Result::ok)
        .map(|e| e.path())
        .filter(|p| p.is_dir())
        .collect();
    dirs.sort();
    assert!(dirs.len() >= 20, "probe fixtures missing");
    let mut multi_unit = 0;
    let mut power = 0;
    for dir in &dirs {
        let docs = common::read_documents(dir);
        let project = probe_project(&docs);
        let kicad =
            metaclaw_kicad_sch::read_kicad_netlist(&parse(read(&dir.join("kicad.net"))).unwrap())
                .unwrap();
        let ours = metaclaw_kicad_sch::build_netlist(&project);
        let name = dir.file_name().unwrap().to_string_lossy().into_owned();
        assert_eq!(parts_drawn(&project), ours.components.len(), "{name}");
        assert_eq!(
            parts_drawn(&project),
            kicad.components.len(),
            "{name}: KiCad's netlist"
        );
        for instance in 0..project.instances.len() {
            for s in metaclaw_kicad_sch::draw_instance(&project, instance).symbols {
                multi_unit += usize::from(s.unit_count > 1);
                power += usize::from(s.power);
                assert!(s.unit_count >= 1, "{name} {}", s.reference);
            }
        }
    }
    assert!(
        multi_unit > 0 && power > 0,
        "the probes hold multi-unit parts and power symbols"
    );

    // The component list probe: R5 on two sheets is two parts, the two symbols R6 of one sheet are one, the
    // multi-unit U? of three sheet instances is one; ten components in KiCad's netlist.
    let dir = fixtures().join("probes/component_list");
    let docs = common::read_documents(&dir);
    assert_eq!(parts_drawn(&probe_project(&docs)), 10);

    // One of them left off the board is no part: `(on_board no)` on the root sheet's R5 (the R5 of the other
    // sheet stays). kicad-cli 10.0 lists nine components for this change (measured 2026-11-16).
    let off: Vec<(String, metaclaw_kicad::Document)> = std::fs::read_dir(&dir)
        .unwrap()
        .filter_map(Result::ok)
        .map(|e| e.path())
        .filter(|p| p.to_string_lossy().ends_with(".kicad_sch"))
        .map(|p| {
            let name = p.file_name().unwrap().to_string_lossy().into_owned();
            let mut text = read(&p);
            if name.starts_with("root_") {
                let at = text.find("(property \"Reference\" \"R5\"").unwrap();
                let flag = text[..at].rfind("(on_board yes)").unwrap();
                text.replace_range(flag..flag + "(on_board yes)".len(), "(on_board no)");
            }
            (name, parse(text).unwrap())
        })
        .collect();
    let project = probe_project(&off);
    let drawn: Vec<bool> = metaclaw_kicad_sch::draw_instance(&project, 0)
        .symbols
        .iter()
        .filter(|s| s.reference == "R5")
        .map(|s| s.on_board)
        .collect();
    assert_eq!(drawn, [false]);
    assert_eq!(parts_drawn(&project), 9);
    assert_eq!(
        metaclaw_kicad_sch::build_netlist(&project).components.len(),
        9
    );
}

/// The same on the reference project (the studio's example): the parts counted from the drawings are the
/// components of its netlist; fewer than its placed symbols when a part is drawn as several units.
#[test]
fn reference_project_parts_from_drawings() {
    let Some(c) = common::array_project() else {
        return skip(
            "reference_project_parts_from_drawings",
            "the reference project is absent",
        );
    };
    let (_, project) = common::load(&c);
    let project = project.unwrap();
    let parts = parts_drawn(&project);
    let mut placed = 0;
    let mut units_beyond_first = 0;
    for instance in 0..project.instances.len() {
        let mut seen = std::collections::BTreeSet::new();
        for s in metaclaw_kicad_sch::draw_instance(&project, instance).symbols {
            if s.reference.starts_with('#') || !s.on_board {
                continue;
            }
            placed += 1;
            if s.unit_count > 1 && !seen.insert(s.reference.clone()) {
                units_beyond_first += 1;
            }
        }
    }
    println!(
        "{}: {} sheet instances, {placed} placed symbols on the board, {parts} parts ({units_beyond_first} further units of multi-unit parts)",
        c.name,
        project.instances.len()
    );
    assert_eq!(
        parts,
        metaclaw_kicad_sch::build_netlist(&project).components.len()
    );
    assert!(parts <= placed);
}
