//! Schematic edit commands on small real files (in tests/fixtures, so they run in a clean checkout): each
//! command kind applies, keeps the model equal to a fresh read of the printed file, reverts to the exact
//! bytes and redoes to the same bytes; the commands round-trip through JSON; and the semantics an editor
//! relies on (attached labels follow, references per instance, library copies, sheet pin pairs, checks).

mod common;
mod edit_common;

use common::fixtures;
use edit_common::pick::{clear_move, free_point, pin_ends, symbol_with_attachments};
use edit_common::{check_models, open_dir, snapshot};
use metaclaw_kicad::parse;
use metaclaw_kicad_sch::checks::{
    dangling_labels, duplicate_references, unannotated, unconnected_pins,
};
use metaclaw_kicad_sch::{
    Mirror, NewLabelKind, Pt, SchCommand, SchEditor, SeededUuids, SymbolFlag,
};

const USB: &str = "usb_sheet.kicad_sch";

fn usb() -> SchEditor {
    let text = common::read(&fixtures().join(USB));
    let mut ed = SchEditor::open(USB, vec![(USB.to_string(), parse(text).unwrap())]).unwrap();
    let lib = common::read(&fixtures().join("switches.kicad_sym"));
    ed.add_library("switches", parse(lib).unwrap()).unwrap();
    ed
}

fn nets_json(ed: &SchEditor) -> String {
    let n = ed.netlist();
    serde_json::to_string(&(&n.nets, &n.components)).unwrap()
}

/// Commands of every kind for the usb sheet, chosen from its contents.
fn usb_commands(ed: &SchEditor) -> Vec<SchCommand> {
    let f = USB.to_string();
    let sch = &ed.project().files[USB];
    let part = symbol_with_attachments(ed, USB, true, 2).expect("a part with labels on its pins");
    let sym = sch.symbols[part].uuid.clone();
    let free = free_point(sch, 0.0);
    let label = sch
        .labels
        .iter()
        .find(|l| l.kind == metaclaw_kicad_sch::model::LabelKind::Local)
        .unwrap()
        .uuid
        .clone();
    vec![
        SchCommand::Move {
            file: f.clone(),
            items: vec![sym.clone()],
            delta: clear_move(ed, USB, part),
            snap: Some(1.27),
        },
        SchCommand::Move {
            file: f.clone(),
            items: vec![label.clone()],
            delta: Pt::new(2.54, 0.0),
            snap: None,
        },
        SchCommand::Rotate {
            file: f.clone(),
            symbol: sym.clone(),
            ccw: true,
        },
        SchCommand::Rotate {
            file: f.clone(),
            symbol: sym.clone(),
            ccw: false,
        },
        SchCommand::Mirror {
            file: f.clone(),
            symbol: sym.clone(),
            axis: Mirror::X,
        },
        SchCommand::Mirror {
            file: f.clone(),
            symbol: sym.clone(),
            axis: Mirror::Y,
        },
        SchCommand::SetField {
            file: f.clone(),
            symbol: sym.clone(),
            name: "Value".into(),
            value: "4k7 \"edited\" é".into(),
        },
        SchCommand::SetField {
            file: f.clone(),
            symbol: sym.clone(),
            name: "Reference".into(),
            value: "R99".into(),
        },
        SchCommand::SetReference {
            file: f.clone(),
            symbol: sym.clone(),
            path: None,
            reference: "R98".into(),
        },
        SchCommand::AddField {
            file: f.clone(),
            symbol: sym.clone(),
            name: "MPN".into(),
            value: "RC0402".into(),
            visible: true,
        },
        SchCommand::SetFieldVisible {
            file: f.clone(),
            symbol: sym.clone(),
            name: "Footprint".into(),
            visible: true,
        },
        SchCommand::SetFieldVisible {
            file: f.clone(),
            symbol: sym.clone(),
            name: "Value".into(),
            visible: false,
        },
        SchCommand::SetFlag {
            file: f.clone(),
            symbol: sym.clone(),
            flag: SymbolFlag::Dnp,
            value: true,
        },
        SchCommand::SetFlag {
            file: f.clone(),
            symbol: sym.clone(),
            flag: SymbolFlag::ExcludeFromBom,
            value: true,
        },
        SchCommand::SetFlag {
            file: f.clone(),
            symbol: sym.clone(),
            flag: SymbolFlag::ExcludeFromBoard,
            value: true,
        },
        SchCommand::Delete {
            file: f.clone(),
            items: vec![sym.clone(), label.clone()],
        },
        SchCommand::AddWire {
            file: f.clone(),
            points: vec![
                free,
                free + Pt::new(10.16, 0.0),
                free + Pt::new(10.16, 5.08),
            ],
            bus: false,
        },
        SchCommand::AddJunction {
            file: f.clone(),
            at: free,
        },
        SchCommand::AddNoConnect {
            file: f.clone(),
            at: free,
        },
        SchCommand::AddLabel {
            file: f.clone(),
            kind: NewLabelKind::Local,
            text: "EDIT_L".into(),
            at: free,
            angle: 180.0,
            shape: "input".into(),
        },
        SchCommand::AddLabel {
            file: f.clone(),
            kind: NewLabelKind::Global,
            text: "EDIT_G".into(),
            at: free,
            angle: 0.0,
            shape: "output".into(),
        },
        SchCommand::AddLabel {
            file: f.clone(),
            kind: NewLabelKind::Hierarchical,
            text: "EDIT_H".into(),
            at: free,
            angle: 90.0,
            shape: "bidirectional".into(),
        },
        SchCommand::AddText {
            file: f.clone(),
            text: "edited\nsecond line".into(),
            at: free,
            angle: 0.0,
        },
        SchCommand::AddSymbol {
            file: f.clone(),
            lib_id: "Device:R".into(),
            library: None,
            at: free,
            angle: 90.0,
            mirror: None,
            unit: 1,
            annotate: true,
        },
        SchCommand::AddSymbol {
            file: f.clone(),
            lib_id: "switches:SN74CBTLV3251PW".into(),
            library: Some("switches".into()),
            at: free,
            angle: 0.0,
            mirror: Some(Mirror::Y),
            unit: 1,
            annotate: false,
        },
        SchCommand::Duplicate {
            file: f.clone(),
            items: vec![sym.clone(), label.clone()],
            delta: Pt::new(0.0, 50.8),
        },
        SchCommand::RenameLabel {
            file: f.clone(),
            label: label.clone(),
            text: "RENAMED".into(),
        },
    ]
}

#[test]
fn every_command_reverts_exactly_and_keeps_the_model() {
    let base = usb();
    let cmds = usb_commands(&base);
    let original = snapshot(&base);
    let mut kinds = std::collections::BTreeSet::new();
    for (k, cmd) in cmds.iter().enumerate() {
        let json = serde_json::to_string(cmd).unwrap();
        let back: SchCommand = serde_json::from_str(&json).unwrap();
        assert_eq!(&back, cmd, "JSON round trip of {json}");
        let mut ed = usb();
        let mut uuids = SeededUuids::new(k as u64);
        let step = ed
            .execute(cmd, &mut uuids)
            .unwrap_or_else(|e| panic!("{json}: {e}"));
        let edited = snapshot(&ed);
        assert_ne!(edited, original, "{json} changed nothing");
        check_models(&ed).unwrap_or_else(|d| panic!("{json}: {d:?}"));
        let stats = ed.last_refresh();
        assert!(stats.items_read <= 12, "{json}: {stats:?}");
        let _ = ed.netlist();
        ed.undo().unwrap();
        assert_eq!(
            snapshot(&ed),
            original,
            "{json}: undo did not restore the bytes"
        );
        check_models(&ed).unwrap_or_else(|d| panic!("{json} undone: {d:?}"));
        ed.redo().unwrap();
        assert_eq!(snapshot(&ed), edited, "{json}: redo differs");
        check_models(&ed).unwrap_or_else(|d| panic!("{json} redone: {d:?}"));
        kinds.insert(cmd.kind());
        println!("{}: \"{}\", {:?}", cmd.kind(), step.label, stats);
    }
    // remove_field and add_sheet_pin have their own tests below (the sheet has no user field and no sheet).
    assert_eq!(kinds.len(), 17, "command kinds covered: {kinds:?}");
}

#[test]
fn removing_a_user_field_reverts_exactly() {
    let mut ed = usb();
    let sym = ed.project().files[USB].symbols[0].uuid.clone();
    let mut uuids = SeededUuids::new(4);
    let original = snapshot(&ed);
    ed.execute(
        &SchCommand::AddField {
            file: USB.into(),
            symbol: sym.clone(),
            name: "MPN".into(),
            value: "X1".into(),
            visible: false,
        },
        &mut uuids,
    )
    .unwrap();
    let with_field = snapshot(&ed);
    ed.execute(
        &SchCommand::RemoveField {
            file: USB.into(),
            symbol: sym,
            name: "MPN".into(),
        },
        &mut uuids,
    )
    .unwrap();
    check_models(&ed).unwrap();
    assert!(ed.project().files[USB].symbols[0].field("MPN").is_none());
    ed.undo().unwrap();
    assert_eq!(snapshot(&ed), with_field);
    ed.undo().unwrap();
    assert_eq!(snapshot(&ed), original);
    check_models(&ed).unwrap();
}

#[test]
fn moved_and_turned_symbols_keep_their_connections() {
    let base = usb();
    let before = nets_json(&base);
    let part = symbol_with_attachments(&base, USB, true, 2).unwrap();
    let sym = base.project().files[USB].symbols[part].uuid.clone();
    let mut uuids = SeededUuids::new(1);
    let mut ed = usb();
    let d = clear_move(&ed, USB, part);
    let cmds = [
        SchCommand::Move {
            file: USB.into(),
            items: vec![sym.clone()],
            delta: d,
            snap: Some(1.27),
        },
        SchCommand::Rotate {
            file: USB.into(),
            symbol: sym.clone(),
            ccw: true,
        },
        SchCommand::Mirror {
            file: USB.into(),
            symbol: sym.clone(),
            axis: Mirror::Y,
        },
        SchCommand::Rotate {
            file: USB.into(),
            symbol: sym.clone(),
            ccw: false,
        },
        SchCommand::Mirror {
            file: USB.into(),
            symbol: sym.clone(),
            axis: Mirror::X,
        },
    ];
    for c in &cmds {
        ed.execute(c, &mut uuids).unwrap();
        let i = ed.project().files[USB]
            .symbols
            .iter()
            .position(|s| s.uuid == sym)
            .unwrap();
        // Every pin end still carries a label.
        let sch = &ed.project().files[USB];
        for p in pin_ends(&ed, USB, i) {
            assert!(
                sch.labels.iter().any(|l| l.at.iu() == p.iu()),
                "{}: no label at {p:?}",
                c.kind()
            );
        }
        assert_eq!(nets_json(&ed), before, "{} changed the netlist", c.kind());
    }
    // The symbol was moved, not just its labels: its anchor is on the 1.27 grid at the new place.
    let s = &ed.project().files[USB].symbols[ed.project().files[USB]
        .symbols
        .iter()
        .position(|s| s.uuid == sym)
        .unwrap()];
    assert!((s.at.x / 1.27 - (s.at.x / 1.27).round()).abs() < 1e-6);
    // KiCad writes the orientation it would: after these steps the transform is listed.
    assert!(s.transform.orientation().is_some());
}

#[test]
fn inserted_items_get_kicads_layout() {
    let mut ed = usb();
    let mut uuids = SeededUuids::new(3);
    let at = Pt::new(300.0, 20.32);
    ed.execute(
        &SchCommand::AddJunction {
            file: USB.into(),
            at,
        },
        &mut uuids,
    )
    .unwrap();
    // The fixture may be checked out with CRLF line ends; the layout is what is compared.
    let text = String::from_utf8(ed.serialize(USB).unwrap())
        .unwrap()
        .replace("\r\n", "\n");
    let u = &ed.project().files[USB]
        .junctions
        .iter()
        .find(|j| j.at.iu() == at.iu())
        .unwrap()
        .uuid;
    let want = format!(
        "\t(junction\n\t\t(at 300 20.32)\n\t\t(diameter 0)\n\t\t(color 0 0 0 0)\n\t\t(uuid \"{u}\")\n\t)\n"
    );
    if !text.contains(&want) {
        let i = text.find(u.as_str()).unwrap();
        panic!(
            "junction text not as KiCad writes it:\n{:?}",
            &text[i.saturating_sub(120)..i + 60]
        );
    }
    ed.execute(
        &SchCommand::AddWire {
            file: USB.into(),
            points: vec![at, at + Pt::new(5.08, 0.0)],
            bus: false,
        },
        &mut uuids,
    )
    .unwrap();
    let text = String::from_utf8(ed.serialize(USB).unwrap())
        .unwrap()
        .replace("\r\n", "\n");
    assert!(text.contains("\t(wire\n\t\t(pts\n\t\t\t(xy 300 20.32) (xy 305.08 20.32)\n\t\t)\n\t\t(stroke\n\t\t\t(width 0)\n\t\t\t(type default)\n\t\t)\n"));
}

#[test]
fn added_symbols_take_free_references_for_every_instance() {
    let dir = fixtures().join("probes/repeat");
    let mut ed = open_dir(&dir, "root_repeat.kicad_sch");
    let mut uuids = SeededUuids::new(5);
    let before: Vec<String> = ed
        .project()
        .placed_symbols()
        .into_iter()
        .map(|p| p.2)
        .collect();
    ed.execute(
        &SchCommand::AddSymbol {
            file: "child.kicad_sch".into(),
            lib_id: "p:R".into(),
            library: None,
            at: Pt::new(50.8, 50.8),
            angle: 0.0,
            mirror: None,
            unit: 1,
            annotate: true,
        },
        &mut uuids,
    )
    .unwrap();
    let after: Vec<String> = ed
        .project()
        .placed_symbols()
        .into_iter()
        .map(|p| p.2)
        .collect();
    let new: Vec<&String> = after.iter().filter(|r| !before.contains(r)).collect();
    assert_eq!(
        new.len(),
        2,
        "one reference per instance of the repeated sheet: {new:?}"
    );
    assert!(duplicate_references(ed.project()).is_empty());
    check_models(&ed).unwrap();
    // Per-instance reference.
    let child = &ed.project().files["child.kicad_sch"];
    let sym = child.symbols.last().unwrap();
    let path = sym.instances[1].path.clone();
    let uuid = sym.uuid.clone();
    let r0 = sym.instances[0].reference.clone();
    ed.execute(
        &SchCommand::SetReference {
            file: "child.kicad_sch".into(),
            symbol: uuid.clone(),
            path: Some(path.clone()),
            reference: r0.clone(),
        },
        &mut uuids,
    )
    .unwrap();
    let dups = duplicate_references(ed.project());
    assert_eq!(dups.len(), 1, "{dups:?}");
    assert!(
        ed.execute(
            &SchCommand::SetReference {
                file: "child.kicad_sch".into(),
                symbol: uuid,
                path: None,
                reference: "R1".into()
            },
            &mut uuids
        )
        .is_err(),
        "a repeated sheet needs the instance path"
    );
    check_models(&ed).unwrap();
}

#[test]
fn sheet_pin_pairs_and_checks() {
    let dir = fixtures().join("probes/sheetpin_local");
    let mut ed = open_dir(&dir, "root_sheetpin_local.kicad_sch");
    let root = ed.project().root_file.clone();
    let sheet = ed.project().files[&root].sheets[0].clone();
    let child_file = ed.project().instances[1].file.clone();
    let mut uuids = SeededUuids::new(9);
    let original = snapshot(&ed);
    let step = ed
        .execute(
            &SchCommand::AddSheetPin {
                file: root.clone(),
                sheet: sheet.uuid.clone(),
                name: "NEW_PIN".into(),
                shape: "input".into(),
                at: Pt::new(sheet.at.x - 3.0, sheet.at.y + 15.0),
                label_at: Pt::new(20.32, 20.32),
                label_angle: 180.0,
            },
            &mut uuids,
        )
        .unwrap();
    assert_eq!(step.documents.len(), 2, "{step:?}");
    let s = &ed.project().files[&root].sheets[0];
    let pin = s.pins.iter().find(|p| p.name == "NEW_PIN").unwrap();
    assert_eq!(pin.at.x, sheet.at.x);
    assert_eq!(pin.angle, 180.0);
    assert!(
        ed.project().files[&child_file]
            .labels
            .iter()
            .any(|l| l.text == "NEW_PIN")
    );
    check_models(&ed).unwrap();
    // The new hierarchical label is on its own: it connects to nothing.
    let net = ed.netlist();
    assert!(
        dangling_labels(ed.project(), &net)
            .iter()
            .any(|l| l.text == "NEW_PIN")
    );
    ed.undo().unwrap();
    assert_eq!(snapshot(&ed), original);
    // Unannotated and unconnected parts.
    ed.execute(
        &SchCommand::AddSymbol {
            file: root.clone(),
            lib_id: ed.project().files[&root].symbols[0].lib_id.clone(),
            library: None,
            at: Pt::new(200.0, 150.0),
            angle: 0.0,
            mirror: None,
            unit: 1,
            annotate: false,
        },
        &mut uuids,
    )
    .unwrap();
    assert_eq!(unannotated(ed.project()).len(), 1);
    ed.undo().unwrap();
    ed.execute(
        &SchCommand::AddSymbol {
            file: root.clone(),
            lib_id: ed.project().files[&root].symbols[0].lib_id.clone(),
            library: None,
            at: Pt::new(200.0, 150.0),
            angle: 0.0,
            mirror: None,
            unit: 1,
            annotate: true,
        },
        &mut uuids,
    )
    .unwrap();
    let net = ed.netlist();
    let open = unconnected_pins(ed.project(), &net);
    assert!(!open.is_empty(), "a new part's pins are unconnected");
    let new = ed.project().files[&root]
        .symbols
        .iter()
        .position(|s| s.uuid == open[0].symbol_uuid)
        .unwrap();
    let at = pin_ends(&ed, &root, new)[0];
    ed.execute(
        &SchCommand::AddNoConnect {
            file: root.clone(),
            at,
        },
        &mut uuids,
    )
    .unwrap();
    let net = ed.netlist();
    let now = unconnected_pins(ed.project(), &net);
    assert_eq!(
        now.len(),
        open.len() - 1,
        "a no-connect flag settles the pin: {open:?} -> {now:?}"
    );
}

#[test]
fn refused_commands_change_nothing() {
    let mut ed = usb();
    let original = snapshot(&ed);
    let sym = ed.project().files[USB].symbols[0].uuid.clone();
    let mut uuids = SeededUuids::new(2);
    let bad = [
        SchCommand::RemoveField {
            file: USB.into(),
            symbol: sym.clone(),
            name: "Value".into(),
        },
        SchCommand::SetField {
            file: USB.into(),
            symbol: sym.clone(),
            name: "NoSuchField".into(),
            value: "x".into(),
        },
        SchCommand::Move {
            file: USB.into(),
            items: vec!["00000000-0000-0000-0000-000000000000".into()],
            delta: Pt::new(1.0, 0.0),
            snap: None,
        },
        SchCommand::AddSymbol {
            file: USB.into(),
            lib_id: "Nope:Nothing".into(),
            library: None,
            at: Pt::new(0.0, 0.0),
            angle: 0.0,
            mirror: None,
            unit: 1,
            annotate: true,
        },
        SchCommand::AddWire {
            file: USB.into(),
            points: vec![Pt::new(1.0, 1.0)],
            bus: false,
        },
        SchCommand::AddField {
            file: USB.into(),
            symbol: sym,
            name: "Value".into(),
            value: "x".into(),
            visible: true,
        },
    ];
    for c in &bad {
        assert!(ed.execute(c, &mut uuids).is_err(), "{c:?} was accepted");
        assert_eq!(snapshot(&ed), original);
    }
    assert!(!ed.session().history().can_undo());
}
