//! Hostile commands an editor or a browser could send: non-finite numbers, angles KiCad cannot hold,
//! shapes that would inject S-expression text, empty or duplicated item lists, unknown files and uuids,
//! zero-length wires, malformed JSON. Each command is either refused with nothing changed, or applied so
//! that the printed file reads again into an equal model, contains no non-finite number, and undo gives
//! back every byte. Nothing may panic.

mod common;
mod edit_common;

use std::panic::{AssertUnwindSafe, catch_unwind};

use common::fixtures;
use edit_common::pick::symbol_with_attachments;
use edit_common::{check_models, snapshot};
use metaclaw_kicad::parse;
use metaclaw_kicad_sch::{
    Mirror, NewLabelKind, Pt, SchCommand, SchEditor, SeededUuids, SymbolFlag, model::LabelKind,
};

const USB: &str = "usb_sheet.kicad_sch";

fn usb() -> SchEditor {
    let text = common::read(&fixtures().join(USB));
    let mut ed = SchEditor::open(USB, vec![(USB.to_string(), parse(text).unwrap())]).unwrap();
    let lib = common::read(&fixtures().join("switches.kicad_sym"));
    ed.add_library("switches", parse(lib).unwrap()).unwrap();
    ed
}

fn hostile(ed: &SchEditor) -> Vec<(&'static str, SchCommand, bool)> {
    let f = || USB.to_string();
    let sch = &ed.project().files[USB];
    let part = symbol_with_attachments(ed, USB, true, 2).expect("a part with labels on its pins");
    let sym = sch.symbols[part].uuid.clone();
    let label = sch
        .labels
        .iter()
        .find(|l| l.kind == LabelKind::Local)
        .unwrap()
        .uuid
        .clone();
    let wire = sch.lines.first().map_or(label.clone(), |l| l.uuid.clone());
    let lib_id = sch.symbols[part].lib_id.clone();
    let p = Pt::new(50.8, 50.8);
    let nan = Pt::new(f64::NAN, 1.0);
    let inf = Pt::new(f64::INFINITY, 0.0);
    // (what, command, must be refused)
    vec![
        (
            "move NaN",
            SchCommand::Move {
                file: f(),
                items: vec![sym.clone()],
                delta: nan,
                snap: None,
            },
            true,
        ),
        (
            "move inf",
            SchCommand::Move {
                file: f(),
                items: vec![label.clone()],
                delta: inf,
                snap: None,
            },
            true,
        ),
        (
            "move 1e300",
            SchCommand::Move {
                file: f(),
                items: vec![wire.clone()],
                delta: Pt::new(1e300, 0.0),
                snap: None,
            },
            true,
        ),
        (
            "move snap inf",
            SchCommand::Move {
                file: f(),
                items: vec![sym.clone()],
                delta: Pt::new(1.0, 1.0),
                snap: Some(f64::INFINITY),
            },
            true,
        ),
        (
            "move snap 1e-300",
            SchCommand::Move {
                file: f(),
                items: vec![sym.clone()],
                delta: Pt::new(1.0, 1.0),
                snap: Some(1e-300),
            },
            false,
        ),
        (
            "move snap NaN",
            SchCommand::Move {
                file: f(),
                items: vec![sym.clone()],
                delta: Pt::new(1.27, 0.0),
                snap: Some(f64::NAN),
            },
            true,
        ),
        (
            "move no items",
            SchCommand::Move {
                file: f(),
                items: vec![],
                delta: Pt::new(1.27, 0.0),
                snap: Some(1.27),
            },
            true,
        ),
        (
            "move zero",
            SchCommand::Move {
                file: f(),
                items: vec![sym.clone()],
                delta: Pt::new(0.0, 0.0),
                snap: None,
            },
            true,
        ),
        (
            "move same twice",
            SchCommand::Move {
                file: f(),
                items: vec![label.clone(), label.clone()],
                delta: Pt::new(2.54, 0.0),
                snap: None,
            },
            false,
        ),
        (
            "move unknown file",
            SchCommand::Move {
                file: "nope.kicad_sch".into(),
                items: vec![sym.clone()],
                delta: Pt::new(1.0, 0.0),
                snap: None,
            },
            true,
        ),
        (
            "move empty file name",
            SchCommand::Move {
                file: "".into(),
                items: vec![sym.clone()],
                delta: Pt::new(1.0, 0.0),
                snap: None,
            },
            true,
        ),
        (
            "rotate a label",
            SchCommand::Rotate {
                file: f(),
                symbol: label.clone(),
                ccw: true,
            },
            true,
        ),
        (
            "mirror a wire",
            SchCommand::Mirror {
                file: f(),
                symbol: wire.clone(),
                axis: Mirror::X,
            },
            true,
        ),
        (
            "set field quote",
            SchCommand::SetField {
                file: f(),
                symbol: sym.clone(),
                name: "Value".into(),
                value: "a\"b) (c\\\n".into(),
            },
            false,
        ),
        (
            "set empty reference",
            SchCommand::SetReference {
                file: f(),
                symbol: sym.clone(),
                path: None,
                reference: "".into(),
            },
            true,
        ),
        (
            "set reference unknown path",
            SchCommand::SetReference {
                file: f(),
                symbol: sym.clone(),
                path: Some("/no/such".into()),
                reference: "R9".into(),
            },
            true,
        ),
        (
            "add field quote name",
            SchCommand::AddField {
                file: f(),
                symbol: sym.clone(),
                name: "N\") (x".into(),
                value: "v".into(),
                visible: true,
            },
            false,
        ),
        (
            "add field empty name",
            SchCommand::AddField {
                file: f(),
                symbol: sym.clone(),
                name: "".into(),
                value: "v".into(),
                visible: true,
            },
            true,
        ),
        (
            "remove Reference",
            SchCommand::RemoveField {
                file: f(),
                symbol: sym.clone(),
                name: "Reference".into(),
            },
            true,
        ),
        (
            "show unknown field",
            SchCommand::SetFieldVisible {
                file: f(),
                symbol: sym.clone(),
                name: "Nope".into(),
                visible: true,
            },
            true,
        ),
        (
            "flag on a label",
            SchCommand::SetFlag {
                file: f(),
                symbol: label.clone(),
                flag: SymbolFlag::Dnp,
                value: true,
            },
            true,
        ),
        (
            "wire no points",
            SchCommand::AddWire {
                file: f(),
                points: vec![],
                bus: false,
            },
            true,
        ),
        (
            "wire zero length",
            SchCommand::AddWire {
                file: f(),
                points: vec![p, p],
                bus: false,
            },
            true,
        ),
        (
            "wire NaN",
            SchCommand::AddWire {
                file: f(),
                points: vec![p, nan],
                bus: false,
            },
            true,
        ),
        (
            "wire with a repeated point",
            SchCommand::AddWire {
                file: f(),
                points: vec![p, p, Pt::new(60.96, 50.8)],
                bus: false,
            },
            false,
        ),
        (
            "junction NaN",
            SchCommand::AddJunction { file: f(), at: nan },
            true,
        ),
        (
            "no-connect inf",
            SchCommand::AddNoConnect { file: f(), at: inf },
            true,
        ),
        (
            "label shape injection",
            SchCommand::AddLabel {
                file: f(),
                kind: NewLabelKind::Global,
                text: "G".into(),
                at: p,
                angle: 0.0,
                shape: "input) (junction (at 0 0)".into(),
            },
            true,
        ),
        (
            "label shape unknown",
            SchCommand::AddLabel {
                file: f(),
                kind: NewLabelKind::Hierarchical,
                text: "H".into(),
                at: p,
                angle: 0.0,
                shape: "sideways".into(),
            },
            true,
        ),
        (
            "label angle 45",
            SchCommand::AddLabel {
                file: f(),
                kind: NewLabelKind::Local,
                text: "L".into(),
                at: p,
                angle: 45.0,
                shape: "input".into(),
            },
            true,
        ),
        (
            "label angle NaN",
            SchCommand::AddLabel {
                file: f(),
                kind: NewLabelKind::Local,
                text: "L".into(),
                at: p,
                angle: f64::NAN,
                shape: "input".into(),
            },
            true,
        ),
        (
            "label text parens",
            SchCommand::AddLabel {
                file: f(),
                kind: NewLabelKind::Local,
                text: "a) (b \"c\"".into(),
                at: p,
                angle: 270.0,
                shape: "input".into(),
            },
            false,
        ),
        (
            "label angle -90",
            SchCommand::AddLabel {
                file: f(),
                kind: NewLabelKind::Local,
                text: "M".into(),
                at: p,
                angle: -90.0,
                shape: "input".into(),
            },
            false,
        ),
        (
            "text NaN",
            SchCommand::AddText {
                file: f(),
                text: "t".into(),
                at: nan,
                angle: 0.0,
            },
            true,
        ),
        (
            "text empty",
            SchCommand::AddText {
                file: f(),
                text: "".into(),
                at: p,
                angle: 0.0,
            },
            true,
        ),
        (
            "symbol angle 45",
            SchCommand::AddSymbol {
                file: f(),
                lib_id: lib_id.clone(),
                library: None,
                at: p,
                angle: 45.0,
                mirror: None,
                unit: 1,
                annotate: true,
            },
            true,
        ),
        (
            "symbol unit 0",
            SchCommand::AddSymbol {
                file: f(),
                lib_id: lib_id.clone(),
                library: None,
                at: p,
                angle: 0.0,
                mirror: None,
                unit: 0,
                annotate: true,
            },
            true,
        ),
        (
            "symbol unit 99",
            SchCommand::AddSymbol {
                file: f(),
                lib_id: lib_id.clone(),
                library: None,
                at: p,
                angle: 0.0,
                mirror: None,
                unit: 99,
                annotate: true,
            },
            true,
        ),
        (
            "symbol at NaN",
            SchCommand::AddSymbol {
                file: f(),
                lib_id: lib_id.clone(),
                library: None,
                at: nan,
                angle: 0.0,
                mirror: None,
                unit: 1,
                annotate: true,
            },
            true,
        ),
        (
            "symbol unknown library",
            SchCommand::AddSymbol {
                file: f(),
                lib_id: "X:Y".into(),
                library: Some("nolib".into()),
                at: p,
                angle: 0.0,
                mirror: None,
                unit: 1,
                annotate: true,
            },
            true,
        ),
        (
            "symbol empty lib_id",
            SchCommand::AddSymbol {
                file: f(),
                lib_id: "".into(),
                library: None,
                at: p,
                angle: 0.0,
                mirror: None,
                unit: 1,
                annotate: true,
            },
            true,
        ),
        (
            "duplicate nothing",
            SchCommand::Duplicate {
                file: f(),
                items: vec![],
                delta: Pt::new(2.54, 0.0),
            },
            true,
        ),
        (
            "duplicate NaN",
            SchCommand::Duplicate {
                file: f(),
                items: vec![sym.clone()],
                delta: nan,
            },
            true,
        ),
        (
            "sheet pin on a symbol",
            SchCommand::AddSheetPin {
                file: f(),
                sheet: sym.clone(),
                name: "P".into(),
                shape: "input".into(),
                at: p,
                label_at: p,
                label_angle: 0.0,
            },
            true,
        ),
        (
            "rename to empty",
            SchCommand::RenameLabel {
                file: f(),
                label: label.clone(),
                text: "".into(),
            },
            true,
        ),
        (
            "rename a symbol",
            SchCommand::RenameLabel {
                file: f(),
                label: sym.clone(),
                text: "X".into(),
            },
            true,
        ),
        (
            "delete nothing",
            SchCommand::Delete {
                file: f(),
                items: vec![],
            },
            true,
        ),
        (
            "delete unknown",
            SchCommand::Delete {
                file: f(),
                items: vec!["x".into()],
            },
            true,
        ),
        (
            "delete twice the same",
            SchCommand::Delete {
                file: f(),
                items: vec![label.clone(), label.clone()],
            },
            false,
        ),
    ]
}

fn no_nonfinite(text: &str) -> bool {
    !text
        .split(|c: char| c.is_whitespace() || c == '(' || c == ')')
        .any(|t| {
            matches!(
                t.to_ascii_lowercase().as_str(),
                "nan" | "inf" | "-inf" | "infinity" | "-nan"
            )
        })
}

#[test]
fn hostile_commands_are_refused_or_applied_cleanly() {
    let mut problems = Vec::new();
    let cmds = hostile(&usb());
    let n = cmds.len();
    for (what, cmd, must_refuse) in cmds {
        // A fresh editor per case: each hostile command meets the original file.
        let mut ed = usb();
        let original = snapshot(&ed);
        let mut uuids = SeededUuids::new(7);
        let r = catch_unwind(AssertUnwindSafe(|| {
            ed.execute(&cmd, &mut uuids).map(|_| ())
        }));
        match r {
            Err(_) => problems.push(format!("{what}: panicked")),
            Ok(Err(_)) => {
                if snapshot(&ed) != original {
                    problems.push(format!("{what}: refused but changed the file"));
                }
            }
            Ok(Ok(())) => {
                if must_refuse {
                    problems.push(format!("{what}: accepted ({cmd:?})"));
                }
                let bytes = ed.serialize(USB).unwrap();
                let text = String::from_utf8(bytes).unwrap();
                if !no_nonfinite(&text) {
                    problems.push(format!("{what}: wrote a non-finite number"));
                }
                match parse(text.clone()) {
                    Err(e) => problems.push(format!("{what}: printed file does not parse: {e}")),
                    Ok(doc) => {
                        let fresh = metaclaw_kicad_sch::Schematic::read(&doc).unwrap();
                        let ours = &ed.project().files[USB];
                        let count = |s: &metaclaw_kicad_sch::Schematic| {
                            (
                                s.symbols.len(),
                                s.labels.len(),
                                s.lines.len(),
                                s.junctions.len(),
                                s.other.len(),
                                s.warnings.len(),
                            )
                        };
                        if count(ours) != count(&fresh) {
                            problems.push(format!(
                                "{what}: model counts {:?} vs fresh {:?}",
                                count(ours),
                                count(&fresh)
                            ));
                        }
                    }
                }
                if let Err(d) = check_models(&ed) {
                    problems.push(format!("{what}: model differs from a fresh read: {d:?}"));
                }
                ed.undo().unwrap();
                if snapshot(&ed) != original {
                    problems.push(format!("{what}: undo did not restore the bytes"));
                }
            }
        }
    }
    println!("hostile commands: {n} cases, {} problems", problems.len());
    for p in &problems {
        println!("PROBLEM {p}");
    }
    assert!(problems.is_empty(), "{problems:#?}");
}

/// Moving a label together with the symbol it sits on moves it once, not twice.
#[test]
fn moving_a_symbol_with_its_label_moves_the_label_once() {
    let mut ed = usb();
    let part = symbol_with_attachments(&ed, USB, true, 2).unwrap();
    let ends = edit_common::pick::pin_ends(&ed, USB, part);
    let sch = &ed.project().files[USB];
    let lab = sch
        .labels
        .iter()
        .find(|l| {
            ends.iter()
                .any(|e| (e.x - l.at.x).abs() < 1e-6 && (e.y - l.at.y).abs() < 1e-6)
        })
        .expect("a label on a pin end");
    let (lu, l0) = (lab.uuid.clone(), lab.at);
    let su = sch.symbols[part].uuid.clone();
    let d = Pt::new(25.4, 12.7);
    ed.execute(
        &SchCommand::Move {
            file: USB.into(),
            items: vec![su, lu.clone()],
            delta: d,
            snap: None,
        },
        &mut SeededUuids::new(1),
    )
    .unwrap();
    let l1 = ed.project().files[USB]
        .labels
        .iter()
        .find(|l| l.uuid == lu)
        .unwrap()
        .at;
    assert!(
        (l1.x - l0.x - d.x).abs() < 1e-6 && (l1.y - l0.y - d.y).abs() < 1e-6,
        "{l0:?} -> {l1:?}"
    );
}

#[test]
fn malformed_command_json_is_an_error() {
    let cases = [
        "",
        "{}",
        "null",
        "[]",
        "{\"op\":\"move\"}",
        "{\"op\":\"move\",\"file\":\"a\",\"items\":\"x\",\"delta\":{\"x\":1,\"y\":2}}",
        "{\"op\":\"teleport\",\"file\":\"a\"}",
        "{\"op\":\"add_label\",\"file\":\"a\",\"kind\":\"weird\",\"text\":\"t\",\"at\":{\"x\":0,\"y\":0}}",
        "{\"op\":\"move\",\"file\":\"a\",\"items\":[],\"delta\":{\"x\":1e999,\"y\":0}}",
        "{\"op\":\"add_symbol\",\"file\":\"a\",\"lib_id\":\"x\",\"at\":{\"x\":0,\"y\":0},\"unit\":-1}",
    ];
    for c in cases {
        let r = catch_unwind(|| serde_json::from_str::<SchCommand>(c).is_err());
        assert!(matches!(r, Ok(true)), "{c} was accepted or panicked");
    }
}

/// A sheet written with CRLF line ends and tabs (KiCad's demos on Windows) keeps them in every inserted or
/// changed item: no lone LF appears.
#[test]
fn crlf_files_stay_crlf_after_edits() {
    let dir = common::demos_dir().join("complex_hierarchy");
    let root = "complex_hierarchy.kicad_sch";
    if !dir.join(root).is_file() {
        return common::skip(
            "crlf_files_stay_crlf_after_edits",
            "KiCad's demos are absent",
        );
    }
    let mut ed = edit_common::open_dir(&dir, root);
    let file = "ampli_ht.kicad_sch".to_string();
    let before = String::from_utf8(ed.serialize(&file).unwrap()).unwrap();
    assert!(before.contains("\r\n"), "the demo is not CRLF here");
    let sch = &ed.project().files[&file];
    let sym = sch.symbols[0].uuid.clone();
    let lib_id = sch.symbols[0].lib_id.clone();
    let mut u = SeededUuids::new(3);
    let p = Pt::new(30.48, 30.48);
    let cmds = [
        SchCommand::AddLabel {
            file: file.clone(),
            kind: NewLabelKind::Global,
            text: "CRLF".into(),
            at: p,
            angle: 0.0,
            shape: "input".into(),
        },
        SchCommand::AddWire {
            file: file.clone(),
            points: vec![p, Pt::new(40.64, 30.48), Pt::new(40.64, 40.64)],
            bus: false,
        },
        SchCommand::AddField {
            file: file.clone(),
            symbol: sym.clone(),
            name: "MPN".into(),
            value: "x".into(),
            visible: true,
        },
        SchCommand::Rotate {
            file: file.clone(),
            symbol: sym.clone(),
            ccw: true,
        },
        SchCommand::AddSymbol {
            file: file.clone(),
            lib_id,
            library: None,
            at: Pt::new(20.32, 20.32),
            angle: 90.0,
            mirror: None,
            unit: 1,
            annotate: true,
        },
        SchCommand::Duplicate {
            file: file.clone(),
            items: vec![sym],
            delta: Pt::new(25.4, 0.0),
        },
    ];
    for c in &cmds {
        ed.execute(c, &mut u)
            .unwrap_or_else(|e| panic!("{c:?}: {e}"));
    }
    let after = String::from_utf8(ed.serialize(&file).unwrap()).unwrap();
    let lone = after
        .as_bytes()
        .windows(2)
        .filter(|w| w[1] == b'\n' && w[0] != b'\r')
        .count()
        + usize::from(after.starts_with('\n'));
    assert_eq!(lone, 0, "{lone} lone LF line ends after edits");
    for _ in &cmds {
        ed.undo().unwrap();
    }
    assert_eq!(
        String::from_utf8(ed.serialize(&file).unwrap()).unwrap(),
        before
    );
}

/// Fields and attribute flags of a multi-unit part stay equal on every unit (as KiCad's symbol properties
/// keep them); undo restores every unit.
#[test]
fn field_and_flag_edits_reach_every_unit() {
    let dir = fixtures().join("probes/dual");
    let mut ed = edit_common::open_dir(&dir, "root_dual.kicad_sch");
    let file = "root_dual.kicad_sch".to_string();
    let original = snapshot(&ed);
    let units: Vec<String> = {
        let sch = &ed.project().files[&file];
        sch.symbols
            .iter()
            .filter(|s| s.reference_for(&ed.project().instances[0].path).0 == "U1")
            .map(|s| s.uuid.clone())
            .collect()
    };
    assert_eq!(units.len(), 2, "the dual probe holds two units of U1");
    let second = units[1].clone();
    let mut u = SeededUuids::new(5);
    let cmds = [
        SchCommand::SetField {
            file: file.clone(),
            symbol: second.clone(),
            name: "Value".into(),
            value: "DUAL-X".into(),
        },
        SchCommand::SetField {
            file: file.clone(),
            symbol: second.clone(),
            name: "Footprint".into(),
            value: "Pkg:SO8".into(),
        },
        SchCommand::SetFlag {
            file: file.clone(),
            symbol: second.clone(),
            flag: SymbolFlag::Dnp,
            value: true,
        },
        SchCommand::SetFlag {
            file: file.clone(),
            symbol: second.clone(),
            flag: SymbolFlag::ExcludeFromBom,
            value: true,
        },
        SchCommand::AddField {
            file: file.clone(),
            symbol: second.clone(),
            name: "MPN".into(),
            value: "LM358".into(),
            visible: false,
        },
    ];
    for c in &cmds {
        ed.execute(c, &mut u)
            .unwrap_or_else(|e| panic!("{c:?}: {e}"));
        check_models(&ed).unwrap();
    }
    let sch = &ed.project().files[&file];
    for uu in &units {
        let s = sch.symbols.iter().find(|s| &s.uuid == uu).unwrap();
        assert_eq!(s.field_value("Value"), "DUAL-X", "{uu}");
        assert_eq!(s.field_value("Footprint"), "Pkg:SO8", "{uu}");
        assert_eq!(s.field_value("MPN"), "LM358", "{uu}");
        assert!(s.dnp && !s.in_bom, "{uu}");
    }
    let n = ed.netlist();
    let c = n.components.iter().find(|c| c.reference == "U1").unwrap();
    assert_eq!((c.value.as_str(), c.dnp, c.in_bom), ("DUAL-X", true, false));
    ed.execute(
        &SchCommand::RemoveField {
            file: file.clone(),
            symbol: units[0].clone(),
            name: "MPN".into(),
        },
        &mut u,
    )
    .unwrap();
    assert!(
        ed.project().files[&file]
            .symbols
            .iter()
            .all(|s| s.field("MPN").is_none())
    );
    for _ in 0..=cmds.len() {
        ed.undo().unwrap();
    }
    assert_eq!(snapshot(&ed), original);
}

/// Where a symbol has instance entries but none for a sheet path, KiCad shows the first entry there
/// (tests/fixtures/probes/no_instance, no_instance_repeat). `SetReference` on such a path writes an entry
/// for it; the other paths keep what they showed. With kicad-cli present KiCad reads the edited files to
/// the same netlist.
#[test]
fn set_reference_reaches_a_path_without_an_entry() {
    let referee = |ed: &SchEditor, dir: &std::path::Path, tag: &str| {
        if !common::kicad_cli().is_file() {
            return;
        }
        let t = edit_common::write_project(ed, dir, tag);
        let (kicad, _) = edit_common::kicad_netlist_of(&t).unwrap();
        let c = metaclaw_kicad_sch::compare(&ed.netlist(), &kicad, 10);
        assert!(c.exact() && c.attributes_equal(), "{tag}: {c:#?}");
        t.finish();
    };

    // A sheet used twice; the first symbol has an entry for the first path only.
    let dir = fixtures().join("probes/no_instance_repeat");
    let mut ed = edit_common::open_dir(&dir, "root_no_instance_repeat.kicad_sch");
    let before = snapshot(&ed);
    let file = "child.kicad_sch";
    let paths: Vec<String> = ed
        .project()
        .instances
        .iter()
        .filter(|i| i.file == file)
        .map(|i| i.path.clone())
        .collect();
    assert_eq!(paths.len(), 2);
    let sym = ed.project().files[file].symbols[0].clone();
    assert_eq!(sym.instances.len(), 1);
    assert_eq!(sym.field_value("Reference"), "R10");
    assert_eq!(sym.reference_for(&paths[0]).0, "R11");
    assert_eq!(
        sym.reference_for(&paths[1]).0,
        "R11",
        "the first entry, not the property"
    );
    let cmd = SchCommand::SetReference {
        file: file.into(),
        symbol: sym.uuid.clone(),
        path: Some(paths[1].clone()),
        reference: "R77".into(),
    };
    ed.execute(&cmd, &mut SeededUuids::new(1)).unwrap();
    check_models(&ed).unwrap();
    let now = &ed.project().files[file].symbols[0];
    assert_eq!(now.instances.len(), 2);
    assert_eq!(now.reference_for(&paths[0]).0, "R11");
    assert_eq!(now.reference_for(&paths[1]).0, "R77");
    let refs: Vec<String> = ed
        .netlist()
        .components
        .iter()
        .map(|c| c.reference.clone())
        .collect();
    assert_eq!(refs.iter().filter(|r| *r == "R11").count(), 1, "{refs:?}");
    assert_eq!(refs.iter().filter(|r| *r == "R77").count(), 1, "{refs:?}");
    referee(&ed, &dir, "no-instance-repeat");
    ed.undo().unwrap();
    assert_eq!(snapshot(&ed), before);

    // Entries of another project's paths only: this project gets a list of its own, with the unit KiCad
    // shows (the foreign entry's unit 2, not the symbol's `(unit 1)`).
    let dir = fixtures().join("probes/no_instance");
    let root = "root_no_instance.kicad_sch";
    let mut ed = edit_common::open_dir(&dir, root);
    let before = snapshot(&ed);
    let path = ed.project().instances[0].path.clone();
    let k = ed.project().files[root]
        .symbols
        .iter()
        .position(|s| s.reference_for(&path).0 == "U41")
        .expect("the two-unit part shown as U41");
    let sym = ed.project().files[root].symbols[k].clone();
    assert_eq!((sym.unit, sym.reference_for(&path).1), (1, 2));
    let cmd = SchCommand::SetReference {
        file: root.into(),
        symbol: sym.uuid.clone(),
        path: None,
        reference: "U9".into(),
    };
    ed.execute(&cmd, &mut SeededUuids::new(1)).unwrap();
    check_models(&ed).unwrap();
    let now = &ed.project().files[root].symbols[k];
    assert_eq!(now.reference_for(&path), ("U9", 2));
    assert_eq!(now.instances.last().unwrap().project, ed.project_name());
    referee(&ed, &dir, "no-instance");
    ed.undo().unwrap();
    assert_eq!(snapshot(&ed), before);
}
