//! KiCad is the referee of the edit commands. Each command kind is applied to a copy of a real project (the
//! reference project, drawn label per pin, and KiCad's wired `complex_hierarchy` demo); the edited files are written
//! under the OS temp folder and `kicad-cli` must load them and export a netlist equal to the one this crate
//! predicts for the edited documents (same components, partition, names and node attributes), and
//! `kicad-cli sch erc` must run. Commands that keep connectivity must leave the netlist as it was. Undo must
//! give back the exact bytes of every file.

mod common;
mod edit_common;

use std::path::PathBuf;
use std::time::Instant;

use common::{fixtures, kicad_root, skip};
use edit_common::pick::{clear_move, free_point, pin_ends, symbol_with_attachments};
use edit_common::{
    check_models, kicad_erc_of, kicad_netlist_of, open_dir, snapshot, write_project,
};
use metaclaw_kicad::parse;
use metaclaw_kicad_sch::model::LabelKind;
use metaclaw_kicad_sch::{
    Mirror, NewLabelKind, Pt, SchCommand, SchEditor, SeededUuids, SymbolFlag, compare,
};

struct Target {
    name: &'static str,
    dir: PathBuf,
    root: String,
    /// The sheet most commands edit (a child sheet with parts).
    sheet: String,
    /// A sheet whose lib_symbols lacks `library_symbol`.
    library_sheet: String,
    library: (String, PathBuf),
    library_symbol: String,
}

fn targets() -> Vec<Target> {
    let mut out = Vec::new();
    if let Some(c) = common::array_project() {
        out.push(Target {
            name: "reference",
            dir: c.dir.clone(),
            root: c.root.clone(),
            sheet: "element.kicad_sch".into(),
            library_sheet: "injection.kicad_sch".into(),
            library: ("switches".into(), fixtures().join("switches.kicad_sym")),
            library_symbol: "switches:SN74CBTLV3251PW".into(),
        });
    }
    let demo = common::demos_dir().join("complex_hierarchy");
    if demo.join("complex_hierarchy.kicad_sch").is_file() {
        out.push(Target {
            name: "complex_hierarchy",
            dir: demo,
            root: "complex_hierarchy.kicad_sch".into(),
            sheet: "ampli_ht.kicad_sch".into(),
            library_sheet: "ampli_ht.kicad_sch".into(),
            library: (
                "Device".into(),
                kicad_root().join("share/kicad/symbols/Device.kicad_sym"),
            ),
            library_symbol: "Device:L".into(),
        });
    }
    out
}

/// One referee case: commands run in order, and whether the netlist must stay as it was (`Some(true)`),
/// must change (`Some(false)`), or either (KiCad decides; a second global name on a net may not win).
struct Case {
    name: String,
    preserves: Option<bool>,
    commands: Vec<SchCommand>,
}

fn case(name: &str, preserves: bool, commands: Vec<SchCommand>) -> Case {
    Case {
        name: name.into(),
        preserves: Some(preserves),
        commands,
    }
}

fn cases(ed: &SchEditor, t: &Target) -> Vec<Case> {
    let f = t.sheet.clone();
    let p = ed.project();
    let sch = &p.files[&f];
    let part = symbol_with_attachments(ed, &f, true, 2)
        .or_else(|| symbol_with_attachments(ed, &f, false, 2))
        .expect("a part whose pins all carry labels or wires");
    let sym = sch.symbols[part].uuid.clone();
    let ends = pin_ends(ed, &f, part);
    let at_pin: Vec<String> = sch
        .labels
        .iter()
        .filter(|l| ends.iter().any(|e| e.iu() == l.at.iu()))
        .map(|l| l.uuid.clone())
        .collect();
    let any_label = sch
        .labels
        .iter()
        .find(|l| l.kind == LabelKind::Local)
        .or(sch.labels.first())
        .expect("a label")
        .uuid
        .clone();
    let free = free_point(sch, 0.0);
    let paths: Vec<String> = p
        .instances_of(&f)
        .map(|i| p.instances[i].path.clone())
        .collect();
    let (prefix, _) = {
        let r = sch.symbols[part].reference_for(&paths[0]).0;
        let digits = r.len() - r.trim_end_matches(|c: char| c.is_ascii_digit()).len();
        (r[..r.len() - digits].to_string(), ())
    };
    let root = p.root_file.clone();
    let sheet_sym = p.files[&root].sheets[0].clone();
    let mut v = vec![
        case(
            "move a symbol (labels follow, wires stretch)",
            true,
            vec![SchCommand::Move {
                file: f.clone(),
                items: vec![sym.clone()],
                delta: clear_move(ed, &f, part),
                snap: Some(1.27),
            }],
        ),
        case(
            "move a label off its pin",
            false,
            vec![SchCommand::Move {
                file: f.clone(),
                items: vec![any_label.clone()],
                delta: Pt::new(0.0, 1.27),
                snap: None,
            }],
        ),
        case(
            "rotate a symbol",
            true,
            vec![SchCommand::Rotate {
                file: f.clone(),
                symbol: sym.clone(),
                ccw: true,
            }],
        ),
        case(
            "mirror a symbol about x",
            true,
            vec![SchCommand::Mirror {
                file: f.clone(),
                symbol: sym.clone(),
                axis: Mirror::X,
            }],
        ),
        case(
            "mirror a symbol about y",
            true,
            vec![SchCommand::Mirror {
                file: f.clone(),
                symbol: sym.clone(),
                axis: Mirror::Y,
            }],
        ),
        case(
            "set Value and Footprint",
            false,
            vec![
                SchCommand::SetField {
                    file: f.clone(),
                    symbol: sym.clone(),
                    name: "Value".into(),
                    value: "EDITED \"v\" é".into(),
                },
                SchCommand::SetField {
                    file: f.clone(),
                    symbol: sym.clone(),
                    name: "Footprint".into(),
                    value: "Resistor_SMD:R_0603_1608Metric".into(),
                },
            ],
        ),
        case(
            "set a reference in one instance",
            false,
            vec![SchCommand::SetReference {
                file: f.clone(),
                symbol: sym.clone(),
                path: Some(paths[0].clone()),
                reference: format!("{prefix}9001"),
            }],
        ),
        case(
            "add a user field, hide Value",
            false,
            vec![
                SchCommand::AddField {
                    file: f.clone(),
                    symbol: sym.clone(),
                    name: "MPN".into(),
                    value: "EDIT-1".into(),
                    visible: true,
                },
                SchCommand::SetFieldVisible {
                    file: f.clone(),
                    symbol: sym.clone(),
                    name: "Value".into(),
                    visible: false,
                },
            ],
        ),
        case(
            "remove a user field",
            true,
            vec![
                SchCommand::AddField {
                    file: f.clone(),
                    symbol: sym.clone(),
                    name: "MPN".into(),
                    value: "EDIT-1".into(),
                    visible: false,
                },
                SchCommand::RemoveField {
                    file: f.clone(),
                    symbol: sym.clone(),
                    name: "MPN".into(),
                },
            ],
        ),
        case(
            "set DNP",
            false,
            vec![SchCommand::SetFlag {
                file: f.clone(),
                symbol: sym.clone(),
                flag: SymbolFlag::Dnp,
                value: true,
            }],
        ),
        case(
            "exclude from BOM",
            false,
            vec![SchCommand::SetFlag {
                file: f.clone(),
                symbol: sym.clone(),
                flag: SymbolFlag::ExcludeFromBom,
                value: true,
            }],
        ),
        case(
            "exclude from board",
            false,
            vec![SchCommand::SetFlag {
                file: f.clone(),
                symbol: sym.clone(),
                flag: SymbolFlag::ExcludeFromBoard,
                value: true,
            }],
        ),
        case(
            "delete a symbol",
            false,
            vec![SchCommand::Delete {
                file: f.clone(),
                items: vec![sym.clone()],
            }],
        ),
        case(
            "add wires from a pin to free space, a T with a junction",
            true,
            {
                // The part goes to free space first, so the new wires touch nothing but its pin.
                let d = clear_move(ed, &f, part);
                let e = ends[0] + d;
                vec![
                    SchCommand::Move {
                        file: f.clone(),
                        items: vec![sym.clone()],
                        delta: d,
                        snap: None,
                    },
                    SchCommand::AddWire {
                        file: f.clone(),
                        points: vec![e, e + Pt::new(20.32, 0.0), e + Pt::new(20.32, 20.32)],
                        bus: false,
                    },
                    SchCommand::AddWire {
                        file: f.clone(),
                        points: vec![e + Pt::new(20.32, 10.16), e + Pt::new(30.48, 10.16)],
                        bus: false,
                    },
                ]
            },
        ),
        case(
            "add a junction and a no-connect in free space",
            true,
            vec![
                SchCommand::AddJunction {
                    file: f.clone(),
                    at: free,
                },
                SchCommand::AddNoConnect {
                    file: f.clone(),
                    at: free + Pt::new(0.0, 5.08),
                },
            ],
        ),
        case(
            "add a global label on a pin",
            false,
            vec![SchCommand::AddLabel {
                file: f.clone(),
                kind: NewLabelKind::Global,
                text: "EDIT_GLOBAL".into(),
                at: ends[0],
                angle: 180.0,
                shape: "bidirectional".into(),
            }],
        ),
        case(
            "add a local and a hierarchical label in free space",
            true,
            vec![
                SchCommand::AddLabel {
                    file: f.clone(),
                    kind: NewLabelKind::Local,
                    text: "EDIT_LOCAL".into(),
                    at: free,
                    angle: 0.0,
                    shape: "input".into(),
                },
                SchCommand::AddLabel {
                    file: f.clone(),
                    kind: NewLabelKind::Hierarchical,
                    text: "EDIT_HIER".into(),
                    at: free + Pt::new(0.0, 10.16),
                    angle: 180.0,
                    shape: "input".into(),
                },
            ],
        ),
        case(
            "add a text",
            true,
            vec![SchCommand::AddText {
                file: f.clone(),
                text: "edit test".into(),
                at: free,
                angle: 0.0,
            }],
        ),
        case(
            "add a symbol from the sheet's lib_symbols",
            false,
            vec![SchCommand::AddSymbol {
                file: f.clone(),
                lib_id: sch.symbols[part].lib_id.clone(),
                library: None,
                at: free,
                angle: 90.0,
                mirror: None,
                unit: 1,
                annotate: true,
            }],
        ),
        case(
            "add a symbol from a library document",
            false,
            vec![SchCommand::AddSymbol {
                file: t.library_sheet.clone(),
                lib_id: t.library_symbol.clone(),
                library: Some(t.library.0.clone()),
                at: free_point(&p.files[&t.library_sheet], 0.0),
                angle: 0.0,
                mirror: Some(Mirror::Y),
                unit: 1,
                annotate: true,
            }],
        ),
        case(
            "duplicate a symbol with its labels",
            false,
            vec![SchCommand::Duplicate {
                file: f.clone(),
                items: std::iter::once(sym.clone())
                    .chain(at_pin.iter().cloned())
                    .collect(),
                delta: clear_move(ed, &f, part) + Pt::new(0.0, 25.4),
            }],
        ),
        case(
            "add a sheet pin and its hierarchical label",
            true,
            vec![SchCommand::AddSheetPin {
                file: root.clone(),
                sheet: sheet_sym.uuid.clone(),
                name: "EDIT_PIN".into(),
                shape: "input".into(),
                at: Pt::new(
                    sheet_sym.at.x + sheet_sym.size.x,
                    sheet_sym.at.y + sheet_sym.size.y - 1.27,
                ),
                label_at: free_point(
                    &p.files[&metaclaw_kicad_sch::project::resolve_sheet_file(
                        &root,
                        &sheet_sym.file,
                    )
                    .unwrap()],
                    20.32,
                ),
                label_angle: 180.0,
            }],
        ),
        case(
            "rename a net label",
            false,
            vec![SchCommand::RenameLabel {
                file: f.clone(),
                label: any_label.clone(),
                text: "EDIT_RENAMED".into(),
            }],
        ),
    ];
    for c in &mut v {
        if c.name == "add a global label on a pin" {
            c.preserves = None;
        }
    }
    if at_pin.is_empty() {
        v.retain(|c| !c.name.starts_with("duplicate"));
    }
    v
}

fn open(t: &Target) -> SchEditor {
    let mut ed = open_dir(&t.dir, &t.root);
    if t.library.1.is_file() {
        ed.add_library(&t.library.0, parse(common::read(&t.library.1)).unwrap())
            .unwrap();
    }
    ed
}

#[test]
fn kicad_accepts_every_edit_and_agrees_on_the_netlist() {
    if !common::kicad_cli().is_file() {
        return skip(
            "kicad_accepts_every_edit_and_agrees_on_the_netlist",
            "kicad-cli is absent",
        );
    }
    let ts = targets();
    if ts.is_empty() {
        return skip(
            "kicad_accepts_every_edit_and_agrees_on_the_netlist",
            "neither the reference project nor KiCad's demos are present",
        );
    }
    let mut failed: Vec<String> = Vec::new();
    let mut runs = 0;
    for t in &ts {
        let base = open(t);
        let base_net = base.netlist();
        let original = snapshot(&base);
        let tp = write_project(&base, &t.dir, &format!("{}-base", t.name));
        let (kicad_base, s0) = kicad_netlist_of(&tp).unwrap();
        let (erc_base, e0) = kicad_erc_of(&tp).unwrap();
        tp.finish();
        let c0 = compare(&base_net, &kicad_base, 4);
        println!(
            "{}: unedited: ours = KiCad {}, fields and flags equal {} (kicad-cli netlist {s0:.1} s, erc {e0:.1} s, {erc_base} ERC items)",
            t.name,
            c0.exact(),
            c0.attributes_equal()
        );
        for d in c0.attribute_diffs.iter().take(4) {
            println!("   {} {}: ours {} KiCad {}", d.0, d.1, d.2, d.3);
        }
        assert!(
            c0.exact() && c0.attributes_equal(),
            "{}: the unedited project already differs",
            t.name
        );
        for (k, c) in cases(&base, t).into_iter().enumerate() {
            let mut ed = open(t);
            let mut uuids = SeededUuids::new(1000 + k as u64);
            let clock = Instant::now();
            let mut ok = true;
            for cmd in &c.commands {
                if let Err(e) = ed.execute(cmd, &mut uuids) {
                    failed.push(format!("{} / {}: {e}", t.name, c.name));
                    ok = false;
                    break;
                }
            }
            if !ok {
                continue;
            }
            let edit_ms = clock.elapsed().as_secs_f64() * 1e3;
            if let Err(d) = check_models(&ed) {
                failed.push(format!("{} / {}: model {d:?}", t.name, c.name));
            }
            let ours = ed.netlist();
            let tp = write_project(&ed, &t.dir, &format!("{}-{k}", t.name));
            let (kicad, s1) = match kicad_netlist_of(&tp) {
                Ok(x) => x,
                Err(e) => {
                    failed.push(format!("{} / {}: {e}", t.name, c.name));
                    continue;
                }
            };
            let erc = kicad_erc_of(&tp);
            runs += 1;
            let cmp = compare(&ours, &kicad, 6);
            let kept = compare(&base_net, &kicad, 6);
            let same = cmp.exact() && cmp.attributes_equal();
            let unchanged = kept.exact() && kept.attributes_equal();
            let line = format!(
                "{} / {}: ours = KiCad {same}, unchanged = {unchanged} ({} nets, {} components; edit {edit_ms:.1} ms, netlist {s1:.1} s, erc {})",
                t.name,
                c.name,
                cmp.nets_kicad,
                cmp.components_kicad,
                match &erc {
                    Ok((n, s)) => format!("{s:.1} s, {n} items"),
                    Err(e) => e.clone(),
                }
            );
            println!("{line}");
            let mut bad = !same || erc.is_err() || c.preserves.is_some_and(|p| p != unchanged);
            if !same {
                for d in cmp.attribute_diffs.iter().take(3) {
                    println!("   {} {}: ours {} KiCad {}", d.0, d.1, d.2, d.3);
                }
                for d in cmp.partition_diffs.iter().take(3) {
                    println!("   partition: {d}");
                }
                for d in cmp.name_diffs.iter().take(3) {
                    println!("   name: ours {:?} KiCad {:?}", d.0, d.1);
                }
                for d in cmp.node_diffs.iter().take(3) {
                    println!("   node {}: ours {:?} KiCad {:?}", d.0, d.1, d.2);
                }
                for d in cmp
                    .components_only_kicad
                    .iter()
                    .chain(&cmp.components_only_ours)
                    .take(3)
                {
                    println!("   component on one side: {d}");
                }
                for d in cmp.value_diffs.iter().chain(&cmp.footprint_diffs).take(3) {
                    println!("   field {}: ours {:?} KiCad {:?}", d.0, d.1, d.2);
                }
            }
            for _ in &c.commands {
                ed.undo().unwrap();
            }
            if snapshot(&ed) != original {
                println!("   undo did not restore the bytes");
                bad = true;
            }
            if bad {
                failed.push(line);
            } else {
                tp.finish();
            }
        }
    }
    println!("kicad-cli runs on edited projects: {runs}");
    assert!(failed.is_empty(), "failed: {failed:#?}");
}
