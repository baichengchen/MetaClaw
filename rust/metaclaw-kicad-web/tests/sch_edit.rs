//! Step W4 (feature `sch`): schematic commands through the project session, natively (the same code the
//! browser's `KicadProject.step` runs). KiCad 10's `kicad-cli` is the referee: after each command kind on the
//! reference project, the project's lean files are written to a folder in the OS temp folder and
//! `kicad-cli sch export netlist` of that folder must equal this crate's netlist text (`sch.netlist()`, the CLI's
//! `netlist`); `kicad-cli sch erc` is run after the kinds that keep a clean design clean. Undo of everything gives
//! back every byte. Skips with a printed reason without the reference project (`tests/common/mod.rs`,
//! `METACLAW_REFERENCE_PROJECT`) or kicad-cli (`KICAD_CLI`). Nothing here hard-codes a count of a board or schematic.
#![cfg(feature = "sch")]

mod common;

use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::Instant;

use common::skip;
use metaclaw_kicad::parse_bytes;
use metaclaw_kicad_sch::{ReferenceNetlist, read_kicad_netlist};
use metaclaw_kicad_web::ErrorKind;
use metaclaw_kicad_web::project::{FileSet, ProjectSession, StepReply};
use metaclaw_kicad_web::sch::{SchItem, kind_word};
use serde_json::{Value, json};

fn kicad_cli() -> Option<PathBuf> {
    let p = std::env::var_os("KICAD_CLI")
        .map(PathBuf::from)
        .unwrap_or_else(common::kicad_cli);
    p.exists().then_some(p)
}

fn step(s: &ProjectSession, request: Value) -> StepReply {
    match s.step_json(&request.to_string()) {
        Ok(r) => r,
        Err(e) => panic!("{request}: {}", e.to_json()),
    }
}

fn item(node: u32, kind: &str) -> SchItem {
    SchItem {
        node,
        kind: kind.to_string(),
        pin: None,
        field: None,
        sheet_pin: None,
    }
}

fn item_json(i: &SchItem) -> Value {
    serde_json::to_value(i).unwrap()
}

/// The project's lean files as they are now, written under `dir` (cleared first).
fn write_project(set: &FileSet, name: &str, dir: &Path) {
    let _ = std::fs::remove_dir_all(dir);
    for p in set.lean_files(name).unwrap() {
        let target = dir.join(&p);
        std::fs::create_dir_all(target.parent().unwrap()).unwrap();
        std::fs::write(&target, set.current_bytes(&p).unwrap()).unwrap();
    }
}

fn kicad_netlist(cli: &Path, root: &Path, out: &Path) -> ReferenceNetlist {
    let st = Command::new(cli)
        .args(["sch", "export", "netlist", "--format", "kicadsexpr", "-o"])
        .arg(out)
        .arg(root)
        .output()
        .unwrap();
    assert!(
        st.status.success(),
        "kicad-cli netlist: {}",
        String::from_utf8_lossy(&st.stderr)
    );
    read_kicad_netlist(&parse_bytes(&std::fs::read(out).unwrap()).unwrap()).unwrap()
}

/// Violations `kicad-cli sch erc` reports (its JSON report, every sheet).
fn kicad_erc(cli: &Path, root: &Path, out: &Path) -> usize {
    let st = Command::new(cli)
        .args(["sch", "erc", "--format", "json", "-o"])
        .arg(out)
        .arg(root)
        .output()
        .unwrap();
    assert!(
        out.exists(),
        "kicad-cli erc: {}",
        String::from_utf8_lossy(&st.stderr)
    );
    let v: Value = serde_json::from_slice(&std::fs::read(out).unwrap()).unwrap();
    v["sheets"]
        .as_array()
        .map(|s| {
            s.iter()
                .map(|x| x["violations"].as_array().map_or(0, Vec::len))
                .sum()
        })
        .unwrap_or(0)
}

fn ours(s: &ProjectSession) -> ReferenceNetlist {
    let text = s.sch_netlist(None, None).unwrap();
    read_kicad_netlist(&parse_bytes(text.as_bytes()).unwrap()).unwrap()
}

type Comp = (String, String, BTreeMap<String, String>, bool, bool);

fn components(n: &ReferenceNetlist) -> BTreeMap<(String, String), Comp> {
    n.components
        .iter()
        .map(|c| {
            (
                (c.reference.clone(), c.sheet_tstamps.clone()),
                (
                    c.value.clone(),
                    c.footprint.clone(),
                    c.fields.clone(),
                    c.dnp,
                    c.in_bom,
                ),
            )
        })
        .collect()
}

type NetKey = Vec<(String, String, Option<String>, String)>;

fn nets(n: &ReferenceNetlist) -> Vec<(String, String, NetKey)> {
    n.nets
        .iter()
        .map(|x| {
            (
                x.code.clone(),
                x.name.clone(),
                x.nodes
                    .iter()
                    .map(|d| {
                        (
                            d.reference.clone(),
                            d.pin.clone(),
                            d.pin_function.clone(),
                            d.pin_type.clone(),
                        )
                    })
                    .collect(),
            )
        })
        .collect()
}

/// Differences between two netlists in components (reference, value, footprint, fields, flags) and nets (order,
/// code, name, nodes in order with pin function and type).
fn differences(a: &ReferenceNetlist, b: &ReferenceNetlist) -> Vec<String> {
    let mut out = Vec::new();
    let (ca, cb) = (components(a), components(b));
    if ca.len() != a.components.len() || cb.len() != b.components.len() {
        out.push("a component listed twice for one sheet path".into());
    }
    for (k, x) in &ca {
        match cb.get(k) {
            None => out.push(format!("component {k:?} only in the first")),
            Some(y) if x != y => out.push(format!("component {k:?}: {x:?} vs {y:?}")),
            _ => {}
        }
    }
    for k in cb.keys().filter(|k| !ca.contains_key(*k)) {
        out.push(format!("component {k:?} only in the second"));
    }
    let (na, nb) = (nets(a), nets(b));
    if na.len() != nb.len() {
        out.push(format!("{} nets vs {}", na.len(), nb.len()));
    }
    for (x, y) in na.iter().zip(&nb) {
        if x != y {
            out.push(format!("net {} {:?} vs {} {:?}", x.0, x.1, y.0, y.1));
        }
    }
    out.truncate(12);
    out
}

/// Sheet instance path of the largest drawing of the project (most symbols), with its drawing JSON.
fn largest_sheet(s: &ProjectSession) -> (String, Value) {
    let mut best: Option<(usize, String, Value)> = None;
    for n in s.sch_tree().unwrap() {
        let d = serde_json::to_value(s.sch_drawing(&n.path).unwrap()).unwrap();
        let k = d["symbols"].as_array().map_or(0, Vec::len);
        if best.as_ref().is_none_or(|b| k > b.0) {
            best = Some((k, n.path.clone(), d));
        }
    }
    let (_, p, d) = best.unwrap();
    (p, d)
}

/// A placed, non-power symbol of a drawing with labels on its pins (`attached` follows), and its reference.
fn symbol_with_labels(s: &ProjectSession, sheet: &str, drawing: &Value) -> (SchItem, String) {
    let mut best: Option<(usize, SchItem, String)> = None;
    for y in drawing["symbols"].as_array().unwrap() {
        if y["power"].as_bool().unwrap() || y["reference"].as_str().unwrap().starts_with('#') {
            continue;
        }
        let it = item(y["id"]["node"].as_u64().unwrap() as u32, "symbol");
        let a = s
            .sch_attached(sheet, std::slice::from_ref(&it), false)
            .unwrap();
        let labels = a.follow.iter().filter(|f| f.kind == "label").count();
        if labels > 0 && best.as_ref().is_none_or(|b| labels > b.0) {
            best = Some((labels, it, y["reference"].as_str().unwrap().to_string()));
        }
    }
    let (_, it, r) = best.expect("a symbol with labels on its pins");
    (it, r)
}

fn first_of_kind(drawing: &Value, list: &str, kind: &str) -> Option<SchItem> {
    drawing[list]
        .as_array()?
        .first()
        .map(|x| item(x["id"]["node"].as_u64().unwrap() as u32, kind))
}

struct Referee {
    cli: PathBuf,
    dir: PathBuf,
    root: PathBuf,
    name: String,
}

impl Referee {
    /// kicad-cli's netlist of the project now; it must equal ours. Answers it.
    fn check(&self, set: &FileSet, s: &ProjectSession, case: &str) -> ReferenceNetlist {
        write_project(set, &self.name, &self.dir);
        let theirs = kicad_netlist(&self.cli, &self.root, &self.dir.join("kicad.net"));
        let mine = ours(s);
        let d = differences(&mine, &theirs);
        assert!(
            d.is_empty(),
            "{} {case}: ours vs kicad-cli: {d:#?}",
            self.name
        );
        theirs
    }

    fn erc(&self) -> usize {
        kicad_erc(&self.cli, &self.root, &self.dir.join("erc.json"))
    }
}

/// The W row of WAVE2.md 5 for schematic edits, on each reference project: every command kind, kicad-cli's netlist of the
/// exported project equal to ours after each; a symbol move with its labels leaves the netlist identical; a
/// Value edit changes only that value; ERC stays at its count after the move, the
/// turn, the mirror and the field edits; undo of everything gives back every byte.
#[test]
fn every_command_kind_against_kicad_cli() {
    let Some(set) = common::reference_set("every_command_kind_against_kicad_cli") else {
        return;
    };
    let Some(cli) = kicad_cli() else {
        skip(
            "every_command_kind_against_kicad_cli",
            "kicad-cli is absent",
        );
        return;
    };
    for name in common::reference_projects().iter().map(String::as_str) {
        let s = set.open_project(name, false).unwrap();
        let lean = set.lean_files(name).unwrap();
        let original: BTreeMap<String, Vec<u8>> = lean
            .iter()
            .map(|p| (p.clone(), set.current_bytes(p).unwrap()))
            .collect();
        let dir = std::env::temp_dir().join(format!(
            "metaclaw-web-schedit-{}-{name}",
            std::process::id()
        ));
        let r = Referee {
            cli: cli.clone(),
            root: dir.join(format!("{name}/{name}.kicad_sch")),
            dir: dir.clone(),
            name: name.to_string(),
        };
        let base = r.check(&set, &s, "unedited");
        let erc0 = r.erc();
        println!("{name}: unedited ERC {erc0} violations");
        let (sheet, drawing) = largest_sheet(&s);
        let (sym, reference) = symbol_with_labels(&s, &sheet, &drawing);
        let sheet_v = json!(sheet);

        // Move with the labels on its pins: the netlist is the same.
        let t = Instant::now();
        let reply = step(
            &s,
            json!({"execute": {"op": "sch_move", "sheet": sheet_v, "items": [item_json(&sym)], "dx": 5.08, "dy": 2.54, "attached": true, "stretch": true}}),
        );
        let move_ms = t.elapsed().as_secs_f64() * 1e3;
        let part = reply.sch.clone().expect("a schematic part");
        assert!(!part.files.is_empty() && !part.instances.is_empty());
        assert_eq!(reply.select_sch.as_ref().unwrap().items, vec![sym.clone()]);
        let after = r.check(&set, &s, "move");
        assert!(
            differences(&after, &base).is_empty(),
            "{name}: a move changed the netlist"
        );
        assert_eq!(r.erc(), erc0, "{name}: ERC after the move");

        // Set Value: only that value changes.
        let t = Instant::now();
        step(
            &s,
            json!({"execute": {"op": "sch_set_field", "sheet": sheet_v, "item": item_json(&sym), "field": "Value", "value": "W4-edited"}}),
        );
        let field_ms = t.elapsed().as_secs_f64() * 1e3;
        let after = r.check(&set, &s, "set Value");
        // The symbol's references in every instance of its file (a repeated sheet is one file: the Value is the
        // file's, so each instance's component shows it).
        let file = s
            .sch_tree()
            .unwrap()
            .into_iter()
            .find(|n| n.path == sheet)
            .unwrap()
            .file;
        let mut refs: BTreeSet<String> = BTreeSet::new();
        for n in s.sch_tree().unwrap().into_iter().filter(|n| n.file == file) {
            let d = serde_json::to_value(s.sch_drawing(&n.path).unwrap()).unwrap();
            for y in d["symbols"].as_array().unwrap() {
                if y["id"]["node"].as_u64() == Some(u64::from(sym.node)) {
                    refs.insert(y["reference"].as_str().unwrap().to_string());
                }
            }
        }
        assert!(refs.contains(&reference));
        let (ca, cb) = (components(&after), components(&base));
        let edited: Vec<_> = ca.iter().filter(|(k, v)| cb.get(*k) != Some(v)).collect();
        assert_eq!(
            edited
                .iter()
                .map(|(k, _)| k.0.clone())
                .collect::<BTreeSet<_>>(),
            refs,
            "{name}: set Value changed other components"
        );
        for (k, v) in &edited {
            let old = &cb[*k];
            assert_eq!(v.0, "W4-edited");
            assert_eq!(
                (&v.1, &v.2, v.3, v.4),
                (&old.1, &old.2, old.3, old.4),
                "{name} {k:?}: only the value changes"
            );
        }
        assert_eq!(ca.len(), cb.len());
        assert_eq!(nets(&after), nets(&base), "{name}: set Value changed a net");
        assert_eq!(r.erc(), erc0, "{name}: ERC after set Value");
        println!(
            "{name}: sheet {sheet}, {reference}: move with labels {move_ms:.1} ms, set Value {field_ms:.1} ms (native, debug or release as built)"
        );

        // Turn, mirror: kicad-cli agrees; ERC as before.
        step(
            &s,
            json!({"execute": {"op": "sch_rotate", "sheet": sheet_v, "items": [item_json(&sym)], "quarterTurns": 1}}),
        );
        // Turns keep every pin's connections: the session refuses a turn after which the nets would hold other
        // pins (the schematic crate joins a power symbol that stays to the new pin end with a straight wire, which
        // can cross other pins' labels: request metaclaw-kicad-sch-W-4.md). An accepted turn leaves the nets and
        // ERC as before; a refused one changes nothing.
        for (case, cmd) in [
            (
                "rotate",
                json!({"op": "sch_rotate", "sheet": sheet_v, "items": [item_json(&sym)], "quarterTurns": 1}),
            ),
            (
                "mirror",
                json!({"op": "sch_mirror", "sheet": sheet_v, "items": [item_json(&sym)], "axis": "y"}),
            ),
        ] {
            let revision = s.revision();
            match s.step_json(&json!({ "execute": cmd }).to_string()) {
                Ok(_) => {
                    let turned = r.check(&set, &s, case);
                    assert_eq!(
                        nets(&turned),
                        nets(&base),
                        "{name} {case}: the nets changed"
                    );
                    let e = r.erc();
                    assert_eq!(e, erc0, "{name}: ERC after {case}");
                    println!("{name}: {reference} {case}: nets as before, ERC {e}");
                }
                Err(e) => {
                    assert_eq!(e.kind, ErrorKind::Refused, "{name} {case}: {}", e.to_json());
                    assert_eq!(s.revision(), revision);
                    let same = r.check(&set, &s, &format!("{case} refused"));
                    assert_eq!(nets(&same), nets(&base));
                    println!(
                        "{name}: {reference} {case}: refused (\"{}\"), nothing changed",
                        e.message
                    );
                }
            }
        }

        // Reference of this instance.
        step(
            &s,
            json!({"execute": {"op": "sch_set_field", "sheet": sheet_v, "item": item_json(&sym), "field": "Reference", "value": format!("{reference}9")}}),
        );
        r.check(&set, &s, "set Reference");

        // The additions and deletions: kicad-cli and ours agree (ERC may change; it is printed).
        let d = serde_json::to_value(s.sch_drawing(&sheet).unwrap()).unwrap();
        let lib_id = d["symbols"]
            .as_array()
            .unwrap()
            .iter()
            .find(|y| !y["power"].as_bool().unwrap())
            .map(|y| y["lib_id"].as_str().unwrap().to_string())
            .unwrap();
        let far = [20.32, 20.32];
        let kinds: Vec<(&str, Value)> = vec![
            (
                "add wire",
                json!({"op": "sch_add_wire", "sheet": sheet_v, "points": [far, [30.48, 20.32]]}),
            ),
            (
                "add junction",
                json!({"op": "sch_add_junction", "sheet": sheet_v, "at": [25.4, 20.32]}),
            ),
            (
                "add no-connect",
                json!({"op": "sch_add_no_connect", "sheet": sheet_v, "at": [30.48, 20.32]}),
            ),
            (
                "add label",
                json!({"op": "sch_add_label", "sheet": sheet_v, "kind": "local", "text": "W4_NET", "at": far, "angle": 0}),
            ),
            (
                "add symbol",
                json!({"op": "sch_add_symbol", "sheet": sheet_v, "libId": lib_id, "at": [40.64, 40.64], "angle": 0, "unit": 1}),
            ),
            (
                "duplicate",
                json!({"op": "sch_duplicate", "sheet": sheet_v, "items": [item_json(&sym)], "dx": 0, "dy": 50.8}),
            ),
            (
                "add text",
                json!({"op": "sch_add_text", "sheet": sheet_v, "text": "W4", "at": [60.96, 20.32]}),
            ),
            (
                "set flag",
                json!({"op": "sch_set_flag", "sheet": sheet_v, "item": item_json(&sym), "flag": "dnp", "value": true}),
            ),
        ];
        for (case, cmd) in kinds {
            let reply = step(&s, json!({ "execute": cmd }));
            let sel = reply.select_sch.as_ref().unwrap();
            if case != "set flag" {
                assert!(!sel.items.is_empty(), "{name} {case}: nothing selected");
            }
            r.check(&set, &s, case);
            println!(
                "{name}: {case}: equal to kicad-cli, ERC {} violations",
                r.erc()
            );
        }
        // Delete: a label of the sheet, then the symbol (its labels stay, as in KiCad).
        let d = serde_json::to_value(s.sch_drawing(&sheet).unwrap()).unwrap();
        if let Some(label) = first_of_kind(&d, "labels", "label") {
            step(
                &s,
                json!({"execute": {"op": "sch_delete", "sheet": sheet_v, "items": [item_json(&label)]}}),
            );
            r.check(&set, &s, "delete a label");
        }
        step(
            &s,
            json!({"execute": {"op": "sch_delete", "sheet": sheet_v, "items": [item_json(&sym)]}}),
        );
        r.check(&set, &s, "delete the symbol");

        // Undo everything: every byte as before; redo then undo again.
        let mut undone = 0;
        while s.history().unwrap().can_undo {
            s.undo().unwrap();
            undone += 1;
        }
        for (p, b) in &original {
            assert!(
                set.current_bytes(p).unwrap() == *b,
                "{name}: {p} differs after undo"
            );
        }
        for _ in 0..undone {
            s.redo().unwrap();
        }
        r.check(&set, &s, "redo of everything");
        while s.history().unwrap().can_undo {
            s.undo().unwrap();
        }
        for (p, b) in &original {
            assert!(
                set.current_bytes(p).unwrap() == *b,
                "{name}: {p} differs after the second undo"
            );
        }
        println!("{name}: {undone} steps undone, redone and undone: every lean file as before");
        let _ = std::fs::remove_dir_all(&dir);
    }
}

/// Refusals change nothing (bytes, revision, history), and the planning copy follows tree commands, undo and
/// redo across schematic and board steps in one history.
#[test]
fn refusals_and_one_history() {
    let Some(set) = common::reference_set("refusals_and_one_history") else {
        return;
    };
    let s = set
        .open_project(&common::reference_project(), false)
        .unwrap();
    let (sheet, drawing) = largest_sheet(&s);
    let (sym, _) = symbol_with_labels(&s, &sheet, &drawing);
    let files: Vec<String> = set.lean_files(&common::reference_project()).unwrap();
    let snapshot = || -> Vec<Vec<u8>> {
        files
            .iter()
            .map(|p| set.current_bytes(p).unwrap())
            .collect()
    };
    let before = snapshot();
    let refusals: Vec<(Value, ErrorKind)> = vec![
        (
            json!({"op": "sch_move", "sheet": sheet, "items": [item_json(&sym)], "dx": 1, "dy": 1, "attached": false, "stretch": false}),
            ErrorKind::BadCommand,
        ),
        (
            json!({"op": "sch_move", "sheet": sheet, "items": [], "dx": 1, "dy": 1, "attached": true, "stretch": true}),
            ErrorKind::BadCommand,
        ),
        (
            json!({"op": "sch_move", "sheet": "/nope", "items": [item_json(&sym)], "dx": 1, "dy": 1, "attached": true, "stretch": true}),
            ErrorKind::UnknownItem,
        ),
        (
            json!({"op": "sch_move", "sheet": sheet, "items": [item(999_999_999, "symbol")], "dx": 1, "dy": 1, "attached": true, "stretch": true}),
            ErrorKind::UnknownItem,
        ),
        (
            json!({"op": "sch_move", "sheet": sheet, "items": [item_json(&sym)], "dx": 1e9, "dy": 1, "attached": true, "stretch": true}),
            ErrorKind::BadCommand,
        ),
        (
            json!({"op": "sch_rotate", "sheet": sheet, "items": [item_json(&sym)], "quarterTurns": 4}),
            ErrorKind::BadCommand,
        ),
        (
            json!({"op": "sch_mirror", "sheet": sheet, "items": [item_json(&sym)], "axis": "z"}),
            ErrorKind::BadCommand,
        ),
        (
            json!({"op": "sch_set_field", "sheet": sheet, "item": item_json(&sym), "field": "NoSuchField", "value": "x"}),
            ErrorKind::Refused,
        ),
        (
            json!({"op": "sch_set_field", "sheet": sheet, "item": item_json(&sym), "field": "Unit", "value": "2"}),
            ErrorKind::Refused,
        ),
        (
            json!({"op": "sch_add_label", "sheet": sheet, "kind": "directive", "text": "x", "at": [1, 1], "angle": 0}),
            ErrorKind::BadCommand,
        ),
        (
            json!({"op": "sch_add_label", "sheet": sheet, "kind": "local", "text": "x", "at": [1, 1], "angle": 45}),
            ErrorKind::BadCommand,
        ),
        (
            json!({"op": "sch_add_symbol", "sheet": sheet, "libId": "No:Such", "at": [1, 1], "angle": 0, "unit": 1}),
            ErrorKind::Refused,
        ),
        (
            json!({"op": "sch_add_wire", "sheet": sheet, "points": [[1, 1]]}),
            ErrorKind::Refused,
        ),
        (
            json!({"op": "sch_move", "sheet": sheet, "items": [item_json(&sym)], "dx": 1, "dy": 1, "attached": true, "stretch": true, "extra": 1}),
            ErrorKind::BadCommand,
        ),
        (
            json!({"op": "sch_nope", "sheet": sheet}),
            ErrorKind::BadCommand,
        ),
    ];
    for (cmd, kind) in &refusals {
        let r = s.step_json(&json!({ "execute": cmd }).to_string());
        let e = r.err().unwrap_or_else(|| panic!("{cmd} was not refused"));
        assert_eq!(e.kind, *kind, "{cmd}: {}", e.to_json());
        assert_eq!(s.revision(), 0);
        assert!(!s.history().unwrap().can_undo);
    }
    // A list with a board command and a schematic one is refused too.
    let mixed = json!({"execute": [
        {"op": "sch_set_field", "sheet": sheet, "item": item_json(&sym), "field": "Value", "value": "x"},
        {"op": "set_number", "document": &common::board_rel(&common::reference_project()), "path": [1, 1], "value": 1, "decimals": 0}
    ]});
    assert_eq!(
        s.step_json(&mixed.to_string()).unwrap_err().kind,
        ErrorKind::BadCommand
    );
    assert_eq!(snapshot(), before);

    // One history: schematic, board-file tree step, schematic, tree step on a schematic file; undo in order.
    let a = step(
        &s,
        json!({"execute": {"op": "sch_set_field", "sheet": sheet, "item": item_json(&sym), "field": "Value", "value": "A"}}),
    );
    assert!(a.sch.is_some());
    let b = step(
        &s,
        json!({"execute": {"op": "set_number", "document": &common::board_rel(&common::reference_project()), "path": [1, 1], "value": 20991231, "decimals": 0}}),
    );
    assert!(b.sch.is_none());
    assert_eq!(
        b.history.undo_documents,
        vec![common::board_rel(&common::reference_project())]
    );
    let c = step(
        &s,
        json!({"execute": {"op": "sch_move", "sheet": sheet, "items": [item_json(&sym)], "dx": 2.54, "dy": 0, "attached": true, "stretch": true}}),
    );
    assert!(
        c.history
            .undo_documents
            .iter()
            .all(|d| d.ends_with(".kicad_sch"))
    );
    let file = c.sch.as_ref().unwrap().files[0].clone();
    let d = step(
        &s,
        json!({"execute": {"op": "set_number", "document": file, "path": [1, 1], "value": 20250114, "decimals": 0}}),
    );
    assert!(
        d.sch.is_some(),
        "a tree step on a schematic file has a schematic part"
    );
    // The copy was dropped by the tree step; the next schematic command opens a new one and agrees.
    let e = step(
        &s,
        json!({"execute": {"op": "sch_set_field", "sheet": sheet, "item": item_json(&sym), "field": "Value", "value": "E"}}),
    );
    assert!(e.sch.is_some());
    let labels: Vec<String> = (0..5)
        .map(|_| {
            let h = s.history().unwrap();
            let docs = h.undo_documents.clone();
            let r = s.undo().unwrap();
            format!("{} {}", r.label, docs.join(","))
        })
        .collect();
    assert!(labels[3].contains("kicad_pcb"), "undo order: {labels:#?}");
    assert_eq!(snapshot(), before);
    // Redo all, then a schematic command on top: still equal to what the copy prints after undo of it.
    for _ in 0..5 {
        s.redo().unwrap();
    }
    step(
        &s,
        json!({"execute": {"op": "sch_set_field", "sheet": sheet, "item": item_json(&sym), "field": "Value", "value": "F"}}),
    );
    while s.history().unwrap().can_undo {
        s.undo().unwrap();
    }
    assert_eq!(snapshot(), before);

    // A group of two schematic commands is one step; cancel restores the bytes.
    s.begin_group("drag").unwrap();
    step(
        &s,
        json!({"execute": {"op": "sch_move", "sheet": sheet, "items": [item_json(&sym)], "dx": 1.27, "dy": 0, "attached": true, "stretch": true}}),
    );
    step(
        &s,
        json!({"execute": {"op": "sch_move", "sheet": sheet, "items": [item_json(&sym)], "dx": 1.27, "dy": 0, "attached": true, "stretch": true}}),
    );
    let g = s.end_group().unwrap();
    assert!(g.sch.is_some());
    assert_eq!(s.history().unwrap().undo_len, 1);
    s.undo().unwrap();
    assert_eq!(snapshot(), before);
    s.begin_group("cancelled").unwrap();
    step(
        &s,
        json!({"execute": {"op": "sch_move", "sheet": sheet, "items": [item_json(&sym)], "dx": 1.27, "dy": 0, "attached": true, "stretch": true}}),
    );
    s.cancel_group().unwrap();
    assert_eq!(snapshot(), before);
    // After undo and cancel the copy still plans right: a move and its undo.
    step(
        &s,
        json!({"execute": {"op": "sch_move", "sheet": sheet, "items": [item_json(&sym)], "dx": 2.54, "dy": 2.54, "attached": true, "stretch": true}}),
    );
    s.undo().unwrap();
    assert_eq!(snapshot(), before);
}

/// KiCad's demo folder (`KICAD_DEMOS`, else under `KICAD_ROOT` or the default install).
fn kicad_demos() -> PathBuf {
    if let Some(d) = std::env::var_os("KICAD_DEMOS") {
        return PathBuf::from(d);
    }
    let root = std::env::var_os("KICAD_ROOT")
        .map(PathBuf::from)
        .or_else(|| {
            std::env::var_os("LOCALAPPDATA").map(|d| PathBuf::from(d).join("Programs/KiCad/10.0"))
        })
        .unwrap_or_else(|| PathBuf::from("KiCad/10.0"));
    root.join("share/kicad/demos")
}

/// A file set of the schematic and project files directly in one folder (the board is left out: the demo's is
/// over the file set's 32 MiB limit).
fn folder_set(dir: &Path) -> FileSet {
    let set = FileSet::new();
    for e in std::fs::read_dir(dir).unwrap() {
        let p = e.unwrap().path();
        if p.extension()
            .is_some_and(|x| x == "kicad_sch" || x == "kicad_pro")
        {
            let name = p.file_name().unwrap().to_string_lossy().into_owned();
            set.put(&name, std::fs::read(&p).unwrap()).unwrap();
        }
    }
    set
}

/// Set Value on one unit of the multi-unit part with units in the most files; check the step names every file
/// and instance holding a unit and that each draws the new value. Answers (reference, units, files) or `None`.
fn multi_unit_case(set: &FileSet, name: &str) -> Option<(String, usize, usize)> {
    let s = set.open_project(name, false).unwrap();
    // reference -> (sheet, file, node, unit) of every placed unit.
    let mut by_ref: BTreeMap<String, Vec<(String, String, u32, u64)>> = BTreeMap::new();
    for n in s.sch_tree().unwrap() {
        let d = serde_json::to_value(s.sch_drawing(&n.path).unwrap()).unwrap();
        for y in d["symbols"].as_array().unwrap() {
            let r = y["reference"].as_str().unwrap();
            if r.starts_with('#') || r.ends_with('?') || y["power"].as_bool().unwrap() {
                continue;
            }
            by_ref.entry(r.to_string()).or_default().push((
                n.path.clone(),
                n.file.clone(),
                y["id"]["node"].as_u64().unwrap() as u32,
                y["unit"].as_u64().unwrap(),
            ));
        }
    }
    let (reference, units) = by_ref
        .iter()
        .filter(|(_, v)| v.iter().map(|x| x.3).collect::<BTreeSet<_>>().len() > 1)
        .max_by_key(|(_, v)| v.iter().map(|x| &x.1).collect::<BTreeSet<_>>().len())?;
    let files: BTreeSet<&String> = units.iter().map(|u| &u.1).collect();
    let (sheet, _, node, _) = &units[0];
    let before: Vec<Vec<u8>> = files
        .iter()
        .map(|f| set.current_bytes(f).unwrap())
        .collect();
    let reply = step(
        &s,
        json!({"execute": {"op": "sch_set_field", "sheet": sheet, "item": item_json(&item(*node, "symbol")), "field": "Value", "value": "W4-units"}}),
    );
    let part = reply.sch.unwrap();
    let named: BTreeSet<&String> = part.files.iter().collect();
    assert_eq!(named, files, "{name} {reference}: files of the step");
    assert!(!part.netlist_changed);
    for (sheet, ..) in units {
        assert!(
            part.instances.contains(sheet),
            "{name} {reference}: instance {sheet}"
        );
        // Every unit now shows the new value in its own drawing.
        let d = serde_json::to_value(s.sch_drawing(sheet).unwrap()).unwrap();
        let shown = d["symbols"].as_array().unwrap().iter().any(|y| {
            y["reference"] == json!(reference)
                && y["fields"]
                    .as_array()
                    .unwrap()
                    .iter()
                    .any(|f| f["name"] == "Value" && f["value"] == "W4-units")
        });
        assert!(shown, "{name} {reference}: {sheet} does not show the value");
    }
    s.undo().unwrap();
    let after: Vec<Vec<u8>> = files
        .iter()
        .map(|f| set.current_bytes(f).unwrap())
        .collect();
    assert!(after == before, "{name}: undo did not restore every file");
    Some((reference.clone(), units.len(), files.len()))
}

/// A field edit of a multi-unit part reaches every unit (the crate writes the field on every placed unit, in
/// every file): the step's files name each file holding a unit, its instances every instance of them, and each
/// of those drawings shows the new value. No part of the RX32 board has units on more than one sheet file;
/// KiCad's `jetson-agx-thor-baseboard` demo has J1 in three files.
#[test]
fn a_multi_unit_edit_names_every_file() {
    if let Some(set) = common::reference_set("a_multi_unit_edit_names_every_file") {
        for name in common::reference_projects().iter().map(String::as_str) {
            match multi_unit_case(&set, name) {
                Some((r, u, f)) => {
                    println!("{name}: {r}: {u} units in {f} files, every one named and redrawn")
                }
                None => println!("{name}: no annotated multi-unit part"),
            }
        }
    }
    let demo = kicad_demos().join("jetson-agx-thor-baseboard");
    if !demo.exists() {
        skip(
            "a_multi_unit_edit_names_every_file",
            &format!("{} is absent", demo.display()),
        );
        return;
    }
    let set = folder_set(&demo);
    let name = set.projects().unwrap()[0].name.clone();
    let (r, u, f) = multi_unit_case(&set, &name).expect("the demo has a multi-unit part");
    assert!(f > 1, "the demo's part spans more than one file");
    println!("{name}: {r}: {u} units in {f} files, every one named and redrawn, undo exact");
}

/// Every node of the edited sheet that the page addressed before a move or a field edit still names the same
/// item after it (the patch sets atoms in place), and `locate` / `probeOf` agree after edits.
#[test]
fn addresses_and_cross_probe_survive_edits() {
    let Some(set) = common::reference_set("addresses_and_cross_probe_survive_edits") else {
        return;
    };
    let s = set
        .open_project(&common::reference_project(), false)
        .unwrap();
    let (sheet, drawing) = largest_sheet(&s);
    let (sym, _) = symbol_with_labels(&s, &sheet, &drawing);
    let nodes = |d: &Value| -> BTreeSet<(u64, String)> {
        let mut out = BTreeSet::new();
        for list in [
            "symbols",
            "lines",
            "labels",
            "junctions",
            "no_connects",
            "texts",
        ] {
            for x in d[list].as_array().into_iter().flatten() {
                out.insert((x["id"]["node"].as_u64().unwrap(), kind_of(&x["id"]["kind"])));
            }
        }
        out
    };
    let before = nodes(&drawing);
    step(
        &s,
        json!({"execute": {"op": "sch_move", "sheet": sheet, "items": [item_json(&sym)], "dx": 2.54, "dy": 0, "attached": true, "stretch": true}}),
    );
    step(
        &s,
        json!({"execute": {"op": "sch_set_field", "sheet": sheet, "item": item_json(&sym), "field": "Value", "value": "Z"}}),
    );
    let after_d = serde_json::to_value(s.sch_drawing(&sheet).unwrap()).unwrap();
    let after = nodes(&after_d);
    assert!(
        before.is_subset(&after),
        "a node changed: {:?}",
        before.difference(&after).take(5).collect::<Vec<_>>()
    );
    let probe = s.sch_probe_of(&sheet, &sym).unwrap().unwrap();
    let back = s.sch_locate(&probe).unwrap().unwrap();
    assert_eq!(back.sheet, sheet);
    assert_eq!(back.item, sym);
    let y = after_d["symbols"]
        .as_array()
        .unwrap()
        .iter()
        .find(|y| y["id"]["node"].as_u64() == Some(u64::from(sym.node)))
        .unwrap();
    assert!(
        y["fields"]
            .as_array()
            .unwrap()
            .iter()
            .any(|f| f["name"] == "Value" && f["value"] == "Z")
    );
    // The attached labels moved with the symbol: the same items are attached at the new place.
    let a = s
        .sch_attached(&sheet, std::slice::from_ref(&sym), false)
        .unwrap();
    assert!(a.follow.iter().any(|f| f.kind == "label"));
    let _ = kind_word;
}

fn kind_of(v: &Value) -> String {
    v.as_str().unwrap_or("").to_string()
}

/// Times of a field edit and of a move with labels on the reference project's largest sheet, after the first schematic step
/// (which opens the planning copy), natively. Printed; the limits are the module's (site test).
#[test]
fn step_times_on_the_reference_project() {
    let Some(set) = common::reference_set("step_times_on_the_reference_project") else {
        return;
    };
    let s = set
        .open_project(&common::reference_project(), false)
        .unwrap();
    // The sheet whose file is the largest (power.kicad_sch on 2026-11-15; read, not assumed).
    let tree = s.sch_tree().unwrap();
    let node = tree
        .iter()
        .max_by_key(|n| set.current_bytes(&n.file).unwrap().len())
        .unwrap();
    let sheet = node.path.clone();
    let drawing = serde_json::to_value(s.sch_drawing(&sheet).unwrap()).unwrap();
    let (sym, reference) = symbol_with_labels(&s, &sheet, &drawing);
    println!(
        "reference: largest sheet file {} ({} bytes), {} symbols drawn",
        node.file,
        set.current_bytes(&node.file).unwrap().len(),
        drawing["symbols"].as_array().unwrap().len()
    );
    let mut times: BTreeMap<&str, Vec<f64>> = BTreeMap::new();
    let mut timed = |what: &'static str, request: Value| {
        let t = Instant::now();
        if request.is_null() {
            s.undo().unwrap();
        } else {
            step(&s, request);
        }
        times
            .entry(what)
            .or_default()
            .push(t.elapsed().as_secs_f64() * 1e3);
    };
    for k in 0..6 {
        timed(
            "set Value",
            json!({"execute": {"op": "sch_set_field", "sheet": sheet, "item": item_json(&sym), "field": "Value", "value": format!("T{k}")}}),
        );
        timed(
            "move with labels",
            json!({"execute": {"op": "sch_move", "sheet": sheet, "items": [item_json(&sym)], "dx": 2.54, "dy": 0, "attached": true, "stretch": true}}),
        );
        timed("undo", Value::Null);
    }
    let t = Instant::now();
    let d = s.sch_drawing(&sheet).unwrap();
    let draw_ms = t.elapsed().as_secs_f64() * 1e3;
    drop(d);
    for (k, v) in &times {
        let rest: Vec<String> = v.iter().map(|x| format!("{x:.1}")).collect();
        println!(
            "reference {sheet} {reference}: {k}: {} ms (first one opens the planning copy)",
            rest.join(", ")
        );
    }
    println!("reference drawing of the sheet after the edits: {draw_ms:.1} ms");
}
