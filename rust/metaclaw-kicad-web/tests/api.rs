mod common;

use std::time::Instant;

use common::{fixture, read, read_or_skip, skip};
use metaclaw_kicad_web::{
    ApiError, CommandSpec, ErrorKind, Workspace, install_panic_hook, module_info, roundtrip,
};

const BOARD: &str = "kicad_saved_small.kicad_pcb";

fn board_workspace() -> (Workspace, Vec<u8>) {
    let bytes = read(&fixture(BOARD));
    let mut ws = Workspace::new();
    ws.add_document(BOARD, &bytes).unwrap();
    (ws, bytes)
}

/// Path of the child atom `index` of the first top-level list with `head`.
fn atom_path(ws: &Workspace, doc: &str, head: &str, index: u32) -> Vec<u32> {
    let top = ws.child_indices(doc, &[], head).unwrap()[0];
    vec![top, index]
}

#[test]
fn documents_open_serialize_and_describe() {
    let (mut ws, bytes) = board_workspace();
    let sch = read(&fixture("usb_sheet.kicad_sch"));
    let table = read(&fixture("fp-lib-table"));
    let info = ws.add_document("usb.kicad_sch", &sch).unwrap();
    assert_eq!(info.root_head, "kicad_sch");
    assert_eq!(info.bytes, sch.len());
    assert!(!info.dirty);
    ws.add_document("fp-lib-table", &table).unwrap();
    assert_eq!(ws.serialize(BOARD).unwrap(), bytes);
    assert_eq!(ws.serialize("usb.kicad_sch").unwrap(), sch);
    assert_eq!(ws.serialize("fp-lib-table").unwrap(), table);
    let paths: Vec<String> = ws.documents().into_iter().map(|d| d.path).collect();
    assert_eq!(paths, [BOARD, "usb.kicad_sch", "fp-lib-table"]);

    let stats = ws.stats(BOARD).unwrap();
    assert_eq!(stats.root_head, "kicad_pcb");
    assert_eq!(stats.top_level["version"], 1);
    assert!(stats.top_level["footprint"] >= 1);
    assert_eq!(stats.top_level_atoms, 1);

    let root = ws.node(BOARD, &[]).unwrap();
    assert_eq!(root.kind, "list");
    assert_eq!(root.head.as_deref(), Some("kicad_pcb"));
    let version = ws
        .node(BOARD, &atom_path(&ws, BOARD, "version", 1))
        .unwrap();
    assert_eq!(version.kind, "atom");
    assert_eq!(version.raw.as_deref(), Some("20260206"));
    assert_eq!(version.quoted, Some(false));

    let dup = ws.add_document(BOARD, &bytes).unwrap_err();
    assert_eq!(dup.kind, ErrorKind::DuplicateDocument);
    assert_eq!(
        ws.serialize("nope").unwrap_err().kind,
        ErrorKind::UnknownDocument
    );
    let bad = ws.node(BOARD, &[9999]).unwrap_err();
    assert_eq!(
        (bad.kind, bad.node_path),
        (ErrorKind::BadPath, Some(vec![9999]))
    );
    ws.remove_document("usb.kicad_sch").unwrap();
    assert_eq!(ws.documents().len(), 2);
    assert_eq!(
        ws.remove_document("usb.kicad_sch").unwrap_err().kind,
        ErrorKind::UnknownDocument
    );
}

#[test]
fn parse_errors_are_structured() {
    let mut ws = Workspace::new();
    let e = ws
        .add_document("x.kicad_pcb", b"(kicad_pcb\n  (version 1)\n  (net 0 \"")
        .unwrap_err();
    assert_eq!(e.kind, ErrorKind::Parse);
    assert_eq!(e.path.as_deref(), Some("x.kicad_pcb"));
    assert_eq!(e.line, Some(3));
    assert!(e.offset.is_some());
    assert!(ws.documents().is_empty());
    let json: serde_json::Value = serde_json::from_str(&e.to_json()).unwrap();
    assert_eq!(json["kind"], "parse");
    assert_eq!(json["line"], 3);
    assert!(json.get("node_path").is_none());
    let utf8 = ws.add_document("y", &[b'(', 0xff, b')']).unwrap_err();
    assert_eq!((utf8.kind, utf8.offset), (ErrorKind::Parse, Some(1)));
    // The JSON form reads back as the same error.
    let back: ApiError = serde_json::from_str(&utf8.to_json()).unwrap();
    assert_eq!(back, utf8);
}

#[test]
fn commands_apply_undo_redo() {
    let (mut ws, original) = board_workspace();
    let version = atom_path(&ws, BOARD, "version", 1);
    let paper = atom_path(&ws, BOARD, "paper", 1);

    let step = ws
        .execute_json(&format!(
            r#"{{"op":"set_number","document":"{BOARD}","path":{version:?},"value":20991231,"decimals":0,"label":"Version"}}"#
        ))
        .unwrap();
    assert_eq!(step.label, "Version");
    assert_eq!(step.documents, [BOARD]);
    assert!(step.history.can_undo && !step.history.can_redo);
    assert_eq!(step.history.dirty, [BOARD]);
    let after_number = ws.serialize(BOARD).unwrap();
    let text = String::from_utf8(after_number.clone()).unwrap();
    assert!(text.contains("(version 20991231)"));
    assert_eq!(after_number.len(), original.len());
    assert_eq!(ws.info(BOARD).unwrap().bytes, after_number.len());

    ws.execute(CommandSpec::SetString {
        document: BOARD.into(),
        path: paper.clone(),
        value: "A3 \"q\" \\ é".into(),
        label: None,
    })
    .unwrap();
    assert_eq!(
        ws.node(BOARD, &paper).unwrap().value.as_deref(),
        Some("A3 \"q\" \\ é")
    );
    assert_eq!(ws.history().undo_label.as_deref(), Some("Set text"));
    ws.execute(CommandSpec::SetAtom {
        document: BOARD.into(),
        path: paper.clone(),
        raw: "\"A2\"".into(),
        label: Some("Raw".into()),
    })
    .unwrap();
    let after_three = ws.serialize(BOARD).unwrap();
    assert_eq!(ws.info(BOARD).unwrap().bytes, after_three.len());

    // Refusals change nothing.
    let before = ws.history();
    for (json, kind) in [
        (
            format!(
                r#"{{"op":"set_atom","document":"{BOARD}","path":[{}],"raw":"1"}}"#,
                version[0]
            ),
            ErrorKind::BadPath,
        ),
        (
            format!(r#"{{"op":"set_atom","document":"{BOARD}","path":{paper:?},"raw":"(a b)"}}"#),
            ErrorKind::Edit,
        ),
        (
            format!(r#"{{"op":"set_atom","document":"{BOARD}","path":[99999],"raw":"1"}}"#),
            ErrorKind::BadPath,
        ),
        (
            r#"{"op":"set_atom","document":"none","path":[1],"raw":"1"}"#.to_string(),
            ErrorKind::UnknownDocument,
        ),
        (r#"{"op":"teleport"}"#.to_string(), ErrorKind::BadCommand),
        (
            format!(r#"{{"op":"set_atom","document":"{BOARD}","path":[1],"raw":"1","x":1}}"#),
            ErrorKind::BadCommand,
        ),
        (
            format!(
                r#"{{"op":"set_number","document":"{BOARD}","path":{version:?},"value":1e400}}"#
            ),
            ErrorKind::BadCommand,
        ),
    ] {
        let e = ws.execute_json(&json).unwrap_err();
        assert_eq!(e.kind, kind, "{json}: {e}");
    }
    assert_eq!(ws.history(), before);
    assert_eq!(ws.serialize(BOARD).unwrap(), after_three);

    ws.undo().unwrap();
    ws.undo().unwrap();
    assert_eq!(ws.serialize(BOARD).unwrap(), after_number);
    let undone = ws.undo().unwrap();
    assert_eq!(undone.label, "Version");
    assert!(!undone.history.can_undo && undone.history.can_redo);
    assert!(undone.history.dirty.is_empty());
    assert_eq!(ws.serialize(BOARD).unwrap(), original);
    assert_eq!(ws.undo().unwrap_err().kind, ErrorKind::History);
    for _ in 0..3 {
        ws.redo().unwrap();
    }
    assert_eq!(ws.serialize(BOARD).unwrap(), after_three);
    assert_eq!(ws.redo().unwrap_err().kind, ErrorKind::History);
    ws.mark_saved(BOARD).unwrap();
    assert!(ws.history().dirty.is_empty());
}

#[test]
fn command_descriptions_are_serde_json() {
    let spec = CommandSpec::SetNumber {
        document: "a".into(),
        path: vec![3, 1],
        value: 1.5,
        decimals: Some(4),
        label: None,
    };
    let text = serde_json::to_string(&spec).unwrap();
    assert_eq!(
        text,
        r#"{"op":"set_number","document":"a","path":[3,1],"value":1.5,"decimals":4}"#
    );
    assert_eq!(serde_json::from_str::<CommandSpec>(&text).unwrap(), spec);
}

#[test]
fn points_of_a_zone_fill() {
    let (ws, _) = board_workspace();
    let zone = ws.child_indices(BOARD, &[], "zone").unwrap()[0];
    let fill = ws.child_indices(BOARD, &[zone], "filled_polygon").unwrap()[0];
    let pts = ws.child_indices(BOARD, &[zone, fill], "pts").unwrap()[0];
    let points = ws.read_points(BOARD, &[zone, fill, pts]).unwrap();
    let text = ws.node_text(BOARD, &[zone, fill, pts]).unwrap();
    let mut expected = Vec::new();
    for part in text.split("(xy ").skip(1) {
        let mut it = part.split([' ', ')']).filter(|s| !s.is_empty());
        expected.push(it.next().unwrap().parse::<f64>().unwrap());
        expected.push(it.next().unwrap().parse::<f64>().unwrap());
    }
    assert!(!expected.is_empty());
    assert_eq!(points.coords, expected);
    assert_eq!(points.arcs, 0);
    let e = ws.read_points(BOARD, &[zone]).unwrap_err();
    assert_eq!(e.kind, ErrorKind::Parse);
    let a = ws
        .read_points(BOARD, &atom_path(&ws, BOARD, "version", 1))
        .unwrap_err();
    assert_eq!(a.kind, ErrorKind::BadPath);
    // All child lists when the head is empty.
    assert_eq!(ws.child_indices(BOARD, &[zone, fill], "").unwrap().len(), 2);
}

#[test]
fn a_panic_becomes_an_error_and_poisons_the_workspace() {
    install_panic_hook();
    let (mut ws, _) = board_workspace();
    let e = ws.probe_panic("probe 42").unwrap_err();
    assert_eq!(e.kind, ErrorKind::Panic);
    assert!(e.message.contains("probe 42"), "{}", e.message);
    // The hook's text names where it panicked.
    assert!(e.message.contains("workspace.rs"), "{}", e.message);
    assert!(ws.is_poisoned());
    let after = ws.guard(|w| w.serialize(BOARD)).unwrap_err();
    assert_eq!(after.kind, ErrorKind::Poisoned);
    assert!(after.message.contains("probe 42"));
    // A new workspace is unaffected.
    let (fresh, bytes) = board_workspace();
    assert_eq!(fresh.serialize(BOARD).unwrap(), bytes);
}

/// `module_info().crates` follows the enabled features (WAVE2.md 2.1): the core and this crate always, one
/// model crate per feature. The site's test holds it equal to BUILD.json.
#[test]
fn module_info_names_the_crates_of_the_enabled_features() {
    let mut want = vec!["metaclaw-kicad", env!("CARGO_PKG_NAME")];
    if cfg!(feature = "project") {
        want.push("metaclaw-kicad-project");
    }
    if cfg!(feature = "pcb") {
        want.push("metaclaw-kicad-pcb");
    }
    if cfg!(feature = "sch") {
        want.push("metaclaw-kicad-sch");
    }
    if cfg!(feature = "altium") {
        want.push("metaclaw-kicad-altium");
    }
    if cfg!(feature = "parts3d") {
        want.push("metaclaw-kicad-parts3d");
    }
    want.sort_unstable();
    assert_eq!(module_info().crates, want);
    // Every crate it can name is a path dependency of this crate.
    let manifest =
        std::fs::read_to_string(concat!(env!("CARGO_MANIFEST_DIR"), "/Cargo.toml")).unwrap();
    for c in &want {
        assert!(
            *c == env!("CARGO_PKG_NAME")
                || manifest.contains(&format!("{c}.workspace = true"))
                || manifest.contains(&format!("{c} = {{ workspace = true"))
                || manifest.contains(&format!("{c} = {{ path = ")),
            "{c} is not a dependency in Cargo.toml"
        );
    }
    assert_eq!(module_info().api_version, metaclaw_kicad_web::API_VERSION);
}

#[test]
fn every_reference_file_round_trips() {
    let files = common::reference_files();
    if files.is_empty() {
        skip(
            "every_reference_file_round_trips",
            "the reference project is absent",
        );
        return;
    }
    let mut ws = Workspace::new();
    let mut total = 0usize;
    for f in &files {
        let bytes = read(f);
        let key = f.to_string_lossy().into_owned();
        ws.add_document(&key, &bytes).unwrap();
        assert_eq!(ws.serialize(&key).unwrap(), bytes, "{key}");
        assert_eq!(ws.info(&key).unwrap().bytes, bytes.len());
        let r = roundtrip(&key, &bytes, true).unwrap();
        assert!(
            r.identical,
            "{key}: printed from nodes differs at {:?}",
            r.first_difference
        );
        total += bytes.len();
    }
    println!(
        "{} reference project files, {total} bytes: serialize and print-from-nodes identical",
        files.len()
    );
}

#[test]
fn a_filled_board_parses_and_reads_its_points() {
    let Some(bytes) = read_or_skip(
        "a_filled_board_parses_and_reads_its_points",
        &common::filled_board(),
    ) else {
        return;
    };
    let mut times = Vec::new();
    for _ in 0..3 {
        let mut ws = Workspace::new();
        let t = Instant::now();
        ws.add_document("board", &bytes).unwrap();
        times.push(t.elapsed().as_secs_f64() * 1e3);
    }
    let mut ws = Workspace::new();
    ws.add_document("board", &bytes).unwrap();
    let t = Instant::now();
    let (mut lists, mut points) = (0usize, 0usize);
    for z in ws.child_indices("board", &[], "zone").unwrap() {
        for f in ws.child_indices("board", &[z], "filled_polygon").unwrap() {
            for p in ws.child_indices("board", &[z, f], "pts").unwrap() {
                points += ws.read_points("board", &[z, f, p]).unwrap().count();
                lists += 1;
            }
        }
    }
    println!(
        "filled board {} bytes: parse {:.1?} ms; {lists} zone-fill pts lists, {points} points in {:.1} ms",
        bytes.len(),
        times,
        t.elapsed().as_secs_f64() * 1e3
    );
    assert!(points > 0);
    if let Some(reference) = read_or_skip(
        "a_filled_board_parses_and_reads_its_points (reference board)",
        &common::reference_board(),
    ) {
        let t = Instant::now();
        ws.add_document("reference", &reference).unwrap();
        println!(
            "reference board {} bytes: parse {:.1} ms",
            reference.len(),
            t.elapsed().as_secs_f64() * 1e3
        );
    }
}
