//! Group 6 (feature `altium`, step W5): the file set's Altium export, natively (the code the browser's
//! `KicadFiles.export_altium` and the CLI twin `export-altium` run).
//!
//! - The files equal, byte for byte, what the Altium crate's native exporter writes for the same project and seed
//!   (`metaclaw-kicad-altium/examples/kicad_project_to_altium.rs` without flags: it reads only the project folder
//!   and `lib/`, the file set holds the whole workspace), on the crate's fixture and on the reference project.
//! - A project without a board or without a schematic gives the crate's notes.
//! - A failed export changes nothing: the session's revision, history and bytes stay, the file set is not
//!   poisoned, and the next export works.
//!
//! Real-file tests read the reference project (`tests/common/mod.rs`, `METACLAW_REFERENCE_PROJECT`) and skip with a printed reason when it is absent.
#![cfg(feature = "altium")]

mod common;

use std::path::Path;

use common::skip;
use metaclaw_kicad::parse_bytes;
use metaclaw_kicad_altium::adapter::{ExportOutput, ProjectDocuments, export_prepared, prepare};
use metaclaw_kicad_project::{Limits, ZipTime, fs as wfs};
use metaclaw_kicad_web::ErrorKind;
use metaclaw_kicad_web::altium::{AltiumOptionsWire, export_options, zip_export};
use metaclaw_kicad_web::project::{FileSet, file_set_limits};

const TIME: ZipTime = ZipTime {
    year: 2026,
    month: 11,
    day: 15,
    hour: 18,
    minute: 40,
    second: 2,
};

const SEED: u64 = 20_261_115;

fn fixture_dir() -> std::path::PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../metaclaw-kicad-altium/tests/fixtures/kicad/adapter_small")
}

/// The fixture as a file set under `small/` (the project folder), with `kicad.net` left out.
fn fixture_set(skip_ext: &[&str]) -> FileSet {
    let set = FileSet::new();
    let dir = fixture_dir();
    for e in std::fs::read_dir(&dir).unwrap() {
        let p = e.unwrap().path();
        let name = p.file_name().unwrap().to_string_lossy().into_owned();
        if name == "kicad.net" || skip_ext.iter().any(|x| name.ends_with(x)) {
            continue;
        }
        set.put(&format!("small/{name}"), std::fs::read(&p).unwrap())
            .unwrap();
    }
    set
}

/// What the Altium crate's native exporter does for `<root>/<folder>` and `<root>/<lib>` (its `main`, without
/// flags): read the two folders, parse every schematic and the board, `prepare`, `export_prepared`.
fn native_exporter(root: &Path, folder: &str, lib: Option<&str>, seed: u64) -> ExportOutput {
    let mut folders = vec![folder];
    folders.extend(lib);
    let ws = wfs::read_workspace(root, &folders, &["__pycache__"], &Limits::default()).unwrap();
    let info = ws
        .projects()
        .into_iter()
        .find(|p| p.folder == folder)
        .unwrap();
    let strip = |p: &str| {
        p.strip_prefix(&format!("{folder}/"))
            .unwrap_or(p)
            .to_string()
    };
    let sheet_docs: Vec<(String, metaclaw_kicad::Document)> = info
        .schematics()
        .into_iter()
        .map(|p| (strip(p), parse_bytes(ws.get(p).unwrap()).unwrap()))
        .collect();
    let board = info
        .board
        .as_ref()
        .map(|b| parse_bytes(ws.get(b).unwrap()).unwrap());
    let pro = info
        .project_file
        .as_ref()
        .map(|p| String::from_utf8(ws.get(p).unwrap().to_vec()).unwrap());
    let sheets: Vec<(&str, &metaclaw_kicad::Document)> =
        sheet_docs.iter().map(|(p, d)| (p.as_str(), d)).collect();
    let root_sch = info.root_schematic.as_deref().map(strip);
    let docs = ProjectDocuments {
        name: &info.name,
        project_file: pro.as_deref(),
        root_schematic: root_sch.as_deref(),
        sheets: &sheets,
        board: board.as_ref(),
    };
    let prepared = prepare(&docs).unwrap();
    export_prepared(&info.name, &prepared, &export_options(seed)).unwrap()
}

fn assert_same_files(ours: &ExportOutput, theirs: &ExportOutput, what: &str) {
    let a: Vec<&str> = ours.files.iter().map(|(p, _)| p.as_str()).collect();
    let b: Vec<&str> = theirs.files.iter().map(|(p, _)| p.as_str()).collect();
    assert_eq!(a, b, "{what}: file list");
    for ((p, x), (_, y)) in ours.files.iter().zip(&theirs.files) {
        assert!(
            x == y,
            "{what}: {p} differs ({} bytes against {})",
            x.len(),
            y.len()
        );
    }
    assert_eq!(ours.notes, theirs.notes, "{what}: notes");
    assert_eq!(ours.counts, theirs.counts, "{what}: counts");
}

fn options(project: &str, seed: u64) -> AltiumOptionsWire {
    serde_json::from_value(serde_json::json!({
        "project": project,
        "time": { "year": TIME.year, "month": TIME.month, "day": TIME.day, "hour": TIME.hour, "minute": TIME.minute, "second": TIME.second },
        "idSeed": seed,
    }))
    .unwrap()
}

#[test]
fn fixture_equals_the_native_exporter_and_zips_every_file() {
    let set = fixture_set(&[]);
    let ours = set.altium_files("adapter_small", 7).unwrap();
    let tmp = tempdir("fixture");
    let root = tmp.join("ws");
    std::fs::create_dir_all(root.join("small")).unwrap();
    for e in std::fs::read_dir(fixture_dir()).unwrap() {
        let p = e.unwrap().path();
        std::fs::copy(&p, root.join("small").join(p.file_name().unwrap())).unwrap();
    }
    let theirs = native_exporter(&root, "small", None, 7);
    std::fs::remove_dir_all(&tmp).unwrap();
    assert_same_files(&ours, &theirs, "adapter_small");
    assert!(ours.files.iter().any(|(p, _)| p.ends_with(".PcbDoc")));
    assert!(ours.files.iter().any(|(p, _)| p.ends_with(".SchDoc")));

    // The archive holds exactly these files, at the given time; the same seed gives the same bytes, another
    // seed other identifiers.
    let made = set.export_altium(&options("adapter_small", 7)).unwrap();
    let back = metaclaw_kicad_project::Workspace::from_zip(&made.zip, &file_set_limits()).unwrap();
    let inside: Vec<(String, Vec<u8>)> = back.to_entries();
    let mut want: Vec<(String, Vec<u8>)> = ours.files.clone();
    want.sort();
    assert_eq!(inside, want);
    assert_eq!(made.summary.files.len(), ours.files.len());
    assert_eq!(made.summary.counts.sheets, ours.counts.sheets);
    let again = set.export_altium(&options("adapter_small", 7)).unwrap();
    assert_eq!(again.zip, made.zip, "deterministic");
    let other = set.export_altium(&options("adapter_small", 8)).unwrap();
    assert_ne!(other.zip, made.zip, "the seed reaches the identifiers");
    // The summary is the page's JSON shape.
    let v = serde_json::to_value(&made.summary).unwrap();
    assert!(v["counts"]["schematicComponents"].is_number(), "{v}");
    assert!(v["files"][0]["path"].is_string() && v["files"][0]["bytes"].is_number());
}

#[test]
fn the_reference_project_equals_the_native_exporter() {
    let dir = common::reference_dir();
    if common::reference_projects().is_empty() {
        skip(
            "the_reference_project_equals_the_native_exporter",
            &format!("{} is absent", dir.display()),
        );
        return;
    }
    // The CLI twin's file set: the whole workspace folder (the browser stores the lean set).
    let set = FileSet::new();
    for (p, b) in wfs::read_folder(&dir, &["__pycache__", ".git"], &file_set_limits()).unwrap() {
        set.put(&p, b).unwrap();
    }
    for name in common::reference_projects() {
        let (name, folder) = (name.as_str(), name.as_str());
        let started = std::time::Instant::now();
        let ours = set.altium_files(name, SEED).unwrap();
        let ours_s = started.elapsed().as_secs_f64();
        let theirs = native_exporter(&dir, folder, Some("lib"), SEED);
        assert_same_files(&ours, &theirs, name);
        let bytes: usize = ours.files.iter().map(|(_, b)| b.len()).sum();
        println!(
            "{name}: {} files {bytes} bytes, {} notes, counts {:?}; export {ours_s:.2} s",
            ours.files.len(),
            ours.notes.len(),
            ours.counts
        );
        assert_eq!(ours.counts.unlinked, 0, "{name}");
        let made = zip_export(&ours, TIME).unwrap();
        assert!(made.zip.len() < bytes, "{name}: the archive deflates");
    }
}

#[test]
fn a_project_without_a_board_or_a_schematic_gives_the_crates_notes() {
    let no_board = fixture_set(&[".kicad_pcb"]);
    let out = no_board.altium_files("adapter_small", 1).unwrap();
    assert!(
        out.notes.iter().any(|n| n.code == "project.no_board"),
        "{:?}",
        out.notes
    );
    assert!(!out.files.iter().any(|(p, _)| p.ends_with(".PcbDoc")));
    assert!(out.files.iter().any(|(p, _)| p.ends_with(".SchDoc")));

    let no_sch = fixture_set(&[".kicad_sch"]);
    let out = no_sch.altium_files("adapter_small", 1).unwrap();
    assert!(
        out.notes.iter().any(|n| n.code == "project.no_schematic"),
        "{:?}",
        out.notes
    );
    assert!(out.files.iter().any(|(p, _)| p.ends_with(".PcbDoc")));
    assert!(!out.files.iter().any(|(p, _)| p.ends_with(".SchDoc")));
    let made = no_sch.export_altium(&options("adapter_small", 1)).unwrap();
    assert!(
        made.summary
            .notes
            .iter()
            .any(|n| n.code == "project.no_schematic")
    );
}

#[test]
fn a_failed_export_changes_nothing() {
    let set = fixture_set(&[]);
    let session = set.open_project("adapter_small", false).unwrap();
    let board = "small/adapter_small.kicad_pcb";
    let original = set.current_bytes(board).unwrap();
    let doc = parse_bytes(&original).unwrap();
    let k = doc
        .iter_children(doc.root())
        .position(|c| doc.is_list(c) && doc.has_head(c, "version"))
        .unwrap();
    let step = serde_json::json!({ "execute": { "op": "set_number", "document": board, "path": [k, 1], "value": 20250114, "decimals": 0 } });
    let r = session.step_json(&step.to_string()).unwrap();
    assert_eq!(r.revision, 1);
    let edited = set.current_bytes(board).unwrap();
    let history = serde_json::to_value(session.history().unwrap()).unwrap();

    // The export reads the session's current bytes.
    assert!(set.export_altium(&options("adapter_small", 3)).is_ok());

    // An unknown project, then a project file that is not JSON: refusals, nothing changed.
    let e = set.export_altium(&options("nothing", 3)).unwrap_err();
    assert_eq!(e.kind, ErrorKind::Project);
    let pro = "small/adapter_small.kicad_pro";
    let good_pro = set.current_bytes(pro).unwrap();
    set.put(pro, b"not json".to_vec()).unwrap();
    let e = set.export_altium(&options("adapter_small", 3)).unwrap_err();
    assert_eq!(e.kind, ErrorKind::Export, "{e}");
    assert!(e.message.starts_with("project file"), "{}", e.message);
    assert_eq!(session.revision(), 1);
    assert_eq!(
        serde_json::to_value(session.history().unwrap()).unwrap(),
        history
    );
    assert_eq!(set.current_bytes(board).unwrap(), edited);
    assert!(!set.is_poisoned());

    // The session goes on, and the next export works.
    let u = session.undo().unwrap();
    assert_eq!(u.revision, 2);
    assert_eq!(set.current_bytes(board).unwrap(), original);
    set.put(pro, good_pro).unwrap();
    assert!(set.export_altium(&options("adapter_small", 3)).is_ok());
}

#[test]
fn the_options_are_checked() {
    for bad in [
        serde_json::json!({ "project": "p", "time": {}, "idSeed": 1 }),
        serde_json::json!({ "project": "p", "time": { "year": 2026, "month": 1, "day": 1, "hour": 0, "minute": 0, "second": 0 }, "idSeed": -1 }),
        serde_json::json!({ "project": "p", "time": { "year": 2026, "month": 1, "day": 1, "hour": 0, "minute": 0, "second": 0 }, "idSeed": 1.5 }),
        serde_json::json!({ "project": "p", "time": { "year": 2026, "month": 1, "day": 1, "hour": 0, "minute": 0, "second": 0 }, "idSeed": 1, "extra": true }),
    ] {
        assert!(
            serde_json::from_value::<AltiumOptionsWire>(bad.clone()).is_err(),
            "{bad}"
        );
    }
    // A calendar the zip writer refuses is an export refusal, not a panic.
    let set = fixture_set(&[]);
    let mut o = options("adapter_small", 1);
    o.time.month = 13;
    let e = set.export_altium(&o).unwrap_err();
    assert_eq!(e.kind, ErrorKind::Export, "{e}");
    assert!(!set.is_poisoned());
}

fn tempdir(label: &str) -> std::path::PathBuf {
    let p = std::env::temp_dir().join(format!(
        "metaclaw-kicad-web-altium-{label}-{}",
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&p);
    std::fs::create_dir_all(&p).unwrap();
    p
}
