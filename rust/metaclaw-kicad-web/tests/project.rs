//! Group 2 (feature `project`): the file set and the project session, natively (the same code the browser's
//! `KicadFiles` / `KicadProject` run). Real-file tests read the reference project (`tests/common/mod.rs`, `METACLAW_REFERENCE_PROJECT`) and skip
//! with a printed reason when it is absent.
#![cfg(feature = "project")]

mod common;

use std::collections::BTreeMap;
use std::time::Instant;

use common::{fixture, read, skip};
use metaclaw_kicad::parse_bytes;
use metaclaw_kicad_project::{Limits, WorkspaceInfo, ZipTime, fs as wfs};
use metaclaw_kicad_web::project::{FileSet, ProjectSession, UNDO_LIMIT, file_set_limits};
use metaclaw_kicad_web::{CommandSpec, ErrorKind, compiled_crates, module_info};

const TIME: ZipTime = ZipTime {
    year: 2026,
    month: 11,
    day: 15,
    hour: 9,
    minute: 30,
    second: 0,
};

/// The reference folder's files (as the browser stores them: every file, `gen/` scripts included), or `None`.
fn reference_entries(test: &str) -> Option<Vec<(String, Vec<u8>)>> {
    let dir = common::reference_dir();
    if common::reference_projects().is_empty() {
        skip(test, &format!("{} is absent", dir.display()));
        return None;
    }
    Some(wfs::read_folder(&dir, &["__pycache__", ".git"], &file_set_limits()).unwrap())
}

fn set_of(entries: &[(String, Vec<u8>)]) -> FileSet {
    let set = FileSet::new();
    for (p, b) in entries {
        set.put(p, b.clone()).unwrap();
    }
    set
}

#[test]
fn module_reports_the_project_crate() {
    let crates = compiled_crates();
    assert!(crates.contains(&"metaclaw-kicad-project"), "{crates:?}");
    assert_eq!(
        crates.len(),
        3 + usize::from(cfg!(feature = "pcb"))
            + usize::from(cfg!(feature = "sch"))
            + usize::from(cfg!(feature = "altium"))
            + usize::from(cfg!(feature = "parts3d")),
        "{crates:?}"
    );
    assert_eq!(
        crates.contains(&"metaclaw-kicad-altium"),
        cfg!(feature = "altium")
    );
    assert_eq!(module_info().api_version, 6);
}

#[test]
fn reference_manifest_projects_and_lean_sets() {
    let Some(entries) = reference_entries("reference_manifest_projects_and_lean_sets") else {
        return;
    };
    let started = Instant::now();
    let set = set_of(&entries);
    let projects = set.projects().unwrap();
    let discovery_ms = started.elapsed().as_secs_f64() * 1e3;
    let names: Vec<&str> = projects.iter().map(|p| p.name.as_str()).collect();
    assert_eq!(names, common::reference_projects());
    for p in &projects {
        assert!(p.missing.is_empty(), "{}: {:?}", p.name, p.missing);
        assert!(p.formats.board.is_some() && p.formats.schematic.is_some());
        for f in &p.files {
            assert!(
                !f.path.contains("/build/")
                    && !f.path.ends_with(".pdf")
                    && !f.path.ends_with(".kicad_prl"),
                "{} is not lean",
                f.path
            );
        }
    }
    // The root and every sub-sheet file of the folder, each once.
    for p in &projects {
        assert_eq!(
            p.sheets.len(),
            common::sub_sheet_files(&p.name).len() + 1,
            "{}: root + sheet files",
            p.name
        );
        assert!(p.sheets.iter().all(|s| s.instances >= 1));
    }
    let mut union: BTreeMap<&str, u64> = BTreeMap::new();
    for p in &projects {
        for f in &p.files {
            union.insert(&f.path, f.bytes);
        }
    }
    let union_bytes: u64 = union.values().sum();
    for p in &projects {
        println!(
            "lean set {}: {} files {} bytes",
            p.name,
            p.files.len(),
            p.files.iter().map(|f| f.bytes).sum::<u64>()
        );
    }
    println!(
        "reference lean sets: {} files {} bytes in all; discovery {discovery_ms:.0} ms",
        union.len(),
        union_bytes
    );

    // Manifest /2 from the lean sets, read back as the browser reads it.
    let info = WorkspaceInfo {
        id: "reference".into(),
        title: "Reference project".into(),
        description: "Every project of the reference folder".into(),
    };
    let rows: Vec<(String, String, String)> = common::reference_projects()
        .iter()
        .enumerate()
        .map(|(i, n)| (format!("p{i}"), format!("Project {n}"), n.clone()))
        .collect();
    let text = set.manifest_json(&info, &rows).unwrap();
    assert!(text.contains("\"schema\": \"metahz.kicad-example/2\""));
    let plan = FileSet::new().manifest_plan(text.as_bytes()).unwrap();
    assert_eq!(plan.schema, 2);
    assert_eq!(plan.projects.len(), rows.len());
    for (p, r) in plan.projects.iter().zip(&rows) {
        assert_eq!(p.name, r.2);
    }
    assert!(
        plan.projects
            .iter()
            .all(|p| p.files.iter().all(|f| f.bytes.is_some()))
    );

    // A file set holding exactly the plan's files has both projects complete.
    let by_path: BTreeMap<&str, &[u8]> = entries
        .iter()
        .map(|(p, b)| (p.as_str(), b.as_slice()))
        .collect();
    let fetched = FileSet::new();
    let mut fetched_paths: Vec<&str> = plan
        .projects
        .iter()
        .flat_map(|p| p.files.iter().map(|f| f.path.as_str()))
        .collect();
    fetched_paths.sort_unstable();
    fetched_paths.dedup();
    for p in &fetched_paths {
        let bytes = by_path[p];
        let declared = plan
            .projects
            .iter()
            .flat_map(|q| &q.files)
            .find(|f| f.path == *p)
            .and_then(|f| f.bytes);
        assert_eq!(declared, Some(bytes.len() as u64), "{p}");
        fetched.put(p, bytes.to_vec()).unwrap();
    }
    assert_eq!(fetched_paths.len(), union.len());
    let again = fetched.projects().unwrap();
    assert_eq!(again.len(), projects.len());
    for (a, b) in again.iter().zip(&projects) {
        assert!(a.missing.is_empty(), "{}: {:?}", a.name, a.missing);
        assert_eq!(a.files, b.files, "{}: the lean set reads the same", a.name);
    }
}

#[test]
fn the_reference_project_opens_its_documents_and_zips_round_trip() {
    let Some(entries) =
        reference_entries("the_reference_project_opens_its_documents_and_zips_round_trip")
    else {
        return;
    };
    let set = set_of(&entries);
    let name = common::reference_project();
    let started = Instant::now();
    let session = set.open_project(&name, false).unwrap();
    let open_ms = started.elapsed().as_secs_f64() * 1e3;
    let info = session.info().unwrap();
    // The root schematic, every sub-sheet file, the board (and the project's library tables, when the session
    // opens them): at least the schematic files and the board, each once.
    let sheets = common::sub_sheet_files(&name);
    assert!(
        info.documents.len() > sheets.len() + 1,
        "{:?}",
        info.documents
    );
    for sheet in &sheets {
        assert!(info.documents.iter().any(|d| d == sheet), "{sheet}");
    }
    let board = common::board_rel(&name);
    assert_eq!(info.board_file.as_deref(), Some(board.as_str()));
    assert_eq!(info.revision, 0);
    let rules = info.rules.expect("the reference project has a .kicad_pro");
    assert!(!rules.net_classes.is_empty());
    assert!(!info.history.can_undo && !info.history.group_open);
    println!(
        "{name} session: {} documents in {open_ms:.0} ms",
        info.documents.len()
    );
    assert_eq!(
        set.open_project(&common::reference_project(), false)
            .err()
            .map(|e| e.kind),
        Some(ErrorKind::Project),
        "a second session of one project is refused"
    );

    let by_path: BTreeMap<&str, &[u8]> = entries
        .iter()
        .map(|(p, b)| (p.as_str(), b.as_slice()))
        .collect();
    for name in common::reference_projects().iter().map(String::as_str) {
        let lean = set.lean_files(name).unwrap();
        let started = Instant::now();
        let zip = set.export_zip(name, true, TIME).unwrap();
        let zip_ms = started.elapsed().as_secs_f64() * 1e3;
        assert_eq!(
            zip,
            set.export_zip(name, true, TIME).unwrap(),
            "deterministic"
        );
        let back = FileSet::new();
        let rows = back.import_zip(&zip).unwrap();
        assert_eq!(rows.len(), lean.len());
        for (row, bytes) in &rows {
            assert_eq!(bytes.as_slice(), by_path[row.path.as_str()], "{}", row.path);
            assert_eq!(back.current_bytes(&row.path).unwrap(), bytes.as_slice());
        }
        let p = back.projects().unwrap();
        assert_eq!(p.len(), 1);
        assert!(p[0].missing.is_empty());
        println!(
            "{name}: lean zip {} bytes ({} files) in {zip_ms:.0} ms, read back identical",
            zip.len(),
            rows.len()
        );
        // Every file of the project (reports and build/ included).
        let all = set.export_zip(name, false, TIME).unwrap();
        assert!(
            back.import_zip(&all).is_err(),
            "the same paths are refused on a second import"
        );
    }
    drop(session);
    assert!(
        set.open_project(&common::reference_project(), false)
            .is_ok(),
        "closed sessions free the project"
    );
}

// ---------------------------------------------------------------------------------------- the session

const BOARD: &str = "small/small.kicad_pcb";

/// A file set with one project (the pcbnew-written fixture board) and its session.
fn small_project() -> (FileSet, ProjectSession, Vec<u8>) {
    let bytes = read(&fixture("kicad_saved_small.kicad_pcb"));
    let set = FileSet::new();
    set.put(BOARD, bytes.clone()).unwrap();
    set.put("small/fp-lib-table", read(&fixture("fp-lib-table")))
        .unwrap();
    let session = set.open_project("small", false).unwrap();
    (set, session, bytes)
}

/// Path of the atom `index` of the first top-level list with `head`.
fn atom(bytes: &[u8], head: &str, index: u32) -> Vec<u32> {
    let doc = parse_bytes(bytes).unwrap();
    let root = doc.root();
    let k = doc
        .iter_children(root)
        .position(|c| doc.is_list(c) && doc.has_head(c, head))
        .unwrap();
    vec![k as u32, index]
}

fn set_number(path: &[u32], value: f64) -> CommandSpec {
    CommandSpec::SetNumber {
        document: BOARD.into(),
        path: path.to_vec(),
        value,
        decimals: Some(0),
        label: Some(format!("Set {value}")),
    }
}

fn step_json(
    session: &ProjectSession,
    v: serde_json::Value,
) -> Result<metaclaw_kicad_web::project::StepReply, metaclaw_kicad_web::ApiError> {
    session.step_json(&v.to_string())
}

#[test]
fn steps_groups_history_documents_and_revision() {
    let (set, s, original) = small_project();
    assert_eq!(s.info().unwrap().documents, [BOARD, "small/fp-lib-table"]);
    let version = atom(&original, "version", 1);
    let r = step_json(
        &s,
        serde_json::json!({ "execute": { "op": "set_number", "document": BOARD, "path": version, "value": 1, "decimals": 0 } }),
    )
    .unwrap();
    assert_eq!(r.revision, 1);
    assert_eq!(r.documents, [BOARD]);
    assert_eq!(r.history.undo_documents, [BOARD]);
    assert!(r.history.redo_documents.is_empty());
    assert_eq!(r.history.dirty, [BOARD]);
    assert!(r.history.can_undo);
    let edited = set.current_bytes(BOARD).unwrap();
    assert_ne!(edited, original);

    // Undo and redo: bytes, documents and revision.
    let u = s.undo().unwrap();
    assert_eq!(u.revision, 2);
    assert_eq!(u.history.redo_documents, [BOARD]);
    assert!(u.history.undo_documents.is_empty());
    assert!(u.history.dirty.is_empty(), "undone to the parsed text");
    assert_eq!(set.current_bytes(BOARD).unwrap(), original);
    let r = s.redo().unwrap();
    assert_eq!(r.revision, 3);
    assert_eq!(set.current_bytes(BOARD).unwrap(), edited);

    // A list is one step; a group of two steps is one undo step.
    let r = s
        .execute(
            vec![set_number(&version, 2.0), set_number(&version, 3.0)],
            Some(3),
        )
        .unwrap();
    assert_eq!(r.revision, 4);
    assert_eq!(r.history.undo_len, 2);
    let h = s.begin_group("Two steps").unwrap();
    assert!(h.group_open && !h.can_undo);
    assert_eq!(
        s.begin_group("again").err().map(|e| e.kind),
        Some(ErrorKind::History)
    );
    let r = s.execute(vec![set_number(&version, 4.0)], None).unwrap();
    assert!(r.history.group_open);
    s.execute(vec![set_number(&version, 5.0)], None).unwrap();
    let before_end = set.current_bytes(BOARD).unwrap();
    let r = s.end_group().unwrap();
    assert_eq!(r.label, "Two steps");
    assert_eq!(r.documents, [BOARD]);
    assert!(!r.history.group_open);
    assert_eq!(r.history.undo_len, 3);
    s.undo().unwrap();
    assert_eq!(
        set.current_bytes(BOARD).unwrap(),
        set_after(&s, &version, 3.0, &set)
    );
    s.redo().unwrap();
    assert_eq!(set.current_bytes(BOARD).unwrap(), before_end);

    // Cancel restores the bytes and leaves no redo entry.
    let at = set.current_bytes(BOARD).unwrap();
    s.begin_group("Cancelled").unwrap();
    s.execute(vec![set_number(&version, 9.0)], None).unwrap();
    let r = s.cancel_group().unwrap();
    assert_eq!(r.documents, [BOARD]);
    assert!(!r.history.group_open && !r.history.can_redo);
    assert_eq!(set.current_bytes(BOARD).unwrap(), at);
    let r = s.end_group();
    assert_eq!(r.err().map(|e| e.kind), Some(ErrorKind::History));
    // An empty group adds no undo step.
    let len = s.history().unwrap().undo_len;
    s.begin_group("Empty").unwrap();
    let r = s.end_group().unwrap();
    assert!(r.documents.is_empty());
    assert_eq!(r.history.undo_len, len);
}

/// The board's bytes with the version atom set to `value` (through a fresh session of a copy).
fn set_after(_s: &ProjectSession, path: &[u32], value: f64, set: &FileSet) -> Vec<u8> {
    let copy = FileSet::new();
    copy.put(BOARD, set.current_bytes(BOARD).unwrap()).unwrap();
    let c = copy.open_project("small", false).unwrap();
    c.execute(vec![set_number(path, value)], None).unwrap();
    copy.current_bytes(BOARD).unwrap()
}

#[test]
fn refusals_leave_bytes_history_and_revision_unchanged() {
    let (set, s, original) = small_project();
    let version = atom(&original, "version", 1);
    s.execute(vec![set_number(&version, 1.0)], None).unwrap();
    let bytes = set.current_bytes(BOARD).unwrap();
    let history = s.history().unwrap();
    let revision = s.revision();
    let refusals: Vec<(serde_json::Value, ErrorKind)> = vec![
        (
            serde_json::json!({ "execute": { "op": "set_atom", "document": BOARD, "path": [version[0]], "raw": "x" } }),
            ErrorKind::BadPath,
        ),
        (
            serde_json::json!({ "execute": { "op": "set_atom", "document": BOARD, "path": [9999, 1], "raw": "x" } }),
            ErrorKind::BadPath,
        ),
        (
            serde_json::json!({ "execute": { "op": "set_atom", "document": "nope.kicad_pcb", "path": version, "raw": "x" } }),
            ErrorKind::UnknownDocument,
        ),
        (
            serde_json::json!({ "execute": { "op": "set_atom", "document": BOARD, "path": version, "raw": "two atoms" } }),
            ErrorKind::Edit,
        ),
        (
            serde_json::json!({ "execute": { "op": "set_number", "document": BOARD, "path": version, "value": 1, "extra": 1 } }),
            ErrorKind::BadCommand,
        ),
        (
            serde_json::json!({ "execute": { "op": "explode" } }),
            ErrorKind::BadCommand,
        ),
        (serde_json::json!({ "execute": [] }), ErrorKind::BadCommand),
        // W2: board commands run with the `pcb` feature; an id the board lacks is refused, and without the
        // feature every board command is `unavailable`.
        (
            serde_json::json!({ "execute": { "op": "pcb_move", "items": [2147483647], "dx": 1, "dy": 0 } }),
            if cfg!(feature = "pcb") {
                ErrorKind::UnknownItem
            } else {
                ErrorKind::Unavailable
            },
        ),
        (
            serde_json::json!({ "execute": { "op": "sch_delete", "sheet": "/", "items": [] } }),
            // Step W4: with the schematic crate the command runs and this project has no schematic.
            if cfg!(feature = "sch") {
                ErrorKind::Schematic
            } else {
                ErrorKind::Unavailable
            },
        ),
        (
            serde_json::json!({ "execute": { "op": "set_number", "document": BOARD, "path": version, "value": 7 }, "expectRevision": 0 }),
            ErrorKind::StaleRevision,
        ),
        (serde_json::json!({ "undo": false }), ErrorKind::BadCommand),
        (serde_json::json!({ "redo": true }), ErrorKind::History),
        (serde_json::json!({ "jump": true }), ErrorKind::BadCommand),
        // A field the request does not have is refused, never dropped: an undo is not guarded by a revision
        // (it used to run whatever the revision was), a misspelt guard does not run the step unguarded, and a
        // request is one thing only.
        (
            serde_json::json!({ "undo": true, "expectRevision": 0 }),
            ErrorKind::BadCommand,
        ),
        (
            serde_json::json!({ "execute": { "op": "set_number", "document": BOARD, "path": version, "value": 7 }, "expectRevison": 0 }),
            ErrorKind::BadCommand,
        ),
        (
            serde_json::json!({ "undo": true, "redo": true }),
            ErrorKind::BadCommand,
        ),
        (
            serde_json::json!({ "execute": { "op": "set_number", "document": BOARD, "path": version, "value": 7 }, "undo": true }),
            ErrorKind::BadCommand,
        ),
        // The second command of a list fails: the first is rolled back.
        (
            serde_json::json!({ "execute": [
            { "op": "set_number", "document": BOARD, "path": version, "value": 8 },
            { "op": "set_atom", "document": BOARD, "path": version, "raw": "two atoms" } ] }),
            ErrorKind::Edit,
        ),
    ];
    for (request, kind) in refusals {
        let e = step_json(&s, request.clone()).expect_err(&request.to_string());
        assert_eq!(e.kind, kind, "{request}: {e}");
        assert_eq!(set.current_bytes(BOARD).unwrap(), bytes, "{request}");
        assert_eq!(s.history().unwrap(), history, "{request}");
        assert_eq!(s.revision(), revision, "{request}");
    }
    assert_eq!(s.rules().err().map(|e| e.kind), Some(ErrorKind::Project));
    // markSaved refusals: no answer yet, wrong revision, a path it did not name.
    assert_eq!(
        s.mark_saved(&[BOARD.into()], revision)
            .err()
            .map(|e| e.kind),
        Some(ErrorKind::StaleRevision)
    );
    s.changed_files().unwrap();
    assert_eq!(
        s.mark_saved(&[BOARD.into()], revision + 1)
            .err()
            .map(|e| e.kind),
        Some(ErrorKind::StaleRevision)
    );
    assert_eq!(
        s.mark_saved(&["small/fp-lib-table".into()], revision)
            .err()
            .map(|e| e.kind),
        Some(ErrorKind::UnknownDocument)
    );
    assert_eq!(s.history().unwrap(), history);
    assert_eq!(
        set.rows()
            .unwrap()
            .iter()
            .find(|r| r.path == BOARD)
            .unwrap()
            .bytes,
        original.len() as u64
    );
}

#[test]
fn changed_files_and_mark_saved() {
    let (set, s, original) = small_project();
    let version = atom(&original, "version", 1);
    assert!(s.changed_files().unwrap().is_empty());
    s.execute(vec![set_number(&version, 1.0)], None).unwrap();
    let changed = s.changed_files().unwrap();
    assert_eq!(changed.len(), 1);
    assert_eq!(changed[0].0, BOARD);
    let saved_bytes = changed[0].1.clone();
    let at = s.revision();
    // A step between the answer and markSaved: the path stays dirty, its stored copy is not rewritten.
    s.execute(vec![set_number(&version, 2.0)], None).unwrap();
    s.mark_saved(&[BOARD.into()], at).unwrap();
    assert_eq!(s.history().unwrap().dirty, [BOARD]);
    let again = s.changed_files().unwrap();
    assert_eq!(again.len(), 1);
    assert_ne!(again[0].1, saved_bytes);
    // Saved at the current revision: clean, and the file set holds the bytes.
    s.mark_saved(&[BOARD.into()], s.revision()).unwrap();
    assert!(s.history().unwrap().dirty.is_empty());
    assert!(s.changed_files().unwrap().is_empty());
    let stored = set.rows().unwrap();
    let row = stored.iter().find(|r| r.path == BOARD).unwrap();
    assert_eq!(row.bytes, again[0].1.len() as u64);
    // Undo after the save: the original bytes are the change.
    s.undo().unwrap();
    s.undo().unwrap();
    let back = s.changed_files().unwrap();
    assert_eq!(back[0].1, original);
}

#[test]
fn undo_depth_is_two_hundred() {
    let (set, s, original) = small_project();
    let version = atom(&original, "version", 1);
    let mut after_five = Vec::new();
    for k in 0..(UNDO_LIMIT + 5) {
        s.execute(vec![set_number(&version, k as f64)], None)
            .unwrap();
        if k == 4 {
            after_five = set.current_bytes(BOARD).unwrap();
        }
    }
    let h = s.history().unwrap();
    assert_eq!(h.undo_len, UNDO_LIMIT);
    for _ in 0..UNDO_LIMIT {
        s.undo().unwrap();
    }
    let h = s.history().unwrap();
    assert!(!h.can_undo);
    assert_eq!(h.undo_label, None);
    assert_eq!(s.undo().err().map(|e| e.kind), Some(ErrorKind::History));
    assert_eq!(set.current_bytes(BOARD).unwrap(), after_five);
    assert_eq!(h.redo_len, UNDO_LIMIT);
}

// ------------------------------------------------------------------------------------- the file set

#[test]
fn file_set_refusals_change_nothing() {
    let small = Limits {
        max_files: 3,
        max_file_bytes: 10,
        max_total_bytes: 25,
        max_archive_bytes: 1 << 20,
        max_path_bytes: 64,
    };
    let set = FileSet::with_limits(small.clone());
    set.put("a/x.kicad_sch", vec![b'('; 10]).unwrap();
    set.put("a\\y.kicad_sch", vec![b'('; 10]).unwrap();
    let rows = set.rows().unwrap();
    assert_eq!(rows.len(), 2);
    assert_eq!(rows[1].path, "a/y.kicad_sch");
    assert_eq!(rows[1].kind, "schematic");
    let cases = [
        ("big.kicad_pcb", 11, ErrorKind::Limit),
        ("c.kicad_pcb", 6, ErrorKind::Limit),
        ("../out.kicad_pcb", 1, ErrorKind::BadPath),
        ("A/X.kicad_sch", 1, ErrorKind::BadPath),
        ("a/x.kicad_sch/inner", 1, ErrorKind::BadPath),
        ("a/x.kicad_sch", 11, ErrorKind::Limit),
    ];
    for (path, n, kind) in cases {
        let e = set.put(path, vec![b'x'; n]).unwrap_err();
        assert_eq!(e.kind, kind, "{path}: {e}");
        assert_eq!(set.rows().unwrap(), rows, "{path}");
    }
    // Replacing a file within the limits is allowed.
    set.put("a/x.kicad_sch", vec![b'('; 4]).unwrap();
    assert_eq!(set.rows().unwrap()[0].bytes, 4);
    let rows = set.rows().unwrap();

    // Archives: damaged, not a zip, a collision with a stored path, over the file limit.
    let mut zip = metaclaw_kicad_project::write_zip(
        [
            ("b/1.txt", b"one".as_slice()),
            ("a/x.kicad_sch", b"(".as_slice()),
        ],
        &metaclaw_kicad_project::ZipOptions::new(TIME),
    )
    .unwrap();
    assert_eq!(
        set.import_zip(b"not a zip").unwrap_err().kind,
        ErrorKind::Archive
    );
    assert_eq!(set.import_zip(&zip).unwrap_err().kind, ErrorKind::BadPath);
    assert_eq!(
        set.rows().unwrap(),
        rows,
        "the colliding archive stored nothing"
    );
    let n = zip.len();
    zip[n / 2] ^= 0xff;
    assert!(set.import_zip(&zip).is_err());
    assert_eq!(set.rows().unwrap(), rows);
    let many = metaclaw_kicad_project::write_zip(
        [("m/1", b"1".as_slice()), ("m/2", b"2".as_slice())],
        &metaclaw_kicad_project::ZipOptions::new(TIME),
    )
    .unwrap();
    assert_eq!(set.import_zip(&many).unwrap_err().kind, ErrorKind::Limit);
    assert_eq!(
        set.rows().unwrap(),
        rows,
        "a partial import was rolled back"
    );

    // Manifests.
    for bad in [
        &b"{"[..],
        b"{}",
        br#"{"schema":"metahz.kicad-example/9"}"#,
        b"\xff",
    ] {
        assert_eq!(
            set.manifest_plan(bad).unwrap_err().kind,
            ErrorKind::Manifest
        );
    }
    assert_eq!(
        set.current_bytes("none").unwrap_err().kind,
        ErrorKind::UnknownDocument
    );
    assert_eq!(
        set.open_project("none", false).err().map(|e| e.kind),
        Some(ErrorKind::Project)
    );
    assert_eq!(
        set.export_zip("none", true, TIME).unwrap_err().kind,
        ErrorKind::Project
    );
    let bad_time = ZipTime { year: 1970, ..TIME };
    let projects = set.projects().unwrap();
    assert_eq!(
        set.export_zip(&projects[0].name, true, bad_time)
            .unwrap_err()
            .kind,
        ErrorKind::Export
    );
    assert_eq!(set.rows().unwrap(), rows);
    let _ = small;
}

#[test]
fn a_panic_poisons_the_file_set_and_its_sessions() {
    metaclaw_kicad_web::install_panic_hook();
    let (set, s, _) = small_project();
    let e = set.probe_panic("probe 7").unwrap_err();
    assert_eq!(e.kind, ErrorKind::Panic);
    assert!(e.message.contains("probe 7"), "{}", e.message);
    assert!(set.is_poisoned());
    assert_eq!(set.rows().unwrap_err().kind, ErrorKind::Poisoned);
    assert_eq!(s.info().unwrap_err().kind, ErrorKind::Poisoned);
    assert_eq!(s.undo().unwrap_err().kind, ErrorKind::Poisoned);
}

#[test]
fn a_schema_one_manifest_plans_its_boards() {
    let manifest =
        br#"{"schema":"metahz.kicad-example/1","id":"demo","title":"T","description":"D","boards":[
      {"id":"main","label":"Main board","schematic_root":"main/main_board.kicad_sch",
       "schematic_files":["main/power.kicad_sch"],"pcb":"main/main_board.kicad_pcb"}]}"#;
    let plan = FileSet::new().manifest_plan(manifest).unwrap();
    assert_eq!(plan.schema, 1);
    assert_eq!(plan.projects.len(), 1);
    let p = &plan.projects[0];
    assert_eq!(
        (p.id.as_str(), p.label.as_str(), p.name.as_str()),
        ("main", "Main board", "main_board")
    );
    assert!(p.project_file.is_none());
    assert!(
        p.files
            .iter()
            .any(|f| f.path == "main/power.kicad_sch" && f.bytes.is_none())
    );
}
