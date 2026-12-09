//! A project's documents in an edit session: edit, collect the changed files, save, export, reload.

mod common;

use std::time::Instant;

use metaclaw_kicad::{Document, EditError, NodeId, Session};
use metaclaw_kicad_project::{
    Limits, OpenOptions, Workspace, ZipOptions, ZipTime, changed_files, document_paths,
    open_project, save_session,
};

/// The `Value` property of the first symbol whose `Reference` is `reference`.
fn value_property(doc: &Document, reference: &str) -> Option<NodeId> {
    let root = doc.root();
    doc.lists_with_head(root, "symbol").find_map(|sym| {
        let props = doc.find_lists(sym, "property");
        let is_it = props.iter().any(|p| {
            doc.str_at(*p, 1).as_deref() == Some("Reference")
                && doc.str_at(*p, 2).as_deref() == Some(reference)
        });
        if !is_it {
            return None;
        }
        props
            .into_iter()
            .find(|p| doc.str_at(*p, 1).as_deref() == Some("Value"))
    })
}

fn first_reference(doc: &Document) -> String {
    let root = doc.root();
    doc.lists_with_head(root, "symbol")
        .find_map(|sym| {
            doc.find_lists(sym, "property")
                .into_iter()
                .find(|p| doc.str_at(*p, 1).as_deref() == Some("Reference"))
                .and_then(|p| doc.str_at(p, 2).map(|v| v.into_owned()))
        })
        .unwrap()
}

fn set_value(session: &mut Session, key: &str, reference: &str, value: &str) {
    let (k, r, v) = (key.to_string(), reference.to_string(), value.to_string());
    session
        .edit("set value", &[key], move |rec| {
            rec.edit(&k, |doc| {
                let prop = value_property(doc, &r).ok_or(EditError::UnknownNode)?;
                doc.set_string_at(prop, 2, &v)
            })
        })
        .unwrap();
}

fn read_value(bytes: &[u8], reference: &str) -> String {
    let doc = metaclaw_kicad::parse_bytes(bytes).unwrap();
    let p = value_property(&doc, reference).unwrap();
    doc.str_at(p, 2).unwrap().into_owned()
}

#[test]
fn reference_edit_save_reload() {
    let Some(original) = common::reference("reference_edit_save_reload") else {
        return;
    };
    let name = common::reference_projects()[0].clone();
    let project = original.project(&name).unwrap();
    let mut session = Session::new();
    let t = Instant::now();
    let keys = open_project(&original, &project, &OpenOptions::default(), &mut session).unwrap();
    println!(
        "{name}: {} documents opened in {:.0} ms",
        keys.len(),
        t.elapsed().as_secs_f64() * 1e3
    );
    // The documents the project's discovery lists, among them every sub-sheet file once and the board.
    assert_eq!(
        keys.len(),
        document_paths(&original, &project, &OpenOptions::default()).len()
    );
    for sheet in common::sub_sheet_files(&name) {
        assert_eq!(keys.iter().filter(|k| **k == sheet).count(), 1, "{sheet}");
    }
    assert_eq!(keys[0], format!("{name}/{name}.kicad_sch"));
    assert!(keys.contains(&format!("{name}/{name}.kicad_pcb")));
    assert!(changed_files(&original, &session).unwrap().is_empty());

    // The first sub-sheet file (by name) is edited.
    let sheet = common::sub_sheet_files(&name)[0].clone();
    let usb = sheet.as_str();
    let reference = first_reference(session.document(usb).unwrap());
    let before = read_value(original.get(usb).unwrap(), &reference);
    set_value(&mut session, usb, &reference, "EDITED é \\ \"q\"");
    let changed = changed_files(&original, &session).unwrap();
    assert_eq!(changed.len(), 1);
    assert_eq!(changed[0].path, usb);
    assert_eq!(
        read_value(&changed[0].bytes, &reference),
        "EDITED é \\ \"q\""
    );

    // Undo makes the file equal to the original again: nothing to save.
    session.undo().unwrap();
    assert!(changed_files(&original, &session).unwrap().is_empty());
    session.redo().unwrap();

    let mut saved = original.clone();
    let written = save_session(&mut saved, &mut session).unwrap();
    assert_eq!(written, [usb]);
    assert!(session.dirty_documents().is_empty());
    assert!(changed_files(&saved, &session).unwrap().is_empty());
    for (p, b) in saved.files() {
        if p != usb {
            assert!(original.get(p).unwrap() == b, "{p} changed");
        }
    }
    let applied = original.with_changes(&changed).unwrap();
    assert_eq!(applied, saved);

    // Export, import, reopen: the edit is there and everything else is as it was.
    let time = ZipTime {
        year: 2026,
        month: 11,
        day: 14,
        hour: 22,
        minute: 0,
        second: 0,
    };
    let zip = saved.to_zip(&ZipOptions::new(time)).unwrap();
    let reloaded = Workspace::from_zip(&zip, &Limits::default()).unwrap();
    assert_eq!(reloaded, saved);
    let mut again = Session::new();
    open_project(
        &reloaded,
        &reloaded.project(&name).unwrap(),
        &OpenOptions::default(),
        &mut again,
    )
    .unwrap();
    assert_eq!(
        read_value(&again.serialize(usb).unwrap(), &reference),
        "EDITED é \\ \"q\""
    );
    assert!(changed_files(&reloaded, &again).unwrap().is_empty());

    // Undo after the save: the file differs from the saved copy again, with the original bytes.
    session.undo().unwrap();
    let back = changed_files(&saved, &session).unwrap();
    assert_eq!(back.len(), 1);
    assert!(back[0].bytes == original.get(usb).unwrap());
    assert_eq!(read_value(&back[0].bytes, &reference), before);
}

#[test]
fn every_reference_project_in_one_session() {
    let Some(ws) = common::reference("every_reference_project_in_one_session") else {
        return;
    };
    let mut session = Session::new();
    let all = OpenOptions {
        libraries: true,
        ..OpenOptions::default()
    };
    let t = Instant::now();
    let mut opened = 0;
    for p in ws.projects() {
        let paths = document_paths(&ws, &p, &all);
        let keys = open_project(&ws, &p, &all, &mut session).unwrap();
        println!(
            "{}: {} documents, {} newly opened",
            p.name,
            paths.len(),
            keys.len()
        );
        opened += keys.len();
    }
    println!(
        "every project with libraries: {opened} documents in {:.0} ms",
        t.elapsed().as_secs_f64() * 1e3
    );
    // A shared library file opens once however many projects use it.
    assert!(
        session
            .documents()
            .keys()
            .any(|k| k.starts_with("lib/") && k.ends_with(".kicad_sym"))
    );
    assert_eq!(opened, session.documents().len());
    // Opening a project again opens nothing new.
    let first = ws.project(&common::reference_projects()[0]).unwrap();
    assert!(
        open_project(&ws, &first, &all, &mut session)
            .unwrap()
            .is_empty()
    );
    // Every document serializes to its file.
    for key in session.documents().keys() {
        assert!(
            session.serialize(key).unwrap() == ws.get(key).unwrap(),
            "{key}"
        );
    }
}

#[test]
fn mini_parse_error_opens_nothing() {
    let mut ws = common::mini();
    ws.replace("mini/sub/b.kicad_sch", b"(kicad_sch (unclosed".to_vec())
        .unwrap();
    let p = ws.project("mini").unwrap();
    let mut session = Session::new();
    let err = open_project(&ws, &p, &OpenOptions::default(), &mut session).unwrap_err();
    println!("{err}");
    assert!(err.to_string().starts_with("mini/sub/b.kicad_sch:"));
    assert_eq!(session.documents().len(), 0);
    // The changed files of a session whose key is not a workspace file are refused.
    let mut s = Session::new();
    s.open(
        "elsewhere.kicad_sch",
        metaclaw_kicad::parse("(kicad_sch)").unwrap(),
    )
    .unwrap();
    s.edit("x", &["elsewhere.kicad_sch"], |rec| {
        rec.edit("elsewhere.kicad_sch", |doc| {
            let root = doc.root();
            let n = doc.new_symbol("x")?;
            doc.append_child(root, n, metaclaw_kicad::Layout::Kicad)
        })
    })
    .unwrap();
    assert!(changed_files(&ws, &s).is_err());
}
