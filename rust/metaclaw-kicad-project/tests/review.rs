//! Independent review: hostile input that earlier versions mishandled, and properties checked over every real file.

mod common;

use metaclaw_kicad_project::json::{JsonValue, Key};
use metaclaw_kicad_project::{
    Limits, Manifest, ProjectError, ProjectFile, Resolution, Workspace, WorkspaceInfo, ZipOptions,
    ZipTime, path, write_zip,
};

fn time() -> ZipTime {
    ZipTime {
        year: 2026,
        month: 11,
        day: 14,
        hour: 23,
        minute: 0,
        second: 0,
    }
}

/// A `.pretty` reference whose case-folded form has another byte length than the existing folder used to slice
/// a path inside a multi-byte character (a panic on input from an uploaded file).
#[test]
fn folder_case_hint_with_unicode_folding() {
    let ws = Workspace::from_entries(
        [
            ("p/p.kicad_pro", b"{}".to_vec()),
            (
                "p/fp-lib-table",
                b"(fp_lib_table (version 7) (lib (name \"X\")(type \"KiCad\")(uri \"${KIPRJMOD}/a\xe2\x84\xa6\xe2\x84\xa6.pretty\")(options \"\")(descr \"\")))"
                    .to_vec(),
            ),
            ("p/a\u{3c9}\u{3c9}.pretty/\u{e9}.kicad_mod", b"(footprint \"x\")".to_vec()),
        ],
        &Limits::default(),
    )
    .unwrap();
    let p = ws.project("p").unwrap();
    let lib = &p.footprint_libraries[0];
    match &lib.resolution {
        Resolution::Missing { case_variant, .. } => {
            assert_eq!(case_variant.as_deref(), Some("p/a\u{3c9}\u{3c9}.pretty"))
        }
        other => panic!("{other:?}"),
    }
}

/// A raw number that is not a number used to reach `expect` in the splice and panic.
#[test]
fn raw_values_are_checked() {
    let mut pf = ProjectFile::parse("x.kicad_pro", b"{\n  \"a\": 1\n}\n").unwrap();
    for bad in ["abc", "1 , \"b\": 2", "", "01", "1.", "-", "NaN"] {
        assert!(
            pf.set(&[Key::Name("a")], JsonValue::Raw(bad.into()))
                .is_err(),
            "{bad:?}"
        );
        assert!(
            pf.set(&[Key::Name("n")], JsonValue::Raw(bad.into()))
                .is_err(),
            "{bad:?}"
        );
    }
    assert!(!pf.is_changed());
    assert!(
        pf.set(&[Key::Name("a")], JsonValue::Raw("2e3".into()))
            .unwrap()
    );
    assert_eq!(pf.bytes(), b"{\n  \"a\": 2e3\n}\n");
    assert!(
        pf.set(&[Key::Name("f")], JsonValue::Float(f64::NAN))
            .is_err()
    );
}

/// A file with a key twice: KiCad (nlohmann) keeps the last, so an edit of the first would be lost. Refused.
#[test]
fn duplicate_keys_are_refused() {
    let e = ProjectFile::parse("d.kicad_pro", b"{\"a\": 1, \"a\": 2}").unwrap_err();
    assert!(e.to_string().contains("twice"), "{e}");
    let e = Manifest::parse(
        br#"{"schema":"metahz.kicad-example/2","id":"x","id":"y","title":"t","projects":[]}"#,
        &Limits::default(),
    )
    .unwrap_err();
    assert!(e.to_string().contains("twice"), "{e}");
}

#[test]
fn hostile_names() {
    let l = Limits::default();
    // Names Windows cannot create or that name a device.
    for bad in [
        "con",
        "a/CON",
        "a/nul.kicad_sch",
        "Aux.txt",
        "a/com1",
        "lpt9.x",
        "COM\u{b9}",
        "a/b<c",
        "a/b>c",
        "a/b\"c",
        "a/b|c",
        "a/b?c",
        "a/b*c",
        "//server/share/x",
        "\\\\server\\share\\x",
        "C:\\x",
        "c:",
        "a/../../x",
        "a/./../..",
        "\u{0}",
        "a/b\u{7f}",
        "a/ ",
        "a/x.",
    ] {
        assert!(path::normalize(bad).is_err(), "{bad:?}");
        let mut ws = Workspace::new();
        assert!(ws.insert(bad, vec![], &l).is_err(), "{bad:?}");
    }
    // Device-like names that are ordinary files.
    for ok in [
        "console.txt",
        "a/conx",
        "com10",
        "lpt",
        "a/nul_x.kicad_sch",
        "ä/ß",
    ] {
        assert!(path::normalize(ok).is_ok(), "{ok:?}");
    }
    // A segment longer than 255 UTF-16 units is refused (no file system stores it); the path limit is separate.
    let long_seg = "a".repeat(256);
    assert!(path::normalize(&long_seg).is_err());
    assert!(path::normalize(&"a".repeat(255)).is_ok());
    let deep = vec!["d"; 600].join("/");
    let mut ws = Workspace::new();
    assert!(matches!(
        ws.insert(&deep, vec![], &l),
        Err(ProjectError::Path { .. })
    ));
    // Case collisions, also through Unicode case and mixed separators.
    let mut ws = Workspace::new();
    ws.insert("Lib/\u{c4}.kicad_sym", vec![], &l).unwrap();
    assert!(ws.insert("lib\\\u{e4}.kicad_sym", vec![], &l).is_err());
    assert!(ws.insert("LIB/\u{c4}.KICAD_SYM", vec![], &l).is_err());
    assert!(ws.insert("lib/\u{e4}.kicad_sym/x", vec![], &l).is_err());
}

/// `write_zip` takes any list: two names that differ in case, or a file that is also a folder, cannot be
/// written (the archive would not extract on Windows and this crate refuses to read it).
#[test]
fn writer_refuses_colliding_names() {
    let o = ZipOptions::new(time());
    assert!(write_zip([("a", &b"1"[..]), ("A", &b"2"[..])], &o).is_err());
    assert!(write_zip([("a", &b"1"[..]), ("a/b", &b"2"[..])], &o).is_err());
    assert!(write_zip([("a/b", &b"1"[..]), ("a", &b"2"[..])], &o).is_err());
    assert!(write_zip([("a", &b"1"[..]), ("a", &b"2"[..])], &o).is_err());
    assert!(write_zip([("x/a", &b"1"[..]), ("x/b", &b"2"[..])], &o).is_ok());
}

#[test]
fn manifest_rules() {
    // A manifest for a project without a `.kicad_pro` cannot be schema 2.
    let ws = Workspace::from_entries(
        [("b/b.kicad_pcb", b"(kicad_pcb)".to_vec())],
        &Limits::default(),
    )
    .unwrap();
    let info = WorkspaceInfo {
        id: "x".into(),
        title: "t".into(),
        description: String::new(),
    };
    assert!(Manifest::for_workspace(&ws, &info, &[("b", "B", "b")]).is_err());
    // A schema-1 manifest reads, but writing it as schema 2 would give a manifest that does not read back.
    let v1 = br#"{"schema":"metahz.kicad-example/1","id":"x","title":"t","boards":[{"id":"b","schematic_root":"b/b.kicad_sch","pcb":"b/b.kicad_pcb","schematic_files":["b/b.kicad_sch"]}]}"#;
    let m = Manifest::parse(v1, &Limits::default()).unwrap();
    assert!(m.to_json().is_err());
    // The manifest JSON is bounded by `max_archive_bytes` too.
    let small = Limits {
        max_archive_bytes: 10,
        ..Limits::default()
    };
    let text = br#"{"schema":"metahz.kicad-example/2","id":"x","title":"t","projects":[{"id":"p","folder":"p","project_file":"p/p.kicad_pro","files":["p/p.kicad_pro"]}]}"#;
    assert!(Manifest::parse(text, &Limits::default()).is_ok());
    assert!(matches!(
        Manifest::parse(text, &small),
        Err(ProjectError::Manifest { .. })
    ));
    // Declared sizes that overflow when added are refused, not wrapped.
    let huge = Limits {
        max_file_bytes: u64::MAX,
        max_total_bytes: u64::MAX,
        ..Limits::default()
    };
    let text = format!(
        r#"{{"schema":"metahz.kicad-example/2","id":"x","title":"t","projects":[{{"id":"p","folder":"p","project_file":"p/p.kicad_pro","files":[{{"path":"p/p.kicad_pro","bytes":{}}},{{"path":"p/q","bytes":{}}},{{"path":"p/r","bytes":{}}}]}}]}}"#,
        i64::MAX,
        i64::MAX,
        i64::MAX
    );
    assert!(Manifest::parse(text.as_bytes(), &huge).is_err());
}
