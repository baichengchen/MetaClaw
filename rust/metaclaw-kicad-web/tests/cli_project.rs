//! The project subcommands of the command-line twin (feature `project`).
#![cfg(feature = "project")]

mod common;

use std::path::{Path, PathBuf};
use std::process::Command;

use common::{fixture, read, skip};
use metaclaw_kicad_web::project::FileSet;

fn cli(args: &[&str]) -> (i32, String, String) {
    let out = Command::new(env!("CARGO_BIN_EXE_metaclaw-kicad"))
        .args(args)
        .output()
        .expect("run metaclaw-kicad");
    (
        out.status.code().unwrap_or(-1),
        String::from_utf8_lossy(&out.stdout).into_owned(),
        String::from_utf8_lossy(&out.stderr).into_owned(),
    )
}

/// A fresh temporary folder, removed by `Drop` (a failing test leaves it for inspection).
struct Temp(PathBuf, bool);

impl Temp {
    fn new(name: &str) -> Self {
        let dir = std::env::temp_dir().join(format!(
            "metaclaw-kicad-web-cli-project-{name}-{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        Temp(dir, false)
    }

    fn path(&self, rel: &str) -> PathBuf {
        self.0.join(rel)
    }

    fn passed(&mut self) {
        self.1 = true;
    }
}

impl Drop for Temp {
    fn drop(&mut self) {
        if self.1 {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }
}

fn s(p: &Path) -> &str {
    p.to_str().unwrap()
}

#[test]
fn project_manifest_and_export_zip_on_the_reference_project() {
    let rx = common::reference_dir();
    let names = common::reference_projects();
    if names.is_empty() {
        skip(
            "project_manifest_and_export_zip_on_the_reference_project",
            "the reference project is absent",
        );
        return;
    }
    let first = names[0].clone();
    // The lean sets the file set itself computes, for the counts below.
    let set = FileSet::new();
    for (p, b) in metaclaw_kicad_project::fs::read_folder(
        &rx,
        &["__pycache__", ".git"],
        &metaclaw_kicad_web::project::file_set_limits(),
    )
    .unwrap()
    {
        set.put(&p, b).unwrap();
    }
    let lean: std::collections::BTreeSet<String> = names
        .iter()
        .flat_map(|n| set.lean_files(n).unwrap())
        .collect();
    let first_lean = set.lean_files(&first).unwrap().len();
    let mut t = Temp::new("reference");
    let (code, out, err) = cli(&["project", s(&rx), "--json"]);
    assert_eq!(code, 0, "{err}");
    let projects: serde_json::Value = serde_json::from_str(&out).unwrap();
    let projects = projects.as_array().unwrap();
    assert_eq!(projects.len(), names.len());
    for p in projects {
        assert_eq!(p["missing"].as_array().unwrap().len(), 0, "{}", p["name"]);
    }

    let manifest = t.path("manifest.v2.json");
    let mut args: Vec<String> = [
        "manifest",
        s(&rx),
        "--id",
        "reference",
        "--title",
        "Reference project",
        "--description",
        "Every project of the reference folder",
    ]
    .iter()
    .map(|a| a.to_string())
    .collect();
    for (i, n) in names.iter().enumerate() {
        args.push("--project".into());
        args.push(format!("p{i}=Project {n}={n}"));
    }
    args.push("--out".into());
    args.push(s(&manifest).to_string());
    let arg_refs: Vec<&str> = args.iter().map(String::as_str).collect();
    let (code, out, err) = cli(&arg_refs);
    assert_eq!(code, 0, "{out}{err}");
    let text = std::fs::read(&manifest).unwrap();
    let plan = FileSet::new().manifest_plan(&text).unwrap();
    assert_eq!(plan.schema, 2);
    assert_eq!(plan.projects.len(), names.len());
    let files: std::collections::BTreeSet<&str> = plan
        .projects
        .iter()
        .flat_map(|p| p.files.iter().map(|f| f.path.as_str()))
        .collect();
    assert_eq!(files.len(), lean.len(), "the union of the lean sets");
    for f in plan.projects.iter().flat_map(|p| &p.files) {
        assert_eq!(
            f.bytes,
            Some(std::fs::metadata(rx.join(&f.path)).unwrap().len()),
            "{}",
            f.path
        );
    }

    let zip = t.path("first.zip");
    let (code, _, err) = cli(&[
        "export-zip",
        s(&rx),
        "--project",
        &first,
        "--out",
        s(&zip),
        "--time",
        "2026-11-15T09:30:00",
    ]);
    assert_eq!(code, 0, "{err}");
    let bytes = std::fs::read(&zip).unwrap();
    let back = FileSet::new();
    let rows = back.import_zip(&bytes).unwrap();
    assert_eq!(rows.len(), first_lean);
    for (row, b) in &rows {
        assert_eq!(b, &read(&rx.join(&row.path)), "{}", row.path);
    }
    // The same input and time give the same bytes; the zip is itself an input.
    let zip2 = t.path("first2.zip");
    let (code, _, err) = cli(&[
        "export-zip",
        s(&zip),
        "--project",
        &first,
        "--out",
        s(&zip2),
        "--time",
        "2026-11-15T09:30:00",
    ]);
    assert_eq!(code, 0, "{err}");
    assert_eq!(std::fs::read(&zip2).unwrap(), bytes);
    t.passed();
}

#[test]
fn apply_replays_steps_and_writes_the_lean_set() {
    let mut t = Temp::new("apply");
    let ws = t.path("ws");
    std::fs::create_dir_all(ws.join("small")).unwrap();
    let board = read(&fixture("kicad_saved_small.kicad_pcb"));
    std::fs::write(ws.join("small/small.kicad_pcb"), &board).unwrap();
    std::fs::write(ws.join("small/notes.txt"), b"not lean").unwrap();
    let doc = metaclaw_kicad::parse_bytes(&board).unwrap();
    let k = doc
        .iter_children(doc.root())
        .position(|c| doc.is_list(c) && doc.has_head(c, "version"))
        .unwrap();
    let steps = serde_json::json!([
        { "execute": { "op": "set_number", "document": "small/small.kicad_pcb", "path": [k, 1], "value": 1, "decimals": 0 } },
        { "beginGroup": "Two" },
        { "execute": { "op": "set_number", "document": "small/small.kicad_pcb", "path": [k, 1], "value": 2, "decimals": 0 } },
        { "execute": { "op": "set_number", "document": "small/small.kicad_pcb", "path": [k, 1], "value": 3, "decimals": 0 } },
        { "endGroup": true },
        { "undo": true },
        { "execute": { "op": "set_atom", "document": "small/small.kicad_pcb", "path": [k], "raw": "x" } }
    ]);
    let commands = t.path("steps.json");
    std::fs::write(&commands, steps.to_string()).unwrap();
    let out = t.path("out");
    let args = [
        "apply",
        s(&ws),
        "--project",
        "small",
        "--commands",
        s(&commands),
        "--out",
        s(&out),
    ];
    let (code, _, err) = cli(&args);
    assert_eq!(code, 1, "the refused last step fails the run: {err}");
    assert!(err.contains("step 6 was refused"), "{err}");
    assert!(!out.exists(), "nothing written");

    let mut args = args.to_vec();
    args.extend(["--allow-refusals", "--json"]);
    let (code, stdout, err) = cli(&args);
    assert_eq!(code, 0, "{err}");
    let report: serde_json::Value = serde_json::from_str(&stdout).unwrap();
    assert_eq!(report["refused"], 1);
    assert_eq!(report["steps"][6]["error"]["kind"], "bad_path");
    assert_eq!(report["steps"][1]["value"]["groupOpen"], true);
    assert_eq!(report["written"], 1);
    let written = std::fs::read(out.join("small/small.kicad_pcb")).unwrap();
    assert!(!out.join("small/notes.txt").exists());
    // Version 1 survives: the group (2, 3) was undone.
    let text = String::from_utf8(written).unwrap();
    assert!(text.contains("(version 1)"), "{}", &text[..80]);
    assert_eq!(
        text.len(),
        String::from_utf8(board)
            .unwrap()
            .replacen(&format!("(version {})", "20260206"), "(version 1)", 1)
            .len()
    );
    t.passed();
}

#[test]
fn project_usage_errors() {
    for args in [
        vec!["project"],
        vec!["manifest", "."],
        vec![
            "manifest",
            ".",
            "--id",
            "x",
            "--title",
            "t",
            "--project",
            "bad",
        ],
        vec!["export-zip", "."],
        vec!["apply", ".", "--project", "p"],
        vec![
            "export-zip",
            ".",
            "--project",
            "p",
            "--out",
            "x.zip",
            "--time",
            "noon",
        ],
        // A field that does not fit is refused, not wrapped into another time (300 used to become month 44).
        vec![
            "export-zip",
            ".",
            "--project",
            "p",
            "--out",
            "x.zip",
            "--time",
            "2026-300-01T00:00:00",
        ],
        vec![
            "export-zip",
            ".",
            "--project",
            "p",
            "--out",
            "x.zip",
            "--time",
            "70000-01-01T00:00:00",
        ],
        vec!["project", ".", "--what"],
    ] {
        let (code, _, err) = cli(&args);
        assert_eq!(code, 2, "{args:?}: {err}");
    }
    let (code, _, err) = cli(&["project", "Z:/no/such/folder.zip"]);
    assert_eq!(code, 1, "{err}");
}
