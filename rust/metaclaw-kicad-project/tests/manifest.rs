//! Example manifests: the site's schema-1 RX32 manifest (whatever boards the published example holds: since
//! 2026-11-16 the one receiver-array board), schema 2 written and read back, and refusals.

mod common;

use metaclaw_kicad_project::{Asset, Limits, Manifest, ProjectError, Workspace, WorkspaceInfo, fs};

#[test]
fn site_manifest_v1_loads() {
    let dir = common::site_examples();
    let Ok(bytes) = std::fs::read(dir.join("manifest.json")) else {
        return common::skip(
            "site_manifest_v1_loads",
            "the site's RX32 example is absent",
        );
    };
    let m = Manifest::parse(&bytes, &Limits::default()).unwrap();
    assert_eq!((m.schema, m.id.as_str()), (1, "rx32"));
    // What the parse must give, read from the same file by an independent JSON reader: the example is generated
    // from the committed reference project, so no folder name or count is written here.
    let raw: serde_json::Value = serde_json::from_slice(&bytes).unwrap();
    let boards = raw["boards"].as_array().unwrap();
    let want: Vec<(String, String, String, usize)> = boards
        .iter()
        .map(|b| {
            let pcb = b["pcb"].as_str().unwrap().to_string();
            let folder = pcb.rsplit_once('/').unwrap().0.to_string();
            let mut files: Vec<&str> = b["schematic_files"]
                .as_array()
                .unwrap()
                .iter()
                .map(|f| f.as_str().unwrap())
                .collect();
            files.push(&pcb);
            files.sort_unstable();
            files.dedup();
            (
                b["id"].as_str().unwrap().to_string(),
                folder,
                pcb.clone(),
                files.len(),
            )
        })
        .collect();
    let ids: Vec<(&str, &str)> = m
        .projects
        .iter()
        .map(|p| (p.id.as_str(), p.folder.as_str()))
        .collect();
    let want_ids: Vec<(&str, &str)> = want.iter().map(|w| (w.0.as_str(), w.1.as_str())).collect();
    assert_eq!(ids, want_ids);
    assert!(!ids.is_empty());
    for (p, w) in m.projects.iter().zip(&want) {
        assert_eq!(p.files.len(), w.3, "{}", p.id);
        assert_eq!(p.board.as_deref(), Some(w.2.as_str()), "{}", p.id);
    }
    let files = m.files();
    assert_eq!(files.len(), want.iter().map(|w| w.3).sum::<usize>());
    // The files the browser would fetch, read from the site folder (never written).
    let entries: Vec<(String, Vec<u8>)> = files
        .iter()
        .map(|f| (f.to_string(), std::fs::read(dir.join(f)).unwrap()))
        .collect();
    let ws = Workspace::from_manifest(&m, entries, &Limits::default()).unwrap();
    assert_eq!(ws.info.as_ref().unwrap().title, m.title);
    // Without a .kicad_pro, each board's stem is a project; the hierarchy is complete, the libraries are not
    // bundled (no tables, so every library id is unlisted).
    let projects = ws.projects();
    let names: Vec<(&str, &str)> = projects
        .iter()
        .map(|p| (p.folder.as_str(), p.name.as_str()))
        .collect();
    // Each board's folder with its board's stem as the project name, in folder order.
    let mut want_names: Vec<(String, String)> = want
        .iter()
        .map(|w| {
            let stem =
                w.2.rsplit_once('/')
                    .unwrap()
                    .1
                    .trim_end_matches(".kicad_pcb");
            (w.1.clone(), stem.to_string())
        })
        .collect();
    want_names.sort();
    let want_names: Vec<(&str, &str)> = want_names
        .iter()
        .map(|(f, n)| (f.as_str(), n.as_str()))
        .collect();
    assert_eq!(names, want_names);
    for p in &projects {
        assert!(p.project_file.is_none() && p.board.is_some());
        assert!(p.missing().is_empty(), "{:?}", p.missing());
        // The sub-sheets: every schematic file but the root, each once however many instances use it.
        let files = want.iter().find(|w| w.1 == p.folder).unwrap().3;
        assert_eq!(p.sheets.len(), files - 2, "{}", p.folder);
    }
}

#[test]
fn v2_written_and_read_back() {
    let Some(ws) = common::reference("v2_written_and_read_back") else {
        return;
    };
    let info = WorkspaceInfo {
        id: "reference".into(),
        title: "Reference project".into(),
        description: "Each KiCad project of the reference folder, sharing lib/.".into(),
    };
    let names = common::reference_projects();
    let ids: Vec<(String, String, String)> = names
        .iter()
        .enumerate()
        .map(|(i, n)| (format!("p{i}"), format!("Project {n}"), n.clone()))
        .collect();
    let id_refs: Vec<(&str, &str, &str)> = ids
        .iter()
        .map(|(a, b, c)| (a.as_str(), b.as_str(), c.as_str()))
        .collect();
    let mut m = Manifest::for_workspace(&ws, &info, &id_refs).unwrap();
    let first = names[0].as_str();
    let json = m.to_json().unwrap();
    let back = Manifest::parse(json.as_bytes(), &Limits::default()).unwrap();
    assert_eq!(back, m);
    assert_eq!(back.schema, 2);
    let project = back.project("p0").unwrap();
    assert_eq!(
        project.project_file.as_deref(),
        Some(format!("{first}/{first}.kicad_pro").as_str())
    );
    for needed in [
        format!("{first}/sym-lib-table"),
        format!("{first}/fp-lib-table"),
    ] {
        assert!(project.files.iter().any(|f| f.path == needed), "{needed}");
    }
    // The project's own libraries are fetched with it; another project's folder is not.
    assert!(
        project
            .files
            .iter()
            .any(|f| f.path.starts_with("lib/") && f.path.ends_with(".kicad_sym"))
    );
    for other in names.iter().skip(1) {
        let prefix = format!("{other}/");
        assert!(!project.files.iter().any(|f| f.path.starts_with(&prefix)));
    }
    println!(
        "schema-2 manifest: {} bytes, {} files to fetch ({} in the first project)",
        json.len(),
        back.files().len(),
        project.files.len()
    );
    let entries: Vec<(String, Vec<u8>)> = back
        .files()
        .iter()
        .map(|f| (f.to_string(), ws.get(f).unwrap().to_vec()))
        .collect();
    let loaded = Workspace::from_manifest(&back, entries, &Limits::default()).unwrap();
    assert_eq!(loaded.projects(), ws.projects());
    assert_eq!(loaded.len(), ws.len());

    // An asset (a 3D model shown with the board) is fetched like a file.
    let mut ws2 = ws.clone();
    ws2.insert(
        "reference_assets/board.glb",
        b"glTF".to_vec(),
        &Limits::default(),
    )
    .unwrap();
    m.projects[0].assets.push(Asset {
        path: "reference_assets/board.glb".into(),
        kind: "model-3d".into(),
        label: Some("Board in 3D".into()),
        bytes: Some(4),
    });
    let with_asset = Manifest::parse(m.to_json().unwrap().as_bytes(), &Limits::default()).unwrap();
    assert_eq!(with_asset.projects[0].assets, m.projects[0].assets);
    assert!(with_asset.files().contains(&"reference_assets/board.glb"));
    let entries: Vec<(String, Vec<u8>)> = with_asset
        .files()
        .iter()
        .map(|f| (f.to_string(), ws2.get(f).unwrap().to_vec()))
        .collect();
    Workspace::from_manifest(&with_asset, entries, &Limits::default()).unwrap();
}

fn base_v2() -> String {
    r#"{"schema": "metahz.kicad-example/2", "id": "mini", "title": "Mini", "description": "",
        "projects": [{"id": "mini", "label": "Mini", "folder": "mini", "project_file": "mini/mini.kicad_pro",
        "files": [{"path": "mini/mini.kicad_pro", "bytes": 3}, "mini/mini.kicad_sch"]}]}"#
        .to_string()
}

#[test]
fn bad_manifests_are_refused() {
    let l = Limits::default();
    assert!(Manifest::parse(base_v2().as_bytes(), &l).is_ok());
    let cases: Vec<(&str, String)> = vec![
        ("not json", "{".into()),
        ("not an object", "[]".into()),
        ("no schema", base_v2().replace("\"schema\": \"metahz.kicad-example/2\",", "")),
        ("unknown schema", base_v2().replace("example/2", "example/9")),
        ("bad id", base_v2().replace("\"id\": \"mini\", \"title\"", "\"id\": \"Mini!\", \"title\"")),
        ("no title", base_v2().replace("\"title\": \"Mini\",", "")),
        ("no projects", base_v2().replace(r#""projects": [{"#, r#""projects": [], "x": [{"#)),
        ("escaping file", base_v2().replace("\"mini/mini.kicad_sch\"", "\"../x.kicad_sch\"")),
        ("absolute file", base_v2().replace("\"mini/mini.kicad_sch\"", "\"/etc/passwd\"")),
        ("drive file", base_v2().replace("\"mini/mini.kicad_sch\"", "\"C:/x\"")),
        ("duplicate file", base_v2().replace("\"mini/mini.kicad_sch\"", "\"mini/mini.kicad_pro\"")),
        ("case duplicate", base_v2().replace("\"mini/mini.kicad_sch\"", "\"MINI/mini.kicad_pro\"")),
        ("project file not listed", base_v2().replace("{\"path\": \"mini/mini.kicad_pro\", \"bytes\": 3}", "\"mini/x.kicad_sch\"")),
        ("project file elsewhere", base_v2().replace("\"project_file\": \"mini/mini.kicad_pro\"", "\"project_file\": \"other/mini.kicad_pro\"")),
        ("project file not .kicad_pro", base_v2().replace("\"project_file\": \"mini/mini.kicad_pro\"", "\"project_file\": \"mini/mini.kicad_sch\"")),
        ("negative bytes", base_v2().replace("\"bytes\": 3", "\"bytes\": -3")),
        ("fractional bytes", base_v2().replace("\"bytes\": 3", "\"bytes\": 3.5")),
        ("files not a list", base_v2().replace("\"files\": [", "\"files\": {\"a\": [").replace("]}]}", "]}}]}")),
        ("file not a string", base_v2().replace("\"mini/mini.kicad_sch\"", "7")),
        ("too large", base_v2().replace("\"bytes\": 3", &format!("\"bytes\": {}", 65u64 << 20))),
        ("duplicate project", base_v2().replace("}]}", "}, {\"id\": \"mini\", \"folder\": \"mini\", \"project_file\": \"mini/mini.kicad_pro\", \"files\": [\"mini/mini.kicad_pro\"]}]}")),
        ("bad asset kind", base_v2().replace("\"mini/mini.kicad_sch\"]", "\"mini/mini.kicad_sch\"], \"assets\": [{\"path\": \"a.glb\", \"kind\": \"Bad Kind\"}]")),
        ("asset also a file", base_v2().replace("\"mini/mini.kicad_sch\"]", "\"mini/mini.kicad_sch\"], \"assets\": [{\"path\": \"mini/mini.kicad_sch\", \"kind\": \"model-3d\"}]")),
        ("v1 bad board", r#"{"schema": "metahz.kicad-example/1", "id": "x", "title": "X", "boards": [{"id": "a"}]}"#.into()),
        ("v1 escaping", r#"{"schema": "metahz.kicad-example/1", "id": "x", "title": "X", "boards": [{"id": "a", "schematic_root": "../a.kicad_sch", "schematic_files": [], "pcb": "a/a.kicad_pcb"}]}"#.into()),
    ];
    for (what, text) in &cases {
        let r = Manifest::parse(text.as_bytes(), &l);
        assert!(r.is_err(), "{what} was accepted");
        println!("{what}: {}", r.unwrap_err());
    }
    assert!(Manifest::parse(&[0xff, 0xfe], &l).is_err());
    assert!(Manifest::parse(&vec![b' '; (4 << 20) + 1], &l).is_err());
    let many = format!(
        r#"{{"schema": "metahz.kicad-example/2", "id": "m", "title": "M", "projects": [{}]}}"#,
        (0..65)
            .map(|i| format!(r#"{{"id": "p{i}", "folder": "p{i}", "project_file": "p{i}/p.kicad_pro", "files": ["p{i}/p.kicad_pro"]}}"#))
            .collect::<Vec<_>>()
            .join(",")
    );
    assert!(Manifest::parse(many.as_bytes(), &l).is_err());

    // Every prefix of a valid manifest: refused or accepted, never a panic.
    let valid = base_v2();
    let mut refused = 0;
    for n in 0..valid.len() {
        if Manifest::parse(&valid.as_bytes()[..n], &l).is_err() {
            refused += 1;
        }
    }
    assert_eq!(refused, valid.len());

    // Fetched files that do not match the manifest.
    let m = Manifest::parse(valid.as_bytes(), &l).unwrap();
    let ok = [
        ("mini/mini.kicad_pro", b"abc".to_vec()),
        ("mini/mini.kicad_sch", b"(kicad_sch)".to_vec()),
    ];
    assert!(Workspace::from_manifest(&m, ok.clone(), &l).is_ok());
    assert_eq!(
        Workspace::from_manifest(&m, [ok[0].clone()], &l),
        Err(ProjectError::ManifestFileMissing {
            path: "mini/mini.kicad_sch".into()
        })
    );
    let mut extra = ok.to_vec();
    extra.push(("mini/other.txt", vec![]));
    assert_eq!(
        Workspace::from_manifest(&m, extra, &l),
        Err(ProjectError::ManifestFileUnlisted {
            path: "mini/other.txt".into()
        })
    );
    let wrong_size = [("mini/mini.kicad_pro", b"abcd".to_vec()), ok[1].clone()];
    assert!(matches!(
        Workspace::from_manifest(&m, wrong_size, &l),
        Err(ProjectError::Manifest { .. })
    ));
}

#[test]
fn fixture_manifest_for_mini() {
    let entries =
        fs::read_folder(&common::fixtures().join("mini"), &[], &Limits::default()).unwrap();
    let ws = Workspace::from_entries(entries, &Limits::default()).unwrap();
    let info = WorkspaceInfo {
        id: "mini".into(),
        title: "Mini".into(),
        description: String::new(),
    };
    let m = Manifest::for_workspace(&ws, &info, &[("mini", "Mini", "mini")]).unwrap();
    assert_eq!(m.files().len(), 11);
    assert!(Manifest::for_workspace(&ws, &info, &[("x", "X", "nope")]).is_err());
    let bad = WorkspaceInfo {
        id: "Not An Id".into(),
        ..info
    };
    assert!(Manifest::for_workspace(&ws, &bad, &[("mini", "Mini", "mini")]).is_err());
}
