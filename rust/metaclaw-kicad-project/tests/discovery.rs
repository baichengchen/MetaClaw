//! Projects, hierarchy and references: the hand-made fixture (every kind of missing reference) and the reference
//! project's KiCad projects.

mod common;

use std::collections::BTreeMap;
use std::time::Instant;

use metaclaw_kicad_project::{RefKind, Resolution, Workspace};

fn missing_list(ws: &Workspace, name: &str) -> Vec<String> {
    let p = ws.project(name).unwrap();
    p.missing()
        .iter()
        .map(|r| {
            let res = match &r.resolution {
                Resolution::Missing {
                    path,
                    case_variant: Some(c),
                } => format!("missing {path} (have {c})"),
                Resolution::Missing {
                    path,
                    case_variant: None,
                } => format!("missing {path}"),
                Resolution::ItemMissing { path } => format!("not in {path}"),
                Resolution::Invalid(why) => format!("invalid: {why}"),
                other => format!("{other:?}"),
            };
            format!("{} {} {:?} -> {res}", r.kind.name(), r.from, r.target)
        })
        .collect()
}

#[test]
fn mini_fixture_references() {
    let ws = common::mini();
    let projects = ws.projects();
    assert_eq!(projects.len(), 1);
    let p = &projects[0];
    assert_eq!(p.name, "mini");
    assert_eq!(p.folder, "mini");
    assert_eq!(p.project_file.as_deref(), Some("mini/mini.kicad_pro"));
    assert_eq!(p.root_schematic.as_deref(), Some("mini/mini.kicad_sch"));
    assert_eq!(p.board.as_deref(), Some("mini/mini.kicad_pcb"));
    let sheets: Vec<(&str, usize, Vec<&str>)> = p
        .sheets
        .iter()
        .map(|s| {
            (
                s.path.as_str(),
                s.instances,
                s.referenced_by.iter().map(String::as_str).collect(),
            )
        })
        .collect();
    assert_eq!(
        sheets,
        [
            ("mini/sub/a.kicad_sch", 2, vec!["mini/mini.kicad_sch"]),
            ("mini/sub/b.kicad_sch", 1, vec!["mini/sub/a.kicad_sch"]),
        ]
    );
    assert!(p.unreadable.is_empty(), "{:?}", p.unreadable);
    // A text variable names the symbol library folder.
    assert_eq!(
        p.symbol_libraries[0].resolution,
        Resolution::Found("lib/mini.kicad_sym".into())
    );
    assert_eq!(
        p.footprint_libraries[0].resolution,
        Resolution::Found("lib/minifp.pretty".into())
    );
    assert!(matches!(
        p.symbol_libraries[1].resolution,
        Resolution::External(_)
    ));
    let got = missing_list(&ws, "mini");
    let want = [
        "sheet mini/mini.kicad_sch \"../../escape.kicad_sch\" -> invalid: \"../../escape.kicad_sch\" leaves the workspace folder through \"..\"",
        "sheet mini/mini.kicad_sch \"missing.kicad_sch\" -> missing mini/missing.kicad_sch",
        "symbol-library mini/sym-lib-table \"${KIPRJMOD}/../lib/absent.kicad_sym\" -> missing lib/absent.kicad_sym",
        "footprint-library mini/fp-lib-table \"${KIPRJMOD}/../lib/gone.pretty\" -> missing lib/gone.pretty",
        "symbol mini/mini.kicad_sch \"mini:Gone\" -> not in lib/mini.kicad_sym",
        "footprint mini/mini.kicad_pcb \"minifp:FP2\" -> missing lib/minifp.pretty/FP2.kicad_mod",
        "schematic-footprint mini/mini.kicad_sch \"gonefp:FPX\" -> missing lib/gone.pretty",
        "model-3d lib/minifp.pretty/FP1.kicad_mod \"../shared/s.wrl\" -> missing shared/s.wrl",
        "model-3d mini/mini.kicad_pcb \"${KIPRJMOD}/models/M2.step\" -> missing mini/models/M2.step (have mini/models/m2.step)",
    ];
    assert_eq!(got, want);
    let unlisted: Vec<&str> = p
        .references
        .iter()
        .filter(|r| r.resolution == Resolution::Unlisted)
        .map(|r| r.target.as_str())
        .collect();
    assert_eq!(unlisted, ["nolib:X"]);
    // The project's files: its folder plus the shared library files it resolves.
    assert_eq!(
        p.files(&ws),
        [
            "lib/mini.kicad_sym",
            "lib/minifp.pretty/FP1.kicad_mod",
            "mini/fp-lib-table",
            "mini/mini.kicad_pcb",
            "mini/mini.kicad_pro",
            "mini/mini.kicad_sch",
            "mini/models/m.step",
            "mini/models/m2.step",
            "mini/sub/a.kicad_sch",
            "mini/sub/b.kicad_sch",
            "mini/sym-lib-table",
        ]
    );
}

#[test]
fn fallback_without_project_file() {
    let mut ws = common::mini();
    ws.remove("mini/mini.kicad_pro");
    let projects = ws.projects();
    let names: Vec<(&str, &str)> = projects
        .iter()
        .map(|p| (p.folder.as_str(), p.name.as_str()))
        .collect();
    // The sheets are used by the root, so only the root and board stem is a project.
    assert_eq!(names, [("mini", "mini")]);
    assert_eq!(projects[0].project_file, None);
    assert_eq!(projects[0].sheets.len(), 2);
}

#[test]
fn reference_project_references() {
    let Some(ws) = common::reference("reference_project_references") else {
        return;
    };
    let t = Instant::now();
    let projects = ws.projects();
    let took = t.elapsed();
    println!(
        "reference workspace: {} files, {} bytes; discovery of {} projects {:.1} ms",
        ws.len(),
        ws.total_bytes(),
        projects.len(),
        took.as_secs_f64() * 1e3
    );
    let names: Vec<&str> = projects.iter().map(|p| p.name.as_str()).collect();
    assert_eq!(names, common::reference_projects());
    for p in &projects {
        let mut by_kind: BTreeMap<(RefKind, &str), usize> = BTreeMap::new();
        for r in &p.references {
            let class = match r.resolution {
                Resolution::Found(_) => "found",
                Resolution::External(_) => "external",
                Resolution::Unlisted => "unlisted",
                _ => "missing",
            };
            *by_kind.entry((r.kind, class)).or_default() += 1;
        }
        println!(
            "{}: {} references {:?}",
            p.name,
            p.references.len(),
            by_kind
        );
        println!(
            "{}: sheets {:?}",
            p.name,
            p.sheets
                .iter()
                .map(|s| (&s.path, s.instances))
                .collect::<Vec<_>>()
        );
        println!("{}: {} files", p.name, p.files(&ws).len());
        assert!(p.unreadable.is_empty(), "{:?}", p.unreadable);
        // Every reference into the workspace resolves; KiCad's own libraries and models are external.
        assert_eq!(missing_list(&ws, &p.name), Vec::<String>::new());
        assert!(
            p.references
                .iter()
                .all(|r| r.resolution != Resolution::Unlisted)
        );
    }
    // Every sub-sheet file of a project folder is in its hierarchy, each listed once.
    for p in &projects {
        let mut sheets: Vec<&str> = p.sheets.iter().map(|s| s.path.as_str()).collect();
        sheets.sort_unstable();
        assert_eq!(sheets, common::sub_sheet_files(&p.name), "{}", p.name);
        assert!(p.sheets.iter().all(|s| s.instances >= 1));
    }
    for p in &projects {
        assert_eq!(
            p.board.as_deref(),
            Some(format!("{0}/{0}.kicad_pcb", p.name).as_str())
        );
        assert_eq!(
            p.symbol_table.as_deref(),
            Some(format!("{}/sym-lib-table", p.name).as_str())
        );
    }
    // Every project uses the shared library folder: a symbol library and a footprint of it.
    for p in &projects {
        let files = p.files(&ws);
        assert!(
            files
                .iter()
                .any(|f| f.starts_with("lib/") && f.ends_with(".kicad_sym"))
        );
        assert!(
            files
                .iter()
                .any(|f| f.starts_with("lib/") && f.ends_with(".kicad_mod"))
        );
    }
}

#[test]
fn reference_project_missing_files_reported_exactly() {
    let Some(mut ws) = common::reference("reference_project_missing_files_reported_exactly") else {
        return;
    };
    // Remove one project footprint file and one project symbol library that the first project uses: every
    // reference that found one of them, and only those, is reported missing with that path.
    let projects = ws.projects();
    let p = &projects[0];
    let found = |r: &metaclaw_kicad_project::Reference| match &r.resolution {
        Resolution::Found(path) => Some(path.clone()),
        _ => None,
    };
    let footprint = p
        .references
        .iter()
        .filter_map(found)
        .find(|f| f.starts_with("lib/") && f.ends_with(".kicad_mod"))
        .expect("a footprint of the project's own library");
    let library = p
        .references
        .iter()
        .filter_map(found)
        .find(|f| f.starts_with("lib/") && f.ends_with(".kicad_sym"))
        .expect("a symbol library of the project's own");
    let removed = [footprint.clone(), library.clone()];
    let want: Vec<String> = p
        .references
        .iter()
        .filter(|r| found(r).is_some_and(|f| removed.contains(&f)))
        .map(|r| {
            format!(
                "{} {} {:?} -> missing {}",
                r.kind.name(),
                r.from,
                r.target,
                found(r).unwrap()
            )
        })
        .collect();
    assert!(want.len() >= 2);
    ws.remove(&footprint).unwrap();
    ws.remove(&library).unwrap();
    let mut got = missing_list(&ws, &p.name);
    let mut want = want;
    got.sort();
    want.sort();
    assert_eq!(got, want);
}
