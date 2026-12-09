//! Feature `parts3d`: the board's closest-match 3D part models through a project session (the code the
//! browser's `KicadProject.board_parts3d` / `board_parts3d_update` run). Part ids are the page ids of the
//! footprints (the ids of `board_scene3d`'s bodies); after board commands the incremental update equals a
//! fresh build, and the scene request does not build the editor.
#![cfg(feature = "parts3d")]

mod common;

use common::{fixture, read};
use metaclaw_kicad_parts3d::{BuildOptions, PartsScene, input_from_board};
use metaclaw_kicad_project::fs as wfs;
use metaclaw_kicad_web::project::{FileSet, ProjectSession, file_set_limits};

fn fixture_session() -> ProjectSession {
    let set = FileSet::new();
    set.put(
        "demo/kicad_saved_small.kicad_pcb",
        read(&fixture("kicad_saved_small.kicad_pcb")),
    )
    .unwrap();
    let name = set.projects().unwrap()[0].name.clone();
    set.open_project(&name, false).unwrap()
}

fn step(s: &ProjectSession, json: serde_json::Value) {
    s.step_json(&json.to_string()).unwrap();
}

#[test]
fn parts3d_ids_are_the_page_ids_and_updates_equal_a_fresh_build() {
    let s = fixture_session();
    let scene = s.board_scene3d().unwrap();
    let a = s.board_parts3d().unwrap();
    assert!(!s.board_editing(), "parts3d() built the editor");
    assert_eq!(a.meta.version, 1);
    assert_eq!(a.meta.counts.parts as usize, a.table.part_item.len());
    // Every footprint body of the scene is a part, by the same id.
    for id in &scene.body_items {
        assert!(a.table.part_item.contains(id), "body {id} has no part");
    }
    // Nothing changed: kind none.
    let d = s.board_parts3d_update().unwrap();
    assert_eq!(d.meta.kind, "none");
    // Move and rotate the first footprint, then delete another: the update brings the same part table as a
    // fresh build of the board at that state.
    let parts = s.board_parts().unwrap();
    assert!(parts.len() >= 2);
    step(
        &s,
        serde_json::json!({ "execute": { "op": "pcb_move", "items": [parts[0].id], "dx": 2.5, "dy": -1 } }),
    );
    step(
        &s,
        serde_json::json!({ "execute": { "op": "pcb_rotate", "items": [parts[0].id], "angle": 90 } }),
    );
    let d = s.board_parts3d_update().unwrap();
    assert_ne!(d.meta.kind, "none");
    let fresh = s.board_parts3d().unwrap();
    assert_eq!(
        d.table.parts, fresh.table.parts,
        "updated part table = fresh build"
    );
    assert_eq!(d.table.part_item, fresh.table.part_item);
    s.undo().unwrap();
    s.undo().unwrap();
    let d = s.board_parts3d_update().unwrap();
    assert_eq!(d.meta.kind, "placement");
}

#[test]
fn update_without_a_scene_is_refused() {
    let s = fixture_session();
    let e = s.board_parts3d_update().unwrap_err();
    assert_eq!(e.kind, metaclaw_kicad_web::ErrorKind::Board);
}

/// A KiCad demo board through a session gives the counts the crate's own reader gives (the classification
/// example's numbers), when KiCad's demos are installed.
#[test]
fn demo_board_counts_match_the_crate() {
    let demos = std::env::var("KICAD_DEMOS")
        .unwrap_or_else(|_| common::demos_dir().to_string_lossy().into_owned());
    let dir = std::path::Path::new(&demos).join("stickhub");
    if !dir.join("StickHub.kicad_pcb").exists() {
        eprintln!("skipped: {} is absent", dir.display());
        return;
    }
    let set = FileSet::new();
    for (p, b) in wfs::read_folder(&dir, &[".git"], &file_set_limits()).unwrap() {
        set.put(&format!("stickhub/{p}"), b).unwrap();
    }
    let name = set.projects().unwrap()[0].name.clone();
    let s = set.open_project(&name, false).unwrap();
    let a = s.board_parts3d().unwrap();
    let doc = metaclaw_kicad::parse_bytes(&read(&dir.join("StickHub.kicad_pcb"))).unwrap();
    let board = metaclaw_kicad_pcb::Board::build(&doc).unwrap();
    let own = PartsScene::build(
        &input_from_board(&board, &|i| i as u32),
        &BuildOptions::default(),
    );
    let b = own.arrays();
    assert_eq!(a.meta.counts.parts, b.meta.counts.parts);
    assert_eq!(a.meta.counts.instances, b.meta.counts.instances);
    assert_eq!(a.table.part_family, b.table.part_family);
    println!(
        "StickHub through the session: {} parts, {} instances",
        a.meta.counts.parts, a.meta.counts.instances
    );
}
