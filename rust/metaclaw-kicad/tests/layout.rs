//! KiCad's layout rules, proved on KiCad-written files: `prettify` reproduces them byte for byte, and nodes
//! inserted or replaced through the edit API get exactly the whitespace KiCad wrote.

mod common;

use std::path::PathBuf;

use metaclaw_kicad::{Layout, NodeId, parse, prettify};

// A hand-edited line in this demo board puts two lists on one line ("(curved_edges no)(filter_ratio 0.9)"),
// and the footprint has a stray ")" after its root; KiCad loads both but would never write them.
const HAND_EDITED: [&str; 2] = [
    "RoyalBlue54L-Feather.kicad_pcb",
    "CONN-SMD_5P-P0.50_HCTL_HC-FPC-05-09-5RLTAG.kicad_mod",
];

fn lf(text: &str) -> String {
    text.replace("\r\n", "\n")
}

fn kicad_written(files: Vec<PathBuf>) -> Vec<(PathBuf, String)> {
    files
        .into_iter()
        .filter(|f| !HAND_EDITED.iter().any(|h| f.ends_with(h)))
        .map(|f| {
            let text = lf(&common::read(&f));
            (f, text)
        })
        .filter(|(_, t)| common::written_by_kicad8(t))
        .collect()
}

#[test]
fn prettify_reproduces_kicad_written_files() {
    let s = common::corpus();
    let mut files: Vec<PathBuf> = [s.demo_designs, s.demo_libraries].concat();
    let demos = files.len();
    files.extend(common::fixture_files().into_iter().filter(|f| {
        f.file_name()
            .is_some_and(|n| n.to_string_lossy().starts_with("kicad_saved"))
    }));
    let checked = kicad_written(files);
    for (file, text) in &checked {
        let out = prettify(text, "\n");
        assert!(
            out.trim_end() == text.trim_end(),
            "{}: prettify differs",
            file.display()
        );
    }
    println!(
        "prettify: {} KiCad-written files identical ({} of them from KiCad's demos, {} hand-edited files left out)",
        checked.len(),
        checked.len().saturating_sub(2),
        HAND_EDITED.len()
    );
    if demos > 0 {
        assert!(checked.len() > 100);
    } else {
        common::skip(
            "prettify over KiCad's demos",
            "demos folder absent; fixtures only",
        );
    }
}

/// Insert an unformatted copy of every list before the original (through `insert_child` with KiCad layout),
/// compare the two texts, and revert. Returns the number of lists checked.
fn planner_on(text: &str, name: &str) -> usize {
    let mut doc = parse(text).unwrap();
    let mut checked = 0;
    let mut stack: Vec<NodeId> = vec![doc.root()];
    while let Some(list) = stack.pop() {
        let children = doc.children(list);
        for (index, &child) in children.iter().enumerate() {
            if !doc.is_list(child) {
                continue;
            }
            let want = doc.print_node(child);
            let copy = common::compact(&mut doc, child);
            let mut change = doc.insert_child(list, index, copy, Layout::Kicad).unwrap();
            let got = doc.print_node(copy);
            assert!(
                got == want,
                "{name}: child {index} of ({}) laid out differently:\n--- KiCad\n{want}\n--- planner\n{got}",
                doc.head(list).unwrap_or("")
            );
            doc.revert(&mut change).unwrap();
            checked += 1;
            stack.push(child);
        }
    }
    assert!(
        doc.print() == text,
        "{name}: reverting every insertion did not restore the file"
    );
    checked
}

#[test]
fn planner_gives_inserted_nodes_kicads_whitespace() {
    let mut files: Vec<(String, String)> = Vec::new();
    for f in common::fixture_files() {
        let n = f.file_name().unwrap().to_string_lossy().into_owned();
        if n.starts_with("kicad_saved") {
            files.push((n, lf(&common::read(&f))));
        }
    }
    let sample = [
        "complex_hierarchy.kicad_pcb",
        "complex_hierarchy.kicad_sch",
        "ecc83-pp.kicad_pcb",
        "video.kicad_sch",
        "esvideo.kicad_sch",
    ];
    let demo: Vec<PathBuf> = common::corpus()
        .demo_designs
        .into_iter()
        .filter(|f| sample.iter().any(|s| f.ends_with(s)))
        .collect();
    let demo_count = demo.len();
    let fixtures = files.len();
    for (f, text) in kicad_written(demo) {
        files.push((f.file_name().unwrap().to_string_lossy().into_owned(), text));
    }
    let mut lists = 0;
    let mut demo_lists = 0;
    for (k, (name, text)) in files.iter().enumerate() {
        let n = planner_on(text, name);
        lists += n;
        if k >= fixtures {
            demo_lists += n;
        }
    }
    println!(
        "layout planner: {lists} lists in {} files laid out exactly as KiCad wrote them ({demo_lists} lists in {demo_count} KiCad demo files)",
        files.len()
    );
    assert!(lists > 500);
    if demo_count == 0 {
        common::skip(
            "planner over KiCad's demos",
            "demos folder absent; fixtures only",
        );
    }
}

#[test]
fn reference_board_items_rebuilt_from_unformatted_copies_leave_the_file_unchanged() {
    let board = common::reference_board();
    if !board.exists() {
        common::skip("reference board rebuild", "reference board absent");
        return;
    }
    let text = common::read(&board);
    let mut doc = parse(text.as_str()).unwrap();
    let root = doc.root();
    let mut replaced = 0;
    let mut index = 1;
    while index < doc.len(root) {
        let child = doc.child(root, index).unwrap();
        if doc.is_list(child) {
            let copy = common::compact(&mut doc, child);
            let _kept_applied = doc.replace_child(root, index, copy, Layout::Kicad).unwrap();
            replaced += 1;
        }
        index += 50;
    }
    assert!(doc.print() == text, "reference board changed");
    println!("reference board: {replaced} items rebuilt from unformatted copies, file identical");
}
