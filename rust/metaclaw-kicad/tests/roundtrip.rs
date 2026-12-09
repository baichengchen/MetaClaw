//! print(parse(t)) == t for every KiCad s-expression file of the corpus, lazily and with every list
//! materialised and printed from its nodes.

mod common;

use std::path::PathBuf;

use metaclaw_kicad::parse;

/// Round-trips each file twice (lazy, then fully expanded); returns (files, bytes, lists, files with text
/// after the root).
fn round_trip(files: &[PathBuf], expand: bool) -> (usize, usize, usize, Vec<String>) {
    let mut bytes = 0;
    let mut lists = 0;
    let mut trailing = Vec::new();
    for file in files {
        let text = common::read(file);
        let mut doc = parse(text.as_str()).unwrap_or_else(|e| panic!("{}: {e}", file.display()));
        assert!(
            doc.print() == text,
            "{}: lazy print differs",
            file.display()
        );
        assert!(
            doc.serialize() == text.as_bytes(),
            "{}: serialize differs",
            file.display()
        );
        if expand {
            let root = doc.root();
            lists += common::expand_all(&mut doc, root);
            assert!(
                doc.print() == text,
                "{}: materialised print differs",
                file.display()
            );
        }
        if doc.has_trailing_text() {
            trailing.push(file.file_name().unwrap().to_string_lossy().into_owned());
        }
        bytes += text.len();
    }
    (files.len(), bytes, lists, trailing)
}

fn group(name: &str, files: &[PathBuf]) {
    if files.is_empty() {
        common::skip(name, "no files (corpus folder absent)");
        return;
    }
    let (n, bytes, lists, trailing) = round_trip(files, true);
    println!(
        "{name}: {n} files, {:.1} MB, {lists} lists, all identical lazily and materialised{}",
        bytes as f64 / 1048576.0,
        if trailing.is_empty() {
            String::new()
        } else {
            format!("; text after the root kept in {}", trailing.join(", "))
        }
    );
}

#[test]
fn fixtures_round_trip() {
    let files = common::fixture_files();
    assert!(files.len() >= 6, "fixtures missing: {files:?}");
    let (n, bytes, lists, _) = round_trip(&files, true);
    println!("fixtures: {n} files, {bytes} bytes, {lists} lists identical");
}

#[test]
fn reference_designs_round_trip() {
    group(
        "reference project schematics and boards",
        &common::corpus().reference_designs,
    );
}

#[test]
fn reference_libraries_round_trip() {
    group(
        "reference project symbol and footprint libraries",
        &common::corpus().reference_libraries,
    );
}

#[test]
fn library_tables_round_trip() {
    group("library tables", &common::corpus().tables);
}

#[test]
fn kicad_demo_designs_round_trip() {
    group(
        "KiCad demos' schematics and boards",
        &common::corpus().demo_designs,
    );
}

#[test]
fn kicad_demo_libraries_round_trip() {
    group(
        "KiCad demos' symbol and footprint libraries",
        &common::corpus().demo_libraries,
    );
}

#[test]
fn whole_corpus_count() {
    let s = common::corpus();
    let all: Vec<PathBuf> = [
        s.reference_designs,
        s.reference_libraries,
        s.tables,
        s.demo_designs,
        s.demo_libraries,
    ]
    .concat();
    if all.is_empty() {
        common::skip("whole corpus", "no corpus folder present");
        return;
    }
    let (n, bytes, _, _) = round_trip(&all, false);
    println!(
        "whole corpus: {n} KiCad s-expression files, {:.1} MB, print(parse(t)) == t for every one",
        bytes as f64 / 1048576.0
    );
}
