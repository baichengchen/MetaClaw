//! The reference board: parse, print, zone points and memory. Measured numbers are printed; the bounds are
//! generous so a loaded machine or a debug build passes, while a regression to one node per number fails
//! the memory bound. Run with `--release` for the numbers worth reporting.

mod common;

use std::time::Instant;

use metaclaw_kicad::{BOARD_DECIMALS, NodeId, parse};

fn ms(t: Instant) -> f64 {
    t.elapsed().as_secs_f64() * 1000.0
}

#[test]
fn the_reference_board_parses_prints_and_decodes_its_zone_points_within_bounds() {
    let board = common::reference_board();
    if !board.exists() {
        common::skip("reference board performance", "reference board absent");
        return;
    }
    let text = common::read(&board);
    let size = text.len();
    let mut best = (f64::MAX, f64::MAX);
    let mut doc = None;
    for _ in 0..3 {
        let t = Instant::now();
        let d = parse(text.as_str()).unwrap();
        let parse_ms = ms(t);
        let t = Instant::now();
        let out = d.print();
        let print_ms = ms(t);
        assert!(out == text);
        best = (best.0.min(parse_ms), best.1.min(print_ms));
        doc = Some(d);
    }
    let mut doc = doc.unwrap();
    let (parse_ms, print_ms) = best;
    let root = doc.root();
    let top = doc.len(root);
    let heap_after_parse = doc.heap_bytes();

    let t = Instant::now();
    let (mut points, mut lists) = (0usize, 0usize);
    let zones: Vec<NodeId> = doc.lists_with_head(root, "zone").collect();
    for &zone in &zones {
        for holder in doc
            .find_lists(zone, "polygon")
            .into_iter()
            .chain(doc.find_lists(zone, "filled_polygon"))
        {
            let Some(pts) = doc.find_list(holder, "pts") else {
                continue;
            };
            points += doc.read_points(pts).unwrap().count();
            lists += 1;
            assert!(doc.is_lazy(pts));
        }
    }
    let points_ms = ms(t);
    let heap_after_points = doc.heap_bytes();

    // One edit, then print again.
    let fp = doc.find_list(root, "footprint").unwrap();
    let at = doc.find_list(fp, "at").unwrap();
    let x = doc.f64_at(at, 1).unwrap();
    let mut change = doc
        .set_number_at(at, 1, x + 1.27, Some(BOARD_DECIMALS))
        .unwrap();
    let t = Instant::now();
    let edited = doc.print();
    let print_edited_ms = ms(t);
    assert_ne!(edited, text);
    doc.revert(&mut change).unwrap();
    let t = Instant::now();
    let bytes = doc.serialize();
    let serialize_ms = ms(t);
    assert!(bytes == text.as_bytes());

    // Everything except point lists, then everything.
    let t = Instant::now();
    let mut stack = vec![root];
    let mut nodes = 0usize;
    while let Some(n) = stack.pop() {
        nodes += 1;
        if doc.is_list(n) && !doc.has_head(n, "pts") {
            stack.extend(doc.children(n));
        }
    }
    let structure_ms = ms(t);
    let heap_structure = doc.heap_bytes();
    let t = Instant::now();
    let r = doc.root();
    doc.expand(r);
    let expand_ms = ms(t);
    let heap_all = doc.heap_bytes();
    let all_nodes = doc.node_count();
    assert!(doc.print() == text);

    let mb = |b: usize| b as f64 / 1048576.0;
    println!(
        "reference board {:.1} MB, {top} top-level items: parse {parse_ms:.1} ms (root read), print {print_ms:.1} ms, \
         print after an edit {print_edited_ms:.1} ms, serialize after revert {serialize_ms:.1} ms; \
         heap after parse {:.1} MB ({:.2} x file); {points} points in {lists} zone point lists read in {points_ms:.1} ms \
         (heap {:.1} MB); every node but point lists ({nodes} nodes) {structure_ms:.0} ms, heap {:.1} MB; \
         everything ({all_nodes} nodes) {expand_ms:.0} ms, heap {:.1} MB",
        mb(size),
        mb(heap_after_parse),
        heap_after_parse as f64 / size as f64,
        mb(heap_after_points),
        mb(heap_structure),
        mb(heap_all),
    );
    // Every zone point list read (a routed board has its fills; an unrouted one its outlines only).
    assert!(lists == 0 || points >= lists);
    assert!(heap_after_parse as f64 <= 3.0 * size as f64);
    assert!(parse_ms < 3000.0);
    assert!(print_ms < 1000.0);
    assert!(points_ms < 5000.0);
}
