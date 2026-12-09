//! Independent review tests: number writer extremes, deep nesting through every edit path, corrupted real
//! files through every read and edit, random edits each followed at once by its inverse on all real files,
//! lazy point lists edited inside and around their spans on a board with zone fills, the fast point reader against an
//! independent reading of every `pts` list of that board, and a toy derived-data consumer that follows
//! the change journal through random execute / undo / redo / group / failure sequences of a session.

mod common;

use std::collections::BTreeMap;
use std::path::PathBuf;

use metaclaw_kicad::*;

/// mulberry32, so a failure names a seed that reproduces it.
struct Rng(u32);
impl Rng {
    fn next(&mut self) -> f64 {
        self.0 = self.0.wrapping_add(0x6d2b79f5);
        let mut t = self.0;
        t = (t ^ (t >> 15)).wrapping_mul(t | 1);
        t ^= t.wrapping_add((t ^ (t >> 7)).wrapping_mul(t | 61));
        f64::from(t ^ (t >> 14)) / 4294967296.0
    }
    fn below(&mut self, n: usize) -> usize {
        ((self.next() * n as f64) as usize).min(n.saturating_sub(1))
    }
    fn byte(&mut self) -> u8 {
        (self.next() * 256.0) as u8
    }
}

/// A random list reached by a random walk from `top` (only lists on the walk are materialised).
fn random_list(doc: &Document, top: NodeId, rng: &mut Rng) -> NodeId {
    let mut at = top;
    loop {
        if at != top && rng.next() < 0.35 {
            return at;
        }
        let lists: Vec<NodeId> = doc.child_lists(at).collect();
        if lists.is_empty() {
            return at;
        }
        at = lists[rng.below(lists.len())];
    }
}

/// Every list below `top` materialised (iteratively), with every read made on the way.
fn read_everything(doc: &Document, top: NodeId) -> usize {
    let mut stack = vec![top];
    let mut nodes = 0;
    while let Some(n) = stack.pop() {
        nodes += 1;
        if doc.is_atom(n) {
            let _ = (doc.raw(n), doc.value(n), doc.is_quoted(n));
            continue;
        }
        let _ = (doc.head(n), doc.span_text(n), doc.close_ws(n));
        if doc.has_head(n, "pts") {
            let _ = doc.read_points(n);
        }
        for k in 0..doc.len(n) {
            let _ = (doc.f64_at(n, k), doc.i64_at(n, k), doc.str_at(n, k));
        }
        // describe_path counts same-head siblings on every level (meant for error messages): sample it.
        if nodes % 997 == 1 {
            let _ = doc.describe_path(n);
        }
        stack.extend(doc.children(n));
    }
    nodes
}

fn small_real_files() -> Vec<PathBuf> {
    let s = common::corpus();
    let mut files: Vec<PathBuf> = [s.reference_designs, s.reference_libraries, s.tables]
        .concat()
        .into_iter()
        .filter(|f| std::fs::metadata(f).is_ok_and(|m| m.len() < 2_000_000))
        .collect();
    for name in [
        "kicad_saved_small.kicad_pcb",
        "kicad_saved_usb.kicad_sch",
        "usb_sheet.kicad_sch",
        "switches.kicad_sym",
        "USB_C_Receptacle_GCT_USB4105_16P_TopMnt_Horizontal_HC.kicad_mod",
    ] {
        files.push(common::fixtures().join(name));
    }
    files
}

// ----------------------------------------------------------------------------------------------- numbers

#[test]
fn numbers_too_large_for_the_grid_are_written_unrounded_not_as_inf() {
    // Before the review, scaling f64::MAX to the board grid overflowed and "inf" was written.
    for v in [f64::MAX, -f64::MAX] {
        // printf("%.10g") rounds f64::MAX up past the largest double, as KiCad's writer would.
        assert_eq!(
            format_kicad_number(v, Some(BOARD_DECIMALS))
                .unwrap()
                .trim_start_matches('-'),
            "1.797693135e+308"
        );
    }
    for v in [1e303, -3.5e305, 1.5e308] {
        let text = format_kicad_number(v, Some(BOARD_DECIMALS)).unwrap();
        let back: f64 = text.parse().unwrap();
        assert!(back.is_finite(), "{v:e} written as {text}");
        assert_eq!(text, format_kicad_number(v, None).unwrap());
    }
    // A grid finer than f64 can hold, or an absurd one (u32::MAX once wrapped to -1 decimals), is no grid.
    assert_eq!(
        format_kicad_number(0.123456789, Some(u32::MAX)).unwrap(),
        "0.123456789"
    );
    assert_eq!(format_kicad_number(0.5, Some(400)).unwrap(), "0.5");
    assert_eq!(format_kicad_number(12.3456, Some(0)).unwrap(), "12");
    // Every value the writer gives reads back finite and writes identically again.
    let mut rng = Rng(7);
    for _ in 0..20_000 {
        let e = (rng.next() * 40.0 - 20.0) as i32;
        let v = (rng.next() - 0.5) * 10f64.powi(e);
        for d in [None, Some(BOARD_DECIMALS), Some(SCHEMATIC_DECIMALS)] {
            let text = format_kicad_number(v, d).unwrap();
            let back: f64 = text.parse().unwrap();
            assert_eq!(format_kicad_number(back, d).unwrap(), text, "{v:e} {d:?}");
            assert!(is_atom_token(&text));
        }
    }
}

// ----------------------------------------------------------------------------------------------- nesting

#[test]
fn deeply_nested_edited_trees_clone_lay_out_and_revert_without_overflowing_the_stack() {
    // 10,000 levels; before the review clone_node, the planner's column walk and its read-back recursed
    // once per level and overflowed the stack.
    let depth = 10_000;
    let text = format!("(r (k 1) {}x{})", "(a ".repeat(depth), ")".repeat(depth));
    let mut doc = parse(text.as_str()).unwrap();
    let r = doc.root();
    doc.expand(r);
    assert_eq!(doc.print(), text);
    let deep = doc.child(r, 2).unwrap();
    let copy = doc.clone_node(deep).unwrap();
    assert_eq!(doc.print_bare(copy), doc.print_bare(deep));
    // Inserting after the deep sibling walks back over its printed text; Kicad layout reads the copy back.
    let mut changes = Vec::new();
    changes.push(doc.insert_child(r, 3, copy, Layout::Kicad).unwrap());
    let small = doc.build(&Sx::list("k", [Sx::int(2)])).unwrap();
    changes.push(doc.append_child(r, small, Layout::Kicad).unwrap());
    let copy2 = doc.clone_node(deep).unwrap();
    changes.push(doc.replace_child(r, 1, copy2, Layout::Kicad).unwrap());
    let edited = doc.print();
    assert!(parse(edited.as_str()).is_ok());
    for c in changes.iter_mut().rev() {
        doc.revert(c).unwrap();
    }
    assert_eq!(doc.print(), text);
    for c in changes.iter_mut() {
        doc.apply(c).unwrap();
    }
    assert_eq!(doc.print(), edited);
}

// ----------------------------------------------------------------------------------------------- corruption

fn corrupt(text: &[u8], rng: &mut Rng) -> Vec<u8> {
    let mut b = text.to_vec();
    const NASTY: &[u8] = b"()\"\\ \n\t\r\x00\xffxy0-.#";
    let edits = 1 + rng.below(4);
    for _ in 0..edits {
        if b.is_empty() {
            break;
        }
        let at = rng.below(b.len());
        match rng.below(6) {
            0 => b.truncate(at),
            1 => b[at] = NASTY[rng.below(NASTY.len())],
            2 => b[at] = rng.byte(),
            3 => {
                b.remove(at);
            }
            4 => {
                let end = (at + rng.below(64)).min(b.len());
                let piece = b[at..end].to_vec();
                let to = rng.below(b.len());
                b.splice(to..to, piece);
            }
            _ => b.insert(at, NASTY[rng.below(NASTY.len())]),
        }
    }
    b
}

/// Parse, read everything, make a few edits and revert them; the text of anything accepted must print back
/// unchanged and every refusal must be an error, never a panic.
fn torture(bytes: &[u8], rng: &mut Rng) -> bool {
    let mut doc = match parse_bytes(bytes) {
        Ok(d) => d,
        Err(e) => {
            assert!(
                e.offset <= bytes.len(),
                "offset {} past {}",
                e.offset,
                bytes.len()
            );
            return false;
        }
    };
    let text = std::str::from_utf8(bytes).unwrap();
    assert!(doc.print() == text);
    let r = doc.root();
    read_everything(&doc, r);
    assert!(doc.print() == text);
    let mut changes = Vec::new();
    for _ in 0..6 {
        let l = random_list(&doc, r, rng);
        let n = doc.len(l);
        let result = match rng.below(5) {
            0 => match (0..n).find(|&k| doc.atom_at(l, k).is_some()) {
                Some(k) => doc.set_number_at(l, k, rng.next() * 100.0, Some(6)),
                None => continue,
            },
            1 => {
                let node = doc
                    .build(&Sx::list("xy", [Sx::num(1.0), Sx::num(2.0)]))
                    .unwrap();
                doc.insert_child(l, rng.below(n + 1), node, Layout::Kicad)
            }
            2 if n > 0 => doc.remove_child(l, rng.below(n)),
            3 if n > 0 => {
                let other = random_list(&doc, r, rng);
                match doc.clone_node(other) {
                    Ok(c) => doc.replace_child(l, rng.below(n), c, Layout::Kicad),
                    Err(e) => Err(e),
                }
            }
            _ => doc
                .parse_node("(pts (xy 0 0) (arc (start 1 1) (mid 2 2) (end 3 3)))")
                .and_then(|p| doc.insert_child(l, rng.below(n + 1), p, Layout::Keep)),
        };
        if let Ok(c) = result {
            changes.push(c);
        }
    }
    let edited = doc.print();
    assert!(
        parse(edited.as_str()).is_ok(),
        "edited text no longer parses"
    );
    for c in changes.iter_mut().rev() {
        doc.revert(c).unwrap();
    }
    assert!(doc.print() == text);
    assert!(doc.serialize() == bytes);
    true
}

#[test]
fn corrupted_real_files_are_refused_with_an_offset_or_read_and_edited_without_panic() {
    let mut files = small_real_files();
    files.retain(|f| std::fs::metadata(f).is_ok_and(|m| m.len() < 300_000));
    let mut rng = Rng(2026);
    let (mut accepted, mut refused) = (0usize, 0usize);
    for f in &files {
        let bytes = std::fs::read(f).unwrap();
        for _ in 0..12 {
            let bad = corrupt(&bytes, &mut rng);
            if torture(&bad, &mut rng) {
                accepted += 1;
            } else {
                refused += 1;
            }
        }
        // Every prefix at 37 points along the file.
        for k in 1..37 {
            let cut = bytes.len() * k / 37;
            if torture(&bytes[..cut], &mut rng) {
                accepted += 1;
            } else {
                refused += 1;
            }
        }
    }
    // Pure noise and pathological shapes.
    for seed in 0..400u32 {
        let mut r = Rng(seed);
        let len = r.below(300);
        let noise: Vec<u8> = (0..len)
            .map(|_| {
                if r.next() < 0.5 {
                    b"(()\" \\x"[r.below(7)]
                } else {
                    r.byte()
                }
            })
            .collect();
        if torture(&noise, &mut rng) {
            accepted += 1;
        } else {
            refused += 1;
        }
    }
    for odd in [
        &b"(a \"\\"[..],
        b"(a \"x\\\"",
        b"(a b\"c) d\")",
        b"(pts (xy 1 2) (arc (start 1 2) (mid 3) (end 5 6)))",
        b"(pts (xy nan inf) (xy 1e400 2))",
        b"(\xef\xbb\xbf)",
        b"\xef\xbb\xbf\xef\xbb\xbf(a)",
        b"#\n#\n(a)#",
        b"(a)(b)",
        b"((((((((",
        b"))))",
        b"()",
    ] {
        if torture(odd, &mut rng) {
            accepted += 1;
        } else {
            refused += 1;
        }
    }
    println!(
        "corruption: {} files, {accepted} corrupted texts accepted (read, edited, reverted), {refused} refused with an offset",
        files.len()
    );
    assert!(accepted > 100 && refused > 100);
}

// ----------------------------------------------------------------------------------------------- inverses

const NASTY_STRINGS: [&str; 6] = [
    "R1",
    "Ω µ é \u{1F600}",
    "quote \" backslash \\ newline \n cr \r tab \t",
    "",
    "(not a list)",
    "\\303\\251 literal",
];

/// One random edit; returns the change, or `None` when it was refused (which must leave the text alone).
fn random_change(doc: &mut Document, rng: &mut Rng) -> Option<Change> {
    let r = doc.root();
    let l = random_list(doc, r, rng);
    let n = doc.len(l);
    let layout = [Layout::Kicad, Layout::Keep, Layout::Verbatim][rng.below(3)];
    let atoms: Vec<usize> = (1..n).filter(|&k| doc.atom_at(l, k).is_some()).collect();
    let before = doc.print();
    let result = match rng.below(9) {
        0 if !atoms.is_empty() => {
            let k = atoms[rng.below(atoms.len())];
            let v = (rng.next() - 0.5) * 1000.0;
            let c = doc.set_number_at(l, k, v, Some(BOARD_DECIMALS));
            if c.is_ok() {
                let want = format_kicad_number(v, Some(BOARD_DECIMALS)).unwrap();
                assert_eq!(doc.raw(doc.child(l, k).unwrap()), Some(want.as_str()));
                let back = doc.f64_at(l, k).unwrap();
                assert!((back - v).abs() <= 5e-7, "{back} vs {v}");
            }
            c
        }
        1 if !atoms.is_empty() => {
            let k = atoms[rng.below(atoms.len())];
            let s = NASTY_STRINGS[rng.below(NASTY_STRINGS.len())];
            let c = doc.set_string_at(l, k, s);
            if c.is_ok() {
                assert_eq!(doc.str_at(l, k).as_deref(), Some(s));
            }
            c
        }
        2 => {
            let node = doc
                .build(&Sx::list(
                    "property",
                    [
                        Sx::str("Name"),
                        Sx::str(NASTY_STRINGS[rng.below(6)]),
                        Sx::list("at", [Sx::num(1.5), Sx::num(-2.25), Sx::int(90)]),
                    ],
                ))
                .unwrap();
            doc.insert_child(l, rng.below(n + 1), node, layout)
        }
        3 if n > 0 => doc.remove_child(l, rng.below(n)),
        4 if n > 0 => {
            let other = random_list(doc, r, rng);
            let c = doc.clone_node(other).unwrap();
            doc.replace_child(l, rng.below(n), c, layout)
        }
        5 if l != r => {
            let to = random_list(doc, r, rng);
            let index = rng.below(doc.len(to) + 1);
            let from = doc.parent(l).unwrap();
            let k = doc.index_of(l).unwrap();
            let to_len = doc.len(to);
            let to_index = if to == from {
                index.min(to_len - 1)
            } else {
                index
            };
            doc.move_child(from, k, to, to_index, layout)
        }
        6 => {
            let other = random_list(doc, r, rng);
            let text = doc.print_node(other);
            let node = doc.parse_node(&text).unwrap();
            doc.insert_child(l, rng.below(n + 1), node, layout)
        }
        7 if doc.has_head(l, "pts") => match doc.read_points(l) {
            Ok(mut p) => {
                for c in p.coords.iter_mut() {
                    *c += 0.001;
                }
                let node = doc.pts_node_like(l, &p, Some(BOARD_DECIMALS)).unwrap();
                doc.replace_node(l, node, Layout::Keep)
            }
            Err(_) => return None,
        },
        8 if n > 0 => {
            let c = doc.child(l, rng.below(n)).unwrap();
            if doc.is_atom(c) {
                doc.set_symbol(c, "sym")
            } else {
                return None;
            }
        }
        _ => return None,
    };
    match result {
        Ok(c) => Some(c),
        Err(_) => {
            assert!(doc.print() == before, "a refused edit changed the text");
            None
        }
    }
}

fn inverse_walk(text: &str, seed: u32, steps: usize) -> usize {
    let mut rng = Rng(seed);
    let mut doc = parse(text).unwrap();
    let mut changes = Vec::new();
    let mut prints = vec![text.to_string()];
    for _ in 0..steps {
        let before = prints.last().unwrap().clone();
        let Some(mut c) = random_change(&mut doc, &mut rng) else {
            continue;
        };
        let after = doc.print();
        // The edit's own inverse restores the exact bytes; applying it again gives the edit's bytes.
        doc.revert(&mut c).unwrap();
        assert!(doc.print() == before, "seed {seed}: revert of one edit");
        doc.apply(&mut c).unwrap();
        assert!(doc.print() == after, "seed {seed}: re-apply of one edit");
        // The edited text reads as KiCad's lexer would and prints back.
        let reread = parse(after.as_str()).expect("edited text parses");
        assert!(reread.print() == after);
        changes.push(c);
        prints.push(after);
    }
    // Unwinding step by step passes through every earlier text.
    for (k, c) in changes.iter_mut().enumerate().rev() {
        doc.revert(c).unwrap();
        assert!(
            doc.print() == prints[k],
            "seed {seed}: unwinding to step {k}"
        );
    }
    assert!(doc.serialize() == text.as_bytes());
    assert!(doc.is_untouched() && !doc.is_dirty());
    changes.len()
}

#[test]
fn every_random_edit_is_undone_by_its_own_inverse_on_every_small_real_file() {
    let files = small_real_files();
    let mut edits = 0;
    for (k, f) in files.iter().enumerate() {
        let text = common::read(f);
        let steps = if text.len() > 500_000 { 12 } else { 30 };
        edits += inverse_walk(&text, 1000 + k as u32, steps);
    }
    for seed in 0..40 {
        let text = common::read(&common::fixtures().join("kicad_saved_small.kicad_pcb"));
        edits += inverse_walk(&text, seed, 40);
    }
    println!(
        "inverses: {edits} random edits on {} files, each reverted and re-applied at once, then unwound through every earlier text",
        files.len()
    );
}

#[test]
fn edits_on_the_reference_boards_are_undone_by_their_inverses() {
    let boards = common::reference_boards();
    if boards.is_empty() {
        common::skip("reference board inverses", "reference boards absent");
        return;
    }
    let mut edits = 0;
    for (k, b) in boards.iter().enumerate() {
        edits += inverse_walk(&common::read(b), 77 + k as u32, 10);
    }
    println!("inverses: {edits} random edits on the reference boards, each undone exactly");
}

// ----------------------------------------------------------------------------------------------- lazy lists

fn diff_window(a: &str, b: &str) -> (usize, usize, usize) {
    let (a, b) = (a.as_bytes(), b.as_bytes());
    let p = a.iter().zip(b).take_while(|(x, y)| x == y).count();
    let max_s = a.len().min(b.len()) - p;
    let s = a
        .iter()
        .rev()
        .zip(b.iter().rev())
        .take(max_s)
        .take_while(|(x, y)| x == y)
        .count();
    (p, a.len() - p - s, b.len() - p - s)
}

#[test]
fn filled_board_point_lists_edited_inside_and_around_their_lazy_spans() {
    let path = common::filled_board();
    if !path.exists() {
        common::skip(
            "filled-board lazy lists",
            "no board with zone fills present",
        );
        return;
    }
    let text = common::read(&path);
    let mut doc = parse(text.as_str()).unwrap();
    let r = doc.root();
    let zones: Vec<NodeId> = doc
        .lists_with_head(r, "zone")
        .filter(|&z| doc.find_list(z, "filled_polygon").is_some())
        .collect();
    assert!(zones.len() > common::FILLED_ZONES);
    let mut changes: Vec<Change> = Vec::new();
    let mut checked = 0;
    for &zone in zones.iter().step_by(zones.len() / 5).take(5) {
        let fill = doc.find_list(zone, "filled_polygon").unwrap();
        let pts = doc.find_list(fill, "pts").unwrap();
        assert!(doc.is_lazy(pts), "finding a point list must not read it");
        let span = doc.source_range(pts).unwrap();
        let lazy_points = doc.read_points(pts).unwrap();
        assert!(doc.is_lazy(pts), "the fast reader must not materialise");
        // An atom just before the lazy span (the layer of the fill) changes; the span stays lazy and verbatim.
        let layer = doc.find_list(fill, "layer").unwrap();
        let before = doc.print();
        // Where the span is in the current text (earlier zones' edits moved it).
        let at = before.find(&text[span.clone()]).unwrap();
        let c = doc.set_string_at(layer, 1, "In1.Cu").unwrap();
        assert!(doc.is_lazy(pts));
        let (p, old, new) = diff_window(&before, &doc.print());
        assert!(p < at && old <= 6 && new <= 8, "{p} {old} {new}");
        changes.push(c);
        // A node inserted right before and right after the lazy span.
        let k = doc.index_of(pts).unwrap();
        let node = doc.build(&Sx::list("island", [])).unwrap();
        changes.push(doc.insert_child(fill, k, node, Layout::Kicad).unwrap());
        let node = doc.build(&Sx::list("island", [])).unwrap();
        changes.push(doc.insert_child(fill, k + 2, node, Layout::Kicad).unwrap());
        assert!(doc.is_lazy(pts));
        assert_eq!(doc.span_text(pts), Some(&text[span.clone()]));
        // One number inside the span: only its bytes change, the reader sees the new value.
        let n = doc.len(pts);
        let xy = doc.child(pts, n / 2).unwrap();
        assert!(doc.has_head(xy, "xy"));
        let materialised: Vec<f64> = (1..n)
            .flat_map(|k| {
                let e = doc.child(pts, k).unwrap();
                [doc.f64_at(e, 1).unwrap(), doc.f64_at(e, 2).unwrap()]
            })
            .collect();
        assert_eq!(materialised, lazy_points.coords);
        let before = doc.print();
        let at = before.find(&text[span.clone()]).unwrap();
        let c = doc
            .set_number_at(xy, 1, 1234.5, Some(BOARD_DECIMALS))
            .unwrap();
        let after = doc.print();
        let (p, old, new) = diff_window(&before, &after);
        assert!(
            p > at && p < at + span.len() && old <= 12 && new <= 6,
            "{p} {old} {new}"
        );
        let edited = doc.read_points(pts).unwrap();
        assert_eq!(edited.coords[2 * (n / 2 - 1)], 1234.5);
        assert_eq!(edited.count(), lazy_points.count());
        changes.push(c);
        // Print after partial materialisation of many other lists changes nothing.
        let mut rng = Rng(checked as u32);
        for _ in 0..200 {
            random_list(&doc, r, &mut rng);
        }
        assert!(doc.print() == after);
        checked += 1;
    }
    // A lazy point list replaced by a built one (inserted with Layout::Keep) and by a clone of itself: a zone the
    // loop above did not edit (from the middle on), so its list is still lazy.
    let step = zones.len() / 5;
    let edited: Vec<usize> = (0..5).map(|k| k * step).collect();
    let pick = (zones.len() / 2..zones.len())
        .chain(0..zones.len() / 2)
        .find(|i| !edited.contains(i))
        .expect("more filled zones than the five edited");
    let zone = zones[pick];
    let fill = doc.find_list(zone, "filled_polygon").unwrap();
    let pts = doc.find_list(fill, "pts").unwrap();
    let mut points = doc.read_points(pts).unwrap();
    for c in points.coords.iter_mut() {
        *c += 0.0005;
    }
    let built = doc
        .pts_node_like(pts, &points, Some(BOARD_DECIMALS))
        .unwrap();
    let c = doc.replace_node(pts, built, Layout::Keep).unwrap();
    assert!(doc.is_lazy(built));
    let back = doc.read_points(built).unwrap();
    for (a, b) in back.coords.iter().zip(&points.coords) {
        assert!((a - b).abs() <= 5e-7);
    }
    changes.push(c);
    let edited = doc.print();
    assert!(parse(edited.as_str()).is_ok());
    for c in changes.iter_mut().rev() {
        doc.revert(c).unwrap();
    }
    assert!(doc.print() == text);
    assert!(doc.serialize() == text.as_bytes());
    assert!(doc.is_lazy(pts) || doc.is_pristine(pts));
    for c in changes.iter_mut() {
        doc.apply(c).unwrap();
    }
    assert!(doc.print() == edited);
    println!(
        "filled-board lazy lists: {checked} filled zones edited inside and around their lazy point lists, one replaced by a built list; reverted to the original bytes and replayed"
    );
}

/// The numbers of a `pts` span read with no knowledge of the tree: every token that parses as a number.
fn naive_numbers(span: &str) -> Vec<f64> {
    span.split(|c: char| c.is_whitespace() || c == '(' || c == ')')
        .filter_map(|t| t.parse::<f64>().ok())
        .collect()
}

#[test]
fn the_fast_reader_equals_an_independent_reading_of_every_pts_list_of_a_filled_board() {
    let path = common::filled_board();
    if !path.exists() {
        common::skip("filled-board pts", "no board with zone fills present");
        return;
    }
    let text = common::read(&path);
    let doc = parse(text.as_str()).unwrap();
    // Find every pts list by heads only (point lists themselves are never materialised here).
    let mut stack = vec![doc.root()];
    let mut pts = Vec::new();
    while let Some(n) = stack.pop() {
        if doc.has_head(n, "pts") {
            pts.push(n);
            continue;
        }
        stack.extend(doc.child_lists(n));
    }
    let (mut entries, mut arcs) = (0usize, 0usize);
    for &p in &pts {
        assert!(doc.is_lazy(p));
        let fast = doc.read_points(p).unwrap();
        let span = doc.span_text(p).unwrap();
        assert_eq!(fast.coords, naive_numbers(span), "{}", doc.describe_path(p));
        // The same through the materialised nodes.
        let mut nodes = Vec::new();
        for e in doc.child_lists(p) {
            if doc.has_head(e, "xy") {
                nodes.extend([doc.f64_at(e, 1).unwrap(), doc.f64_at(e, 2).unwrap()]);
            } else {
                for part in doc.child_lists(e) {
                    nodes.extend([doc.f64_at(part, 1).unwrap(), doc.f64_at(part, 2).unwrap()]);
                }
            }
        }
        assert_eq!(fast.coords, nodes);
        entries += fast.count();
        arcs += fast.arcs;
    }
    assert!(doc.print() == text);
    println!(
        "filled-board pts: {} point lists, {entries} entries ({arcs} arcs): fast reader = independent token reading = materialised values",
        pts.len()
    );
}

// ----------------------------------------------------------------------------------------------- session

/// A toy model keeping derived data per open document: the printed text of every top-level item by node,
/// and the root's own atoms. It updates itself only from the journal entries since its last position.
/// Per document: journal position, printed text of each top-level list, the root's own atoms.
type Derived = (u64, BTreeMap<NodeId, String>, Vec<String>);

#[derive(Default)]
struct Model {
    docs: BTreeMap<String, Derived>,
    rebuilds: usize,
    updated_items: usize,
}

fn full_items(doc: &Document) -> (BTreeMap<NodeId, String>, Vec<String>) {
    let r = doc.root();
    let mut items = BTreeMap::new();
    let mut atoms = Vec::new();
    for c in doc.children(r) {
        if doc.is_list(c) {
            items.insert(c, doc.print_bare(c));
        } else {
            atoms.push(doc.raw(c).unwrap().to_string());
        }
    }
    (items, atoms)
}

impl Model {
    fn open(&mut self, key: &str, doc: &Document) {
        let (items, atoms) = full_items(doc);
        self.docs
            .insert(key.to_string(), (doc.journal_end(), items, atoms));
    }

    fn follow(&mut self, key: &str, doc: &Document) {
        let (pos, items, atoms) = self.docs.get_mut(key).unwrap();
        match doc.journal_since(*pos) {
            Err(_) => {
                let (i, a) = full_items(doc);
                *items = i;
                *atoms = a;
                self.rebuilds += 1;
            }
            Ok(entries) => {
                let net = NetChanges::of(entries);
                for n in &net.removed {
                    items.remove(n);
                }
                for &n in net.inserted.iter().chain(&net.changed) {
                    if doc.is_list(n) {
                        items.insert(n, doc.print_bare(n));
                        self.updated_items += 1;
                    }
                }
                let root_atoms_moved = net
                    .inserted
                    .iter()
                    .chain(&net.removed)
                    .any(|&n| doc.is_atom(n));
                if net.root || root_atoms_moved {
                    *atoms = full_items(doc).1;
                }
            }
        }
        *pos = doc.journal_end();
    }

    fn check(&self, session: &Session, at: &str) {
        for (key, (_, items, atoms)) in &self.docs {
            let doc = session.document(key).unwrap();
            let (want_items, want_atoms) = full_items(doc);
            assert!(
                *items == want_items,
                "{at}: derived items of {key} are stale"
            );
            assert_eq!(*atoms, want_atoms, "{at}: root atoms of {key}");
        }
    }
}

const KEYS: [&str; 3] = ["board", "schematic", "table"];

/// A command body making 1-4 random edits over the three documents, optionally failing at the end.
fn random_body(rec: &mut Recording<'_>, rng: &mut Rng, fail: bool) -> Result<(), EditError> {
    for _ in 0..1 + rng.below(4) {
        let key = KEYS[rng.below(3)];
        let doc = rec.doc(key)?;
        let r = doc.root();
        let n = doc.len(r);
        let items: Vec<usize> = (1..n)
            .filter(|&k| doc.child(r, k).is_some_and(|c| doc.is_list(c)))
            .collect();
        match rng.below(7) {
            0 => {
                let index = 1 + rng.below(n);
                let node = rec.doc_mut(key)?.build(&Sx::list(
                    "gr_text",
                    [Sx::str("new"), Sx::list("at", [Sx::num(rng.next())])],
                ))?;
                rec.edit(key, |d| d.insert_child(r, index, node, Layout::Kicad))?;
            }
            1 if items.len() > 2 => {
                let k = items[rng.below(items.len())];
                rec.edit(key, |d| d.remove_child(r, k))?;
            }
            2 if !items.is_empty() => {
                let item = doc.child(r, items[rng.below(items.len())]).unwrap();
                let l = random_list(doc, item, rng);
                let atoms: Vec<usize> = (1..doc.len(l))
                    .filter(|&k| doc.atom_at(l, k).is_some())
                    .collect();
                if let Some(&k) = atoms.get(rng.below(atoms.len().max(1))) {
                    let v = rng.next() * 10.0;
                    rec.edit(key, |d| d.set_number_at(l, k, v, Some(6)))?;
                }
            }
            3 if items.len() > 1 => {
                let k = items[rng.below(items.len())];
                let to = 1 + rng.below(n - 1);
                rec.edit(key, |d| d.move_child(r, k, r, to, Layout::Kicad))?;
            }
            4 if items.len() > 1 => {
                // A nested list moves from one top-level item into another.
                let a = doc.child(r, items[rng.below(items.len())]).unwrap();
                let b = doc.child(r, items[rng.below(items.len())]).unwrap();
                let inner: Vec<usize> = (1..doc.len(a))
                    .filter(|&k| doc.child(a, k).is_some_and(|c| doc.is_list(c)))
                    .collect();
                if a != b && !inner.is_empty() {
                    let k = inner[rng.below(inner.len())];
                    let to = doc.len(b);
                    rec.edit(key, |d| d.move_child(a, k, b, to, Layout::Kicad))?;
                }
            }
            5 => {
                // The root's own text: a top-level atom, then the head itself.
                let atom = rec.doc_mut(key)?.new_symbol("extra")?;
                rec.edit(key, |d| d.insert_child(r, 1, atom, Layout::Kicad))?;
                rec.edit(key, |d| d.set_symbol_at(r, 1, "extra2"))?;
            }
            _ if !items.is_empty() => {
                let k = items[rng.below(items.len())];
                let old = doc.child(r, k).unwrap();
                let copy = rec.doc_mut(key)?.clone_node(old)?;
                rec.edit(key, |d| d.replace_child(r, k, copy, Layout::Keep))?;
            }
            _ => {}
        }
    }
    if fail {
        return Err(EditError::Command("refused on purpose".into()));
    }
    Ok(())
}

fn snapshot(session: &Session) -> Vec<String> {
    KEYS.iter()
        .map(|k| String::from_utf8(session.serialize(k).unwrap()).unwrap())
        .collect()
}

#[test]
fn a_journal_following_model_stays_consistent_through_random_session_sequences() {
    let files = [
        common::fixtures().join("kicad_saved_small.kicad_pcb"),
        common::fixtures().join("kicad_saved_usb.kicad_sch"),
        common::fixtures().join("lib_tables/fp-lib-table"),
    ];
    let texts: Vec<String> = files.iter().map(|f| common::read(f)).collect();
    let mut steps_run = 0;
    let mut model_totals = (0, 0);
    for seed in 0..25u32 {
        let mut rng = Rng(seed);
        let mut session = Session::new();
        let mut model = Model::default();
        for (k, t) in KEYS.iter().zip(&texts) {
            session.open(*k, parse(t.as_str()).unwrap()).unwrap();
            model.open(k, session.document(k).unwrap());
        }
        // timeline[k] is the text after k undoable steps; `cursor` is the current position.
        let mut timeline = vec![snapshot(&session)];
        let mut cursor = 0usize;
        let mut group_start: Option<usize> = None;
        let mut saved: Vec<String> = texts.clone();
        for step in 0..60 {
            let at = format!("seed {seed} step {step}");
            let choice = rng.next();
            let touched: Vec<String> = if choice < 0.55 {
                let fail = rng.next() < 0.15;
                let body_seed = seed * 1000 + step;
                let result = session.edit("random", &KEYS, move |rec| {
                    random_body(rec, &mut Rng(body_seed), fail)
                });
                match result {
                    Ok(s) => {
                        timeline.truncate(cursor + 1);
                        timeline.push(snapshot(&session));
                        cursor += 1;
                        s.documents
                    }
                    Err(_) => {
                        assert_eq!(
                            snapshot(&session),
                            timeline[cursor],
                            "{at}: failed command left changes"
                        );
                        Vec::new()
                    }
                }
            } else if choice < 0.62 {
                // Two commands as one step whose second part fails: nothing may remain.
                let a = seed * 7000 + step;
                let parts: Vec<Box<dyn EditCommand>> = vec![
                    Box::new(TreeCommand::new("a", &KEYS, move |rec| {
                        random_body(rec, &mut Rng(a), false)
                    })),
                    Box::new(TreeCommand::new("b", &KEYS, move |rec| {
                        random_body(rec, &mut Rng(a + 1), true)
                    })),
                ];
                assert!(
                    session
                        .execute(Box::new(Composite::new("both", parts)))
                        .is_err()
                );
                assert_eq!(
                    snapshot(&session),
                    timeline[cursor],
                    "{at}: failed composite left changes"
                );
                Vec::new()
            } else if choice < 0.77 {
                match session.undo() {
                    Ok(s) => {
                        cursor -= 1;
                        assert_eq!(snapshot(&session), timeline[cursor], "{at}: undo");
                        s.documents
                    }
                    Err(_) => {
                        assert!(cursor == 0 || group_start.is_some(), "{at}: undo refused");
                        Vec::new()
                    }
                }
            } else if choice < 0.87 {
                match session.redo() {
                    Ok(s) => {
                        cursor += 1;
                        assert_eq!(snapshot(&session), timeline[cursor], "{at}: redo");
                        s.documents
                    }
                    Err(_) => Vec::new(),
                }
            } else if choice < 0.92 && group_start.is_none() {
                session.begin_group("drag").unwrap();
                group_start = Some(cursor);
                Vec::new()
            } else if let Some(start) = group_start {
                group_start = None;
                if rng.next() < 0.5 {
                    let docs = session.cancel_group().unwrap();
                    if cursor > start {
                        cursor = start;
                        timeline.truncate(cursor + 1);
                    }
                    assert_eq!(snapshot(&session), timeline[cursor], "{at}: cancel");
                    docs
                } else {
                    let s = session.end_group().unwrap();
                    if cursor > start {
                        let last = timeline[cursor].clone();
                        timeline.truncate(start + 1);
                        timeline.push(last);
                        cursor = start + 1;
                    }
                    s.map(|s| s.documents).unwrap_or_default()
                }
            } else {
                let k = KEYS[rng.below(3)];
                session.mark_saved(k).unwrap();
                saved[KEYS.iter().position(|x| *x == k).unwrap()] =
                    String::from_utf8(session.serialize(k).unwrap()).unwrap();
                Vec::new()
            };
            // The model follows only the documents the step names.
            for key in &touched {
                model.follow(key, session.document(key).unwrap());
            }
            model.check(&session, &at);
            for (k, key) in KEYS.iter().enumerate() {
                let doc = session.document(key).unwrap();
                if !doc.is_dirty() {
                    assert!(
                        doc.serialize() == saved[k].as_bytes(),
                        "{at}: clean {key} differs from its save"
                    );
                }
                if doc.is_untouched() {
                    assert!(
                        doc.serialize() == texts[k].as_bytes(),
                        "{at}: untouched {key}"
                    );
                }
            }
            steps_run += 1;
        }
        if group_start.is_some() {
            session.end_group().unwrap();
        }
        // Unwind everything: the original bytes, and a model that followed every step still agrees.
        while let Ok(s) = session.undo() {
            for key in &s.documents {
                model.follow(key, session.document(key).unwrap());
            }
        }
        model.check(&session, "unwound");
        for (k, key) in KEYS.iter().enumerate() {
            assert!(
                session.serialize(key).unwrap() == texts[k].as_bytes(),
                "seed {seed}: unwound {key}"
            );
        }
        model_totals.0 += model.updated_items;
        model_totals.1 += model.rebuilds;
    }
    println!(
        "session: {steps_run} random steps over 25 seeds (commands, failing commands and composites, undo, redo, groups, cancels, saves); the journal-following model updated {} items incrementally, {} rebuilds, equal to a full rebuild after every step",
        model_totals.0, model_totals.1
    );
}

// ----------------------------------------------------------------------------------------------- misuse

#[test]
fn ids_of_another_document_name_no_node_there() {
    // Before the review a NodeId was a bare arena index, so an id of one open document silently named
    // some other node in a second one (and an edit through it changed that node).
    let text = "(kicad_pcb (version 1) (segment (start 0 0) (end 1 1)))";
    let mut a = parse(text).unwrap();
    let mut b = parse(text).unwrap();
    let seg_a = a.child(a.root(), 2).unwrap();
    let seg_b = b.child(b.root(), 2).unwrap();
    assert_ne!(seg_a, seg_b);
    assert_eq!(seg_a.as_u32(), seg_b.as_u32());
    let start_a = a.child(seg_a, 1).unwrap();
    // Reads through a foreign id find nothing.
    assert_eq!(b.kind(seg_a), None);
    assert_eq!(b.head(seg_a), None);
    assert_eq!(b.parent(seg_a), None);
    assert_eq!(b.child(seg_a, 0), None);
    assert!(b.children(seg_a).is_empty());
    assert_eq!(b.print_node(seg_a), "");
    assert!(b.path_of(start_a).is_empty());
    assert!(!b.is_attached(seg_a));
    // Edits through a foreign id are refused and change nothing.
    let x = a.child(start_a, 1).unwrap();
    assert_eq!(
        b.set_number(x, 5.0, None).unwrap_err(),
        EditError::UnknownNode
    );
    assert_eq!(b.remove_node(seg_a).unwrap_err(), EditError::NotAttached);
    assert_eq!(
        b.remove_child(seg_a, 0).unwrap_err(),
        EditError::UnknownNode
    );
    let node_a = a.build(&Sx::list("via", [])).unwrap();
    let r = b.root();
    assert_eq!(
        b.insert_child(r, 1, node_a, Layout::Kicad).unwrap_err(),
        EditError::UnknownNode
    );
    assert_eq!(b.clone_node(seg_a).unwrap_err(), EditError::UnknownNode);
    assert!(
        b.build(&Sx::List(vec![Sx::sym("x"), Sx::Node(node_a)]))
            .is_err()
    );
    assert_eq!(b.print(), text);
    // Copying between documents goes through import_node.
    let copy = b.import_node(&a, seg_a).unwrap();
    let c = b.append_child(r, copy, Layout::Kicad).unwrap();
    assert!(b.print().matches("(segment").count() == 2);
    b.revert(&mut { c }).unwrap();
    assert_eq!(b.print(), text);
}

#[test]
fn a_change_of_one_document_is_refused_by_another() {
    let mut a = parse("(a (b 1))").unwrap();
    let mut b = parse("(a (b 1))").unwrap();
    let list = a.child(a.root(), 1).unwrap();
    let mut c = a.set_number_at(list, 1, 2.0, None).unwrap();
    assert_eq!(b.revert(&mut c).unwrap_err(), EditError::WrongDocument);
    assert_eq!(b.print(), "(a (b 1))");
    a.revert(&mut c).unwrap();
    assert_eq!(b.apply(&mut c).unwrap_err(), EditError::WrongDocument);
    assert_eq!(a.print(), "(a (b 1))");
}

#[test]
fn the_reference_boards_and_the_largest_schematics_parse_print_and_materialise_quickly() {
    let mut files = common::reference_boards();
    files.extend(largest_reference_schematic());
    files.push(common::demos_dir().join("vme-wren/fpga-power.kicad_sch"));
    for f in files.iter().filter(|f| f.exists()) {
        let text = common::read(f);
        let mb = text.len() as f64 / 1e6;
        let (mut parse_ms, mut print_ms, mut all_ms) = (f64::MAX, f64::MAX, f64::MAX);
        let mut nodes = 0;
        for _ in 0..3 {
            let t = std::time::Instant::now();
            let doc = parse(text.as_str()).unwrap();
            parse_ms = parse_ms.min(t.elapsed().as_secs_f64() * 1e3);
            let t = std::time::Instant::now();
            assert!(doc.print() == text);
            print_ms = print_ms.min(t.elapsed().as_secs_f64() * 1e3);
            let t = std::time::Instant::now();
            nodes = read_everything(&doc, doc.root());
            all_ms = all_ms.min(t.elapsed().as_secs_f64() * 1e3);
        }
        println!(
            "timing {}: {mb:.1} MB, parse {parse_ms:.1} ms, print {print_ms:.1} ms, every node read ({nodes} nodes) {all_ms:.0} ms (best of 3)",
            f.file_name().unwrap().to_string_lossy()
        );
        if cfg!(not(debug_assertions)) {
            assert!(
                parse_ms < 600.0 && print_ms < 200.0,
                "generous release bounds"
            );
        }
    }
}

/// The largest schematic file of the reference project, if any.
fn largest_reference_schematic() -> Option<PathBuf> {
    common::corpus()
        .reference_designs
        .into_iter()
        .filter(|p| p.extension().is_some_and(|e| e == "kicad_sch"))
        .max_by_key(|p| std::fs::metadata(p).map(|m| m.len()).unwrap_or(0))
}

#[test]
fn recording_refuses_a_change_of_another_document() {
    // Before the review `record` accepted any change under any key; the step then could not be undone.
    let mut session = Session::new();
    session.open("a", parse("(a (b 1))").unwrap()).unwrap();
    session.open("b", parse("(a (b 1))").unwrap()).unwrap();
    let mut other = parse("(a (b 1))").unwrap();
    let list = other.child(other.root(), 1).unwrap();
    let foreign = other.set_number_at(list, 1, 3.0, None).unwrap();
    let err = session
        .edit("bad", &["a"], move |rec| {
            rec.edit("a", |d| {
                let l = d.child(d.root(), 1).unwrap();
                d.set_number_at(l, 1, 2.0, None)
            })?;
            rec.record("b", foreign)
        })
        .unwrap_err();
    assert_eq!(err, EditError::WrongDocument);
    assert_eq!(session.serialize("a").unwrap(), b"(a (b 1))");
    assert!(!session.history().can_undo());
}

#[test]
fn an_inconsistent_point_list_is_refused_not_a_panic() {
    let mut doc = parse("(a)").unwrap();
    let bad = PointList {
        kinds: vec![POINT_XY, POINT_ARC],
        offsets: vec![0],
        coords: vec![1.0, 2.0],
        arcs: 1,
    };
    assert!(matches!(
        doc.pts_node(&bad, 1, None),
        Err(EditError::Points(_))
    ));
    let short = PointList {
        kinds: vec![POINT_ARC],
        offsets: vec![0],
        coords: vec![1.0, 2.0, 3.0],
        arcs: 1,
    };
    assert!(matches!(
        doc.pts_node(&short, 1, None),
        Err(EditError::Points(_))
    ));
    assert!(PointList::from_xy(&[1.0]).is_err());
    let nan = PointList::from_xy(&[1.0, f64::NAN]).unwrap();
    assert!(matches!(
        doc.pts_node(&nan, 1, None),
        Err(EditError::NotFinite(_))
    ));
}

/// A command whose revert always fails (a model's own command with a bug, or a stale reference).
struct StuckCommand(Option<Change>);
impl EditCommand for StuckCommand {
    fn label(&self) -> &str {
        "stuck"
    }
    fn documents(&self) -> Vec<String> {
        vec!["a".into()]
    }
    fn apply(&mut self, docs: &mut Documents) -> Result<(), EditError> {
        let d = docs.require_mut("a")?;
        let l = d.child(d.root(), 1).unwrap();
        self.0 = Some(d.set_number_at(l, 1, 9.0, None)?);
        Ok(())
    }
    fn revert(&mut self, _: &mut Documents) -> Result<(), EditError> {
        Err(EditError::Command("cannot revert".into()))
    }
}

#[test]
fn a_group_that_cannot_be_cancelled_stays_open_and_unchanged() {
    // Before the review a failing part left the earlier parts reverted and the group dropped.
    let mut session = Session::new();
    session
        .open("a", parse("(a (b 1) (c 1))").unwrap())
        .unwrap();
    session.begin_group("drag").unwrap();
    session.execute(Box::new(StuckCommand(None))).unwrap();
    session
        .edit("c", &["a"], |rec| {
            rec.edit("a", |d| {
                let l = d.child(d.root(), 2).unwrap();
                d.set_number_at(l, 1, 5.0, None)
            })
        })
        .unwrap();
    let before = session.serialize("a").unwrap();
    assert!(session.cancel_group().is_err());
    assert_eq!(session.serialize("a").unwrap(), before);
    assert!(session.history().is_grouping());
    assert!(session.end_group().unwrap().is_some());
    assert_eq!(session.history().undo_len(), 1);
}

#[test]
fn reverting_out_of_order_over_the_same_atom_is_refused_instead_of_corrupting() {
    // Before the review atom and whitespace changes replayed blindly: reverting A under B left "2" in the
    // file after both were reverted.
    let text = "(a (x 1))";
    let mut doc = parse(text).unwrap();
    let l = doc.child(doc.root(), 1).unwrap();
    let mut a = doc.set_number_at(l, 1, 2.0, None).unwrap();
    let mut b = doc.set_number_at(l, 1, 3.0, None).unwrap();
    assert_eq!(doc.revert(&mut a).unwrap_err(), EditError::ForeignEdit);
    assert_eq!(doc.print(), "(a (x 3))");
    doc.revert(&mut b).unwrap();
    doc.revert(&mut a).unwrap();
    assert_eq!(doc.print(), text);
    assert!(doc.is_untouched());
    // Whitespace: removing the head hands its line start to the next atom; a later edit of that atom's
    // whitespace (here by putting a node before it) makes the removal's revert refuse rather than guess.
    let mut doc = parse(
        "(a
	(b c d)
)",
    )
    .unwrap();
    let b = doc.child(doc.root(), 1).unwrap();
    let c = doc.child(b, 1).unwrap();
    let mut removal = doc.remove_child(b, 0).unwrap();
    let ws_moved = doc.ws(c).to_string();
    let sym = doc.new_symbol("z").unwrap();
    let mut ins = doc.insert_child(b, 0, sym, Layout::Verbatim).unwrap();
    if doc.ws(c) != ws_moved {
        assert_eq!(
            doc.revert(&mut removal).unwrap_err(),
            EditError::ForeignEdit
        );
    }
    doc.revert(&mut ins).unwrap();
    doc.revert(&mut removal).unwrap();
    assert_eq!(
        doc.print(),
        "(a
	(b c d)
)"
    );
}
