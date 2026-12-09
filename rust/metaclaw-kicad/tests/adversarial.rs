//! Random edit sequences and their inverses, made at once on a lazy tree and on a fully materialised one;
//! the fast point reader against materialised values; the value writers against KiCad-written text.

mod common;

use std::path::PathBuf;

use metaclaw_kicad::{
    BOARD_DECIMALS, Change, Document, EditError, Layout, NodeId, Sx, format_kicad_number, parse,
    quote_kicad_string,
};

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
}

fn tokens(doc: &Document, node: NodeId, out: &mut Vec<String>) {
    match doc.raw(node) {
        Some(raw) => out.push(raw.to_string()),
        None => {
            out.push("(".into());
            for c in doc.children(node) {
                tokens(doc, c, out);
            }
            out.push(")".into());
        }
    }
}

fn shallow(doc: &Document, list: NodeId) -> Vec<String> {
    doc.children(list)
        .into_iter()
        .map(|c| {
            doc.raw(c)
                .map(str::to_string)
                .unwrap_or_else(|| format!("({}", doc.head(c).unwrap_or("")))
        })
        .collect()
}

/// A random list reached by a random walk from the root (only lists on the walk are materialised).
fn random_list_path(doc: &Document, rng: &mut Rng) -> Vec<usize> {
    let mut path = Vec::new();
    let mut at = doc.root();
    loop {
        if !path.is_empty() && rng.next() < 0.3 {
            return path;
        }
        let lists: Vec<usize> = doc
            .children(at)
            .iter()
            .enumerate()
            .filter(|(_, c)| doc.is_list(**c))
            .map(|(k, _)| k)
            .collect();
        if lists.is_empty() {
            return path;
        }
        let k = lists[rng.below(lists.len())];
        path.push(k);
        at = doc.child(at, k).unwrap();
    }
}

fn at(doc: &Document, path: &[usize]) -> NodeId {
    doc.node_at(doc.root(), path).expect("path exists")
}

const LAYOUTS: [Layout; 3] = [Layout::Kicad, Layout::Keep, Layout::Verbatim];

/// One edit described by paths, so it can be made on two trees.
#[derive(Clone, Debug)]
enum Edit {
    Atom {
        path: Vec<usize>,
        k: usize,
        salt: u64,
    },
    InsertList {
        path: Vec<usize>,
        index: usize,
        layout: Layout,
        salt: u64,
    },
    InsertAtom {
        path: Vec<usize>,
        index: usize,
        layout: Layout,
        salt: u64,
    },
    Remove {
        path: Vec<usize>,
        k: usize,
    },
    Replace {
        path: Vec<usize>,
        k: usize,
        other: Vec<usize>,
        layout: Layout,
    },
    Move {
        path: Vec<usize>,
        other: Vec<usize>,
        index: usize,
        layout: Layout,
    },
    Quoted {
        path: Vec<usize>,
        k: usize,
        salt: u64,
    },
}

fn random_edit(doc: &Document, rng: &mut Rng, salt: u64) -> Option<Edit> {
    let path = random_list_path(doc, rng);
    let target = at(doc, &path);
    let n = doc.len(target);
    let kind = rng.below(7);
    let index = rng.below(n + 1);
    let layout = LAYOUTS[rng.below(3)];
    let other = random_list_path(doc, rng);
    let atoms = |skip_head: bool| -> Vec<usize> {
        doc.children(target)
            .iter()
            .enumerate()
            .filter(|(k, c)| doc.is_atom(**c) && (!skip_head || *k > 0))
            .map(|(k, _)| k)
            .collect()
    };
    match kind {
        0 => {
            let a = atoms(true);
            if a.is_empty() {
                return None;
            }
            Some(Edit::Atom {
                path,
                k: a[rng.below(a.len())],
                salt,
            })
        }
        1 => Some(Edit::InsertList {
            path,
            index,
            layout,
            salt,
        }),
        2 => Some(Edit::InsertAtom {
            path,
            index,
            layout,
            salt,
        }),
        3 if n > 0 => Some(Edit::Remove {
            path,
            k: index.min(n - 1),
        }),
        4 if n > 0 => Some(Edit::Replace {
            path,
            k: index.min(n - 1),
            other,
            layout,
        }),
        5 if !path.is_empty() => Some(Edit::Move {
            path,
            other,
            index,
            layout,
        }),
        6 => {
            let a = atoms(false);
            if a.is_empty() {
                return None;
            }
            Some(Edit::Quoted {
                path,
                k: a[rng.below(a.len())],
                salt,
            })
        }
        _ => None,
    }
}

/// Make the edit; `None` when it was (correctly) refused.
fn perform(d: &mut Document, e: &Edit) -> Option<(Change, NodeId)> {
    match e {
        Edit::Atom { path, k, salt } => {
            let l = at(d, path);
            let a = d.child(l, *k).unwrap();
            let raw = d.raw(a).unwrap().to_string();
            let change = if raw.starts_with('"') {
                let v = format!("{} é\"\\\n{salt}", d.value(a).unwrap());
                d.set_string(a, &v)
            } else if let Some(v) = raw.parse::<f64>().ok().filter(|v| v.is_finite()) {
                d.set_number(a, v - 1.0000005, Some(BOARD_DECIMALS))
            } else {
                d.set_symbol(a, &format!("{raw}_{salt}"))
            };
            Some((change.unwrap(), l))
        }
        Edit::InsertList {
            path,
            index,
            layout,
            salt,
        } => {
            let l = at(d, path);
            let sx = Sx::list(
                &format!("fz{salt}"),
                [
                    Sx::int(*salt as i64),
                    Sx::str(&format!("s {salt}")),
                    Sx::list("xy", [Sx::num(1.5), Sx::num(-2.0)]),
                    Sx::list("nested", [Sx::list("deeper", [Sx::sym("x")])]),
                ],
            );
            let node = d.build(&sx).unwrap();
            Some((d.insert_child(l, *index, node, *layout).unwrap(), l))
        }
        Edit::InsertAtom {
            path,
            index,
            layout,
            salt,
        } => {
            let l = at(d, path);
            let node = if salt % 2 == 1 {
                d.new_string(&format!("a{salt}"))
            } else {
                d.new_symbol(&format!("b{salt}"))
            }
            .unwrap();
            Some((d.insert_child(l, *index, node, *layout).unwrap(), l))
        }
        Edit::Remove { path, k } => {
            let l = at(d, path);
            Some((d.remove_child(l, *k).unwrap(), l))
        }
        Edit::Replace {
            path,
            k,
            other,
            layout,
        } => {
            let l = at(d, path);
            let source = at(d, other);
            let copy = d.clone_node(source).unwrap();
            Some((d.replace_child(l, *k, copy, *layout).unwrap(), l))
        }
        Edit::Move {
            path,
            other,
            index,
            layout,
        } => {
            let from = at(d, &path[..path.len() - 1]);
            let k = path[path.len() - 1];
            let node = d.child(from, k).unwrap();
            let dest = at(d, other);
            let mut inside = false;
            let mut q = Some(dest);
            while let Some(p) = q {
                inside |= p == node;
                q = d.parent(p);
            }
            if inside {
                let before = d.print();
                assert_eq!(
                    d.move_child(from, k, dest, 0, *layout).unwrap_err(),
                    EditError::WouldContainItself
                );
                assert!(d.print() == before);
                return None;
            }
            let limit = d.len(dest) - usize::from(dest == from);
            Some((
                d.move_child(from, k, dest, (*index).min(limit), *layout)
                    .unwrap(),
                dest,
            ))
        }
        Edit::Quoted { path, k, salt } => {
            let l = at(d, path);
            let a = d.child(l, *k).unwrap();
            Some((d.set_string(a, &format!("\"\r\n\\ (x) {salt}")).unwrap(), l))
        }
    }
}

fn fuzz(text: &str, seed: u32, steps: usize, eager: bool) -> usize {
    let mut rng = Rng(seed);
    let mut lazy = parse(text).unwrap();
    let mut full = eager.then(|| {
        let mut d = parse(text).unwrap();
        let r = d.root();
        d.expand(r);
        d
    });
    let held: Vec<(NodeId, Vec<usize>)> = (0..12)
        .map(|_| {
            let p = random_list_path(&lazy, &mut rng);
            (at(&lazy, &p), p)
        })
        .collect();
    let mut changes: Vec<Change> = Vec::new();
    let mut full_changes: Vec<Change> = Vec::new();
    let mut scratch = parse("(scratch)").unwrap();
    for step in 0..steps {
        let Some(edit) = random_edit(&lazy, &mut rng, u64::from(seed) * 1000 + step as u64) else {
            continue;
        };
        let Some((change, parent)) = perform(&mut lazy, &edit) else {
            continue;
        };
        changes.push(change);
        // The edited list reads back from its own text with the same tokens (no atoms ran together).
        let printed = lazy.print_bare(parent);
        let reread = scratch.parse_node(&printed).unwrap();
        if printed.len() < 100_000 {
            let (mut a, mut b) = (Vec::new(), Vec::new());
            tokens(&scratch, reread, &mut a);
            tokens(&lazy, parent, &mut b);
            assert_eq!(a, b, "seed {seed} step {step} {edit:?}");
        } else {
            assert_eq!(
                shallow(&scratch, reread),
                shallow(&lazy, parent),
                "seed {seed} step {step}"
            );
        }
        if let Some(f) = full.as_mut() {
            let (c, _) = perform(f, &edit).expect("the same edit applies to the materialised tree");
            full_changes.push(c);
            assert!(
                f.print() == lazy.print(),
                "seed {seed} step {step}: lazy and materialised trees differ ({edit:?})"
            );
        }
        // Partial materialisation does not change the text.
        let before = lazy.print();
        random_list_path(&lazy, &mut rng);
        assert!(lazy.print() == before);
    }
    let edited = lazy.print();
    assert!(
        parse(edited.as_str()).is_ok(),
        "seed {seed}: edited text does not parse"
    );
    for c in changes.iter_mut().rev() {
        lazy.revert(c).unwrap();
    }
    assert!(
        lazy.print() == text,
        "seed {seed}: revert did not restore the bytes"
    );
    assert!(lazy.is_untouched());
    for (node, p) in &held {
        assert_eq!(lazy.node_at(lazy.root(), p), Some(*node), "seed {seed}");
        assert_eq!(&lazy.path_of(*node), p);
    }
    for c in changes.iter_mut() {
        lazy.apply(c).unwrap();
    }
    assert!(lazy.print() == edited, "seed {seed}: replay differs");
    for c in changes.iter_mut().rev() {
        lazy.revert(c).unwrap();
    }
    assert!(lazy.print() == text);
    if let Some(f) = full.as_mut() {
        for c in full_changes.iter_mut().rev() {
            f.revert(c).unwrap();
        }
        assert!(f.print() == text);
    }
    changes.len()
}

fn small_and_big() -> (Vec<PathBuf>, Vec<PathBuf>) {
    let s = common::corpus();
    let all: Vec<PathBuf> = [s.reference_designs, s.reference_libraries, s.tables].concat();
    all.into_iter().partition(|f| {
        std::fs::metadata(f)
            .map(|m| m.len() < 2_000_000)
            .unwrap_or(false)
    })
}

#[test]
fn a_hand_written_board_many_seeds_lazy_and_materialised_agree() {
    let text = "(kicad_pcb\n\t(version 20260206)\n\t(net 1 \"GND\")\n\t(footprint \"R\"\n\t\t(at 1 2 90)\n\t\t(property \"Reference\" \"R1\"\n\t\t\t(at 0 -1 90)\n\t\t)\n\t)\n\t(zone\n\t\t(polygon\n\t\t\t(pts\n\t\t\t\t(xy 0 0) (xy 10 0) (xy 10 10)\n\t\t\t)\n\t\t)\n\t)\n)\n";
    let made: usize = (1..=300).map(|seed| fuzz(text, seed, 25, true)).sum();
    println!("random edits: {made} edits over 300 seeds on a hand-written board");
    assert!(made > 3000);
}

#[test]
fn fixtures_lazy_and_materialised_agree() {
    let mut made = 0;
    for (k, f) in common::fixture_files().iter().enumerate() {
        made += fuzz(&common::read(f), 5000 + k as u32, 30, true);
    }
    println!("random edits: {made} edits on the fixtures, all reverted to the original bytes");
}

#[test]
fn every_reference_file_below_2_mb_lazy_and_materialised_agree() {
    let (small, _) = small_and_big();
    if small.is_empty() {
        common::skip("reference random edits", "reference project absent");
        return;
    }
    let mut made = 0;
    for (k, f) in small.iter().enumerate() {
        made += fuzz(&common::read(f), 7000 + k as u32, 30, true);
    }
    println!(
        "random edits: {made} edits on {} reference project files, all reverted to the original bytes",
        small.len()
    );
}

#[test]
fn a_sample_of_kicads_demo_designs() {
    let sample: Vec<PathBuf> = common::corpus()
        .demo_designs
        .into_iter()
        .step_by(9)
        .collect();
    if sample.is_empty() {
        common::skip("demo random edits", "KiCad demos absent");
        return;
    }
    let mut made = 0;
    for (k, f) in sample.iter().enumerate() {
        made += fuzz(&common::read(f), 9000 + k as u32, 20, false);
    }
    println!(
        "random edits: {made} edits on {} demo files, all reverted to the original bytes",
        sample.len()
    );
}

#[test]
fn the_reference_files_above_2_mb_lazy_tree() {
    let (_, big) = small_and_big();
    if big.is_empty() {
        common::skip("big reference random edits", "reference project absent");
        return;
    }
    let mut made = 0;
    for f in &big {
        let text = common::read(f);
        for seed in 1..=3 {
            made += fuzz(&text, seed, 15, false);
        }
    }
    let names: Vec<String> = big
        .iter()
        .map(|f| f.file_name().unwrap().to_string_lossy().into_owned())
        .collect();
    println!(
        "random edits: {made} edits on {}, all reverted to the original bytes",
        names.join(", ")
    );
    assert!(made > 10);
}

#[test]
fn editing_one_point_of_a_zone_fill_touches_only_that_point() {
    let board = common::filled_board();
    if !board.exists() {
        common::skip("zone point edit", "no board with zone fills present");
        return;
    }
    let text = common::read(&board);
    let mut doc = parse(text.as_str()).unwrap();
    let root = doc.root();
    let zone = doc
        .lists_with_head(root, "zone")
        .find(|&z| {
            doc.span_text(z)
                .is_some_and(|t| t.contains("filled_polygon"))
        })
        .unwrap();
    let filled = doc.find_lists(zone, "filled_polygon");
    let pts = doc.find_list(filled[0], "pts").unwrap();
    let other = filled.get(1).map(|f| doc.find_list(*f, "pts").unwrap());
    let before = doc.read_points(pts).unwrap();
    let mid = doc.len(pts) / 2;
    let xy = doc.child(pts, mid).unwrap();
    let x = doc.child(xy, 1).unwrap();
    let old_raw = doc.raw(x).unwrap().to_string();
    let mut change = doc.set_number(x, 1234.5, Some(BOARD_DECIMALS)).unwrap();
    assert!(other.is_none_or(|o| doc.is_lazy(o)));
    let after = doc.read_points(pts).unwrap();
    assert_eq!(after.coords[2 * (mid - 1)], 1234.5);
    assert_eq!(after.count(), before.count());
    let out = doc.print();
    assert_eq!(out.len(), text.len() - old_raw.len() + "1234.5".len());
    let prefix = out
        .bytes()
        .zip(text.bytes())
        .take_while(|(a, b)| a == b)
        .count();
    let suffix = out
        .bytes()
        .rev()
        .zip(text.bytes().rev())
        .take_while(|(a, b)| a == b)
        .count();
    assert!(prefix + suffix >= text.len() - old_raw.len());
    doc.revert(&mut change).unwrap();
    assert!(doc.print() == text);
    assert_eq!(doc.read_points(pts).unwrap(), before);
    let i = doc.index_of(pts).unwrap();
    let mut removal = doc.remove_child(filled[0], i).unwrap();
    doc.revert(&mut removal).unwrap();
    assert_eq!(doc.child(filled[0], i), Some(pts));
    assert!(doc.print() == text);
}

/// All `pts` lists below `node` in document order.
fn collect_pts(doc: &Document, node: NodeId, out: &mut Vec<NodeId>) {
    for c in doc.child_lists(node) {
        if doc.has_head(c, "pts") {
            out.push(c);
        } else {
            collect_pts(doc, c, out);
        }
    }
}

fn numbers(doc: &Document, list: NodeId, out: &mut Vec<f64>) {
    for c in doc.children(list).into_iter().skip(1) {
        match doc.raw(c) {
            Some(raw) => out.push(raw.parse().unwrap()),
            None => numbers(doc, c, out),
        }
    }
}

/// (lists, entries, arcs) of the pts lists of `files`, each checked against its materialised values.
fn check_points(files: &[PathBuf]) -> (usize, usize, usize) {
    let (mut lists, mut arcs, mut points) = (0, 0, 0);
    for f in files {
        let text = common::read(f);
        if !text.contains("(pts") {
            continue;
        }
        let lazy = parse(text.as_str()).unwrap();
        let full = parse(text.as_str()).unwrap();
        let (mut lp, mut fp) = (Vec::new(), Vec::new());
        collect_pts(&lazy, lazy.root(), &mut lp);
        collect_pts(&full, full.root(), &mut fp);
        for (k, (&a, &b)) in lp.iter().zip(&fp).enumerate() {
            let fast = lazy.read_points(a).unwrap();
            assert!(lazy.is_lazy(a));
            let mut values = Vec::new();
            numbers(&full, b, &mut values);
            let slow = {
                let mut d = parse(full.print_node(b).trim_start()).unwrap();
                let r = d.root();
                d.expand(r);
                d.read_points(r).unwrap()
            };
            let same = values.len() == fast.coords.len()
                && values
                    .iter()
                    .zip(&fast.coords)
                    .all(|(x, y)| x.to_bits() == y.to_bits())
                && slow == fast;
            assert!(
                same,
                "{}: pts list {k} reads differently lazily and materialised",
                f.display()
            );
            arcs += fast.arcs;
            points += fast.count();
            lists += 1;
        }
    }
    (lists, points, arcs)
}

#[test]
fn the_fast_point_reader_agrees_with_materialised_values() {
    let groups: [(&str, Vec<PathBuf>); 3] = [
        ("KiCad demo designs", common::corpus().demo_designs),
        (
            "reference board",
            [common::reference_board()]
                .into_iter()
                .filter(|p| p.exists())
                .collect(),
        ),
        ("fixtures", common::fixture_files()),
    ];
    for (name, files) in &groups {
        if files.is_empty() {
            common::skip(name, "files absent");
            continue;
        }
        let (lists, points, arcs) = check_points(files);
        println!(
            "fast point reader, {name}: {lists} pts lists ({points} entries, {arcs} arcs) equal to their materialised values"
        );
    }
}

#[test]
fn every_number_and_string_of_kicad_written_files_is_written_back_identically() {
    let mut files: Vec<PathBuf> = common::corpus()
        .demo_designs
        .into_iter()
        .step_by(9)
        .collect();
    let board = common::reference_board();
    if board.exists() {
        files.push(board);
    }
    let corpus_files = files.len();
    files.extend(
        common::fixture_files()
            .into_iter()
            .filter(|f| f.to_string_lossy().contains("kicad_saved")),
    );
    let mut corpus_counts = (0, 0, 0);
    let (mut numbers, mut strings) = (0usize, 0usize);
    let mut odd: Vec<String> = Vec::new();
    let mut checked = 0;
    for (fk, f) in files.iter().enumerate() {
        if fk == corpus_files {
            corpus_counts = (numbers, strings, checked);
        }
        let text = common::read(f);
        if !common::written_by_kicad8(&text) {
            continue;
        }
        checked += 1;
        let doc = parse(text.as_str()).unwrap();
        let mut stack = vec![doc.root()];
        while let Some(n) = stack.pop() {
            if let Some(raw) = doc.raw(n) {
                if raw.starts_with('"') {
                    strings += 1;
                    if quote_kicad_string(&doc.value(n).unwrap()) != raw {
                        odd.push(format!("{}: {raw}", f.display()));
                    }
                } else if raw.as_bytes()[0].is_ascii_digit()
                    || (raw.starts_with('-')
                        && raw.as_bytes().get(1).is_some_and(u8::is_ascii_digit))
                {
                    let Some(v) = raw.parse::<f64>().ok().filter(|v| v.is_finite()) else {
                        continue;
                    };
                    numbers += 1;
                    // Text KiCad did not format (stack-up fields, DRC rules) can carry trailing zeros.
                    let trailing_zero = raw.contains('.') && raw.ends_with('0');
                    if !trailing_zero && format_kicad_number(v, None).as_deref() != Some(raw) {
                        odd.push(format!("{}: {raw}", f.display()));
                    }
                }
            } else {
                stack.extend(doc.children(n));
            }
        }
    }
    println!(
        "value writers: {numbers} numbers and {strings} quoted strings of {checked} KiCad-written files written back identically ({} numbers and {} strings in {} files of the demo sample and the reference board)",
        corpus_counts.0, corpus_counts.1, corpus_counts.2
    );
    assert_eq!(
        odd.iter().take(20).collect::<Vec<_>>(),
        Vec::<&String>::new()
    );
    assert!(numbers > 1000);
}
