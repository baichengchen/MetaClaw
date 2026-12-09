//! Hostile input: every schematic of the corpus (fixtures always; the reference project and KiCad's demos when present) is
//! corrupted in ways that keep it a readable S-expression (atoms replaced by hostile values, lists deleted,
//! duplicated or cut short, a sheet pointed at its own file) and then run through everything a caller can
//! reach: model, hierarchy, netlist, drawing, geometry queries, checks, an editor with random commands and
//! their undo. Nothing may panic; an error is an acceptable answer. A failure prints the file, the mutation
//! and the panic message; the corrupted text is written to the OS temp folder for reproduction.

mod common;
mod edit_common;

use std::panic::{AssertUnwindSafe, catch_unwind};
use std::path::Path;
use std::time::Instant;

use common::{demo_projects, files_below, fixtures, read_documents, reference_projects};
use edit_common::random::{Rng, command};
use metaclaw_kicad::{Document, parse};
use metaclaw_kicad_sch::checks::{
    dangling_labels, duplicate_references, unannotated, unconnected_pins,
};
use metaclaw_kicad_sch::{
    Project, Pt, Rect, SchEditor, Schematic, SeededUuids, SheetQuery, build_netlist, draw_instance,
};

#[derive(Clone, Copy, PartialEq)]
enum Tok {
    Open,
    Close,
    Atom,
}

/// Tokens of an S-expression text with their byte ranges (strings with escapes are one atom).
fn tokens(text: &str) -> Vec<(Tok, usize, usize)> {
    let b = text.as_bytes();
    let mut out = Vec::new();
    let mut i = 0;
    while i < b.len() {
        match b[i] {
            b'(' => {
                out.push((Tok::Open, i, i + 1));
                i += 1;
            }
            b')' => {
                out.push((Tok::Close, i, i + 1));
                i += 1;
            }
            c if c.is_ascii_whitespace() => i += 1,
            b'"' => {
                let s = i;
                i += 1;
                while i < b.len() && b[i] != b'"' {
                    if b[i] == b'\\' {
                        i += 1;
                    }
                    i += 1;
                }
                i = (i + 1).min(b.len());
                out.push((Tok::Atom, s, i));
            }
            _ => {
                let s = i;
                while i < b.len() && !b[i].is_ascii_whitespace() && b[i] != b'(' && b[i] != b')' {
                    i += 1;
                }
                out.push((Tok::Atom, s, i));
            }
        }
    }
    out
}

fn matching_close(toks: &[(Tok, usize, usize)], open: usize) -> Option<usize> {
    let mut depth = 0i32;
    for (k, t) in toks.iter().enumerate().skip(open) {
        match t.0 {
            Tok::Open => depth += 1,
            Tok::Close => {
                depth -= 1;
                if depth == 0 {
                    return Some(k);
                }
            }
            Tok::Atom => {}
        }
    }
    None
}

const HOSTILE: [&str; 30] = [
    "nan",
    "inf",
    "-inf",
    "1e308",
    "-1e308",
    "1e-320",
    "0",
    "-0",
    "4294967296",
    "-99999999999999999999",
    "\"\"",
    "\"${Reference}\"",
    "\"${\"",
    "\"~\"",
    "\"{\"",
    "\"D[\"",
    "\"D[0..99999]\"",
    "\"A{B{C}}\"",
    "\"/\"",
    "\"../x.kicad_sch\"",
    "x",
    "yes",
    "no",
    "\"\\\\\"",
    "()",
    "(at)",
    "(at nan nan nan)",
    "\"{slash}\"",
    "\"USB{DP DM}\"",
    "-90",
];

/// One mutation of `text`: a description and the new text.
fn mutate(text: &str, rng: &mut Rng, self_name: &str) -> (String, String) {
    let toks = tokens(text);
    let atoms: Vec<usize> = (0..toks.len())
        .filter(|&k| toks[k].0 == Tok::Atom)
        .collect();
    let opens: Vec<usize> = (1..toks.len())
        .filter(|&k| toks[k].0 == Tok::Open)
        .collect();
    if atoms.is_empty() || opens.is_empty() {
        return ("empty".into(), String::new());
    }
    match rng.below(7) {
        0 | 1 => {
            let a = toks[*rng.pick(&atoms).unwrap()];
            let h = HOSTILE[rng.below(HOSTILE.len())];
            (
                format!("atom at {} -> {h}", a.1),
                format!("{}{h}{}", &text[..a.1], &text[a.2..]),
            )
        }
        2 => {
            let o = *rng.pick(&opens).unwrap();
            let Some(c) = matching_close(&toks, o) else {
                return ("unbalanced".into(), text.to_string());
            };
            let (s, e) = (toks[o].1, toks[c].2);
            (
                format!("delete list at {s}"),
                format!("{}{}", &text[..s], &text[e..]),
            )
        }
        3 => {
            let o = *rng.pick(&opens).unwrap();
            let Some(c) = matching_close(&toks, o) else {
                return ("unbalanced".into(), text.to_string());
            };
            let (s, e) = (toks[o].1, toks[c].2);
            (
                format!("duplicate list at {s}"),
                format!("{}{} {}", &text[..e], &text[s..e], &text[e..]),
            )
        }
        4 => {
            // Cut after a token and close every list still open.
            let k = rng.below(toks.len());
            let mut depth = 0usize;
            for t in &toks[..=k] {
                match t.0 {
                    Tok::Open => depth += 1,
                    Tok::Close => depth = depth.saturating_sub(1),
                    Tok::Atom => {}
                }
            }
            (
                format!("cut after {}", toks[k].2),
                format!("{}{}\n", &text[..toks[k].2], ")".repeat(depth)),
            )
        }
        5 => {
            let a = toks[*rng.pick(&atoms).unwrap()];
            (
                format!("delete atom at {}", a.1),
                format!("{}{}", &text[..a.1], &text[a.2..]),
            )
        }
        _ => {
            // A sheet that names its own file (or its parent): KiCad refuses recursion.
            match text.find("(property \"Sheetfile\" \"") {
                Some(p) => {
                    let s = p + "(property \"Sheetfile\" \"".len();
                    let e = s + text[s..].find('"').unwrap_or(0);
                    (
                        format!("Sheetfile at {s} -> {self_name}"),
                        format!("{}{self_name}{}", &text[..s], &text[e..]),
                    )
                }
                None => {
                    let a = toks[*rng.pick(&atoms).unwrap()];
                    (
                        format!("atom at {} -> 1e308", a.1),
                        format!("{}1e308{}", &text[..a.1], &text[a.2..]),
                    )
                }
            }
        }
    }
}

/// Everything a caller can reach for a project; panics propagate.
fn exercise(root: &str, texts: &[(String, String)], rng: &mut Rng) {
    let parse_all = || -> Vec<(String, Document)> {
        texts
            .iter()
            .filter_map(|(p, t)| Some((p.clone(), parse(t.clone()).ok()?)))
            .collect()
    };
    let docs = parse_all();
    for (_, d) in &docs {
        let _ = Schematic::read(d);
    }
    let Ok(project) = Project::build(root, docs.iter().map(|(p, d)| (p.as_str(), d))) else {
        return;
    };
    let nl = build_netlist(&project);
    let _ = duplicate_references(&project);
    let _ = unannotated(&project);
    let _ = unconnected_pins(&project, &nl);
    let _ = dangling_labels(&project, &nl);
    let _ = project.pages();
    let _ = project.placed_symbols();
    for i in 0..project.instances.len().min(4) {
        let d = draw_instance(&project, i);
        let _ = serde_json::to_string(&d);
        let q = SheetQuery::for_instance(&project, i);
        let sch = project.schematic(i);
        for s in 0..sch.symbols.len().min(40) {
            let _ = q.symbol_bbox(s);
            let _ = q.symbol_bbox_with_fields(s);
            for p in q.pins(s) {
                let _ = q.attached_at(p.end);
            }
        }
        for _ in 0..5 {
            let p = rng.point();
            let _ = q.hit_test(p, 1.0);
            let _ = q.attached_at(p);
        }
        let _ = q.hit_test(Pt::new(f64::NAN, f64::INFINITY), f64::NAN);
        let _ = q.items_in_rect(
            Rect::from_points(Pt::new(0.0, 0.0), Pt::new(500.0, 500.0)),
            true,
        );
        let _ = q.items_in_rect(
            Rect {
                min: Pt::new(f64::NAN, 0.0),
                max: Pt::new(1.0, f64::NAN),
            },
            false,
        );
    }
    let Ok(mut ed) = SchEditor::open(root, parse_all()) else {
        return;
    };
    let before: Vec<(String, Vec<u8>)> = ed
        .project()
        .files
        .keys()
        .map(|k| (k.clone(), ed.serialize(k).unwrap()))
        .collect();
    let mut uuids = SeededUuids::new(rng.next());
    let mut done = 0;
    for k in 0..12 {
        if let Some(cmd) = command(&ed, rng, k, None)
            && ed.execute(&cmd, &mut uuids).is_ok()
        {
            done += 1;
        }
    }
    let _ = ed.netlist();
    for _ in 0..done {
        ed.undo().expect("undo of an executed command");
    }
    for (k, b) in before {
        assert!(ed.serialize(&k).unwrap() == b, "undo did not restore {k}");
    }
}

fn panic_text(e: &(dyn std::any::Any + Send)) -> String {
    e.downcast_ref::<String>()
        .cloned()
        .or_else(|| e.downcast_ref::<&str>().map(|s| s.to_string()))
        .unwrap_or_default()
}

/// Mutate each file of a project `per_file` times and exercise the project; returns the failures.
fn fuzz_project(
    name: &str,
    dir: &Path,
    root: &str,
    per_file: usize,
    seed: u64,
    fails: &mut Vec<String>,
    slowest: &mut f64,
) -> usize {
    let verbose = std::env::var_os("METACLAW_SCH_FUZZ_VERBOSE").is_some();
    let docs = read_documents(dir);
    let texts: Vec<(String, String)> = docs.iter().map(|(p, d)| (p.clone(), d.print())).collect();
    let mut rng = Rng(seed);
    let mut runs = 0;
    for (fi, (path, text)) in texts.iter().enumerate() {
        let self_name = Path::new(path)
            .file_name()
            .map(|n| n.to_string_lossy().into_owned())
            .unwrap_or_default();
        for m in 0..per_file {
            let (what, new) = mutate(text, &mut rng, &self_name);
            if parse(new.clone()).is_err() {
                continue;
            }
            let mut set = texts.clone();
            set[fi].1 = new.clone();
            let mut r2 = Rng(rng.next());
            runs += 1;
            if verbose {
                eprintln!("RUN {name}/{path} {m}: {what}");
            }
            let clock = Instant::now();
            let res = catch_unwind(AssertUnwindSafe(|| exercise(root, &set, &mut r2)));
            let secs = clock.elapsed().as_secs_f64();
            if secs > *slowest {
                *slowest = secs;
            }
            if let Err(e) = res {
                let keep = std::env::temp_dir().join(format!(
                    "metaclaw-sch-fuzz-{}-{}-{m}.kicad_sch",
                    name.replace(['/', ' '], "_"),
                    self_name
                ));
                let _ = std::fs::write(&keep, &new);
                fails.push(format!(
                    "{name}/{path}: {what}: {} (text kept at {})",
                    panic_text(&*e),
                    keep.display()
                ));
            }
        }
    }
    runs
}

#[test]
fn corrupted_files_never_panic() {
    let t = Instant::now();
    let per: usize = std::env::var("METACLAW_SCH_FUZZ_PER_FILE")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(if cfg!(debug_assertions) { 6 } else { 40 });
    let mut fails = Vec::new();
    let mut runs = 0;
    let mut slowest = 0.0f64;
    // Fixtures: the usb sheet and every probe.
    let fx = fixtures();
    let usb = std::env::temp_dir().join(format!("metaclaw-sch-fuzz-usb-{}", std::process::id()));
    std::fs::create_dir_all(&usb).unwrap();
    std::fs::copy(
        fx.join("usb_sheet.kicad_sch"),
        usb.join("usb_sheet.kicad_sch"),
    )
    .unwrap();
    runs += fuzz_project(
        "usb",
        &usb,
        "usb_sheet.kicad_sch",
        per * 3,
        1,
        &mut fails,
        &mut slowest,
    );
    let _ = std::fs::remove_dir_all(&usb);
    for probe in files_below(&fx.join("probes"), ".kicad_sch") {
        let file = probe.file_name().unwrap().to_string_lossy().into_owned();
        if !file.starts_with("root") {
            continue;
        }
        let dir = probe.parent().unwrap();
        let name = dir.file_name().unwrap().to_string_lossy().into_owned();
        runs += fuzz_project(&name, dir, &file, per, 2, &mut fails, &mut slowest);
    }
    let mut big = 0;
    for c in reference_projects().into_iter().chain(demo_projects()) {
        let size: u64 = files_below(&c.dir, ".kicad_sch")
            .iter()
            .filter_map(|p| std::fs::metadata(p).ok())
            .map(|m| m.len())
            .sum();
        // Large projects cost a netlist per run; fewer mutations there.
        let n = if size > 3_000_000 {
            big += 1;
            (per / 10).max(1)
        } else if size > 1_000_000 {
            (per / 4).max(1)
        } else {
            per
        };
        runs += fuzz_project(&c.name, &c.dir, &c.root, n, 3, &mut fails, &mut slowest);
    }
    println!(
        "fuzz: {runs} corrupted projects exercised ({big} large), {} panics, slowest run {slowest:.2} s, {:.1} s in all",
        fails.len(),
        t.elapsed().as_secs_f64()
    );
    for f in fails.iter().take(40) {
        println!("PANIC {f}");
    }
    assert!(fails.is_empty(), "{} inputs panicked", fails.len());
}
