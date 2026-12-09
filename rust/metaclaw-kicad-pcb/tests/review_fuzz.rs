//! Review: no panic on any input. Real boards are truncated (and closed again so the tree accepts them),
//! have atoms replaced by hostile values, lists deleted or duplicated; every accepted text goes through
//! the whole pipeline (model, render geometry, 3D, pick index, editor with copper, connectivity, checks,
//! ratsnest, route candidates) and a few commands, each undone to the exact bytes. Commands with hostile
//! arguments (NaN, infinities, negative sizes, unknown keys and layers, out-of-range indices) must return
//! an error or work, never panic, and undo must restore the bytes.

mod common;

use std::panic::{AssertUnwindSafe, catch_unwind};
use std::path::Path;

use metaclaw_kicad::{Session, parse};
use metaclaw_kicad_pcb::{
    BBox, Board, BoardCommand, BoardEditor, CheckOptions, FlipDirection, GraphicShape, ItemKind,
    ItemRef, KeepoutRules, LayerSet, PickIndex, Pt, RectMode, RenderGeometry, RouteRequest,
    RouteStart, Scene3d, SequentialUuids, TrackEnd,
};

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
    fn below(&mut self, n: usize) -> usize {
        if n == 0 {
            0
        } else {
            (self.next() % n as u64) as usize
        }
    }
}

/// Byte ranges of atoms (bare tokens and quoted strings) and the positions of '(' with their ')'.
type Spans = Vec<(usize, usize)>;

fn scan(text: &str) -> (Spans, Spans) {
    let b = text.as_bytes();
    let mut atoms = Vec::new();
    let mut lists = Vec::new();
    let mut stack = Vec::new();
    let mut i = 0;
    while i < b.len() {
        match b[i] {
            b'(' => {
                stack.push(i);
                i += 1;
            }
            b')' => {
                if let Some(s) = stack.pop() {
                    lists.push((s, i + 1));
                }
                i += 1;
            }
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
                atoms.push((s, i));
            }
            c if c.is_ascii_whitespace() => i += 1,
            _ => {
                let s = i;
                while i < b.len()
                    && !b[i].is_ascii_whitespace()
                    && !matches!(b[i], b'(' | b')' | b'"')
                {
                    i += 1;
                }
                atoms.push((s, i));
            }
        }
    }
    (atoms, lists)
}

/// Truncate at `at` (a token boundary) and close every open list.
fn truncate_closed(text: &str, at: usize) -> String {
    let mut out = text[..at].to_string();
    let (_, _) = scan(&out);
    let mut depth = 0i64;
    let mut in_str = false;
    let mut esc = false;
    for c in out.bytes() {
        if in_str {
            if esc {
                esc = false;
            } else if c == b'\\' {
                esc = true;
            } else if c == b'"' {
                in_str = false;
            }
            continue;
        }
        match c {
            b'"' => in_str = true,
            b'(' => depth += 1,
            b')' => depth -= 1,
            _ => {}
        }
    }
    if in_str {
        out.push('"');
    }
    for _ in 0..depth.max(0) {
        out.push(')');
    }
    out
}

const HOSTILE: &[&str] = &[
    "nan",
    "inf",
    "-inf",
    "1e400",
    "-1e400",
    "1e300",
    "-1e300",
    "0",
    "-0",
    "\"\"",
    "x",
    "\"x\"",
    "999999999999",
    "-999999999",
    "1e-320",
    "yes",
    "no",
    "F.Cu",
    "B.Cu",
    "In99.Cu",
    "\"*.Cu\"",
    "()",
    "(at)",
    "(xy)",
    "(pts)",
    "(net)",
    "(net -1)",
    "(net 99999)",
    "(layers)",
    "(size)",
    "(drill)",
    "(at nan nan)",
    "(xy 1e308 -1e308)",
    "\"00000000-0000-0000-0000-000000000000\"",
    "(pts (xy 0 0))",
    "(pts (xy 0 0) (xy 0 0) (xy 0 0))",
    "(arc (start 0 0) (mid 0 0) (end 0 0))",
];

fn mutate(text: &str, rng: &mut Rng) -> (String, String) {
    let (atoms, lists) = scan(text);
    match rng.below(5) {
        0 => {
            // Truncate at an atom or list boundary.
            let at = if rng.below(2) == 0 && !atoms.is_empty() {
                atoms[rng.below(atoms.len())].1
            } else if !lists.is_empty() {
                lists[rng.below(lists.len())].0 + 1
            } else {
                text.len() / 2
            };
            (truncate_closed(text, at), format!("truncate at {at}"))
        }
        1 | 2 => {
            let mut out = text.to_string();
            let mut what = String::new();
            // Replace up to 3 atoms (from the end so earlier ranges stay valid).
            let mut picks: Vec<usize> = (0..1 + rng.below(3))
                .map(|_| rng.below(atoms.len()))
                .collect();
            picks.sort_unstable();
            picks.dedup();
            for &k in picks.iter().rev() {
                let (s, e) = atoms[k];
                let v = HOSTILE[rng.below(HOSTILE.len())];
                what.push_str(&format!(
                    "atom {s}..{e} {:?} -> {v}; ",
                    &text[s..e.min(s + 40)]
                ));
                out.replace_range(s..e, v);
            }
            (out, what)
        }
        3 => {
            let (s, e) = lists[rng.below(lists.len().saturating_sub(1))];
            let mut out = text.to_string();
            out.replace_range(s..e, "");
            (
                out,
                format!("delete list {s}..{e} {:?}", &text[s..e.min(s + 40)]),
            )
        }
        _ => {
            let (s, e) = lists[rng.below(lists.len().saturating_sub(1))];
            let mut out = text.to_string();
            let copy = text[s..e].to_string();
            out.insert_str(e, &format!(" {copy}"));
            (
                out,
                format!("duplicate list {s}..{e} {:?}", &text[s..e.min(s + 40)]),
            )
        }
    }
}

fn live_keys(b: &Board, kind: ItemKind) -> Vec<String> {
    (0..b.len_of(kind) as u32)
        .map(|index| ItemRef { kind, index })
        .filter(|&r| b.is_live(r))
        .map(|r| b.key_of(r).to_string())
        .collect()
}

/// Everything a viewer and editor would do with a board. Returns an error text on a mismatch (not on
/// a refused input).
fn pipeline(text: &str, rng: &mut Rng, commands: usize) -> Result<(), String> {
    let Ok(doc) = parse(text.to_string()) else {
        return Ok(());
    };
    let Ok(board) = Board::build(&doc) else {
        return Ok(());
    };
    let _ = board.counts();
    let _ = RenderGeometry::build(&board, &doc);
    let _ = Scene3d::build(&board);
    let pick = PickIndex::build(&board);
    let all = LayerSet(u128::MAX);
    let mut bb = board.outline.bbox;
    if bb.is_empty() {
        bb = BBox::around(Pt::new(0.0, 0.0), 50.0);
    }
    for _ in 0..20 {
        let p = Pt::new(
            bb.min.x + (rng.below(1000) as f64 / 1000.0) * (bb.max.x - bb.min.x + 1.0),
            bb.min.y + (rng.below(1000) as f64 / 1000.0) * (bb.max.y - bb.min.y + 1.0),
        );
        let _ = pick.hit_test(p, 0.2, all);
        let _ = pick.nearest_anchor(&board, p, 1.0, all);
        let _ = pick.in_rect(
            BBox {
                min: p,
                max: p.plus(Pt::new(2.0, 2.0)),
            },
            all,
            RectMode::Touching,
        );
    }
    let _ = pick.hit_test(Pt::new(f64::NAN, 0.0), f64::NAN, all);
    let _ = pick.hit_test(Pt::new(f64::INFINITY, 1e300), f64::INFINITY, all);
    let _ = pick.nearest_anchor(&board, Pt::new(f64::NAN, f64::NAN), f64::INFINITY, all);

    let mut s = Session::new();
    s.open("b", doc).map_err(|e| format!("{e}"))?;
    let Ok(mut e) = BoardEditor::open("b", s.document("b").unwrap(), None) else {
        return Ok(());
    };
    let _ = e.checks(&CheckOptions::default());
    let _ = e.connectivity().ratsnest();
    let _ = e.render();
    let pads = live_keys(e.board(), ItemKind::Pad);
    let tracks = live_keys(e.board(), ItemKind::Track);
    let fps = live_keys(e.board(), ItemKind::Footprint);
    let layer_names: Vec<String> = e
        .board()
        .layers
        .list
        .iter()
        .map(|l| l.name.clone())
        .collect();
    for _ in 0..3 {
        if let Some(p) = pads.get(rng.below(pads.len())) {
            let req = RouteRequest {
                start: RouteStart::Pad { pad: p.clone() },
                cursor: [rng.below(100) as f64, rng.below(100) as f64],
                layer: layer_names
                    .get(rng.below(layer_names.len()))
                    .cloned()
                    .unwrap_or_default(),
                width: None,
                snap_radius: None,
                posture: None,
            };
            let _ = e.route_candidate(&req);
        }
        if let Some(t) = tracks.get(rng.below(tracks.len())) {
            let req = RouteRequest {
                start: RouteStart::TrackEnd {
                    track: t.clone(),
                    end: TrackEnd::End,
                },
                cursor: [f64::NAN, 1e300],
                layer: "F.Cu".into(),
                width: Some(-1.0),
                snap_radius: Some(f64::INFINITY),
                posture: None,
            };
            let _ = e.route_candidate(&req);
        }
    }
    // A few commands, each undone to the exact bytes.
    let mut u = SequentialUuids::new(rng.next());
    for _ in 0..commands {
        let cmd = match rng.below(5) {
            0 => fps
                .get(rng.below(fps.len()))
                .map(|f| BoardCommand::MoveFootprints {
                    footprints: vec![f.clone()],
                    by: [1.0, -0.5],
                }),
            1 => fps
                .get(rng.below(fps.len()))
                .map(|f| BoardCommand::RotateFootprint {
                    footprint: f.clone(),
                    angle: 33.0,
                }),
            2 => fps
                .get(rng.below(fps.len()))
                .map(|f| BoardCommand::FlipFootprint {
                    footprint: f.clone(),
                    direction: FlipDirection::TopBottom,
                }),
            3 => tracks
                .get(rng.below(tracks.len()))
                .map(|t| BoardCommand::Delete {
                    items: vec![t.clone()],
                }),
            _ => pads
                .get(rng.below(pads.len()))
                .map(|p| BoardCommand::SetPadNet {
                    pad: p.clone(),
                    net: "FUZZ_NET".into(),
                }),
        };
        let Some(cmd) = cmd else { continue };
        let before = s.serialize("b").unwrap();
        if e.execute(&mut s, &cmd, &mut u).is_ok() {
            let _ = e.checks(&CheckOptions::default());
            e.undo(&mut s)
                .map_err(|err| format!("undo of {cmd:?}: {err}"))?;
            if s.serialize("b").unwrap() != before {
                return Err(format!("undo of {cmd:?} did not restore the bytes"));
            }
        } else if s.serialize("b").unwrap() != before {
            return Err(format!("failed {cmd:?} changed the bytes"));
        }
    }
    Ok(())
}

fn run_corpus(label: &str, path: &Path, rounds: usize, commands: usize, seed: u64) -> Vec<String> {
    let text = common::read(path);
    let mut rng = Rng(seed);
    let mut problems = Vec::new();
    let mut accepted = 0;
    for round in 0..rounds {
        let (m, what) = mutate(&text, &mut rng);
        if parse(m.clone()).is_ok() {
            accepted += 1;
        }
        let mut r2 = Rng(rng.next() | 1);
        let res = catch_unwind(AssertUnwindSafe(|| pipeline(&m, &mut r2, commands)));
        let problem = match res {
            Ok(Ok(())) => None,
            Ok(Err(e)) => Some(e),
            Err(p) => Some(
                p.downcast_ref::<String>()
                    .cloned()
                    .or_else(|| p.downcast_ref::<&str>().map(|s| s.to_string()))
                    .unwrap_or_else(|| "panic".into()),
            ),
        };
        if let Some(p) = problem {
            if let Ok(dir) = std::env::var("METACLAW_FUZZ_KEEP") {
                let _ = std::fs::write(
                    Path::new(&dir).join(format!("{label}-{round}.kicad_pcb")),
                    &m,
                );
            }
            problems.push(format!("{label} round {round} ({what}): {p}"));
        }
    }
    println!(
        "{label}: {rounds} mutations, {accepted} parsed, {} problems",
        problems.len()
    );
    problems
}

#[test]
fn mutated_real_boards_never_panic() {
    let mut problems = Vec::new();
    let fx = common::fixtures();
    let quiet = std::panic::take_hook();
    std::panic::set_hook(Box::new(|_| {}));
    let release = !cfg!(debug_assertions);
    // METACLAW_FUZZ_ROUNDS sets the number of mutations per small fixture (a longer run).
    let small = std::env::var("METACLAW_FUZZ_ROUNDS")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(if release { 400 } else { 60 });
    problems.extend(run_corpus(
        "synthetic",
        &fx.join("synthetic_v9.kicad_pcb"),
        small,
        4,
        0x1234_5678,
    ));
    problems.extend(run_corpus(
        "saved",
        &fx.join("kicad_saved_small.kicad_pcb"),
        small,
        4,
        0x9abc_def1,
    ));
    let demos = common::demo_boards();
    for d in demos.iter().filter(|p| {
        std::fs::metadata(p)
            .map(|m| m.len() < 700_000)
            .unwrap_or(false)
    }) {
        let name = d.file_stem().unwrap().to_string_lossy().to_string();
        problems.extend(run_corpus(
            &name,
            d,
            if release { 40 } else { 4 },
            2,
            0x5151 + name.len() as u64,
        ));
    }
    if release {
        for b in common::boards_under_test() {
            problems.extend(run_corpus(&b.name, &b.path, 8, 1, 0x7777));
        }
    }
    std::panic::set_hook(quiet);
    assert!(
        problems.is_empty(),
        "{} problems:\n{}",
        problems.len(),
        problems.join("\n")
    );
}

/// Hostile command arguments on the fixture: an error or a working edit, never a panic; undo restores.
#[test]
fn hostile_commands_never_panic() {
    let text = common::read(&common::fixtures().join("kicad_saved_small.kicad_pcb"));
    let mut s = Session::new();
    s.open("b", parse(text).unwrap()).unwrap();
    let mut e = BoardEditor::open("b", s.document("b").unwrap(), None).unwrap();
    let b = e.board();
    let fp = live_keys(b, ItemKind::Footprint)[0].clone();
    let tr = live_keys(b, ItemKind::Track)[0].clone();
    let via = live_keys(b, ItemKind::Via)[0].clone();
    let pad = live_keys(b, ItemKind::Pad)[0].clone();
    let zone = b
        .zones
        .iter()
        .find(|z| z.owner.is_none())
        .unwrap()
        .key
        .to_string();
    let gr = b
        .graphics
        .iter()
        .find(|g| g.owner.is_none())
        .unwrap()
        .key
        .to_string();
    let net = b.net(b.tracks[0].net).name.clone();
    let n = f64::NAN;
    let i = f64::INFINITY;
    let cmds = vec![
        BoardCommand::MoveFootprints {
            footprints: vec![fp.clone()],
            by: [n, 0.0],
        },
        BoardCommand::MoveFootprints {
            footprints: vec![fp.clone()],
            by: [i, 0.0],
        },
        BoardCommand::MoveFootprints {
            footprints: vec![fp.clone()],
            by: [1e300, 1e300],
        },
        BoardCommand::MoveFootprints {
            footprints: vec!["nope".into()],
            by: [1.0, 0.0],
        },
        BoardCommand::MoveFootprints {
            footprints: vec![],
            by: [1.0, 0.0],
        },
        BoardCommand::MoveFootprints {
            footprints: vec![fp.clone(), fp.clone()],
            by: [1.0, 0.0],
        },
        BoardCommand::MoveFootprints {
            footprints: vec![tr.clone()],
            by: [1.0, 0.0],
        },
        BoardCommand::RotateFootprint {
            footprint: fp.clone(),
            angle: n,
        },
        BoardCommand::RotateFootprint {
            footprint: fp.clone(),
            angle: 1e300,
        },
        BoardCommand::RotateFootprint {
            footprint: fp.clone(),
            angle: -720.0,
        },
        BoardCommand::RotateFootprint {
            footprint: pad.clone(),
            angle: 90.0,
        },
        BoardCommand::FlipFootprint {
            footprint: via.clone(),
            direction: FlipDirection::LeftRight,
        },
        BoardCommand::SetFootprintField {
            footprint: fp.clone(),
            name: "".into(),
            value: "x".into(),
        },
        BoardCommand::SetFootprintField {
            footprint: fp.clone(),
            name: "Reference".into(),
            value: "\"\\\n)(".into(),
        },
        BoardCommand::SetLocked {
            items: vec![pad.clone()],
            locked: true,
        },
        BoardCommand::AddTrack {
            start: [0.0, 0.0],
            end: [0.0, 0.0],
            mid: None,
            width: 0.2,
            layer: "F.Cu".into(),
            net: net.clone(),
        },
        BoardCommand::AddTrack {
            start: [0.0, 0.0],
            end: [1.0, 0.0],
            mid: Some([0.5, 0.0]),
            width: 0.2,
            layer: "F.Cu".into(),
            net: net.clone(),
        },
        BoardCommand::AddTrack {
            start: [0.0, 0.0],
            end: [1.0, 0.0],
            mid: Some([0.0, 0.0]),
            width: 0.2,
            layer: "F.Cu".into(),
            net: net.clone(),
        },
        BoardCommand::AddTrack {
            start: [n, 0.0],
            end: [1.0, 0.0],
            mid: None,
            width: 0.2,
            layer: "F.Cu".into(),
            net: net.clone(),
        },
        BoardCommand::AddTrack {
            start: [0.0, 0.0],
            end: [1.0, 0.0],
            mid: None,
            width: -0.2,
            layer: "F.Cu".into(),
            net: net.clone(),
        },
        BoardCommand::AddTrack {
            start: [0.0, 0.0],
            end: [1.0, 0.0],
            mid: None,
            width: n,
            layer: "F.Cu".into(),
            net: net.clone(),
        },
        BoardCommand::AddTrack {
            start: [0.0, 0.0],
            end: [1.0, 0.0],
            mid: None,
            width: 0.2,
            layer: "F.SilkS".into(),
            net: net.clone(),
        },
        BoardCommand::AddTrack {
            start: [0.0, 0.0],
            end: [1.0, 0.0],
            mid: None,
            width: 0.2,
            layer: "Nope".into(),
            net: net.clone(),
        },
        BoardCommand::AddTrack {
            start: [0.0, 0.0],
            end: [1.0, 0.0],
            mid: None,
            width: 0.2,
            layer: "F.Cu".into(),
            net: "".into(),
        },
        BoardCommand::Delete { items: vec![] },
        BoardCommand::Delete {
            items: vec!["nope".into()],
        },
        BoardCommand::Delete {
            items: vec![tr.clone(), tr.clone()],
        },
        BoardCommand::Delete {
            items: vec![fp.clone(), pad.clone()],
        },
        BoardCommand::MoveTrackEnd {
            track: tr.clone(),
            end: TrackEnd::Start,
            to: [n, n],
            drag: true,
        },
        BoardCommand::MoveTrackEnd {
            track: via.clone(),
            end: TrackEnd::Start,
            to: [1.0, 1.0],
            drag: true,
        },
        BoardCommand::MoveTracks {
            tracks: vec![tr.clone()],
            by: [i, 0.0],
            drag: true,
        },
        BoardCommand::SetTrackWidth {
            tracks: vec![tr.clone()],
            width: 0.0,
        },
        BoardCommand::SetTrackWidth {
            tracks: vec![tr.clone()],
            width: -1.0,
        },
        BoardCommand::SetTrackWidth {
            tracks: vec![tr.clone()],
            width: n,
        },
        BoardCommand::SetTrackLayer {
            tracks: vec![tr.clone()],
            layer: "Edge.Cuts".into(),
        },
        BoardCommand::SetNet {
            items: vec![tr.clone()],
            net: "".into(),
        },
        BoardCommand::SetNet {
            items: vec![gr.clone()],
            net: net.clone(),
        },
        BoardCommand::AddVia {
            at: [0.0, 0.0],
            size: 0.2,
            drill: 0.4,
            from: None,
            to: None,
            net: net.clone(),
        },
        BoardCommand::AddVia {
            at: [0.0, 0.0],
            size: -1.0,
            drill: 0.1,
            from: None,
            to: None,
            net: net.clone(),
        },
        BoardCommand::AddVia {
            at: [0.0, 0.0],
            size: 0.6,
            drill: 0.3,
            from: Some("B.Cu".into()),
            to: Some("F.Cu".into()),
            net: net.clone(),
        },
        BoardCommand::AddVia {
            at: [0.0, 0.0],
            size: 0.6,
            drill: 0.3,
            from: Some("F.Cu".into()),
            to: Some("F.Cu".into()),
            net: net.clone(),
        },
        BoardCommand::AddVia {
            at: [0.0, 0.0],
            size: 0.6,
            drill: 0.3,
            from: Some("F.SilkS".into()),
            to: None,
            net: net.clone(),
        },
        BoardCommand::MoveVias {
            vias: vec![via.clone()],
            by: [n, 0.0],
            drag: true,
        },
        BoardCommand::RenameNet {
            from: net.clone(),
            to: "".into(),
        },
        BoardCommand::RenameNet {
            from: net.clone(),
            to: net.clone(),
        },
        BoardCommand::RenameNet {
            from: "nope".into(),
            to: "x".into(),
        },
        BoardCommand::RenameNet {
            from: "".into(),
            to: "x".into(),
        },
        BoardCommand::SetPadNet {
            pad: fp.clone(),
            net: net.clone(),
        },
        BoardCommand::SetZoneOutline {
            zone: zone.clone(),
            polygons: vec![],
        },
        BoardCommand::SetZoneOutline {
            zone: zone.clone(),
            polygons: vec![vec![]],
        },
        BoardCommand::SetZoneOutline {
            zone: zone.clone(),
            polygons: vec![vec![[0.0, 0.0], [1.0, 1.0]]],
        },
        BoardCommand::SetZoneOutline {
            zone: zone.clone(),
            polygons: vec![vec![[0.0, 0.0], [n, 1.0], [1.0, 0.0]]],
        },
        BoardCommand::MoveZoneVertex {
            zone: zone.clone(),
            polygon: 99,
            index: 0,
            to: [0.0, 0.0],
        },
        BoardCommand::MoveZoneVertex {
            zone: zone.clone(),
            polygon: 0,
            index: usize::MAX,
            to: [0.0, 0.0],
        },
        BoardCommand::MoveZoneVertex {
            zone: zone.clone(),
            polygon: 0,
            index: 0,
            to: [n, 0.0],
        },
        BoardCommand::MoveZone {
            zone: zone.clone(),
            by: [i, 0.0],
        },
        BoardCommand::MoveZone {
            zone: tr.clone(),
            by: [1.0, 0.0],
        },
        BoardCommand::SetZonePriority {
            zone: zone.clone(),
            priority: i64::MIN,
        },
        BoardCommand::SetZoneLayers {
            zone: zone.clone(),
            layers: vec![],
        },
        BoardCommand::SetZoneLayers {
            zone: zone.clone(),
            layers: vec!["Nope".into()],
        },
        BoardCommand::AddKeepout {
            layers: vec![],
            polygon: vec![[0.0, 0.0], [1.0, 0.0], [1.0, 1.0]],
            rules: KeepoutRules::default(),
            name: None,
        },
        BoardCommand::AddKeepout {
            layers: vec!["F.Cu".into()],
            polygon: vec![],
            rules: KeepoutRules::default(),
            name: None,
        },
        BoardCommand::AddKeepout {
            layers: vec!["F.Cu".into()],
            polygon: vec![[n, 0.0], [1.0, 0.0], [1.0, 1.0]],
            rules: KeepoutRules::default(),
            name: Some("\"q\"".into()),
        },
        BoardCommand::AddGraphic {
            layer: "F.SilkS".into(),
            shape: GraphicShape::Circle {
                center: [0.0, 0.0],
                radius: -1.0,
            },
            width: 0.1,
            fill: false,
        },
        BoardCommand::AddGraphic {
            layer: "F.SilkS".into(),
            shape: GraphicShape::Poly { points: vec![] },
            width: 0.1,
            fill: true,
        },
        BoardCommand::AddGraphic {
            layer: "Edge.Cuts".into(),
            shape: GraphicShape::Arc {
                start: [0.0, 0.0],
                mid: [0.0, 0.0],
                end: [0.0, 0.0],
            },
            width: 0.1,
            fill: false,
        },
        BoardCommand::AddGraphic {
            layer: "Edge.Cuts".into(),
            shape: GraphicShape::Line {
                start: [n, n],
                end: [i, i],
            },
            width: n,
            fill: false,
        },
        BoardCommand::AddGraphic {
            layer: "Nope".into(),
            shape: GraphicShape::Line {
                start: [0.0, 0.0],
                end: [1.0, 1.0],
            },
            width: 0.1,
            fill: false,
        },
        BoardCommand::SetGraphicShape {
            item: gr.clone(),
            shape: GraphicShape::Poly {
                points: vec![[0.0, 0.0]],
            },
        },
        BoardCommand::SetGraphicShape {
            item: tr.clone(),
            shape: GraphicShape::Line {
                start: [0.0, 0.0],
                end: [1.0, 1.0],
            },
        },
        BoardCommand::MoveGraphics {
            items: vec![gr.clone()],
            by: [n, 0.0],
        },
        BoardCommand::AddText {
            layer: "F.SilkS".into(),
            text: "".into(),
            at: [0.0, 0.0],
            angle: n,
            size: Some(-1.0),
            thickness: Some(n),
        },
        BoardCommand::AddText {
            layer: "F.SilkS".into(),
            text: "a\"b\\c\nd".into(),
            at: [0.0, 0.0],
            angle: 0.0,
            size: Some(1.0),
            thickness: Some(0.15),
        },
    ];
    let mut u = SequentialUuids::new(7);
    let mut problems = Vec::new();
    let quiet = std::panic::take_hook();
    std::panic::set_hook(Box::new(|_| {}));
    let mut accepted = Vec::new();
    for cmd in &cmds {
        let before = s.serialize("b").unwrap();
        let r = catch_unwind(AssertUnwindSafe(|| e.execute(&mut s, cmd, &mut u)));
        match r {
            Err(p) => {
                let msg = p
                    .downcast_ref::<String>()
                    .cloned()
                    .or_else(|| p.downcast_ref::<&str>().map(|s| s.to_string()))
                    .unwrap_or_default();
                problems.push(format!("PANIC {cmd:?}: {msg}"));
                break;
            }
            Ok(Err(_)) => {
                if s.serialize("b").unwrap() != before {
                    problems.push(format!("failed command changed bytes: {cmd:?}"));
                }
            }
            Ok(Ok(_)) => {
                let after = s.serialize("b").unwrap();
                let t = String::from_utf8(after.clone()).unwrap();
                let txt_ok = parse(t.clone())
                    .ok()
                    .and_then(|d| Board::build(&d).ok())
                    .is_some();
                if !txt_ok {
                    problems.push(format!(
                        "accepted command wrote a board that does not build: {cmd:?}"
                    ));
                }
                // Values KiCad cannot read.
                for bad in ["NaN", "nan", "inf", "1e300", "e+"] {
                    if t.contains(bad) && !String::from_utf8(before.clone()).unwrap().contains(bad)
                    {
                        problems.push(format!("accepted command wrote {bad:?}: {cmd:?}"));
                    }
                }
                let d = e.differences_from_rebuild(s.document("b").unwrap());
                if !d.is_empty() {
                    problems.push(format!(
                        "incremental differs after {cmd:?}: {:?}",
                        &d[..d.len().min(3)]
                    ));
                }
                accepted.push(format!("{cmd:?}"));
                if e.undo(&mut s).is_err() || s.serialize("b").unwrap() != before {
                    problems.push(format!("undo did not restore: {cmd:?}"));
                }
            }
        }
    }
    std::panic::set_hook(quiet);
    println!(
        "accepted {} of {} hostile commands:",
        accepted.len(),
        cmds.len()
    );
    for a in &accepted {
        println!("  {a}");
    }
    assert!(problems.is_empty(), "{}", problems.join("\n"));
}

/// Route requests with a NaN or infinite cursor, width or snap radius are refused (a NaN path meets no
/// copper and used to come back as clear).
#[test]
fn hostile_route_requests_are_refused() {
    let text = common::read(&common::fixtures().join("kicad_saved_small.kicad_pcb"));
    let mut s = Session::new();
    s.open("b", parse(text).unwrap()).unwrap();
    let e = BoardEditor::open("b", s.document("b").unwrap(), None).unwrap();
    let pad = e
        .board()
        .pads
        .iter()
        .find(|p| p.layers.contains(e.board().layers.get("F.Cu").unwrap()))
        .unwrap()
        .key
        .to_string();
    let req = |cursor: [f64; 2], width: Option<f64>, snap: Option<f64>| RouteRequest {
        start: RouteStart::Pad { pad: pad.clone() },
        cursor,
        layer: "F.Cu".into(),
        width,
        snap_radius: snap,
        posture: None,
    };
    assert!(e.route_candidate(&req([20.0, 20.0], None, None)).is_ok());
    for bad in [
        req([f64::NAN, 20.0], None, None),
        req([20.0, f64::INFINITY], None, None),
        req([1e300, 0.0], None, None),
        req([20.0, 20.0], Some(f64::INFINITY), None),
        req([20.0, 20.0], Some(-0.1), None),
        req([20.0, 20.0], None, Some(f64::NAN)),
        req([20.0, 20.0], None, Some(-1.0)),
    ] {
        assert!(e.route_candidate(&bad).is_err(), "{bad:?}");
    }
}
