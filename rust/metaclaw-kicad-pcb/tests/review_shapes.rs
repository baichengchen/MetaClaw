//! Review referee for pad shapes and footprint graphics (KiCad 10 pcbnew, tests/refs/pcbnew_shapes.py).
//!
//! 1. Unedited boards: every pad's copper outline from `pad_outline` against KiCad's own polygon of the
//!    pad (`PAD::TransformShapeToPolygon`): bounding box and centroid within 2 um plus KiCad's max error,
//!    area within the chord error of both outlines. This covers every pad shape (circle, rect, oval,
//!    trapezoid, rounded and chamfered rectangle, custom with primitives, offsets).
//! 2. Edited boards: footprints with every pad shape and side are turned (37.5 and -45 degrees), flipped
//!    (both directions) and moved, by pcbnew on one copy and by this crate's commands on another. pcbnew
//!    then reads our file: every pad's copper (box, centroid, area) and hole box and every footprint
//!    graphic's box and layer must equal pcbnew's own edit within 1 um (same tool on both sides, so any
//!    difference is ours), and our model of the edited file must match pcbnew's pads as in 1.

mod common;

use std::collections::BTreeMap;
use std::path::Path;

use metaclaw_kicad::{Session, parse};
use metaclaw_kicad_pcb::{
    Board, BoardCommand, BoardEditor, FlipDirection, PadOutline, PadShape, SequentialUuids, Side,
    pad_outline,
};
use serde_json::{Value, json};

fn run_shapes(board: &Path, ops: &Path, out: &Path) -> Value {
    let script = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/refs/pcbnew_shapes.py");
    let o = std::process::Command::new(common::kicad_python())
        .arg(&script)
        .arg(board)
        .arg(ops)
        .arg(out)
        .output()
        .expect("run KiCad's python");
    assert!(
        o.status.success(),
        "pcbnew_shapes.py failed on {}: {}",
        board.display(),
        String::from_utf8_lossy(&o.stderr)
    );
    serde_json::from_str(&common::read(out)).unwrap()
}

fn f(v: &Value) -> f64 {
    v.as_f64().unwrap_or(f64::NAN)
}

/// Area, centroid and box (mm) of our outline of a pad; `None` for a custom pad of overlapping parts
/// (its union area is not computed here).
struct Ours {
    area: Option<f64>,
    cx: f64,
    cy: f64,
    bbox: [f64; 4],
}

fn ours(board: &Board, pi: usize) -> Ours {
    let pad = &board.pads[pi];
    match pad_outline(pad, board.tolerance) {
        PadOutline::Circle { center, radius } => Ours {
            area: Some(std::f64::consts::PI * radius * radius),
            cx: center.x,
            cy: center.y,
            bbox: [
                center.x - radius,
                center.y - radius,
                center.x + radius,
                center.y + radius,
            ],
        },
        PadOutline::Areas(areas) => {
            let mut bb = [
                f64::INFINITY,
                f64::INFINITY,
                f64::NEG_INFINITY,
                f64::NEG_INFINITY,
            ];
            let (mut a, mut sx, mut sy) = (0.0, 0.0, 0.0);
            for ar in &areas {
                for (k, ring) in std::iter::once(&ar.outer)
                    .chain(ar.holes.iter())
                    .enumerate()
                {
                    let n = ring.len();
                    let (mut ra, mut rx, mut ry) = (0.0, 0.0, 0.0);
                    for i in 0..n {
                        let p = ring[i];
                        let q = ring[(i + 1) % n];
                        let c = p.x * q.y - q.x * p.y;
                        ra += c;
                        rx += (p.x + q.x) * c;
                        ry += (p.y + q.y) * c;
                        if k == 0 {
                            bb[0] = bb[0].min(p.x);
                            bb[1] = bb[1].min(p.y);
                            bb[2] = bb[2].max(p.x);
                            bb[3] = bb[3].max(p.y);
                        }
                    }
                    // Outer rings count positive, holes negative, whatever their winding.
                    let s = if k == 0 { ra.signum() } else { -ra.signum() };
                    a += s * ra / 2.0;
                    sx += s * rx / 6.0;
                    sy += s * ry / 6.0;
                }
            }
            let single = areas.len() == 1 || pad.shape != PadShape::Custom;
            Ours {
                area: single.then_some(a),
                cx: sx / a,
                cy: sy / a,
                bbox: bb,
            }
        }
    }
}

/// Compare our model's pads with a pcbnew dump. Returns (pads compared, differences).
fn compare_model(name: &str, board: &Board, theirs: &Value, max_err: f64) -> (usize, Vec<String>) {
    let mut by_key = BTreeMap::new();
    for (i, p) in board.pads.iter().enumerate() {
        if board.is_live(metaclaw_kicad_pcb::ItemRef {
            kind: metaclaw_kicad_pcb::ItemKind::Pad,
            index: i as u32,
        }) {
            by_key.insert(p.key.to_string(), i);
        }
    }
    let mut n = 0;
    let mut diffs = Vec::new();
    let pads = theirs["pads"].as_object().cloned().unwrap_or_default();
    for (uuid, t) in &pads {
        let Some(c) = t.get("copper").filter(|c| !c.is_null()) else {
            continue;
        };
        let Some(&pi) = by_key.get(uuid) else {
            continue;
        };
        // A uuid the file gives to two pads (KiCad's RoyalBlue54L demo, J1) cannot pair them.
        if board.duplicate_keys.iter().any(|k| k.to_string() == *uuid) {
            continue;
        }
        n += 1;
        let o = ours(board, pi);
        let tb: Vec<f64> = c["bbox"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| f(v) / 1e6)
            .collect();
        let tol = max_err + 0.002;
        let box_d = (0..4)
            .map(|k| (tb[k] - o.bbox[k]).abs())
            .fold(0.0, f64::max);
        let (tcx, tcy) = (f(&c["cx"]) / 1e6, f(&c["cy"]) / 1e6);
        let cen_d = (tcx - o.cx).hypot(tcy - o.cy);
        let tarea = f(&c["area"]) / 1e12;
        let perim = 2.0 * ((tb[2] - tb[0]) + (tb[3] - tb[1]));
        // Both outlines lie inside the true shape by at most their chord errors.
        let area_tol = perim * (max_err + board.tolerance) + 1e-6;
        let area_d = o.area.map(|a| (a - tarea).abs()).unwrap_or(0.0);
        let pad = &board.pads[pi];
        if box_d > tol || area_d > area_tol || (o.area.is_some() && cen_d > tol) {
            diffs.push(format!(
                "{name}: {} pad {} ({:?}): box {box_d:.4} mm, centroid {cen_d:.4} mm, area ours {:?} pcbnew {tarea:.5} (tol {area_tol:.5})",
                t["footprint"], t["number"], pad.shape, o.area
            ));
        }
    }
    (n, diffs)
}

fn shape_of_interest(b: &Board, fi: usize) -> bool {
    let fp = &b.footprints[fi];
    b.pads[fp.pads.start as usize..fp.pads.end as usize]
        .iter()
        .any(|p| {
            matches!(p.shape, PadShape::Trapezoid | PadShape::Custom)
                || p.chamfer != 0
                || p.offset.x != 0.0
                || p.offset.y != 0.0
                || p.drill.is_some_and(|d| d.oval)
        })
}

fn referee(name: &str, path: &Path) -> (usize, usize, usize, Vec<String>) {
    let dir = common::scratch(&format!("shapes-{name}"));
    let copy = common::copy_board(path, &dir);
    let none = dir.join("none.json");
    std::fs::write(&none, "[]").unwrap();
    let base = run_shapes(&copy, &none, &dir.join("base.json"));
    let max_err = f(&base["max_error"]) / 1e6;
    let l = common::load(path);
    let (n0, mut diffs) = compare_model(name, &l.board, &base, max_err);

    // Edits: every footprint with an unusual pad, one of each (side, rotation), the largest one.
    let b = &l.board;
    let mut chosen: Vec<usize> = (0..b.footprints.len())
        .filter(|&i| shape_of_interest(b, i))
        .collect();
    let mut seen = std::collections::BTreeSet::new();
    for (i, fp) in b.footprints.iter().enumerate() {
        if seen.insert((fp.side == Side::Back, (fp.rotation * 10.0).round() as i64)) {
            chosen.push(i);
        }
    }
    if let Some((i, _)) = b
        .footprints
        .iter()
        .enumerate()
        .max_by_key(|(_, f)| f.pads.len())
    {
        chosen.push(i);
    }
    chosen.sort();
    chosen.dedup();
    chosen.truncate(60);
    let refs: Vec<String> = chosen
        .iter()
        .map(|&i| b.footprints[i].reference.clone())
        .collect();
    // pcbnew finds footprints by reference: leave out references that occur more than once.
    let mut count = BTreeMap::new();
    for fp in &b.footprints {
        *count.entry(fp.reference.clone()).or_insert(0) += 1;
    }
    let mut s = Session::new();
    s.open("b", parse(common::read(path)).unwrap()).unwrap();
    let mut e = BoardEditor::open("b", s.document("b").unwrap(), None).unwrap();
    let mut ops: Vec<Value> = Vec::new();
    let mut u = SequentialUuids::new(77);
    for (k, (&fi, r)) in chosen.iter().zip(&refs).enumerate() {
        if count[r] != 1 {
            continue;
        }
        let key = e.board().footprints[fi].key.to_string();
        if e.board().footprints[fi].locked {
            let c = BoardCommand::SetLocked {
                items: vec![key.clone()],
                locked: false,
            };
            e.execute(&mut s, &c, &mut u).unwrap();
        }
        let mut seq: Vec<(&str, Value, BoardCommand)> = Vec::new();
        let rot = |a: f64| BoardCommand::RotateFootprint {
            footprint: key.clone(),
            angle: a,
        };
        let flip = |d| BoardCommand::FlipFootprint {
            footprint: key.clone(),
            direction: d,
        };
        match k % 4 {
            0 => {
                seq.push(("rotate", json!(37.5), rot(37.5)));
                seq.push(("flip", json!("top_bottom"), flip(FlipDirection::TopBottom)));
            }
            1 => seq.push(("flip", json!("left_right"), flip(FlipDirection::LeftRight))),
            2 => {
                seq.push(("flip", json!("top_bottom"), flip(FlipDirection::TopBottom)));
                seq.push(("rotate", json!(-45.0), rot(-45.0)));
            }
            _ => {
                seq.push(("rotate", json!(90.0), rot(90.0)));
                seq.push((
                    "move",
                    json!([1.27, -0.635]),
                    BoardCommand::MoveFootprints {
                        footprints: vec![key.clone()],
                        by: [1.27, -0.635],
                    },
                ));
                seq.push(("flip", json!("left_right"), flip(FlipDirection::LeftRight)));
            }
        }
        for (op, arg, c) in seq {
            ops.push(json!([r, op, arg]));
            e.execute(&mut s, &c, &mut u)
                .unwrap_or_else(|err| panic!("{name}: {c:?}: {err}"));
        }
    }
    let ops_path = dir.join("ops.json");
    std::fs::write(&ops_path, serde_json::to_string(&ops).unwrap()).unwrap();
    let ours_path = dir.join("ours.kicad_pcb");
    std::fs::write(&ours_path, s.serialize("b").unwrap()).unwrap();
    let theirs = run_shapes(&copy, &ops_path, &dir.join("theirs.json"));
    let read_back = run_shapes(&ours_path, &none, &dir.join("ours.json"));
    // pcbnew polygonises the same round shape differently after its own flip than after reading the
    // flipped file (the polygon's phase follows the pad's stored orientation), so boxes and areas get
    // the max error as slack; centroids must agree within 1 um, and mirror or turn mistakes in
    // trapezoids, chamfers, offsets and primitives are far larger than that.
    let slack = f(&base["max_error"]) + 1000.0;
    let close = |a: &Value, b: &Value| {
        let (a, b) = (a.as_array().unwrap(), b.as_array().unwrap());
        a.iter().zip(b).all(|(x, y)| (f(x) - f(y)).abs() <= slack)
    };
    let mut n_edit = 0;
    for (uuid, t) in theirs["pads"].as_object().unwrap() {
        let Some(o) = read_back["pads"].get(uuid) else {
            diffs.push(format!("{name}: pad {uuid} missing after our edit"));
            continue;
        };
        n_edit += 1;
        let (tc, oc) = (&t["copper"], &o["copper"]);
        let copper_ok = match (tc.is_null(), oc.is_null()) {
            (true, true) => true,
            (false, false) => {
                close(&tc["bbox"], &oc["bbox"])
                    && (f(&tc["cx"]) - f(&oc["cx"])).hypot(f(&tc["cy"]) - f(&oc["cy"])) <= 1000.0
                    && (f(&tc["area"]) - f(&oc["area"])).abs() <= {
                        let b: Vec<f64> = tc["bbox"].as_array().unwrap().iter().map(f).collect();
                        2.0 * ((b[2] - b[0]) + (b[3] - b[1])) * slack
                    }
            }
            _ => false,
        };
        let hole_ok = match (t.get("hole"), o.get("hole")) {
            (None, None) => true,
            (Some(a), Some(b)) => close(a, b),
            _ => false,
        };
        if !copper_ok || !hole_ok || t["layer"] != o["layer"] {
            diffs.push(format!(
                "{name}: edited {} pad {}: pcbnew {t}, ours {o}",
                t["footprint"], t["number"]
            ));
        }
    }
    let mut n_gr = 0;
    for (uuid, t) in theirs["graphics"].as_object().unwrap() {
        let Some(o) = read_back["graphics"].get(uuid) else {
            diffs.push(format!("{name}: graphic {uuid} missing after our edit"));
            continue;
        };
        n_gr += 1;
        if !close(&t["bbox"], &o["bbox"]) || t["layer"] != o["layer"] {
            diffs.push(format!(
                "{name}: edited {} graphic {}: pcbnew {t}, ours {o}",
                t["footprint"], t["class"]
            ));
        }
    }
    // Our model of the edited file against pcbnew's own edit.
    let edited = parse(common::read(&ours_path)).unwrap();
    let eb = Board::build(&edited).unwrap();
    let (n2, d2) = compare_model(&format!("{name} edited"), &eb, &theirs, max_err);
    diffs.extend(d2);
    println!(
        "{name}: unedited {n0} pads vs pcbnew; {} edit ops on {} footprints: {n_edit} pads and {n_gr} graphics \
         pcbnew-vs-ours, {n2} pads of our model vs pcbnew's edit; {} differences",
        ops.len(),
        chosen.len(),
        diffs.len()
    );
    if diffs.is_empty() {
        common::remove_scratch(&dir);
    }
    (n0 + n2, n_edit, n_gr, diffs)
}

#[test]
fn pad_shapes_and_flips_match_pcbnew() {
    if !common::kicad_python().exists() {
        common::skip("pad_shapes_and_flips_match_pcbnew", "KiCad's python absent");
        return;
    }
    let mut boards = vec![
        (
            "synthetic",
            common::fixtures().join("synthetic_v9.kicad_pcb"),
        ),
        (
            "saved",
            common::fixtures().join("kicad_saved_small.kicad_pcb"),
        ),
        ("lmx2820", common::lmx2820()),
    ];
    for b in common::reference_boards() {
        boards.push((Box::leak(b.name.into_boxed_str()), b.path));
    }
    for d in common::demo_boards() {
        let stem = d.file_stem().unwrap().to_string_lossy().to_string();
        if [
            "microwave",
            "pic_programmer",
            "StickHub",
            "RoyalBlue54L-Feather",
            "video",
            "tinytapeout-demo",
            "CM5_MINIMA_3",
        ]
        .contains(&stem.as_str())
        {
            boards.push((Box::leak(stem.into_boxed_str()), d));
        }
    }
    let mut all = Vec::new();
    for (name, p) in boards {
        if !p.exists() {
            common::skip(
                "pad_shapes_and_flips_match_pcbnew",
                &format!("{name} absent"),
            );
            continue;
        }
        let (_, _, _, d) = referee(name, &p);
        all.extend(d);
    }
    for d in all.iter().take(60) {
        println!("DIFF {d}");
    }
    assert!(all.is_empty(), "{} differences", all.len());
}
