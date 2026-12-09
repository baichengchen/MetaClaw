//! Every zone fill of each board under test (KiCad demo boards, then the reference project's boards)
//! triangulated: the triangles turn one way (no inverted area) and
//! cover the fill's area (KiCad writes each filled polygon as one ring, holes joined by zero-width cuts, so
//! the ring's signed area is the copper area) to within 1e-6 of it.

mod common;

use std::time::Instant;

use metaclaw_kicad_pcb::{earcut, triangle_area};

fn ring_area(c: &[f64]) -> f64 {
    let n = c.len() / 2;
    let mut s = 0.0;
    for i in 0..n {
        let j = (i + 1) % n;
        s += c[2 * i] * c[2 * j + 1] - c[2 * j] * c[2 * i + 1];
    }
    s / 2.0
}

fn check(name: &str, path: &std::path::Path) {
    let l = common::load(path);
    let (mut fills, mut points, mut triangles) = (0usize, 0usize, 0usize);
    let mut worst = 0.0f64;
    let mut total_area = 0.0;
    let mut inverted_total = 0.0;
    let t = Instant::now();
    for z in &l.board.zones {
        for f in &z.fills {
            let list = l.board.fill_point_list(&l.doc, f).unwrap();
            assert_eq!(list.arcs, 0, "fills are polylines");
            let c = &list.coords;
            let tri = earcut(c, &[]);
            fills += 1;
            points += list.count();
            triangles += tri.len() / 3;
            let want = ring_area(c);
            // The triangulator gives all triangles one turning sense whichever way the ring runs: any
            // triangle of the other sense is inverted area.
            let areas: Vec<f64> = tri
                .chunks(3)
                .map(|t| triangle_area(c, t[0], t[1], t[2]))
                .collect();
            let sign = areas.iter().sum::<f64>().signum();
            let (mut same, mut inverted) = (0.0, 0.0);
            for &a in &areas {
                if a * sign >= 0.0 {
                    same += a.abs();
                } else {
                    inverted += a.abs();
                }
            }
            let want = want.abs();
            let err = (same - want).abs() / want.max(1e-300);
            let inv = inverted / want.max(1e-300);
            worst = worst.max(err).max(inv);
            total_area += want;
            inverted_total += inverted;
            assert!(
                err <= 1e-6 && inv <= 1e-6,
                "{name} zone {} fill on {}: {} points, area {want} triangulated {same} (rel {err:e}), inverted {inverted}",
                z.key,
                l.board.layers.name(f.layer),
                list.count()
            );
        }
    }
    let ms = t.elapsed().as_secs_f64() * 1e3;
    println!(
        "{name}: {fills} fills, {points} points, {triangles} triangles in {ms:.1} ms (decode + triangulate); \
         copper area {total_area:.3} mm2; worst relative area error {worst:e}; inverted area {inverted_total:e} mm2"
    );
}

#[test]
fn zone_fills_of_each_board() {
    let mut neutral = 0;
    for b in common::boards_under_test() {
        check(&b.name, &b.path);
        if b.neutral {
            neutral += 1;
        }
    }
    common::assert_neutral_coverage("zone_fills_of_each_board", neutral);
    // The fixture's fill: a 28 x 18 pour with a 2 x 2 hole joined by a cut.
    check(
        "synthetic fixture",
        &common::fixtures().join("synthetic_v9.kicad_pcb"),
    );
}

/// Flat coordinates of an area (outer ring, then holes) and the start vertex of each hole, as the render
/// geometry hands them to the triangulator.
fn area_coords(a: &metaclaw_kicad_pcb::Area) -> (Vec<f64>, Vec<usize>) {
    let mut coords: Vec<f64> = a.outer.iter().flat_map(|p| [p.x, p.y]).collect();
    let mut holes = Vec::new();
    for h in a.holes.iter().filter(|h| h.len() >= 3) {
        holes.push(coords.len() / 2);
        coords.extend(h.iter().flat_map(|p| [p.x, p.y]));
    }
    (coords, holes)
}

/// Review: every pad outline (rectangles, rounded and chamfered rectangles, ovals, trapezoids, and every
/// custom pad's anchor and primitives) of the boards under test and the fixtures, triangulated as the render
/// geometry does (outer ring then holes): one turning sense, and the triangles cover the outline's area
/// (outer minus holes) within 1e-6 of it. The F.Cu render buffers hold exactly those pad triangles.
#[test]
fn every_pad_outline_triangulates_to_its_area() {
    use metaclaw_kicad_pcb::{ItemKind, PadOutline, PadShape, RenderGeometry, pad_outline};
    let mut boards = vec![
        (
            "synthetic",
            common::fixtures().join("synthetic_v9.kicad_pcb"),
        ),
        (
            "saved",
            common::fixtures().join("kicad_saved_small.kicad_pcb"),
        ),
    ];
    for b in common::boards_under_test() {
        boards.push((Box::leak(b.name.into_boxed_str()), b.path));
    }
    let ring = |pts: &[metaclaw_kicad_pcb::Pt]| {
        let c: Vec<f64> = pts.iter().flat_map(|p| [p.x, p.y]).collect();
        ring_area(&c).abs()
    };
    for (name, path) in boards {
        let l = common::load(&path);
        let b = &l.board;
        let (mut areas, mut custom, mut worst) = (0usize, 0usize, 0.0f64);
        let (mut want_triangles, mut want_fcu) = (0usize, 0usize);
        let fl = b.layers.get("F.Cu");
        for pad in &b.pads {
            let PadOutline::Areas(list) = pad_outline(pad, b.tolerance) else {
                continue;
            };
            if pad.shape == PadShape::Custom {
                custom += 1;
            }
            let on_fcu = fl.is_some_and(|l| pad.layers.contains(l));
            for a in &list {
                let (coords, holes) = area_coords(a);
                let want = ring(&a.outer)
                    - a.holes
                        .iter()
                        .filter(|h| h.len() >= 3)
                        .map(|h| ring(h))
                        .sum::<f64>();
                let tri = earcut(&coords, &holes);
                want_triangles += tri.len() / 3;
                if on_fcu {
                    want_fcu += tri.len() / 3;
                }
                let tri_areas: Vec<f64> = tri
                    .chunks(3)
                    .map(|t| triangle_area(&coords, t[0], t[1], t[2]))
                    .collect();
                let sign = tri_areas.iter().sum::<f64>().signum();
                let (mut same, mut inverted) = (0.0, 0.0);
                for &x in &tri_areas {
                    if x * sign >= 0.0 {
                        same += x.abs();
                    } else {
                        inverted += x.abs();
                    }
                }
                let err = (same - want).abs() / want.max(1e-300);
                let inv = inverted / want.max(1e-300);
                worst = worst.max(err).max(inv);
                areas += 1;
                assert!(
                    err <= 1e-6 && inv <= 1e-6,
                    "{name} pad {} ({:?}) of footprint {}: area {want} triangulated {same} (rel {err:e}), inverted {inverted}",
                    pad.number,
                    pad.shape,
                    b.footprints[pad.footprint as usize].reference
                );
            }
        }
        let g = RenderGeometry::build(b, &l.doc);
        let fcu: usize = g
            .layers
            .iter()
            .filter(|lg| lg.name == "F.Cu")
            .flat_map(|lg| lg.shapes.runs.chunks(3))
            .filter(|run| b.item_ref(run[0]).is_some_and(|r| r.kind == ItemKind::Pad))
            .map(|run| run[2] as usize / 3)
            .sum();
        println!(
            "{name}: {areas} pad areas ({custom} custom pads, {want_triangles} triangles), worst relative area error {worst:e}; \
             F.Cu pad triangles in the render buffers {fcu} (expected {want_fcu})"
        );
        assert_eq!(fcu, want_fcu, "{name}: render buffers of F.Cu pads");
    }
}
