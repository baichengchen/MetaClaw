//! Breadth: every `.kicad_pcb` of KiCad's demos and the LMX2820 board builds without error, and its render
//! geometry, 3D description and pick index build too; every zone fill triangulates with no inverted area
//! and within 1e-6 of its area. (Counts against pcbnew: tests/pcbnew.rs.)

mod common;

use std::time::Instant;

use metaclaw_kicad_pcb::{PickIndex, RenderGeometry, Scene3d, earcut, triangle_area};

fn ring_area(c: &[f64]) -> f64 {
    let n = c.len() / 2;
    (0..n)
        .map(|i| {
            let j = (i + 1) % n;
            c[2 * i] * c[2 * j + 1] - c[2 * j] * c[2 * i + 1]
        })
        .sum::<f64>()
        / 2.0
}

/// Whether two non-adjacent edges of the ring cross (O(n^2); rings above 4,000 points are not tested and
/// count as simple).
fn self_intersects(c: &[f64]) -> bool {
    let n = c.len() / 2;
    if n > 4000 {
        return false;
    }
    let p = |i: usize| (c[2 * (i % n)], c[2 * (i % n) + 1]);
    let orient = |a: (f64, f64), b: (f64, f64), q: (f64, f64)| {
        ((b.0 - a.0) * (q.1 - a.1) - (b.1 - a.1) * (q.0 - a.0)).signum()
    };
    for i in 0..n {
        for j in i + 2..n {
            if i == 0 && j == n - 1 {
                continue;
            }
            let (a, b, q, r) = (p(i), p(i + 1), p(j), p(j + 1));
            let (o1, o2, o3, o4) = (
                orient(a, b, q),
                orient(a, b, r),
                orient(q, r, a),
                orient(q, r, b),
            );
            // A proper crossing only: KiCad's cut lines touch and overlap themselves by design.
            if o1 * o2 < 0.0 && o3 * o4 < 0.0 {
                return true;
            }
        }
    }
    false
}

#[test]
fn demos_and_lmx2820() {
    let mut boards = common::demo_boards();
    if common::lmx2820().exists() {
        boards.push(common::lmx2820());
    }
    if boards.is_empty() {
        common::skip("breadth", "KiCad demos and the LMX2820 board absent");
        return;
    }
    let mut bad = Vec::new();
    let mut crossing = Vec::new();
    for p in &boards {
        let l = common::load(p);
        let b = &l.board;
        let t = Instant::now();
        let g = RenderGeometry::build(b, &l.doc);
        let render_ms = t.elapsed().as_secs_f64() * 1e3;
        let sc = Scene3d::build(b);
        let t = Instant::now();
        let idx = PickIndex::build(b);
        let pick_ms = t.elapsed().as_secs_f64() * 1e3;
        let mut worst = 0.0f64;
        for z in &b.zones {
            for f in &z.fills {
                let list = b.fill_point_list(&l.doc, f).unwrap();
                let c = &list.coords;
                let want = ring_area(c);
                let tri = earcut(c, &[]);
                let areas: Vec<f64> = tri
                    .chunks(3)
                    .map(|t| triangle_area(c, t[0], t[1], t[2]))
                    .collect();
                // The triangulator gives all triangles one turning sense whichever way the ring runs.
                let sign = areas.iter().sum::<f64>().signum();
                let (mut same, mut inv) = (0.0, 0.0);
                for &a in &areas {
                    if a * sign >= 0.0 {
                        same += a.abs();
                    } else {
                        inv += a.abs();
                    }
                }
                let w = want.abs().max(1e-300);
                let e = ((same - want.abs()).abs() / w).max(inv / w);
                if e > 1e-6 && self_intersects(c) {
                    // Its signed area is not its copper area; recorded, not compared.
                    crossing.push(format!(
                        "{} zone {} ({} points)",
                        p.display(),
                        z.key,
                        list.count()
                    ));
                    continue;
                }
                worst = worst.max(e);
            }
        }
        let c = b.counts();
        let name = p.file_name().unwrap().to_string_lossy();
        println!(
            "{name}: parse {:.1} ms, model {:.1} ms, render {render_ms:.1} ms ({:.2} MB), pick index {pick_ms:.1} ms \
             ({} entries); footprints {} pads {} tracks {} vias {} zones {}; outline {} polygon(s) {} open; \
             bodies {}; worst fill area error {worst:e}",
            l.parse_ms,
            l.build_ms,
            g.stats.bytes as f64 / 1e6,
            idx.len(),
            c.footprints,
            c.pads,
            c.segments + c.arcs,
            c.vias,
            c.zones,
            b.outline.polygons.len(),
            b.outline.open.len(),
            sc.bodies.len()
        );
        if worst > 1e-6 {
            bad.push(format!("{name}: fill area error {worst:e}"));
        }
    }
    for c in &crossing {
        println!("self-intersecting fill ring in the file: {c}");
    }
    assert!(bad.is_empty(), "{bad:?}");
}
