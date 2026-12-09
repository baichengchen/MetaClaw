//! Picking on each board under test (KiCad demo boards, then the reference project's boards) and the
//! fixture: every pad, via and track is found where it is; hits are ordered small before large;
//! rectangles and snapping; 10,000 picks within 0.1 s in a release build.

mod common;

use std::time::Instant;

use metaclaw_kicad_pcb::{AnchorKind, BBox, ItemKind, ItemRef, LayerSet, PickIndex, Pt, RectMode};

fn check_board(name: &str, path: &std::path::Path) {
    let l = common::load(path);
    let b = &l.board;
    let t = Instant::now();
    let idx = PickIndex::build(b);
    let build_ms = t.elapsed().as_secs_f64() * 1e3;
    println!(
        "{name}: pick index of {} entries built in {build_ms:.1} ms",
        idx.len()
    );
    let r = |kind, index: usize| ItemRef {
        kind,
        index: index as u32,
    };
    for (i, p) in b.pads.iter().enumerate() {
        let hits = idx.hit_test(p.pos.plus(p.offset.rotated(p.angle)), 1e-6, p.layers);
        assert!(
            hits.iter().any(|h| h.item == r(ItemKind::Pad, i)),
            "{name}: pad {} of {} not hit at its centre",
            p.number,
            b.footprints[p.footprint as usize].reference
        );
        for w in hits.windows(2) {
            assert!(
                w[0].area <= w[1].area,
                "hits not ordered small before large"
            );
        }
    }
    for (i, v) in b.vias.iter().enumerate() {
        let hits = idx.hit_test(v.at, 0.0, v.span);
        assert!(hits.iter().any(|h| h.item == r(ItemKind::Via, i)));
    }
    for (i, t) in b.tracks.iter().enumerate() {
        if t.mid.is_none() {
            let m = t.start.plus(t.end).scale(0.5);
            let hits = idx.hit_test(m, 0.0, LayerSet::single(t.layer));
            assert!(hits.iter().any(|h| h.item == r(ItemKind::Track, i)));
            // Not hit on another layer.
            let other = LayerSet(b.layers.copper_set().0 & !LayerSet::single(t.layer).0);
            assert!(
                !idx.hit_test(m, 0.0, other)
                    .iter()
                    .any(|h| h.item == r(ItemKind::Track, i))
            );
        }
    }
    // A footprint is hit at its origin, or (a footprint whose origin lies outside its courtyard) at the
    // centre of one of its pads.
    let mut outside = 0;
    for (i, f) in b.footprints.iter().enumerate() {
        let hit_at = |q: Pt| {
            idx.hit_test(q, 0.0, LayerSet::single(f.layer))
                .iter()
                .any(|h| h.item == r(ItemKind::Footprint, i))
        };
        if hit_at(f.at) {
            continue;
        }
        outside += 1;
        assert!(
            f.pads.clone().any(|p| hit_at(b.pads[p as usize].pos)) || f.pads.is_empty(),
            "{name}: footprint {} hit neither at its origin nor at a pad",
            f.reference
        );
    }
    println!("{name}: {outside} footprints with the origin outside their courtyard");
    // Everything lies inside a rectangle around the board.
    let all = BBox {
        min: Pt::new(-1e4, -1e4),
        max: Pt::new(1e4, 1e4),
    };
    assert_eq!(
        idx.in_rect(all, LayerSet::ALL, RectMode::Inside).len(),
        idx.len()
    );
    // Snapping: a point 10 um beside a pad snaps to a pad centre, track end or via centre within 20 um.
    let mut snapped = 0;
    for p in b.pads.iter().take(200) {
        let a = idx
            .nearest_anchor(b, p.pos.plus(Pt::new(0.01, 0.0)), 0.02, p.layers)
            .expect("an anchor near a pad");
        assert!(a.distance <= 0.01 + 1e-9);
        if a.kind == AnchorKind::PadCenter {
            snapped += 1;
        }
    }
    println!(
        "{name}: 200 snaps beside pads, {snapped} to a pad centre (others to a coincident track end or via)"
    );
    // Speed: 10,000 picks at points spread over the board, 0.1 mm tolerance, all copper layers visible.
    let bb = b.outline.bbox;
    let mut seed = 0x2545_f491_4f6c_dd1du64;
    let mut next = || {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        (seed >> 11) as f64 / (1u64 << 53) as f64
    };
    let pts: Vec<Pt> = (0..10_000)
        .map(|_| {
            Pt::new(
                bb.min.x + next() * bb.width(),
                bb.min.y + next() * bb.height(),
            )
        })
        .collect();
    let visible = b.layers.copper_set();
    let t = Instant::now();
    let mut total = 0usize;
    for &p in &pts {
        total += idx.hit_test(p, 0.1, visible).len();
    }
    let s = t.elapsed().as_secs_f64();
    println!("{name}: 10,000 picks in {:.1} ms ({total} hits)", s * 1e3);
    if cfg!(debug_assertions) {
        println!("{name}: debug build, speed not asserted");
    } else {
        assert!(s <= 0.1, "{s} s");
    }
    let t = Instant::now();
    let mut found = 0usize;
    for &p in pts.iter().take(1000) {
        let r = BBox::around(p, 1.0);
        found += idx.in_rect(r, visible, RectMode::Touching).len();
    }
    println!(
        "{name}: 1,000 rectangle queries (2 x 2 mm) in {:.1} ms ({found} items)",
        t.elapsed().as_secs_f64() * 1e3
    );
}

#[test]
fn picking_on_each_board() {
    let mut neutral = 0;
    for b in common::boards_under_test() {
        check_board(&b.name, &b.path);
        if b.neutral {
            neutral += 1;
        }
    }
    common::assert_neutral_coverage("picking_on_each_board", neutral);
}

#[test]
fn fixture_picking() {
    check_board(
        "synthetic fixture",
        &common::fixtures().join("synthetic_v9.kicad_pcb"),
    );
}
