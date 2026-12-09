//! Rule areas (keep-outs) are drawn hatched on their layer whatever the fill display (request SHOW-3d-2,
//! 2026-11-16): the hatch of a square, of a square with a hole, and the bound on huge areas.

mod common;

use metaclaw_kicad_pcb::geom::Pt;
use metaclaw_kicad_pcb::render::{RenderGeometry, keepout_hatch};
use metaclaw_kicad_pcb::{Board, ItemKind};

fn square(x0: f64, y0: f64, side: f64) -> Vec<Pt> {
    vec![
        Pt { x: x0, y: y0 },
        Pt {
            x: x0 + side,
            y: y0,
        },
        Pt {
            x: x0 + side,
            y: y0 + side,
        },
        Pt {
            x: x0,
            y: y0 + side,
        },
    ]
}

#[test]
fn a_square_is_hatched_at_its_pitch_and_every_segment_lies_inside() {
    let rings = vec![square(10.0, 20.0, 7.0)];
    let segs = keepout_hatch(&rings, 1.0);
    // x + y runs from 30 to 44: lines at 31 .. 43, 13 of them.
    assert_eq!(segs.len(), 13);
    for [a, b] in &segs {
        for p in [a, b] {
            assert!(
                p.x >= 10.0 - 1e-9
                    && p.x <= 17.0 + 1e-9
                    && p.y >= 20.0 - 1e-9
                    && p.y <= 27.0 + 1e-9,
                "{p:?}"
            );
        }
        assert!(
            ((a.x + a.y) - (b.x + b.y)).abs() < 1e-9,
            "a hatch segment is a 45-degree line"
        );
    }
}

#[test]
fn a_hole_splits_the_lines_that_cross_it() {
    let rings = vec![square(0.0, 0.0, 10.0), square(4.0, 4.0, 2.0)];
    let segs = keepout_hatch(&rings, 1.0);
    // Lines x + y = 9, 10, 11 cross the hole: two segments each. Line 8 touches the hole's lower corner and is split
    // there into two segments that meet (the half-open crossing rule); line 12 touches the upper corner and is not.
    let crossing = segs
        .iter()
        .filter(|[a, _]| ((a.x + a.y) - 10.0).abs() < 1.01)
        .count();
    assert_eq!(crossing, 6);
    assert_eq!(segs.len(), 19 + 3 + 1);
}

#[test]
fn degenerate_and_huge_areas_are_bounded() {
    assert!(keepout_hatch(&[], 1.0).is_empty());
    assert!(keepout_hatch(&[square(0.0, 0.0, 5.0)], 0.0).is_empty());
    assert!(keepout_hatch(&[square(0.0, 0.0, 5.0)], f64::NAN).is_empty());
    assert!(keepout_hatch(&[vec![Pt { x: 0.0, y: 0.0 }, Pt { x: 1.0, y: 1.0 }]], 1.0).is_empty());
    let huge = keepout_hatch(&[square(0.0, 0.0, 1.0e6)], 0.001);
    assert!(huge.len() <= 4096, "{}", huge.len());
}

/// The render buffers carry a rule area's outline and hatch in the layer's `keepouts` class only (the 2D view draws
/// it, the 3D view leaves it out): no keep-out zone draws into `lines`, and every keep-out layer has its hatch.
#[test]
fn keepout_hatch_is_its_own_class_and_never_a_line() {
    let doc = metaclaw_kicad::parse(common::read(
        &common::fixtures().join("synthetic_v9.kicad_pcb"),
    ))
    .unwrap();
    let b = Board::build(&doc).unwrap();
    let g = RenderGeometry::build(&b, &doc);
    let zone_of = |id: u32| b.item_ref(id).map(|r| (r.kind, r.index));
    let mut keepout_layers = 0;
    for (zi, z) in b.zones.iter().enumerate() {
        if z.keepout.is_none() {
            continue;
        }
        let hatch = keepout_hatch(
            &z.polygons,
            metaclaw_kicad_pcb::render::KEEPOUT_HATCH_PITCH_MM,
        );
        assert!(!hatch.is_empty());
        for l in z.layers.iter() {
            let lg = &g.layers[l as usize];
            let own = lg
                .keepouts
                .items
                .iter()
                .filter(|&&id| zone_of(id) == Some((ItemKind::Zone, zi as u32)))
                .count();
            assert_eq!(own, z.polygons.len() + hatch.len(), "layer {}", lg.name);
            keepout_layers += 1;
        }
    }
    assert!(
        keepout_layers >= 2,
        "the fixture has a keep-out on F.Cu and B.Cu"
    );
    for lg in &g.layers {
        for &id in &lg.lines.items {
            if let Some((ItemKind::Zone, zi)) = zone_of(id) {
                panic!("zone {zi} draws into the lines of {}", lg.name);
            }
        }
        for &id in &lg.keepouts.items {
            let (kind, zi) = zone_of(id).expect("a keep-out polyline names its zone");
            assert_eq!(kind, ItemKind::Zone);
            assert!(b.zones[zi as usize].keepout.is_some());
        }
    }
}
