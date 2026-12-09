//! The golden placement values of INTERFACE.md 1.1 (factor 5, inset 0.004, to 1e-5); the three.js builder
//! tests the same table with `placeVertex`.

use metaclaw_kicad_parts3d::dims::Xf;
use metaclaw_kicad_parts3d::place::{Placed, place};

fn part(x: f64, y: f64, rot: f64, zb: f64, zf: f64, side: f64) -> Placed {
    Placed {
        x,
        y,
        rotation: rot,
        z_base: zb,
        z_far: zf,
        side,
    }
}

/// Part, instance transform, unit vertex, THROUGH, expected board point.
type Case = (Placed, Xf, [f64; 3], bool, [f64; 3]);

#[test]
fn golden_table() {
    let id = Xf::szt(1.0, 1.0, 1.0, 0.0, [0.0, 0.0, 0.0]);
    let moved = Xf::szt(1.0, 1.0, 1.0, 0.0, [2.0, 0.0, 0.0]);
    let cases: [Case; 7] = [
        (
            part(10.0, 20.0, 90.0, 1.6, 0.0, 1.0),
            id,
            [1.0, 0.0, 0.5],
            false,
            [10.0, 19.0, 1.704],
        ),
        (
            part(10.0, 20.0, 0.0, 1.6, 0.0, 1.0),
            id,
            [1.0, 2.0, 0.5],
            false,
            [11.0, 22.0, 1.704],
        ),
        (
            part(10.0, 20.0, 0.0, 0.0, 1.6, -1.0),
            id,
            [1.0, 0.0, 0.5],
            false,
            [11.0, 20.0, -0.104],
        ),
        (
            part(10.0, 20.0, 0.0, 1.6, 0.0, 1.0),
            id,
            [0.0, 0.0, -2.0],
            true,
            [10.0, 20.0, -0.4],
        ),
        (
            part(10.0, 20.0, 0.0, 0.0, 1.6, -1.0),
            id,
            [0.0, 0.0, -2.0],
            true,
            [10.0, 20.0, 2.0],
        ),
        (
            part(10.0, 20.0, 0.0, 1.6, 0.0, 1.0),
            id,
            [0.0, 0.0, 1.0],
            true,
            [10.0, 20.0, 1.804],
        ),
        (
            part(0.0, 0.0, 30.0, 1.6, 0.0, 1.0),
            moved,
            [0.0, 0.0, 0.0],
            false,
            [1.7320508, -1.0, 1.604],
        ),
    ];
    for (k, (p, xf, v, through, want)) in cases.iter().enumerate() {
        let q = xf.apply(*v);
        let got = place(q, p, *through, 5.0, 0.004);
        for i in 0..3 {
            assert!(
                (got[i] - want[i]).abs() < 1e-5,
                "case {}: got {got:?}, want {want:?}",
                k + 1
            );
        }
        // The f32 record path gives the same to 1e-5.
        let rec = [
            p.x as f32,
            p.y as f32,
            p.rotation as f32,
            p.z_base as f32,
            p.z_far as f32,
            p.side as f32,
            0.0,
            0.0,
        ];
        let got32 = place(q, &Placed::of_record(&rec), *through, 5.0, 0.004);
        for i in 0..3 {
            assert!((got32[i] - want[i]).abs() < 1e-5, "case {} (f32)", k + 1);
        }
    }
}
