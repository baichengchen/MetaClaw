use metaclaw_harp::{
    physical::{
        HeightField, Material, height_derivative::HeightDerivativePlan,
        height_support::HeightSupport64,
    },
    tiled_grid::{Field, GlobalYee64},
};
use std::collections::BTreeSet;
#[test]
fn interval_support_equals_exhaustive_nonzero_derivatives_at_pixel_edges() {
    let m = [Material {
        id: "PLA".into(),
        epsilon_r: [2.57, 2.7, 3.],
        mu_r: [1.; 3],
        sigma_s_m: 0.1287,
    }];
    for nonuniform in [false, true] {
        let axes = core::array::from_fn(|a| {
            (0..=8)
                .map(|i| {
                    i as f64 * 0.001
                        + if nonuniform {
                            i as f64 * i as f64 * (a + 1) as f64 * 0.000003
                        } else {
                            0.
                        }
                })
                .collect::<Vec<_>>()
        });
        for pitch in [[0.001, 0.001], [0.00049, 0.00151], [0.0017, 0.0012]] {
            let h = [HeightField {
                id: "steps".into(),
                material: 0,
                origin_m: [0.001; 3],
                pitch_m: pitch,
                shape: [2, 2],
                heights_m: vec![0.001213, 0.001731, 0.002271, 0.002813],
            }];
            let derivative = HeightDerivativePlan::new(&axes, &m, &[], &h).unwrap();
            let planner = HeightSupport64::new(&axes, &m, &[], &h).unwrap();
            let layout = GlobalYee64::new([8; 3]).unwrap();
            for pixel in 0..4 {
                let support = planner.pixel(0, pixel, 10000, 240000).unwrap();
                let mut actual = BTreeSet::new();
                planner
                    .verify_and_visit(0, pixel, &support, |_, _, i| {
                        actual.insert(i);
                    })
                    .unwrap();
                let mut expected = BTreeSet::new();
                for i in 0..layout.count(Field::Electric) {
                    let (c, q) = layout.decode(Field::Electric, i).unwrap();
                    let d = derivative.electric(0, pixel, c, q).unwrap();
                    if d.mass != 0. || d.loss != 0. {
                        expected.insert(i);
                    }
                }
                assert_eq!(actual, expected);
                assert_eq!(actual.len() as u64, support.samples);
                assert_eq!(support.maximum_indexed_complex_bytes, 24 * support.samples);
                assert!(support.samples > 0);
                assert!(
                    planner
                        .pixel(0, pixel, support.samples - 1, 240000)
                        .is_err()
                );
                assert!(
                    planner
                        .pixel(0, pixel, 10000, support.maximum_indexed_complex_bytes - 1)
                        .is_err()
                );
                let (c, q) = layout
                    .decode(Field::Electric, *actual.first().unwrap())
                    .unwrap();
                assert!(!support.excludes(&[(c, q)]));
                assert!(support.excludes(&[(0, [0, 7, 7])]));
            }
        }
    }
}
#[test]
fn million_pixel_support_queries_do_not_expand_volume_or_geometry() {
    let axes = core::array::from_fn(|_| (0..=8).map(|i| i as f64 * 0.001).collect::<Vec<_>>());
    let m = [Material {
        id: "PLA".into(),
        epsilon_r: [2.57; 3],
        mu_r: [1.; 3],
        sigma_s_m: 0.1287,
    }];
    let h = [HeightField {
        id: "million".into(),
        material: 0,
        origin_m: [0.002; 3],
        pitch_m: [0.001 / 1024.; 2],
        shape: [1024; 2],
        heights_m: (0..1048576)
            .map(|i| 0.001123 + (i % 127) as f64 * 1e-8)
            .collect(),
    }];
    let planner = HeightSupport64::new(&axes, &m, &[], &h).unwrap();
    for pixel in [0, 1023, 524288, 1048575] {
        let s = planner.pixel(0, pixel, 100, 2400).unwrap();
        assert!(s.samples > 0);
        let mut n = 0;
        planner
            .verify_and_visit(0, pixel, &s, |_, _, _| n += 1)
            .unwrap();
        assert_eq!(n, s.samples);
    }
}
