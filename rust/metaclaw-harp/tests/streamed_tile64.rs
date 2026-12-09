//! Exact discrete-state parity, not continuum/convergence qualification.
use metaclaw_harp::{
    float64::{Coefficients, update_e_cell, update_h_cell},
    physical::{
        CpmlSettings, HeightField, Material, PhysicalMesh, cpml_profiles_for_axes,
        sampler64::PhysicalSampler64,
    },
    streamed_tile64::StreamedTile64,
    tiled_grid::{Field, TilePlan64},
    yee_transport64::{AxisCpml64, DielectricYee64},
};
fn staged_parity(nonuniform: bool) {
    let axes: [Vec<f64>; 3] = core::array::from_fn(|a| {
        (0..=10)
            .map(|i| {
                i as f64 * 0.00025
                    + if nonuniform {
                        0.000003 * (i as f64 * (a + 1) as f64).sin()
                    } else {
                        0.
                    }
            })
            .collect()
    });
    let materials = vec![Material {
        id: "PLA assumption".into(),
        epsilon_r: [2.75; 3],
        mu_r: [1.; 3],
        sigma_s_m: 0.10097,
    }];
    let heights = vec![HeightField {
        id: "stepped coupon".into(),
        material: 0,
        origin_m: [0.00075, 0.00075, 0.00075],
        pitch_m: [0.0005; 2],
        shape: [2, 2],
        heights_m: vec![0.00025, 0.0005, 0.0005, 0.00025],
    }];
    let mesh = PhysicalMesh::compile_with_height_fields(
        axes.clone(),
        &materials,
        &[],
        &[],
        &heights,
        true,
    )
    .unwrap();
    let l = mesh.layout;
    let ne = l.count(true);
    let nh = l.count(false);
    let dt = 0.25e-12;
    let profiles = cpml_profiles_for_axes(
        &axes,
        l,
        dt,
        [[2, 2]; 3],
        CpmlSettings {
            reflection: 1e-7,
            kappa: 5.,
            alpha_rate: 1e10,
            grading_order: 3.,
        },
    )
    .unwrap();
    let cpml = AxisCpml64 {
        electric: core::array::from_fn(|a| {
            (0..=10)
                .map(|q| {
                    let r = l.profile_row(a, q, true);
                    [profiles[3 * r], profiles[3 * r + 1], profiles[3 * r + 2]]
                })
                .collect()
        }),
        magnetic: core::array::from_fn(|a| {
            (0..10)
                .map(|q| {
                    let r = l.profile_row(a, q, false);
                    [profiles[3 * r], profiles[3 * r + 1], profiles[3 * r + 2]]
                })
                .collect()
        }),
    };
    let ca: Vec<_> = mesh
        .loss
        .iter()
        .map(|loss| (1. - dt * loss / 2.) / (1. + dt * loss / 2.))
        .collect();
    let cb: Vec<_> = mesh
        .loss
        .iter()
        .map(|loss| dt / (1. + dt * loss / 2.))
        .collect();
    let coefficients = Coefficients {
        widths: &mesh.widths,
        sh: &mesh.sh,
        ie: &mesh.ie,
        ca: &ca,
        cb: &cb,
        profiles: &profiles,
        pec: &mesh.pec,
    };
    coefficients.validate(&l).unwrap();
    let source = l.electric_index(0, [4, 4, 2]).unwrap();
    for extent in [[3, 4, 2], [16; 3], [1, 3, 4]] {
        let sampler = PhysicalSampler64::new(&axes, &materials, &[], &heights, true).unwrap();
        let mut run = DielectricYee64::new(
            sampler, &axes, &cpml, dt, extent, 101, 10_000_000, 1_000_000,
        )
        .unwrap();
        let mut e = vec![0.; ne];
        let mut h = vec![0.; nh];
        let mut he = vec![0.; 2 * ne];
        let mut hh = vec![0.; 2 * nh];
        for step in 0..24 {
            for i in 0..nh {
                let r = update_h_cell(i, &l, dt, &coefficients, &e, h[i], [hh[i], hh[nh + i]]);
                h[i] = r.value;
                hh[i] = r.history[0];
                hh[nh + i] = r.history[1];
            }
            let packets = stage(&run, extent, Field::Magnetic);
            run.streamed_half_step(
                Field::Magnetic,
                extent,
                16 * 1024 * 1024,
                &mut metaclaw_harp::streamed_tile64::CpuTileExecutor64,
            )
            .unwrap();
            check_staged(&run, Field::Magnetic, &packets);
            for i in 0..ne {
                let r = update_e_cell(i, &l, &coefficients, &h, e[i], [he[i], he[ne + i]]);
                e[i] = r.value;
                he[i] = r.history[0];
                he[ne + i] = r.history[1];
            }
            let packets = stage(&run, extent, Field::Electric);
            run.streamed_half_step(
                Field::Electric,
                extent,
                16 * 1024 * 1024,
                &mut metaclaw_harp::streamed_tile64::CpuTileExecutor64,
            )
            .unwrap();
            check_staged(&run, Field::Electric, &packets);
            // Specified compact test current; not the user's 5m radar excitation.
            let delta =
                1e-12 * (2. * core::f64::consts::PI * 60e9 * (step as f64 + 0.5) * dt).sin();
            e[source] += delta;
            run.transport
                .add_after_half_step(Field::Electric, &[(source as u64, delta)])
                .unwrap();
            for (field, values, hist) in [(Field::Electric, &e, &he), (Field::Magnetic, &h, &hh)] {
                for (i, v) in values.iter().enumerate() {
                    assert_eq!(
                        run.transport.field(field).get(i as u64).unwrap().to_bits(),
                        v.to_bits(),
                        "field {field:?} step {step} index {i}"
                    );
                }
                for (i, v) in hist.iter().enumerate() {
                    assert_eq!(
                        run.history(field).get(i as u64).unwrap().to_bits(),
                        v.to_bits(),
                        "history {field:?} step {step} index {i}"
                    );
                }
            }
        }
        assert_eq!(run.transport.completed_steps(), 24);
        assert!(run.history(Field::Electric).stored_values() < (2 * ne) as u64);
        assert!(run.history(Field::Magnetic).stored_values() < (2 * nh) as u64);
        assert!(he.iter().chain(&hh).any(|v| *v != 0.));
    }
    let make = || PhysicalSampler64::new(&axes, &materials, &[], &heights, true).unwrap();
    assert!(DielectricYee64::new(make(), &axes, &cpml, dt, [3; 3], 101, 100, 100).is_err());
    assert!(
        DielectricYee64::new(
            make(),
            &axes,
            &cpml,
            1e-8,
            [3; 3],
            101,
            10_000_000,
            1_000_000
        )
        .is_err()
    );
}

fn stage(
    run: &DielectricYee64<'_>,
    extent: [u64; 3],
    field: Field,
) -> Vec<(u64, metaclaw_harp::float64::CellUpdate)> {
    let plan = TilePlan64::new(run.sampler().layout(), extent).unwrap();
    let mut result = Vec::new();
    let mut owned = vec![false; run.sampler().layout().count(field) as usize];
    for tile in 0..plan.count() {
        assert!(StreamedTile64::gather(run, plan, tile, field, 0).is_err());
        let packet = StreamedTile64::gather(run, plan, tile, field, 16 * 1024 * 1024).unwrap();
        assert!(packet.is_current_for(run));
        assert!(packet.staging_and_result_bytes() <= 16 * 1024 * 1024);
        for (index, value) in packet.evaluate_owned().unwrap() {
            assert!(!owned[index as usize]);
            owned[index as usize] = true;
            result.push((index, value));
        }
    }
    assert!(owned.iter().all(|v| *v));
    result
}
fn check_staged(
    run: &DielectricYee64<'_>,
    field: Field,
    values: &[(u64, metaclaw_harp::float64::CellUpdate)],
) {
    for &(index, value) in values {
        assert_eq!(
            run.transport.field(field).get(index).unwrap().to_bits(),
            value.value.to_bits()
        );
        for term in 0..2 {
            assert_eq!(
                run.history(field)
                    .get(term as u64 * run.sampler().layout().count(field) + index)
                    .unwrap()
                    .to_bits(),
                value.history[term].to_bits()
            );
        }
    }
}
#[test]
fn all_boundary_and_partial_tiles_match_global_halfsteps() {
    for nonuniform in [false, true] {
        staged_parity(nonuniform);
    }
}
#[test]
fn untrusted_backend_result_and_budget_refusal_are_fail_closed() {
    use metaclaw_harp::{
        Error,
        streamed_tile64::{CpuTileExecutor64, TileExecutor64},
    };
    struct Corrupt;
    impl TileExecutor64 for Corrupt {
        fn execute(
            &mut self,
            p: &StreamedTile64,
        ) -> Result<Vec<(u64, metaclaw_harp::float64::CellUpdate)>, Error> {
            let mut v = p.evaluate_owned()?;
            v[0].1.value += 1.;
            Ok(v)
        }
    }
    let axes: [Vec<f64>; 3] = core::array::from_fn(|_| (0..=6).map(|i| i as f64 * 0.001).collect());
    let p = metaclaw_harp::physical::boundary64::exterior_cpml(
        &axes,
        1e-13,
        [[1, 1]; 3],
        CpmlSettings {
            reflection: 1e-8,
            kappa: 3.,
            alpha_rate: 0.,
            grading_order: 3.,
        },
    )
    .unwrap();
    let sampler = PhysicalSampler64::new(&axes, &[], &[], &[], false).unwrap();
    let mut run =
        DielectricYee64::new(sampler, &axes, &p, 1e-13, [2; 3], 17, 1_000_000, 1_000_000).unwrap();
    assert!(
        run.streamed_half_step(Field::Magnetic, [2; 3], 0, &mut CpuTileExecutor64)
            .is_err()
    );
    assert!(run.transport.at_full_step());
    assert!(!run.transport.is_poisoned());
    assert!(
        run.streamed_half_step(Field::Magnetic, [2; 3], 1_000_000, &mut Corrupt)
            .is_err()
    );
    assert!(run.transport.is_poisoned());
    assert_eq!(run.transport.completed_steps(), 0);
    for i in 0..run.sampler().layout().count(Field::Magnetic) {
        assert_eq!(run.transport.field(Field::Magnetic).get(i).unwrap(), 0.);
    }
}
