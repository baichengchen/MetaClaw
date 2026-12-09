//! Exact discrete-state parity, not continuum/convergence qualification.
use metaclaw_harp::{
    float64::{Coefficients, update_e_cell, update_h_cell},
    physical::{
        CpmlSettings, HeightField, Material, PhysicalMesh, cpml_profiles_for_axes,
        sampler64::PhysicalSampler64,
    },
    tiled_grid::Field,
    yee_transport64::{AxisCpml64, DielectricYee64},
};
fn physical_parity(workers: usize) {
    let axes: [Vec<f64>; 3] =
        core::array::from_fn(|_| (0..=10).map(|i| i as f64 * 0.00025).collect());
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
        false,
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
    for extent in [[3, 4, 2], [2, 3, 4], [1, 3, 4]] {
        if workers > 10usize.div_ceil(extent[0] as usize) {
            continue;
        }
        let sampler = PhysicalSampler64::new(&axes, &materials, &[], &heights, false).unwrap();
        let mut run = DielectricYee64::new(
            sampler, &axes, &cpml, dt, extent, 101, 10_000_000, 1_000_000,
        )
        .unwrap();
        run.set_parallel_workers(workers, 64 * 1024 * 1024).unwrap();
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
            run.half_step(Field::Magnetic).unwrap();
            for i in 0..ne {
                let r = update_e_cell(i, &l, &coefficients, &h, e[i], [he[i], he[ne + i]]);
                e[i] = r.value;
                he[i] = r.history[0];
                he[ne + i] = r.history[1];
            }
            run.half_step(Field::Electric).unwrap();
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
    let make = || PhysicalSampler64::new(&axes, &materials, &[], &heights, false).unwrap();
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

#[test]
fn parallel_physical_parity() {
    for workers in [1, 2, 3, 4, 6] {
        physical_parity(workers);
    }
}
