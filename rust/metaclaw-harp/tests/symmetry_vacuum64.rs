//! Admission-only temporal validation tests. Never advances a field trajectory.
use metaclaw_harp::{
    Error,
    physical::{CpmlSettings, HeightField, Material, boundary64::exterior_cpml},
    symmetry_sampled::RawSampledSymmetryRun,
    symmetry_storage64::{SymmetryInput, SymmetryPlan64},
    symmetry_vacuum64::{MAX_BYTES, MAX_STEPS, VacuumDiagnostic64, WINDOW},
};
#[test]
fn frozen_vacuum_preflight_accounts_all_storage_without_propagation() {
    let n = 24usize;
    let dx = 5. * 2f64.powi(-13);
    let axes: [Vec<f64>; 3] =
        core::array::from_fn(|_| (0..=n).map(|i| (i as f64 - 12.) * dx).collect());
    let dt = 0.7 * dx / (299792458. * 3f64.sqrt());
    let profiles = exterior_cpml(
        &axes,
        dt,
        [[2; 2]; 3],
        CpmlSettings {
            reflection: 1e-8,
            kappa: 3.,
            alpha_rate: 0.,
            grading_order: 3.,
        },
    )
    .unwrap();
    let materials = [Material {
        id: "assumed PLA control only".into(),
        epsilon_r: [1.; 3],
        mu_r: [1.; 3],
        sigma_s_m: 0.,
    }];
    let heights = [HeightField {
        id: "small mirrored dielectric".into(),
        material: 0,
        origin_m: [-dx, -dx, 0.],
        pitch_m: [dx / 2.; 2],
        shape: [4; 2],
        heights_m: (0..16)
            .map(|i| {
                let x = (i % 4usize).min(3 - i % 4);
                let y = (i / 4usize).min(3 - i / 4);
                dx * [0.25, 0.5, 0.75, 1.][2 * y + x]
            })
            .collect(),
    }];
    let bounds = core::array::from_fn(|a| [axes[a][5], axes[a][19]]);
    let plan = SymmetryPlan64::new_exact_node_source(SymmetryInput {
        axes: &axes,
        profiles: &profiles,
        material: &materials[0],
        height: &heights[0],
        source_position_m: [0., 0., -5.],
        moment_x_re_im: [1e-15, 0.3e-15],
        frequency_hz: 60e9,
        mask_bounds: bounds,
    })
    .unwrap();

    let grid = metaclaw_harp::tiled_grid::GlobalYee64::new([24; 3]).unwrap();
    let trace_count: u64 = metaclaw_harp::symmetry_vacuum64::SURFACES
        .iter()
        .map(|&limits| {
            metaclaw_harp::surface_capture64::SurfaceCapturePlan64::new(grid, limits)
                .unwrap()
                .traces()
        })
        .sum();
    assert_eq!(trace_count, 6552);
    assert_eq!(WINDOW, 256);
    assert_eq!(MAX_STEPS, 2048);
    assert!(RawSampledSymmetryRun::new(&plan, dt, 121, 64 << 20).is_err());
    let ordinary = RawSampledSymmetryRun::new(&plan, dt, 80, 64 << 20).unwrap();
    assert!(VacuumDiagnostic64::prepare(ordinary, MAX_BYTES).is_err());
    let run = RawSampledSymmetryRun::new_temporal_validation(&plan, dt, MAX_STEPS, 127, 64 << 20)
        .unwrap();
    assert_eq!(run.completed_steps(), 0);
    // The unchanged PLA controller must reject this separate vacuum fixture.
    assert!(
        metaclaw_harp::symmetry_temporal64::TemporalValidation64::prepare(run, MAX_BYTES).is_err()
    );
    let run = RawSampledSymmetryRun::new_temporal_validation(&plan, dt, MAX_STEPS, 127, 64 << 20)
        .unwrap();
    let control = VacuumDiagnostic64::prepare(run, MAX_BYTES).unwrap();
    let m = control.memory();
    assert!(m.accounted_peak_bytes <= metaclaw_harp::symmetry_vacuum64::PAYLOAD_LIMIT);
    const {
        assert!(
            8 * 32768 + 984 * 1280 + 6552 * 384 + 16384
                < metaclaw_harp::symmetry_vacuum64::OUTPUT_LIMIT
        );
    }
    assert!(m.fit_capacity_bytes >= m.full_field_samples * 24);
    assert!(m.rolling_capacity_bytes >= m.full_field_samples * 32);
    assert!(m.forcing_capacity_bytes >= m.full_field_samples * 24);
    assert!(m.residual_capacity_bytes > 0 && m.metric_capacity_bytes > 0 && m.workspace_bytes > 0);
    assert_eq!(control.completed_steps(), 0);
    assert!(!control.poisoned());
    assert!(!control.drift_settled());
    assert!(control.reports().iter().all(Option::is_none));
    assert!(control.source_forcing_entries().iter().all(|&n| n > 0));
    println!(
        "temporal preflight only: memory={m:?}, source_entries={:?}, steps=0; propagation NOT RUN",
        control.source_forcing_entries()
    );
    drop(control);
    let run = RawSampledSymmetryRun::new_temporal_validation(&plan, dt, MAX_STEPS, 127, 64 << 20)
        .unwrap();
    assert!(matches!(
        VacuumDiagnostic64::prepare(run, 1),
        Err(Error::Shape)
    ));
}
