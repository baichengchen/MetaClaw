use metaclaw_harp::{
    incident_direct::{Budget, TfsfDirect},
    incident_field::Dipole,
    physical::{
        CpmlSettings, HeightField, Material, PhysicalMesh, boundary64::exterior_cpml,
        sampler64::PhysicalSampler64,
    },
    source_transport64::{DipoleTfsf64, SourceBudget64},
    tiled_grid::Field,
    yee_transport64::DielectricYee64,
};
use rustfft::num_complex::Complex64 as C;
#[test]
fn global64_five_metre_dipole_matches_native_discrete_trajectory() {
    let dx = 0.00025;
    let dt = 0.25e-12;
    let axes: [Vec<f64>; 3] = core::array::from_fn(|_| (0..=20).map(|i| i as f64 * dx).collect());
    let materials = vec![Material {
        id: "lossless PLA parity fixture".into(),
        epsilon_r: [2.75; 3],
        mu_r: [1.; 3],
        sigma_s_m: 0.,
    }];
    let heights = vec![HeightField {
        id: "steps".into(),
        material: 0,
        origin_m: [0.002, 0.002, 0.002],
        pitch_m: [0.0005; 2],
        shape: [2, 2],
        heights_m: vec![0.00025, 0.0005, 0.0005, 0.00025],
    }];
    let bounds = [[axes[0][5], axes[0][15]]; 3];
    let dipole = Dipole::new(
        [0.0025, 0.0025, -5.],
        60e9,
        [C::new(1e-12, 0.), C::new(0., 0.), C::new(0., 0.)],
        "ideal x Hertzian dipole; not measured radar",
    )
    .unwrap();
    let mesh = PhysicalMesh::compile_with_height_fields(
        axes.clone(),
        &materials,
        &[],
        &[],
        &heights,
        false,
    )
    .unwrap();
    let cpml = exterior_cpml(
        &axes,
        dt,
        [[2, 2]; 3],
        CpmlSettings {
            reflection: 1e-8,
            kappa: 3.,
            alpha_rate: 0.,
            grading_order: 3.,
        },
    )
    .unwrap();
    let source_budget = SourceBudget64 {
        max_candidates: 1_000_000,
        max_bytes: 100_000_000,
        max_steps: 12,
    };
    let sampler = PhysicalSampler64::new(&axes, &materials, &[], &heights, false).unwrap();
    let mut source = DipoleTfsf64::prepare(
        &axes,
        &sampler,
        &cpml,
        dt,
        dipole.clone(),
        bounds,
        source_budget,
    )
    .unwrap();
    let mut run = DielectricYee64::new(
        sampler,
        &axes,
        &cpml,
        dt,
        [7, 6, 8],
        1024,
        100_000_000,
        1_000_000,
    )
    .unwrap();
    let mut native = TfsfDirect::new_ideal_dipole(
        &mesh,
        dt,
        2,
        &dipole,
        bounds,
        Budget {
            max_cells: 100_000,
            max_steps: 12,
            max_bytes: 200_000_000,
        },
    )
    .unwrap();
    source.initialize(&mut run).unwrap();
    let compare = |run: &DielectricYee64<'_>, native: &TfsfDirect| {
        for (f, v, h) in [
            (
                Field::Electric,
                native.electric(),
                native.electric_history(),
            ),
            (
                Field::Magnetic,
                native.magnetic(),
                native.magnetic_history(),
            ),
        ] {
            for (i, value) in v.iter().enumerate() {
                assert_eq!(
                    run.transport.field(f).get(i as u64).unwrap().to_bits(),
                    value.to_bits(),
                    "{f:?} sample {i} step {}",
                    native.completed_steps()
                );
            }
            for (i, terms) in h.iter().enumerate() {
                for (term, value) in terms.iter().enumerate() {
                    assert_eq!(
                        run.history(f)
                            .get((term * v.len() + i) as u64)
                            .unwrap()
                            .to_bits(),
                        value.to_bits(),
                        "{f:?} history {i} step {}",
                        native.completed_steps()
                    );
                }
            }
        }
    };
    compare(&run, &native);
    assert!(source.correction_counts().iter().all(|&n| n > 0));
    for _ in 0..12 {
        source.advance(&mut run).unwrap();
        native.advance(1).unwrap();
        compare(&run, &native);
    }
    assert!(source.advance(&mut run).is_err());
    let sampler = PhysicalSampler64::new(&axes, &materials, &[], &heights, false).unwrap();
    assert!(
        DipoleTfsf64::prepare(
            &axes,
            &sampler,
            &cpml,
            dt,
            dipole,
            bounds,
            SourceBudget64 {
                max_candidates: 10,
                max_bytes: 1000,
                max_steps: 1
            }
        )
        .is_err()
    );
}

#[test]
fn streaming_target_runs_bounded_vacuum_window_without_volume_dft() {
    use metaclaw_harp::target_stream64::TargetStream64;
    let dx = 0.00025;
    let dt = 0.25e-12;
    let axes: [Vec<f64>; 3] = core::array::from_fn(|_| (0..=24).map(|i| i as f64 * dx).collect());
    let cpml = exterior_cpml(
        &axes,
        dt,
        [[2, 2]; 3],
        CpmlSettings {
            reflection: 1e-8,
            kappa: 3.,
            alpha_rate: 0.,
            grading_order: 3.,
        },
    )
    .unwrap();
    let sampler = PhysicalSampler64::new(&axes, &[], &[], &[], false).unwrap();
    let dipole = Dipole::new(
        [0.0025, 0.0025, -5.],
        60e9,
        [C::new(1e-12, 0.), C::new(0., 0.), C::new(0., 0.)],
        "ideal feed diagnostic",
    )
    .unwrap();
    let mut source = DipoleTfsf64::prepare(
        &axes,
        &sampler,
        &cpml,
        dt,
        dipole,
        [[axes[0][5], axes[0][19]]; 3],
        SourceBudget64 {
            max_candidates: 1_000_000,
            max_bytes: 100_000_000,
            max_steps: 16,
        },
    )
    .unwrap();
    let mut run = DielectricYee64::new(
        sampler,
        &axes,
        &cpml,
        dt,
        [7, 6, 8],
        1024,
        100_000_000,
        1_000_000,
    )
    .unwrap();
    source.initialize(&mut run).unwrap();
    let mut target = TargetStream64::new(
        &axes,
        &run,
        &source,
        [[axes[0][8], axes[0][16]]; 3],
        [0.0025, 0.0025, 3000.],
        0,
        1000,
        16,
    )
    .unwrap();
    assert_eq!(target.quadrature_points(), 384);
    assert!(TargetStream64::storage_bytes() < 4096);

    assert!(target.push(&run).is_err());
    // Refuse zero-source, changed clock and changed material runs before fitting.
    for case in 0..3 {
        let foreign_materials = vec![Material {
            id: "foreign PLA".into(),
            epsilon_r: [2.75; 3],
            mu_r: [1.; 3],
            sigma_s_m: 0.,
        }];
        let foreign_heights = vec![HeightField {
            id: "crosses capture".into(),
            material: 0,
            origin_m: [axes[0][8], axes[0][8], axes[0][8]],
            pitch_m: [dx; 2],
            shape: [1, 1],
            heights_m: vec![dx],
        }];
        let foreign_sampler = PhysicalSampler64::new(
            &axes,
            if case == 2 { &foreign_materials } else { &[] },
            &[],
            if case == 2 { &foreign_heights } else { &[] },
            false,
        )
        .unwrap();
        let mut foreign = DielectricYee64::new(
            foreign_sampler,
            &axes,
            &cpml,
            if case == 1 { dt * 0.5 } else { dt },
            [7, 6, 8],
            1024,
            100_000_000,
            1_000_000,
        )
        .unwrap();
        for _ in 0..6 {
            foreign.half_step(Field::Magnetic).unwrap();
            foreign.half_step(Field::Electric).unwrap();
        }
        assert!(target.push(&foreign).is_err());
        assert!(
            TargetStream64::new(
                &axes,
                &foreign,
                &source,
                [[axes[0][8], axes[0][16]]; 3],
                [0.0025, 0.0025, 3000.],
                0,
                1000,
                16
            )
            .is_err()
        );
        assert!(source.advance(&mut foreign).is_err());
        assert!(target.reading().is_err());
    }
    // A separately valid source/run cannot be mixed into this observer.
    let other_sampler = PhysicalSampler64::new(&axes, &[], &[], &[], false).unwrap();
    let mut other_source = DipoleTfsf64::prepare(
        &axes,
        &other_sampler,
        &cpml,
        dt,
        source.dipole().clone(),
        source.bounds(),
        SourceBudget64 {
            max_candidates: 1_000_000,
            max_bytes: 100_000_000,
            max_steps: 16,
        },
    )
    .unwrap();
    let mut other_run = DielectricYee64::new(
        other_sampler,
        &axes,
        &cpml,
        dt,
        [7, 6, 8],
        1024,
        100_000_000,
        1_000_000,
    )
    .unwrap();
    other_source.initialize(&mut other_run).unwrap();
    other_source.advance(&mut other_run).unwrap();
    assert!(target.push(&other_run).is_err());
    assert!(source.advance(&mut other_run).is_err());
    assert!(
        TargetStream64::new(
            &axes,
            &other_run,
            &other_source,
            [[axes[0][8], axes[0][16]]; 3],
            [0.0025, 0.0025, 3000.],
            0,
            1000,
            16
        )
        .is_ok()
    );
    for _ in 0..16 {
        source
            .advance_streamed(
                &mut run,
                [7, 6, 8],
                16 * 1024 * 1024,
                &mut metaclaw_harp::streamed_tile64::CpuTileExecutor64,
            )
            .unwrap();
        target.push(&run).unwrap();
    }
    let value = target.reading().unwrap();
    // Restoring an old transport must not restore a certificate after CPML changed.
    let mut other_target = TargetStream64::new(
        &axes,
        &other_run,
        &other_source,
        [[axes[0][8], axes[0][16]]; 3],
        [0.0025, 0.0025, 3000.],
        0,
        1000,
        16,
    )
    .unwrap();
    let history_before: Vec<_> = (0..2 * other_run.sampler().layout().count(Field::Magnetic))
        .map(|i| other_run.history(Field::Magnetic).get(i).unwrap().to_bits())
        .collect();
    let temporary_sampler = PhysicalSampler64::new(&axes, &[], &[], &[], false).unwrap();
    let mut temporary = DielectricYee64::new(
        temporary_sampler,
        &axes,
        &cpml,
        dt,
        [7, 6, 8],
        1024,
        100_000_000,
        1_000_000,
    )
    .unwrap();
    for i in 0..temporary.sampler().layout().count(Field::Electric) {
        temporary
            .transport
            .initialize(Field::Electric, i, 1.0 + i as f64 * 0.01)
            .unwrap();
    }
    std::mem::swap(&mut other_run.transport, &mut temporary.transport);
    other_run.half_step(Field::Magnetic).unwrap();
    std::mem::swap(&mut other_run.transport, &mut temporary.transport);
    assert!(history_before.iter().enumerate().any(|(i, v)| {
        *v != other_run
            .history(Field::Magnetic)
            .get(i as u64)
            .unwrap()
            .to_bits()
    }));
    assert!(other_target.push(&other_run).is_err());
    assert!(other_target.reading().is_err());
    assert!(other_source.advance(&mut other_run).is_err());
    assert!(
        TargetStream64::new(
            &axes,
            &other_run,
            &other_source,
            [[axes[0][8], axes[0][16]]; 3],
            [0.0025, 0.0025, 3000.],
            0,
            1000,
            16
        )
        .is_err()
    );
    let mut sealed = TargetStream64::new(
        &axes,
        &run,
        &source,
        [[axes[0][8], axes[0][16]]; 3],
        [0.0025, 0.0025, 3000.],
        0,
        1000,
        16,
    )
    .unwrap();
    run.transport
        .add_after_half_step(Field::Electric, &[(0, 1.0)])
        .unwrap();
    assert!(sealed.push(&run).is_err());
    assert!(sealed.reading().is_err());
    assert_eq!(value.samples, 16);
    assert!(value.total_e.re.is_finite() && value.total_e.im.is_finite());
    assert!(value.direct_feed_e.norm() > 0.);
    // This validates actual execution, not settling/mesh/quadrature convergence.
    eprintln!(
        "unqualified diagnostic target total={:?}, scattered={:?}, rawsurface={:?}, analyticincidentleakage={:?}, direct={:?}",
        value.total_e,
        value.enclosed_e,
        value.raw_enclosed_e,
        value.incident_surface_leakage_e,
        value.direct_feed_e
    );
}
