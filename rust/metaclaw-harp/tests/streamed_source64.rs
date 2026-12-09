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
fn source_parity(extent: [u64; 3]) {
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
        [3, 6, 8],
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
        source
            .advance_streamed(
                &mut run,
                extent,
                16 * 1024 * 1024,
                &mut metaclaw_harp::streamed_tile64::CpuTileExecutor64,
            )
            .unwrap();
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
fn streamed_source_parity() {
    for extent in [[3, 6, 8], [7, 4, 5]] {
        source_parity(extent);
    }
}
