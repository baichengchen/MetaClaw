use metaclaw_harp::{
    copper_edit::C64,
    physical::{
        CpmlSettings, HeightField, Material, PhysicalMesh,
        boundary64::exterior_cpml,
        global_coarse64::NodalCoarse64,
        global_cocg64::solve_cocg64_auxiliary,
        global_harmonic64::{ComplexField64, GlobalHarmonic64},
        sampler64::PhysicalSampler64,
    },
    tiled_grid::{Field, TilePlan64},
};
#[test]
fn fixed_gradient_coarse_control_is_symmetric_and_checks_full_solve() {
    let axes = core::array::from_fn(|_| (0..=8).map(|i| i as f64 * 0.000625).collect::<Vec<_>>());
    let m = [Material {
        id: "PLA".into(),
        epsilon_r: [2.57; 3],
        mu_r: [1.; 3],
        sigma_s_m: 0.1287,
    }];
    let h = [HeightField {
        id: "step".into(),
        material: 0,
        origin_m: [0.0021; 3],
        pitch_m: [0.0006; 2],
        shape: [1, 1],
        heights_m: vec![0.000713],
    }];
    let mesh =
        PhysicalMesh::compile_with_height_fields(axes.clone(), &m, &[], &[], &h, true).unwrap();
    let dt = 0.7 * mesh.cfl_limit();
    let profiles = exterior_cpml(
        &axes,
        dt,
        [[1; 2]; 3],
        CpmlSettings {
            reflection: 1e-8,
            kappa: 3.,
            alpha_rate: 0.,
            grading_order: 3.,
        },
    )
    .unwrap();
    let sampler = PhysicalSampler64::new(&axes, &m, &[], &h, true).unwrap();
    let grid = sampler.layout();
    let ne = grid.count(Field::Electric);
    let tiles = TilePlan64::new(grid, [4; 3]).unwrap();
    let op = GlobalHarmonic64::new(sampler, &profiles, dt, 60e9, 1 << 20).unwrap();
    assert!(NodalCoarse64::new(&op, &tiles, 1).is_err());
    let coarse = NodalCoarse64::new(&op, &tiles, 16 << 20).unwrap();
    println!(
        "coarse bytes={} condition={} inverse_residual={} curl={} full_preconditioner_symmetry={}",
        coarse.allocated_bytes(),
        coarse.condition_estimate,
        coarse.inverse_residual,
        coarse.maximum_relative_curl,
        coarse.preconditioner_symmetry_error
    );
    let mut expected = ComplexField64::zeroed(ne, 257, 1 << 20).unwrap();
    let mut rhs = ComplexField64::zeroed(ne, 257, 1 << 20).unwrap();
    let mut x = ComplexField64::zeroed(ne, 257, 1 << 20).unwrap();
    for i in 0..ne {
        expected
            .set(
                i,
                C64::new((i as f64 * 0.31).sin(), (i as f64 * 0.17).cos()),
            )
            .unwrap();
    }
    op.apply(&tiles, &expected, &mut rhs, 16 << 20, ne).unwrap();
    let receipt = solve_cocg64_auxiliary(
        &op,
        &tiles,
        &rhs,
        &mut x,
        257,
        16 << 20,
        2000,
        1e-8,
        60.,
        &coarse,
    )
    .unwrap();
    println!("{receipt:?}");
    assert!(receipt.converged);
    let mut error: f64 = 0.;
    let mut norm: f64 = 0.;
    for i in 0..ne {
        let a = expected.get(i).unwrap();
        let d = x.get(i).unwrap() - a;
        error = error.hypot(d.re).hypot(d.im);
        norm = norm.hypot(a.re).hypot(a.im);
    }
    assert!(error / norm < 1e-6);
}

#[test]
fn fixed_gradient_vector_control_is_symmetric_and_checks_full_solve() {
    let axes = core::array::from_fn(|_| (0..=8).map(|i| i as f64 * 0.000625).collect::<Vec<_>>());
    let m = [Material {
        id: "PLA".into(),
        epsilon_r: [2.57; 3],
        mu_r: [1.; 3],
        sigma_s_m: 0.1287,
    }];
    let h = [HeightField {
        id: "step".into(),
        material: 0,
        origin_m: [0.0021; 3],
        pitch_m: [0.0006; 2],
        shape: [1, 1],
        heights_m: vec![0.000713],
    }];
    let mesh =
        PhysicalMesh::compile_with_height_fields(axes.clone(), &m, &[], &[], &h, true).unwrap();
    let dt = 0.7 * mesh.cfl_limit();
    let profiles = exterior_cpml(
        &axes,
        dt,
        [[1; 2]; 3],
        CpmlSettings {
            reflection: 1e-8,
            kappa: 3.,
            alpha_rate: 0.,
            grading_order: 3.,
        },
    )
    .unwrap();
    let sampler = PhysicalSampler64::new(&axes, &m, &[], &h, true).unwrap();
    let grid = sampler.layout();
    let ne = grid.count(Field::Electric);
    let tiles = TilePlan64::new(grid, [4; 3]).unwrap();
    let op = GlobalHarmonic64::new(sampler, &profiles, dt, 60e9, 1 << 20).unwrap();
    assert!(NodalCoarse64::new(&op, &tiles, 1).is_err());
    let coarse = NodalCoarse64::new_with_vectors(&op, &tiles, 16 << 20, true).unwrap();
    assert_eq!(coarse.rank(), 32);
    assert!(coarse.maximum_vector_curl > 1e-3);
    println!(
        "coarse bytes={} condition={} inverse_residual={} curl={} full_preconditioner_symmetry={}",
        coarse.allocated_bytes(),
        coarse.condition_estimate,
        coarse.inverse_residual,
        coarse.maximum_relative_curl,
        coarse.preconditioner_symmetry_error
    );
    let mut expected = ComplexField64::zeroed(ne, 257, 1 << 20).unwrap();
    let mut rhs = ComplexField64::zeroed(ne, 257, 1 << 20).unwrap();
    let mut x = ComplexField64::zeroed(ne, 257, 1 << 20).unwrap();
    for i in 0..ne {
        expected
            .set(
                i,
                C64::new((i as f64 * 0.31).sin(), (i as f64 * 0.17).cos()),
            )
            .unwrap();
    }
    op.apply(&tiles, &expected, &mut rhs, 16 << 20, ne).unwrap();
    let receipt = solve_cocg64_auxiliary(
        &op,
        &tiles,
        &rhs,
        &mut x,
        257,
        16 << 20,
        2000,
        1e-8,
        60.,
        &coarse,
    )
    .unwrap();
    println!("{receipt:?}");
    assert!(receipt.converged);
    let mut error: f64 = 0.;
    let mut norm: f64 = 0.;
    for i in 0..ne {
        let a = expected.get(i).unwrap();
        let d = x.get(i).unwrap() - a;
        error = error.hypot(d.re).hypot(d.im);
        norm = norm.hypot(a.re).hypot(a.im);
    }
    assert!(error / norm < 1e-6);
}
