use metaclaw_harp::{
    copper_edit::{C64, sparse::norm2},
    physical::{
        CpmlSettings, HeightField, Material, PhysicalMesh,
        boundary64::exterior_cpml,
        cpml_profiles,
        global_cocg64::{
            solve_cocg64, solve_cocg64_block_preconditioned, solve_cocg64_preconditioned,
        },
        global_harmonic64::{ComplexField64, GlobalHarmonic64},
        open_harmonic::OpenHarmonic,
        sampler64::PhysicalSampler64,
    },
    tiled_grid::{Field, TilePlan64},
};
#[test]
fn bounded_five_vector_cocg_checks_original_residual_and_known_solution() {
    let axes = core::array::from_fn(|_| (0..=4).map(|i| i as f64 * 0.001).collect::<Vec<_>>());
    let m = [Material {
        id: "PLA".into(),
        epsilon_r: [2.57; 3],
        mu_r: [1.; 3],
        sigma_s_m: 0.1287,
    }];
    let h = [HeightField {
        id: "step".into(),
        material: 0,
        origin_m: [0.0011; 3],
        pitch_m: [0.0006; 2],
        shape: [1, 1],
        heights_m: vec![0.000713],
    }];
    let mesh =
        PhysicalMesh::compile_with_height_fields(axes.clone(), &m, &[], &[], &h, true).unwrap();
    let dt = 0.5 * mesh.cfl_limit();
    let settings = CpmlSettings {
        reflection: 1e-6,
        kappa: 2.,
        alpha_rate: 1e9,
        grading_order: 3.,
    };
    let flat = cpml_profiles(&mesh, dt, [[1; 2]; 3], settings).unwrap();
    let axis = exterior_cpml(&axes, dt, [[1; 2]; 3], settings).unwrap();
    let native = OpenHarmonic::new(&mesh, dt, 60e9, &flat, 1000, 64 << 20, 40, 10).unwrap();
    let sampler = PhysicalSampler64::new(&axes, &m, &[], &h, true).unwrap();
    let grid = sampler.layout();
    let ne = grid.count(Field::Electric);
    let op = GlobalHarmonic64::new(sampler, &axis, dt, 60e9, 1 << 20).unwrap();
    let tiles = TilePlan64::new(grid, [2; 3]).unwrap();
    let expected: Vec<_> = (0..ne)
        .map(|i| C64::new((i as f64 * 0.31).sin(), (i as f64 * 0.17).cos()))
        .collect();
    for i in 0..ne {
        let mut unit = vec![C64::new(0., 0.); ne as usize];
        unit[i as usize] = C64::new(1., 0.);
        let reference = native.apply(&unit)[i as usize];
        let (c, q) = grid.decode(Field::Electric, i).unwrap();
        assert!((op.diagonal(c, q).unwrap() - reference).norm() < 1e-12 * reference.norm().max(1.));
    }
    for i in 0..ne {
        let j = i ^ 1;
        if j >= ne {
            continue;
        }
        let mut unit = vec![C64::new(0., 0.); ne as usize];
        unit[j as usize] = C64::new(1., 0.);
        let reference = native.apply(&unit)[i as usize];
        let (c, q) = grid.decode(Field::Electric, i).unwrap();
        assert!((op.entry(c, q, j).unwrap() - reference).norm() < 1e-12 * reference.norm().max(1.));
    }
    let b = native.apply(&expected);
    let mut rhs = ComplexField64::zeroed(ne, 17, 1 << 20).unwrap();
    let mut x = ComplexField64::zeroed(ne, 17, 1 << 20).unwrap();
    for (i, v) in b.iter().enumerate() {
        rhs.set(i as u64, *v).unwrap();
    }
    assert!(solve_cocg64(&op, &tiles, &rhs, &mut x, 17, 1, 600, 1e-9).is_err());
    let receipt = solve_cocg64(&op, &tiles, &rhs, &mut x, 17, 1 << 20, 600, 1e-9).unwrap();
    println!("{receipt:?}");
    assert!(receipt.converged);
    let actual: Vec<_> = (0..ne).map(|i| x.get(i).unwrap()).collect();
    let error = norm2(
        &actual
            .iter()
            .zip(&expected)
            .map(|(a, b)| a - b)
            .collect::<Vec<_>>(),
    ) / norm2(&expected);
    println!("full coupled manufactured-solution relative error={error}");
    assert!(error < 1e-7);
    let mut jacobi = ComplexField64::zeroed(ne, 17, 1 << 20).unwrap();
    assert!(
        solve_cocg64_preconditioned(&op, &tiles, &rhs, &mut jacobi, 17, 1, 600, 1e-9, 30., true)
            .is_err()
    );
    let pre = solve_cocg64_preconditioned(
        &op,
        &tiles,
        &rhs,
        &mut jacobi,
        17,
        1 << 20,
        600,
        1e-9,
        30.,
        true,
    )
    .unwrap();
    println!("Jacobi {pre:?}");
    assert!(pre.converged);
    let err = (0..ne)
        .map(|i| (jacobi.get(i).unwrap() - expected[i as usize]).norm_sqr())
        .sum::<f64>()
        .sqrt()
        / norm2(&expected);
    assert!(err < 1e-7);
    let mut block = ComplexField64::zeroed(ne, 17, 1 << 20).unwrap();
    let block_receipt = solve_cocg64_block_preconditioned(
        &op,
        &tiles,
        &rhs,
        &mut block,
        17,
        1 << 20,
        2000,
        1e-9,
        30.,
        true,
        true,
    )
    .unwrap();
    println!("Block {block_receipt:?}");
    assert!(block_receipt.converged);
    let block_error = (0..ne)
        .map(|i| (block.get(i).unwrap() - expected[i as usize]).norm_sqr())
        .sum::<f64>()
        .sqrt()
        / norm2(&expected);
    assert!(block_error < 1e-7);
    // Finite values whose naive squared norms overflow must never false-converge.
    for amplitude in [1e155, 1e-200] {
        let mut high = ComplexField64::zeroed(ne, 17, 1 << 20).unwrap();
        let mut high_rhs = ComplexField64::zeroed(ne, 17, 1 << 20).unwrap();
        for i in 0..ne {
            high.set(i, expected[i as usize] * amplitude).unwrap();
        }
        op.apply(&tiles, &high, &mut high_rhs, 1 << 20, ne).unwrap();
        for i in 0..ne {
            high_rhs.set(i, high_rhs.get(i).unwrap() * 1.01).unwrap();
        }
        let attempted = solve_cocg64(&op, &tiles, &high_rhs, &mut high, 17, 1 << 20, 1, 1e-9);
        match attempted {
            Ok(r) => {
                assert!(!r.converged);
                assert!(r.true_relative_residual > 0.009);
            }
            Err(e) => assert!(matches!(e, metaclaw_harp::Error::NonFinite)),
        }
    }
    assert!(rhs.set(0, C64::new(f64::INFINITY, 0.)).is_err());
    assert!(rhs.set(0, C64::new(f64::NAN, 0.)).is_err());
    let mut one = ComplexField64::zeroed(ne, 17, 1 << 20).unwrap();
    let stopped = solve_cocg64(&op, &tiles, &rhs, &mut one, 17, 1 << 20, 1, 1e-12).unwrap();
    assert!(!stopped.converged);
    assert_eq!(stopped.reason, "iteration budget");
    assert!(stopped.true_relative_residual > 1e-12);
}
