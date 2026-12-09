use metaclaw_harp::physical::{HeightField, Material, height_adjoint::solve_height_control};
#[test]
fn adjoint_matches_reconverged_full_wave_height_perturbations() {
    let axes = core::array::from_fn(|_| (0..=5).map(|i| i as f64 * 0.001).collect::<Vec<_>>());
    let materials = [Material {
        id: "PLA-assumed-control".into(),
        epsilon_r: [2.57; 3],
        mu_r: [1.; 3],
        sigma_s_m: std::f64::consts::TAU * 60e9 * 8.8541878128e-12 * 2.57 * 0.015,
    }];
    let heights = [HeightField {
        id: "four-step-control".into(),
        material: 0,
        origin_m: [0.001; 3],
        pitch_m: [0.001; 2],
        shape: [2, 2],
        heights_m: vec![0.00121, 0.00173, 0.00227, 0.00281],
    }];
    let run = |h: &[HeightField], gradient| {
        solve_height_control(
            axes.clone(),
            &materials,
            &[],
            h,
            60e9,
            5e-13,
            (0, [1, 2, 2]),
            (0, [2, 2, 2]),
            gradient,
        )
        .unwrap()
    };
    let a = run(&heights, true);
    assert_eq!(a.electric_unknowns, 240);
    assert!(a.objective > 0.);
    assert!(a.forward_residual < 1e-10 && a.adjoint_residual.unwrap() < 1e-10);
    for delta in [1e-8, 5e-9] {
        for pixel in 0..4 {
            let mut p = heights.clone();
            let mut n = heights.clone();
            p[0].heights_m[pixel] += delta;
            n[0].heights_m[pixel] -= delta;
            let plus = run(&p, false);
            let minus = run(&n, false);
            let fd = (plus.objective - minus.objective) / (2. * delta);
            let relative =
                (a.gradient[pixel] - fd).abs() / fd.abs().max(a.gradient[pixel].abs()).max(1e-12);
            println!(
                "pixel={pixel} delta={delta} objective={} adjoint={} finite_difference={fd} relative_error={relative} forward_residual={} adjoint_residual={}",
                a.objective,
                a.gradient[pixel],
                a.forward_residual,
                a.adjoint_residual.unwrap()
            );
            assert!(
                relative < 2e-5,
                "gradient mismatch pixel {pixel}: {relative}"
            );
        }
    }
}
#[test]
fn bounded_control_and_material_enclosure_fail_closed() {
    use metaclaw_harp::physical::sampler64::PhysicalSampler64;
    let axes = core::array::from_fn(|_| (0..=8).map(|i| i as f64 * 0.001).collect::<Vec<_>>());
    let m = [Material {
        id: "PLA".into(),
        epsilon_r: [2.57; 3],
        mu_r: [1.; 3],
        sigma_s_m: 0.1,
    }];
    let h = [HeightField {
        id: "step".into(),
        material: 0,
        origin_m: [0.002; 3],
        pitch_m: [0.001; 2],
        shape: [1, 1],
        heights_m: vec![0.00121],
    }];
    assert!(
        solve_height_control(
            axes.clone(),
            &m,
            &[],
            &h,
            60e9,
            5e-13,
            (0, [1, 2, 2]),
            (0, [2, 2, 2]),
            true
        )
        .is_err()
    );
    let s = PhysicalSampler64::new(&axes, &m, &[], &h, true).unwrap();
    assert!(s.supports_inside([[0., 0.008]; 3], 0.001));
    assert!(!s.supports_inside([[0., 0.008]; 3], 0.003));
    assert!(!s.supports_inside([[0., f64::NAN]; 3], 0.));
    assert!(!s.supports_inside([[0., 0.008]; 3], -1.));
}
#[test]
fn localized_electric_identity_matches_full_curl_and_fresh_solves_in_vacuum_collar() {
    let axes = core::array::from_fn(|_| (0..=5).map(|i| i as f64 * 0.001).collect::<Vec<_>>());
    let m = [Material {
        id: "PLA".into(),
        epsilon_r: [2.57; 3],
        mu_r: [1.; 3],
        sigma_s_m: 0.1287,
    }];
    let h = [HeightField {
        id: "steps".into(),
        material: 0,
        origin_m: [0.001; 3],
        pitch_m: [0.001; 2],
        shape: [2, 2],
        heights_m: vec![0.00121, 0.00173, 0.00227, 0.00281],
    }];
    let run = |h: &[HeightField], gradient| {
        solve_height_control(
            axes.clone(),
            &m,
            &[],
            h,
            60e9,
            5e-13,
            (0, [0, 2, 2]),
            (0, [4, 2, 2]),
            gradient,
        )
        .unwrap()
    };
    let result = run(&h, true);
    let local = result.localized_gradient.as_ref().unwrap();
    for (pixel, &local_value) in local.iter().enumerate() {
        let relative =
            (local_value - result.gradient[pixel]).abs() / result.gradient[pixel].abs().max(1e-12);
        assert!(
            relative < 2e-8,
            "normalization cancellation residual {relative}"
        );
        let delta = 1e-8;
        let mut p = h.clone();
        let mut n = h.clone();
        p[0].heights_m[pixel] += delta;
        n[0].heights_m[pixel] -= delta;
        let fd = (run(&p, false).objective - run(&n, false).objective) / (2. * delta);
        let error = (local_value - fd).abs() / fd.abs().max(1e-12);
        println!(
            "local pixel={pixel} normalization_cancellation_relative={relative} finite_difference_relative={error} forward_residual={} adjoint_residual={}",
            result.forward_residual,
            result.adjoint_residual.unwrap()
        );
        assert!(error < 2e-5);
    }
    let unsupported = solve_height_control(
        axes,
        &m,
        &[],
        &h,
        60e9,
        5e-13,
        (0, [1, 2, 2]),
        (0, [2, 2, 2]),
        true,
    )
    .unwrap();
    assert!(unsupported.localized_gradient.is_none());
}
