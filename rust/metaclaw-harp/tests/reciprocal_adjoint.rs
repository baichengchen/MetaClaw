use metaclaw_harp::{
    copper_edit::{C64 as C, harmonic::gmres, sparse::norm2},
    physical::{
        CpmlSettings, HeightField, Material, PhysicalMesh,
        boundary64::exterior_cpml,
        cpml_profiles,
        global_harmonic64::GlobalHarmonic64,
        height_derivative::HeightDerivativePlan,
        open_harmonic::{LinearFieldObjective, ObjectiveAdjoint, OpenHarmonic},
        reciprocal_adjoint::{SourceRole, VirtualElectricIncrement, passive_rhs, recover_lambda},
        sampler64::PhysicalSampler64,
    },
    tiled_grid::Field,
};
#[test]
fn complex_loss_aware_virtual_increment_roundtrip_and_refusals() {
    let dt = 5e-13;
    let f = 60e9;
    let omega = core::f64::consts::TAU * f;
    let wd = 2. * (omega * dt / 2.).sin() / dt;
    for loss in [0., 2e11] {
        for rhs in [C::new(0.2, -0.7), C::new(-0.4, 0.9)] {
            let p = VirtualElectricIncrement::from_scaled_rhs(rhs, dt, f, loss).unwrap();
            assert_eq!(p.role(), SourceRole::VirtualAdjointOnly);
            let cb = dt / (1. + dt * loss / 2.);
            let recovered =
                C::new(0., wd / omega.powi(2)) * p.increment_negative_time().conj() / cb;
            assert!((recovered - rhs).norm() / rhs.norm() < 3e-15);
            // Real samples at the electric-update half-clock preserve both quadratures.
            let z = p.increment_negative_time();
            for n in [0., 3., 17.] {
                let t = (n + 0.5) * dt;
                let a = (z * C::from_polar(1., -omega * t)).re;
                let b = (z.conj() * C::from_polar(1., omega * t)).re;
                assert_eq!(a, b);
            }
        }
    }
    assert!(passive_rhs(C::new(1., 0.), C::new(0., 0.)).is_err());
    for (dt, f, loss) in [
        (0., 60e9, 0.),
        (1e-9, 60e9, 0.),
        (5e-13, 60e9, -1.),
        (5e-13, f64::NAN, 0.),
    ] {
        assert!(VirtualElectricIncrement::from_scaled_rhs(C::new(1., 0.), dt, f, loss).is_err());
    }
}
fn evaluate(heights: [f64; 4], gradient: bool) -> (f64, Vec<f64>) {
    let axes = core::array::from_fn(|_| (0..=6).map(|q| q as f64 * 0.001).collect::<Vec<_>>());
    let m = [Material {
        id: "lossy four-height algebra control".into(),
        epsilon_r: [2.57; 3],
        mu_r: [1.; 3],
        sigma_s_m: 0.1287,
    }];
    let h = [HeightField {
        id: "independent heights".into(),
        material: 0,
        origin_m: [0.0015; 3],
        pitch_m: [0.001; 2],
        shape: [2, 2],
        heights_m: heights.to_vec(),
    }];
    let mesh =
        PhysicalMesh::compile_with_height_fields(axes.clone(), &m, &[], &[], &h, true).unwrap();
    let dt = 0.5 * mesh.cfl_limit();
    let f = 60e9;
    let settings = CpmlSettings {
        reflection: 1e-8,
        kappa: 3.,
        alpha_rate: 1e9,
        grading_order: 3.,
    };
    let profiles = cpml_profiles(&mesh, dt, [[1; 2]; 3], settings).unwrap();
    let ap = exterior_cpml(&axes, dt, [[1; 2]; 3], settings).unwrap();
    let op = OpenHarmonic::new(&mesh, dt, f, &profiles, 512, 64 << 20, 200, 20).unwrap();
    let sampler = PhysicalSampler64::new(&axes, &m, &[], &h, true).unwrap();
    let grid = sampler.layout();
    let ne = mesh.ie.len();
    let global = GlobalHarmonic64::new(sampler, &ap, dt, f, 1 << 20).unwrap();
    let mut fe = vec![C::new(0., 0.); ne];
    let mut fh = vec![C::new(0., 0.); mesh.sh.len()];
    fe[0] = C::new(1e11, 0.3e11);
    fh[0] = C::new(-0.2e11, 0.1e11);
    let solution = op.solve(&fe, &fh, 1e-11).unwrap();
    let objective = LinearFieldObjective {
        electric: vec![(ne - 1, C::new(0.7, -0.2))],
        magnetic: vec![(0, C::new(0.2, 0.1))],
        offset: C::new(0.03, -0.04),
    };
    let value = objective.offset
        + objective.electric[0].1 * solution.electric[ne - 1]
        + objective.magnetic[0].1 * solution.magnetic[0];
    if !gradient {
        return (value.norm_sqr(), vec![]);
    }
    let oracle = op.objective_adjoint(&solution, &objective, 1e-11).unwrap();
    let mut effective = vec![C::new(0., 0.); ne];
    effective[ne - 1] = objective.electric[0].1;
    let (cols, vals) = op.ch.row(0);
    for (&i, &v) in cols.iter().zip(vals) {
        effective[i] -= objective.magnetic[0].1 * v / C::new(0., op.wd);
    }
    let rhs: Vec<_> = effective.iter().map(|w| w.conj() * value).collect();
    let weights: Vec<_> = (0..ne)
        .map(|i| {
            let (c, q) = grid.decode(Field::Electric, i as u64).unwrap();
            global.row_scale(c, q).unwrap()
        })
        .collect();
    assert!(weights.iter().any(|w| w.im.abs() > 1e-4));
    let transformed: Vec<_> = rhs
        .iter()
        .zip(&weights)
        .map(|(&r, &w)| passive_rhs(r, w).unwrap())
        .collect();
    let (v, _) = gmres(
        &|x| op.apply(x),
        &transformed,
        None,
        1e-12,
        0.,
        200,
        20,
        &|x| x.to_vec(),
        &mut |_| {},
    );
    let lambda: Vec<_> = v
        .iter()
        .zip(&weights)
        .map(|(&v, &w)| recover_lambda(v, w).unwrap())
        .collect();
    let residual = norm2(
        &op.apply_adjoint(&lambda)
            .iter()
            .zip(&rhs)
            .map(|(a, b)| a - b)
            .collect::<Vec<_>>(),
    ) / norm2(&rhs);
    assert!(residual < 2e-10, "true adjoint residual {residual}");
    assert!(
        norm2(
            &lambda
                .iter()
                .zip(&oracle.lambda)
                .map(|(a, b)| a - b)
                .collect::<Vec<_>>()
        ) / norm2(&oracle.lambda)
            < 2e-8
    );
    let adj = ObjectiveAdjoint {
        value,
        lambda,
        residual,
    };
    let derivatives = HeightDerivativePlan::new(&axes, &m, &[], &h).unwrap();
    let mut gradients = vec![];
    for pixel in 0..4 {
        let mut die = vec![0.; ne];
        let mut dl = vec![0.; ne];
        for i in 0..ne {
            let (c, q) = grid.decode(Field::Electric, i as u64).unwrap();
            let d = derivatives.electric(0, pixel, c, q).unwrap();
            assert!(d.valid_radius_m > 1e-8);
            die[i] = d.ie / mesh.ie[i];
            dl[i] = d.loss;
        }
        // Sources and fixed observation support are vacuum and design independent.
        assert_eq!(die[0], 0.);
        assert_eq!(die[ne - 1], 0.);
        for &i in cols {
            assert_eq!(die[i], 0.);
        }
        let dh = vec![0.; mesh.sh.len()];
        let cosine = (core::f64::consts::TAU * f * dt / 2.).cos();
        let g = op
            .height_objective_derivative(&solution, &adj, &objective, &die, &dh, &dl, cosine)
            .unwrap();
        let expected = op
            .height_objective_derivative(&solution, &oracle, &objective, &die, &dh, &dl, cosine)
            .unwrap();
        assert!((g - expected).abs() / g.abs().max(expected.abs()).max(1e-20) < 2e-8);
        gradients.push(g);
    }
    println!(
        "unknowns={ne} forward={} reciprocal_adjoint={} objective={}",
        solution.relative_residual,
        residual,
        value.norm_sqr()
    );
    (value.norm_sqr(), gradients)
}
#[test]
fn passive_cpml_adjoint_matches_same_four_height_objective_at_two_perturbations() {
    let start = std::time::Instant::now();
    let h = [0.00121, 0.00173, 0.00227, 0.00281];
    let (_, g) = evaluate(h, true);
    for delta in [1e-8, 5e-9] {
        for pixel in 0..4 {
            assert!(
                start.elapsed().as_secs() < 120,
                "bounded host algebra time exhausted"
            );
            let mut p = h;
            let mut n = h;
            p[pixel] += delta;
            n[pixel] -= delta;
            let fd = (evaluate(p, false).0 - evaluate(n, false).0) / (2. * delta);
            let error = (fd - g[pixel]).abs() / fd.abs().max(g[pixel].abs()).max(1e-20);
            println!(
                "pixel={pixel} delta={delta} reciprocal={} fd={fd} relative={error}",
                g[pixel]
            );
            assert!(error < 2e-4);
        }
    }
}

#[test]
fn extreme_finite_complex_weights_do_not_square_overflow_or_underflow() {
    for scale in [1e200, 1e-200] {
        let weight = C::new(scale, -0.5 * scale);
        let rhs = C::new(0.75, -0.25);
        let result = passive_rhs(rhs, weight).unwrap();
        let restored = recover_lambda(result, weight).unwrap();
        assert!((restored - rhs).norm() / rhs.norm() < 5e-15);
        assert!(result.re != 0. && result.im != 0.);
    }
    let result = passive_rhs(C::new(1., 0.), C::new(1e200, 0.)).unwrap();
    assert_eq!(result, C::new(1e-200, 0.));
    assert!(passive_rhs(C::new(1e308, 0.), C::new(1e-308, 0.)).is_err());
    assert!(passive_rhs(C::new(1e-308, 0.), C::new(1e308, 0.)).is_err());
    // Purely imaginary conversion denominator ~1e200: generic complex
    // division squared this to infinity, despite a representable increment.
    let dt = 1e100;
    let frequency = 1e-200;
    let rhs = C::new(0.75, -0.25);
    // The existing omega-squared scale gate deliberately refuses this range.
    assert!(VirtualElectricIncrement::from_scaled_rhs(rhs, dt, frequency, 0.).is_err());
    // Large but admitted imaginary denominator, with both phase quadratures.
    let dt = 1e100;
    let frequency = 1e-150;
    let p = VirtualElectricIncrement::from_scaled_rhs(rhs, dt, frequency, 0.).unwrap();
    let omega = core::f64::consts::TAU * frequency;
    let wd = 2. * (omega * dt / 2.).sin() / dt;
    let z = p.increment_negative_time();
    let restored = C::new(z.im / dt, z.re / dt) * (wd / omega.powi(2));
    assert!((restored - rhs).norm() / rhs.norm() < 5e-15);
}

#[test]
fn nonzero_subnormal_products_and_lost_weight_components_refuse() {
    assert!(recover_lambda(C::new(1e-200, 0.), C::new(1e-200, 0.)).is_err());
    let smallest = f64::from_bits(1);
    assert!(
        VirtualElectricIncrement::from_scaled_rhs(C::new(smallest, 0.), 5e-13, 60e9, 0.).is_err()
    );
    assert!(passive_rhs(C::new(1., 0.), C::new(1e308, smallest)).is_err());
    assert!(passive_rhs(C::new(1., 0.), C::new(smallest, 1e308)).is_err());
    // Actual zero sources remain legal; they are not underflowed nonzero values.
    assert_eq!(
        recover_lambda(C::new(0., 0.), C::new(1e-200, 0.)).unwrap(),
        C::new(0., 0.)
    );
    assert_eq!(
        VirtualElectricIncrement::from_scaled_rhs(C::new(0., 0.), 5e-13, 60e9, 0.)
            .unwrap()
            .increment_negative_time(),
        C::new(0., 0.)
    );
}
