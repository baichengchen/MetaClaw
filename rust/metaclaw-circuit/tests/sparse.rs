use metaclaw_circuit::sparse::*;
use nalgebra::{DMatrix, DVector};
use num_complex::Complex64 as C;
#[test]
fn sparse_lu_reuses_symbolic_graph_and_matches_dense_multiple_rhs() {
    let n = 40;
    let mut entries = Vec::new();
    for i in 0..n {
        entries.push((i, i, C::new(4. + i as f64 / 100., 0.5)));
        if i > 0 {
            entries.push((i, i - 1, C::new(-1., 0.1)));
            entries.push((i - 1, i, C::new(-0.7, -0.2)));
        }
    }
    let pattern = entries.iter().map(|&(i, j, _)| (i, j)).collect::<Vec<_>>();
    let mut symbolic = SymbolicAnalysis::analyze(n, &pattern).unwrap();
    for scale in [1., 1.3] {
        let values = entries
            .iter()
            .map(|&(i, j, v)| (i, j, v * scale))
            .collect::<Vec<_>>();
        let factor = symbolic.factorize(&values).unwrap();
        assert_eq!(factor.solver_identity, SOLVER_ID);
        assert!(factor.factor_nonzeros < 6 * n);
        let mut dense = DMatrix::zeros(n, n);
        for &(i, j, v) in &values {
            dense[(i, j)] += v;
        }
        for k in 1..=3 {
            let rhs = (0..n)
                .map(|i| C::new((i + k) as f64 / 10., k as f64 / 2.))
                .collect::<Vec<_>>();
            let exact = dense
                .clone()
                .lu()
                .solve(&DVector::from_column_slice(&rhs))
                .unwrap();
            let actual = factor.solve(&rhs).unwrap();
            let error = actual
                .iter()
                .zip(exact.iter())
                .map(|(a, b)| (a - b).norm_sqr())
                .sum::<f64>()
                .sqrt();
            assert!(error / exact.norm() < 1e-10);
        }
    }
    assert_eq!(symbolic.analysis_count, 1);
    assert_eq!(symbolic.factorization_count, 2);
}
#[test]
fn zero_diagonal_mna_pivot_and_duplicate_stamps_are_actual_sparse_lu() {
    let mut s = SymbolicAnalysis::analyze(2, &[(0, 0), (0, 1), (1, 0)]).unwrap();
    let factor = s
        .factorize(&[
            (0, 0, C::new(1., 0.)),
            (0, 0, C::new(1., 0.)),
            (0, 1, C::new(1., 0.)),
            (1, 0, C::new(1., 0.)),
        ])
        .unwrap();
    assert_eq!(
        factor.solve(&[C::new(0., 0.), C::new(3., 0.)]).unwrap(),
        vec![C::new(3., 0.), C::new(-6., 0.)]
    );
    let mut p = SymbolicAnalysis::analyze(2, &[(0, 1), (1, 0)]).unwrap();
    let f = p
        .factorize(&[(0, 1, C::new(2., 1.)), (1, 0, C::new(1., 0.))])
        .unwrap();
    let x = f.solve(&[C::new(2., 1.), C::new(2., 0.)]).unwrap();
    assert_eq!(x, vec![C::new(2., 0.), C::new(1., 0.)]);
}
#[test]
fn wrong_nonfinite_singular_or_outside_pattern_never_falls_back_dense() {
    assert!(SymbolicAnalysis::analyze(2, &[(2, 0)]).is_err());
    let mut s = SymbolicAnalysis::analyze(2, &[(0, 0), (1, 1)]).unwrap();
    assert!(s.factorize(&[(0, 0, C::new(1., 0.))]).is_err());
    assert!(
        s.factorize(&[(0, 0, C::new(f64::NAN, 0.)), (1, 1, C::new(1., 0.))])
            .is_err()
    );
    assert!(
        s.factorize(&[(0, 0, C::new(0., 0.)), (1, 1, C::new(1., 0.))])
            .is_err()
    );
    let f = s
        .factorize(&[(0, 0, C::new(1e-30, 0.)), (1, 1, C::new(1e30, 0.))])
        .unwrap();
    let x = f.solve(&[C::new(2e-30, 0.), C::new(3e30, 0.)]).unwrap();
    assert!((x[0].re - 2.).abs() < 1e-10);
    assert!((x[1].re - 3.).abs() < 1e-10);
    assert!(f.solve(&[C::new(1., 0.)]).is_err());
}
#[test]
fn sparse_newton_reuses_one_symbolic_analysis_for_fresh_jacobians() {
    let result = metaclaw_circuit::numerics::solve_newton_sparse(
        &[0.5, 0.7],
        &metaclaw_circuit::numerics::NewtonOptions::default(),
        |x| Ok(vec![x[0] * x[0] - 2., x[1] * x[1] - 3.]),
        |x| Ok(vec![(0, 0, 2. * x[0]), (1, 1, 2. * x[1])]),
    )
    .unwrap();
    assert_eq!(result.symbolic_analyses, 1);
    assert!(result.numeric_factorizations >= 3);
    assert!((result.solution.state[0] - 2f64.sqrt()).abs() < 1e-9);
    assert!((result.solution.state[1] - 3f64.sqrt()).abs() < 1e-9);
}
#[test]
fn sparse_implicit_steps_reuse_graph_across_whole_trajectory() {
    use metaclaw_circuit::{network::*, periodic::*};
    let model = Network {
        node_count: 1,
        elements: vec![
            Element::Resistor {
                positive: Some(0),
                negative: None,
                ohms: 10.,
            },
            Element::Capacitor {
                positive: Some(0),
                negative: None,
                farads: 0.01,
            },
        ],
    };
    let options = TimeOptions {
        method: IntegrationMethod::BackwardEuler,
        state_scales: vec![0.5],
        equation_scales: vec![0.1],
        ..TimeOptions::default()
    };
    let source = |_: f64, out: &mut [f64]| {
        out[0] = 0.1;
        Ok(())
    };
    let sparse = transient_sparse(&model, &source, &[0.], 0., 0.1, 32, &options).unwrap();
    let dense = transient(&model, &source, &[0.], 0., 0.1, 32, &options).unwrap();
    assert_eq!(sparse.symbolic_analyses, 1);
    assert_eq!(sparse.numeric_factorizations, 32);
    assert!(
        sparse
            .trajectory
            .states
            .iter()
            .zip(dense.states)
            .all(|(a, b)| (a[0] - b[0]).abs() < 1e-10)
    );
    let refusal =
        transient_sparse(&model, &source, &[0.], 0., 0.1, 32, &TimeOptions::default()).unwrap_err();
    assert_eq!(refusal.numeric_factorizations, 0);
}
#[test]
fn sparse_transient_refuses_missing_analytic_contract_even_at_zero_residual() {
    use metaclaw_circuit::{DaeModel, Result, periodic::*};
    struct NoStamps;
    impl DaeModel for NoStamps {
        fn dimension(&self) -> usize {
            1
        }
        fn charge(&self, x: &[f64], o: &mut [f64]) -> Result<()> {
            o[0] = x[0];
            Ok(())
        }
        fn current(&self, _: &[f64], o: &mut [f64]) -> Result<()> {
            o[0] = 0.;
            Ok(())
        }
    }
    let options = TimeOptions {
        method: IntegrationMethod::BackwardEuler,
        ..TimeOptions::default()
    };
    let error = transient_sparse(
        &NoStamps,
        &|_: f64, o: &mut [f64]| {
            o[0] = 0.;
            Ok(())
        },
        &[0.],
        0.,
        1.,
        2,
        &options,
    )
    .unwrap_err();
    assert_eq!(error.numeric_factorizations, 0);
    assert!(error.error.contains("analytic charge/current COO"));
}
