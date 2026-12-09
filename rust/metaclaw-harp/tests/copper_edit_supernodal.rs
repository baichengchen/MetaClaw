//! Original-equation checks for the multifrontal numeric LU path.
//!
//! These synthetic, well-conditioned matrices exercise asymmetric values and
//! patterns, branching sparse fill, N/T/H solves, replay and pivoted fallback.
//! The fixed gates are residual <= 1e-12 and solution error <= 1e-11; no Python
//! fixture or physical-scene acceptance tolerance is changed by these tests.
use metaclaw_harp::copper_edit::C64;
use metaclaw_harp::copper_edit::dense::Trans;
use metaclaw_harp::copper_edit::factor::{Factor, SparseLu};
use metaclaw_harp::copper_edit::sparse::{Csr, norm2};

const RESIDUAL_LIMIT: f64 = 1e-12;
const SOLUTION_LIMIT: f64 = 1e-11;

fn branching_matrix() -> Csr<C64> {
    let (nx, ny) = (17, 19);
    let n = nx * ny;
    let mut rows = Vec::new();
    let mut columns = Vec::new();
    let mut values = Vec::new();
    let mut add = |r, c, v| {
        rows.push(r);
        columns.push(c);
        values.push(v);
    };
    for y in 0..ny {
        for x in 0..nx {
            let i = y * nx + x;
            add(i, i, C64::new(20. + (i % 5) as f64, 0.3));
            for j in [
                (x + 1 < nx).then_some(i + 1),
                (y + 1 < ny).then_some(i + nx),
            ]
            .into_iter()
            .flatten()
            {
                // Deliberately neither transpose nor Hermitian symmetry.
                add(i, j, C64::new(0.13, -0.03 * (i % 3) as f64));
                add(j, i, C64::new(-0.07 * (j % 4) as f64, 0.11));
            }
            if x + 2 < nx && y % 3 == 0 {
                // The symmetrized symbolic pattern must cover this one-way
                // edge without synthesizing an entry in the numeric matrix.
                add(i, i + 2, C64::new(0.04, -0.09));
            }
        }
    }
    Csr::from_triplets(n, n, &rows, &columns, &values)
}

fn truth(n: usize) -> Vec<C64> {
    (0..n)
        .map(|i| C64::new((i as f64 * 0.17).sin(), (i as f64 * 0.29).cos()))
        .collect()
}

fn verify_equation(factor: &SparseLu, a: &Csr<C64>, trans: Trans) -> Vec<C64> {
    let equation = match trans {
        Trans::N => a.clone(),
        Trans::T => a.transpose(),
        Trans::H => a.transpose().conj(),
    };
    let expected = truth(a.nrows);
    let rhs = equation.matvec_c(&expected);
    let solved = factor.solve(&rhs, trans).unwrap();
    let residual: Vec<_> = equation
        .matvec_c(&solved)
        .iter()
        .zip(&rhs)
        .map(|(v, b)| v - b)
        .collect();
    let error: Vec<_> = solved.iter().zip(&expected).map(|(v, x)| v - x).collect();
    let residual = norm2(&residual) / norm2(&rhs);
    let error = norm2(&error) / norm2(&expected);
    assert!(
        residual <= RESIDUAL_LIMIT,
        "{trans:?} residual={residual:e}"
    );
    assert!(
        error <= SOLUTION_LIMIT,
        "{trans:?} solution error={error:e}"
    );
    solved
}

#[test]
fn multifrontal_branching_nonsymmetric_equations_and_fixed_thread_replay() {
    let a = branching_matrix();
    for threads in [1, 4] {
        let first = SparseLu::factorize_with_threads(&a, "ND", threads).unwrap();
        let replay = SparseLu::factorize_with_threads(&a, "ND", threads).unwrap();
        assert_eq!(first.numeric_backend, "parallel_multifrontal_lu");
        assert_eq!(first.threads, threads);
        assert!(first.symbolic_s.is_finite() && first.symbolic_s >= 0.);
        assert!(first.numeric_s.is_finite() && first.numeric_s >= 0.);
        assert_eq!(first.factor_nnz(), replay.factor_nnz());
        let storage = first.storage(a.nnz());
        assert_eq!(storage.factor_nnz_measured, Some(first.factor_nnz()));
        assert!(first.peak_bytes_estimated.unwrap() >= storage.factor_bytes_measured.unwrap());
        for trans in [Trans::N, Trans::T, Trans::H] {
            let solved = verify_equation(&first, &a, trans);
            let repeated = verify_equation(&replay, &a, trans);
            assert!(solved.iter().zip(&repeated).all(|(x, y)| {
                x.re.to_bits() == y.re.to_bits() && x.im.to_bits() == y.im.to_bits()
            }));
        }
    }
}

#[test]
fn diagonal_threshold_failure_uses_pivoted_lu_and_keeps_n_t_h_equations() {
    let n = 256;
    let mut rows: Vec<_> = (2..n).collect();
    let mut columns = rows.clone();
    let mut values = vec![C64::new(3., 0.2); n - 2];
    rows.extend([0, 1]);
    columns.extend([1, 0]);
    values.extend([C64::new(1., -0.3), C64::new(2., 0.7)]);
    let a = Csr::from_triplets(n, n, &rows, &columns, &values);
    let factor = SparseLu::factorize_with_threads(&a, "AMD", 4).unwrap();
    assert_eq!(factor.numeric_backend, "pivoted_panel_lu");
    for trans in [Trans::N, Trans::T, Trans::H] {
        verify_equation(&factor, &a, trans);
    }
}

#[test]
fn singular_refusal_thread_admission_and_explicit_close() {
    let mut singular = Csr::<C64>::identity(256);
    singular.data[0] = C64::new(0., 0.);
    assert!(SparseLu::factorize_with_threads(&singular, "AMD", 4).is_err());
    let a = branching_matrix();
    assert!(SparseLu::factorize_with_threads(&a, "ND", 0).is_err());
    let mut factor = SparseLu::factorize_with_threads(&a, "ND", 4).unwrap();
    assert!(!factor.closed());
    assert!(factor.solve(&[C64::new(1., 0.)], Trans::N).is_err());
    factor.close();
    assert!(factor.closed());
    for trans in [Trans::N, Trans::T, Trans::H] {
        assert!(factor.solve(&truth(a.nrows), trans).is_err());
    }
    factor.close();
}
