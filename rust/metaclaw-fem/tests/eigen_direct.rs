use metaclaw_fem::solve::dense::{DenseLu, DenseOperator};
use metaclaw_fem::solve::eigen::{
    EigenOptions, EigenResult, dense_generalized_eigenvalues, dense_hermitian_generalized,
    shift_invert_eigs,
};
use metaclaw_fem::{C64, FemError};
use std::f64::consts::PI;

#[cfg(feature = "harp-lu")]
use metaclaw_fem::Result;
#[cfg(feature = "harp-lu")]
use metaclaw_fem::solve::direct::{HarpLuFactory, solve_verified};
#[cfg(feature = "harp-lu")]
use metaclaw_fem::solve::{LinearOperator, LinearSolver, SolverFactory};
#[cfg(feature = "harp-lu")]
use metaclaw_fem::sparse::Csr;
#[cfg(feature = "harp-lu")]
use std::sync::atomic::{AtomicUsize, Ordering};
#[cfg(feature = "harp-lu")]
use std::time::Instant;

const ZERO: C64 = C64::new(0.0, 0.0);
const ONE: C64 = C64::new(1.0, 0.0);

struct SplitMix64(u64);

impl SplitMix64 {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut mixed = self.0;
        mixed = (mixed ^ (mixed >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        mixed = (mixed ^ (mixed >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        mixed ^ (mixed >> 31)
    }

    fn signed(&mut self) -> f64 {
        (self.next() >> 11) as f64 * (2.0 / (1_u64 << 53) as f64) - 1.0
    }

    fn complex(&mut self) -> C64 {
        C64::new(self.signed(), self.signed())
    }
}

fn diagonal(n: usize, mut entry: impl FnMut(usize) -> C64) -> DenseOperator {
    let mut data = vec![ZERO; n * n];
    for i in 0..n {
        data[i * (n + 1)] = entry(i);
    }
    DenseOperator { n, data }
}

fn dense_shifted_factor(a: &DenseOperator, b: &DenseOperator, sigma: C64) -> DenseLu {
    let shifted: Vec<_> = a
        .data
        .iter()
        .zip(&b.data)
        .map(|(a, b)| a - sigma * b)
        .collect();
    DenseLu::new(a.n, &shifted).unwrap()
}

fn nearest(mut values: Vec<C64>, sigma: C64, count: usize) -> Vec<C64> {
    values.sort_by(|a, b| {
        (a - sigma)
            .norm()
            .total_cmp(&(b - sigma).norm())
            .then(a.re.total_cmp(&b.re))
            .then(a.im.total_cmp(&b.im))
    });
    values.truncate(count);
    values
}

fn norm(vector: &[C64]) -> f64 {
    vector.iter().map(C64::norm_sqr).sum::<f64>().sqrt()
}

fn check_pairs(result: &EigenResult, expected: &[C64], atol: f64, rtol: f64) {
    assert!(
        result.converged,
        "failed to converge in {} restarts",
        result.restarts
    );
    assert_eq!(result.pairs.len(), expected.len());
    for (pair, expected) in result.pairs.iter().zip(expected) {
        assert!(
            (pair.value - expected).norm() <= atol + rtol * expected.norm(),
            "eigenvalue {}, expected {expected}",
            pair.value
        );
        assert!(pair.relative_residual.is_finite());
        assert!((norm(&pair.vector) - 1.0).abs() <= 1e-13);
        let peak = pair.vector.iter().map(|z| z.norm()).fold(0.0, f64::max);
        assert!(
            pair.vector
                .iter()
                .any(|z| { (z.norm() - peak).abs() <= 1e-14 && z.re > 0.0 && z.im.abs() <= 1e-14 })
        );
    }
}

#[test]
fn dense_generalized_known_2x2() {
    let lambda1 = C64::new(1.0, 1.0);
    let lambda2 = C64::new(3.0, -2.0);
    let b = [C64::new(2.0, 0.0), ONE, ONE, C64::new(3.0, 0.0)];
    let a = [
        b[0] * lambda1,
        b[0] + b[1] * lambda2,
        b[2] * lambda1,
        b[2] + b[3] * lambda2,
    ];
    let mut values = dense_generalized_eigenvalues(2, &a, &b).unwrap();
    values.sort_by(|a, b| a.re.total_cmp(&b.re));
    assert!((values[0] - lambda1).norm() <= 1e-13);
    assert!((values[1] - lambda2).norm() <= 1e-13);
}

#[test]
fn dense_hermitian_generalized_diagonal() {
    let a = diagonal(4, |i| C64::new([12.0, -2.0, 8.0, 5.0][i], 0.0));
    let b = diagonal(4, |i| C64::new([3.0, 4.0, 4.0, 5.0][i], 0.0));
    let values = dense_hermitian_generalized(4, &a.data, &b.data).unwrap();
    assert_eq!(values.len(), 4);
    for (value, expected) in values.into_iter().zip([-0.5, 1.0, 2.0, 4.0]) {
        assert!((value - expected).abs() <= 1e-13);
    }
}

#[test]
fn krylov_schur_diagonal_pencil() {
    let n = 300;
    let a = diagonal(n, |i| C64::new((i + 1) as f64, 0.0));
    let b = diagonal(n, |_| ONE);
    let sigma = C64::new(50.3, 0.0);
    let opts = EigenOptions::new(6);
    let lu = dense_shifted_factor(&a, &b, sigma);
    let result = shift_invert_eigs(&a, &b, &lu, sigma, &opts, None).unwrap();
    let expected = [50.0, 51.0, 49.0, 52.0, 48.0, 53.0].map(|x| C64::new(x, 0.0));
    check_pairs(&result, &expected, 1e-12, 0.0);
    for pair in result.pairs {
        assert!(
            pair.relative_residual <= 1e-10,
            "relative residual {}",
            pair.relative_residual
        );
    }
}

#[test]
fn krylov_schur_nonhermitian_vs_dense() {
    let n = 400;
    let mut rng = SplitMix64(913);
    let mut a = diagonal(n, |i| {
        C64::new(0.5 + 0.008 * (i as f64 - 200.0), 0.2) + 0.03 * rng.complex()
    });
    let mut b = diagonal(n, |_| ONE);
    for i in 0..n {
        // Keep small diagonal blocks so the full dense Schur reference
        // deflates quickly in the debug profile. The upper couplings still
        // exercise back-substitution for the non-Hermitian eigenvectors.
        let block_start = i / 5 * 5;
        for j in block_start..(i + 6).min(n) {
            if i != j && rng.signed() > 0.0 {
                a.data[i * n + j] = 0.02 * rng.complex();
                b.data[i * n + j] = 0.006 * rng.complex();
            }
        }
    }
    let sigma = C64::new(0.5, 0.2);
    let opts = EigenOptions::new(8);
    let reference = dense_generalized_eigenvalues(n, &a.data, &b.data).unwrap();
    let expected = nearest(reference, sigma, opts.nev);
    let lu = dense_shifted_factor(&a, &b, sigma);
    let result = shift_invert_eigs(&a, &b, &lu, sigma, &opts, None).unwrap();
    check_pairs(&result, &expected, 0.0, 1e-10);
    for pair in result.pairs {
        assert!(
            pair.relative_residual <= 1e-10,
            "relative residual {}",
            pair.relative_residual
        );
    }
}

#[test]
fn krylov_schur_cavity_like_pencil() {
    let n = 100;
    let rank = n - 20;
    let mut rng = SplitMix64(217);
    let mut a = diagonal(n, |_| ZERO);
    for i in 0..rank {
        // The first rank columns of D form an invertible upper triangular block.
        let row = [
            (i, 0.5 + i as f64 / 45.0 + 0.02 * rng.signed()),
            (i + 1, 0.12 * rng.signed()),
            (rank + i % 20, 0.15 * rng.signed()),
        ];
        for (j, dj) in row {
            for (k, dk) in row {
                a.data[j * n + k] += C64::new(dj * dk, 0.0);
            }
        }
    }
    let b = diagonal(n, |_| C64::new(1.0 + 0.2 * rng.signed(), 0.0));
    let sigma = C64::new(2.0, 0.0);
    let opts = EigenOptions::new(6);
    let reference = dense_hermitian_generalized(n, &a.data, &b.data).unwrap();
    assert_eq!(reference.iter().filter(|x| x.abs() <= 1e-12).count(), 20);
    let expected = nearest(
        reference.into_iter().map(|x| C64::new(x, 0.0)).collect(),
        sigma,
        opts.nev,
    );
    assert!(expected.iter().all(|x| x.norm() > 1e-12));
    let lu = dense_shifted_factor(&a, &b, sigma);
    let result = shift_invert_eigs(&a, &b, &lu, sigma, &opts, None).unwrap();
    check_pairs(&result, &expected, 1e-11, 0.0);
}

#[test]
fn krylov_schur_clustered_pencil_with_large_null_space() {
    let nonzero = [20.0, 20.0, 20.000001, 29.0, 33.0, 38.0, 40.0, 50.0];
    let a = diagonal(24, |i| {
        C64::new(nonzero.get(i).copied().unwrap_or(0.0), 0.0)
    });
    let b = diagonal(24, |_| ONE);
    let sigma = C64::new(15.0, 0.0);
    let lu = dense_shifted_factor(&a, &b, sigma);
    // The sixteen null modes map to the same Ritz value, with three nearby
    // physical modes at the other end of the shift-invert spectrum.
    let opts = EigenOptions {
        seed: 38,
        ..EigenOptions::new(4)
    };
    let result = shift_invert_eigs(&a, &b, &lu, sigma, &opts, None).unwrap();
    let expected = nonzero[..opts.nev]
        .iter()
        .map(|&x| C64::new(x, 0.0))
        .collect::<Vec<_>>();
    check_pairs(&result, &expected, 1e-12, 0.0);
    for pair in result.pairs {
        assert!(pair.relative_residual <= 1e-10);
    }
}

#[test]
fn krylov_schur_singular_b() {
    let n = 80;
    let a = diagonal(n, |i| C64::new((i + 1) as f64, 0.0));
    let b = diagonal(n, |i| if (20..30).contains(&i) { ZERO } else { ONE });
    let sigma = C64::new(24.7, 0.0);
    let opts = EigenOptions::new(6);
    let expected = nearest(
        (0..n)
            .filter(|i| !(20..30).contains(i))
            .map(|i| C64::new((i + 1) as f64, 0.0))
            .collect(),
        sigma,
        opts.nev,
    );
    let lu = dense_shifted_factor(&a, &b, sigma);
    let result = shift_invert_eigs(&a, &b, &lu, sigma, &opts, None).unwrap();
    check_pairs(&result, &expected, 1e-12, 0.0);
}

fn laplacian_mode(index: usize, length: usize) -> f64 {
    2.0 - 2.0 * (index as f64 * PI / (length + 1) as f64).cos()
}

#[test]
fn laplacian_1d_closed_form() {
    let n = 500;
    let mut a = diagonal(n, |_| C64::new(2.0, 0.0));
    for i in 1..n {
        a.data[i * n + i - 1] = -ONE;
        a.data[(i - 1) * n + i] = -ONE;
    }
    let b = diagonal(n, |_| ONE);
    let sigma = C64::new(0.01, 0.0);
    let opts = EigenOptions::new(5);
    let expected = nearest(
        (1..=n)
            .map(|i| C64::new(laplacian_mode(i, n), 0.0))
            .collect(),
        sigma,
        opts.nev,
    );
    let lu = dense_shifted_factor(&a, &b, sigma);
    let result = shift_invert_eigs(&a, &b, &lu, sigma, &opts, None).unwrap();
    check_pairs(&result, &expected, 1e-12, 0.0);
}

#[test]
fn restart_budget_reports_not_converged() {
    let n = 80;
    let a = diagonal(n, |i| C64::new(i as f64 + 1.0, 0.0));
    let b = diagonal(n, |_| ONE);
    let sigma = C64::new(40.5, 0.0);
    let lu = dense_shifted_factor(&a, &b, sigma);
    let opts = EigenOptions {
        ncv: 6,
        max_restarts: 1,
        ..EigenOptions::new(4)
    };
    let result = shift_invert_eigs(&a, &b, &lu, sigma, &opts, None).unwrap();
    assert!(!result.converged);
    assert_eq!(result.restarts, opts.max_restarts);
    assert_eq!(result.pairs.len(), opts.nev);
    assert!(
        result
            .pairs
            .iter()
            .all(|pair| pair.relative_residual.is_finite())
    );
    assert!(
        result
            .pairs
            .iter()
            .any(|pair| pair.relative_residual > opts.tol)
    );
}

#[test]
fn refusals() {
    let a = diagonal(24, |i| C64::new(i as f64 + 1.0, 0.0));
    let b = diagonal(24, |_| ONE);
    let small = diagonal(3, |_| ONE);
    let sigma = ZERO;
    let lu = dense_shifted_factor(&a, &b, sigma);
    let wrong_lu = DenseLu::new(3, &small.data).unwrap();
    let opts = EigenOptions::new(2);
    assert!(matches!(
        shift_invert_eigs(&a, &small, &lu, sigma, &opts, None),
        Err(FemError::Invalid(_))
    ));
    assert!(matches!(
        shift_invert_eigs(&a, &b, &wrong_lu, sigma, &opts, None),
        Err(FemError::Invalid(_))
    ));
    for bad in [
        EigenOptions {
            nev: 0,
            ..opts.clone()
        },
        EigenOptions {
            ncv: 3,
            ..opts.clone()
        },
        EigenOptions {
            ncv: 25,
            ..opts.clone()
        },
    ] {
        assert!(matches!(
            shift_invert_eigs(&a, &b, &lu, sigma, &bad, None),
            Err(FemError::Invalid(_))
        ));
    }
    assert!(matches!(
        shift_invert_eigs(&a, &b, &lu, sigma, &opts, Some(&[ONE; 23])),
        Err(FemError::Invalid(_))
    ));
    assert!(matches!(
        shift_invert_eigs(&a, &b, &lu, C64::new(f64::NAN, 0.0), &opts, None),
        Err(FemError::Numerical(_))
    ));
}

#[cfg(feature = "harp-lu")]
fn csr_matvec(a: &Csr<C64>, x: &[C64], y: &mut [C64]) {
    for (i, yi) in y.iter_mut().enumerate() {
        let row = a.indptr[i]..a.indptr[i + 1];
        *yi = row.map(|p| a.data[p] * x[a.indices[p] as usize]).sum();
    }
}

#[cfg(feature = "harp-lu")]
struct SparseOperator(Csr<C64>);

#[cfg(feature = "harp-lu")]
impl LinearOperator<C64> for SparseOperator {
    fn nrows(&self) -> usize {
        self.0.nrows
    }

    fn ncols(&self) -> usize {
        self.0.ncols
    }

    fn apply(&self, x: &[C64], y: &mut [C64]) -> Result<()> {
        csr_matvec(&self.0, x, y);
        Ok(())
    }
}

#[cfg(feature = "harp-lu")]
fn csr_from_rows(rows: Vec<Vec<(usize, C64)>>) -> Csr<C64> {
    let n = rows.len();
    let nnz = rows.iter().map(Vec::len).sum();
    let mut indptr = Vec::with_capacity(n + 1);
    let mut indices = Vec::with_capacity(nnz);
    let mut data = Vec::with_capacity(nnz);
    indptr.push(0);
    for mut row in rows {
        row.sort_unstable_by_key(|entry| entry.0);
        for (column, value) in row {
            indices.push(column as u32);
            data.push(value);
        }
        indptr.push(indices.len());
    }
    Csr {
        nrows: n,
        ncols: n,
        indptr,
        indices,
        data,
    }
}

#[cfg(feature = "harp-lu")]
fn dominant_sparse(n: usize, rng: &mut SplitMix64) -> Csr<C64> {
    let mut rows = vec![Vec::new(); n];
    for i in 0..n {
        for j in i + 1..(i + 7).min(n) {
            if j == i + 1 || rng.signed() > 0.0 {
                rows[i].push((j, rng.complex()));
                rows[j].push((i, rng.complex()));
            }
        }
    }
    for (i, row) in rows.iter_mut().enumerate() {
        let radius = row.iter().map(|(_, value)| value.norm()).sum::<f64>();
        row.push((i, C64::new(radius + 2.0, rng.signed())));
    }
    csr_from_rows(rows)
}

#[cfg(feature = "harp-lu")]
fn grid_laplacian(side: usize, depth: usize, diag: C64) -> Csr<C64> {
    let plane = side * side;
    let n = plane * depth;
    let mut rows = Vec::with_capacity(n);
    for i in 0..n {
        let (x, y, z) = (i % side, (i / side) % side, i / plane);
        let mut row = Vec::with_capacity(7);
        if z > 0 {
            row.push((i - plane, -ONE));
        }
        if y > 0 {
            row.push((i - side, -ONE));
        }
        if x > 0 {
            row.push((i - 1, -ONE));
        }
        row.push((i, diag));
        if x + 1 < side {
            row.push((i + 1, -ONE));
        }
        if y + 1 < side {
            row.push((i + side, -ONE));
        }
        if z + 1 < depth {
            row.push((i + plane, -ONE));
        }
        rows.push(row);
    }
    csr_from_rows(rows)
}

#[cfg(feature = "harp-lu")]
#[test]
fn harp_lu_solves_complex_sparse() {
    let n = 3000;
    let mut rng = SplitMix64(3800);
    let a = dominant_sparse(n, &mut rng);
    let rhs: Vec<_> = (0..n).map(|_| rng.complex()).collect();
    let factor = HarpLuFactory::default().factor(&a).unwrap();
    assert_eq!(factor.name(), "rust_sparse_lu");
    assert_eq!(factor.n(), n);
    assert!(factor.factor_bytes() > 0);
    let mut x = vec![ZERO; n];
    factor.solve(&rhs, &mut x).unwrap();
    let mut residual = vec![ZERO; n];
    csr_matvec(&a, &x, &mut residual);
    for (r, b) in residual.iter_mut().zip(&rhs) {
        *r -= b;
    }
    let relative = norm(&residual) / norm(&rhs);
    assert!(relative <= 1e-12, "relative residual {relative}");
}

#[cfg(feature = "harp-lu")]
#[test]
fn harp_lu_matches_dense() {
    let n = 200;
    let mut rng = SplitMix64(6109);
    let a = dominant_sparse(n, &mut rng);
    let rhs: Vec<_> = (0..n).map(|_| rng.complex()).collect();
    let mut dense = vec![ZERO; n * n];
    for i in 0..n {
        for p in a.indptr[i]..a.indptr[i + 1] {
            dense[i * n + a.indices[p] as usize] = a.data[p];
        }
    }
    let mut reference = vec![ZERO; n];
    DenseLu::new(n, &dense)
        .unwrap()
        .solve(&rhs, &mut reference)
        .unwrap();
    let mut x = vec![ZERO; n];
    HarpLuFactory::default()
        .factor(&a)
        .unwrap()
        .solve(&rhs, &mut x)
        .unwrap();
    for (x, reference) in x.iter_mut().zip(&reference) {
        *x -= reference;
    }
    let relative = norm(&x) / norm(&reference);
    assert!(relative <= 1e-12, "relative solution error {relative}");
}

#[cfg(feature = "harp-lu")]
#[test]
fn harp_lu_refuses_singular() {
    let a = csr_from_rows(vec![vec![(0, ONE)], Vec::new(), vec![(2, ONE)]]);
    assert!(matches!(
        HarpLuFactory::default().factor(&a),
        Err(FemError::Numerical(_))
    ));
}

#[cfg(feature = "harp-lu")]
struct PerturbedSolve {
    factor: Box<dyn LinearSolver<C64>>,
    calls: AtomicUsize,
}

#[cfg(feature = "harp-lu")]
impl LinearSolver<C64> for PerturbedSolve {
    fn n(&self) -> usize {
        self.factor.n()
    }

    fn solve(&self, b: &[C64], x: &mut [C64]) -> Result<()> {
        self.calls.fetch_add(1, Ordering::Relaxed);
        self.factor.solve(b, x)?;
        for entry in x {
            *entry *= 1.0 + 1e-5;
        }
        Ok(())
    }

    fn factor_bytes(&self) -> usize {
        self.factor.factor_bytes()
    }

    fn name(&self) -> &str {
        self.factor.name()
    }
}

#[cfg(feature = "harp-lu")]
#[test]
fn solve_verified_refines_and_refuses() {
    let n = 32;
    let mut rng = SplitMix64(880);
    let a = dominant_sparse(n, &mut rng);
    let rhs: Vec<_> = (0..n).map(|_| rng.complex()).collect();
    let solver = PerturbedSolve {
        factor: HarpLuFactory::default().factor(&a).unwrap(),
        calls: AtomicUsize::new(0),
    };
    let (x, info) = solve_verified(&a, &rhs, &solver, 2, 1e-12).unwrap();
    assert_eq!(info.refinements, 2);
    assert!(info.relative_residual <= 1e-12);
    let mut residual = vec![ZERO; n];
    csr_matvec(&a, &x, &mut residual);
    for (r, b) in residual.iter_mut().zip(&rhs) {
        *r -= b;
    }
    assert!(norm(&residual) / norm(&rhs) <= 1e-12);
    assert!(matches!(
        solve_verified(&a, &rhs, &solver, 2, 1e-300),
        Err(FemError::Numerical(_))
    ));

    let before = solver.calls.load(Ordering::Relaxed);
    let (zero, info) = solve_verified(&a, &[ZERO; 32], &solver, 2, 1e-12).unwrap();
    assert_eq!(zero, vec![ZERO; n]);
    assert_eq!(info.refinements, 0);
    assert_eq!(info.relative_residual, 0.0);
    assert_eq!(solver.calls.load(Ordering::Relaxed), before);
}

#[cfg(feature = "harp-lu")]
#[test]
fn eigs_with_harp_lu_2d_laplacian() {
    let side = 60;
    let a = SparseOperator(grid_laplacian(side, 1, C64::new(4.0, 0.0)));
    let n = a.nrows();
    let b = SparseOperator(csr_from_rows((0..n).map(|i| vec![(i, ONE)]).collect()));
    let sigma = C64::new(0.05, 0.0);
    let shifted = grid_laplacian(side, 1, C64::new(4.0, 0.0) - sigma);
    let factor = HarpLuFactory::default().factor(&shifted).unwrap();
    let opts = EigenOptions {
        ncv: 80,
        ..EigenOptions::new(6)
    };
    let reference = (1..=side)
        .flat_map(|i| {
            (1..=side)
                .map(move |j| C64::new(laplacian_mode(i, side) + laplacian_mode(j, side), 0.0))
        })
        .collect();
    let expected = nearest(reference, sigma, opts.nev);
    let result = shift_invert_eigs(&a, &b, factor.as_ref(), sigma, &opts, None).unwrap();
    check_pairs(&result, &expected, 1e-11, 0.0);
}

#[cfg(feature = "harp-lu")]
#[test]
#[ignore]
fn bench_harp_lu_200k() {
    let a = grid_laplacian(60, 60, C64::new(5.5, 0.05));
    let factory = HarpLuFactory {
        threads: 4,
        ..HarpLuFactory::default()
    };
    let start = Instant::now();
    let factor = factory.factor(&a).unwrap();
    let factor_seconds = start.elapsed().as_secs_f64();
    let b = vec![ONE; a.nrows];
    let mut x = vec![ZERO; a.nrows];
    let start = Instant::now();
    factor.solve(&b, &mut x).unwrap();
    let solve_seconds = start.elapsed().as_secs_f64();
    println!(
        "n = {}, 4 threads: factor {factor_seconds:.3} s, solve {solve_seconds:.3} s",
        a.nrows
    );
}

#[test]
fn generic_krylov_schur_keeps_nearest_gradient_modes() {
    let values = [0.0, 0.0, 2.0, 2.0, 3.5, 7.0, 12.0, 18.0];
    let a = diagonal(values.len(), |i| C64::new(values[i], 0.0));
    let b = diagonal(values.len(), |_| ONE);
    let shift = C64::new(0.7, 0.0);
    let inverse = dense_shifted_factor(&a, &b, shift);
    let result = shift_invert_eigs(&a, &b, &inverse, shift, &EigenOptions::new(2), None).unwrap();
    check_pairs(&result, &[ZERO, ZERO], 1e-12, 0.0);
}
