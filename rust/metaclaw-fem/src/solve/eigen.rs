//! Shift-invert Krylov-Schur and dense generalized eigensolvers.
use super::{LinearOperator, LinearSolver};
use crate::{C64, FemError, Result, Scalar};
use nalgebra::linalg::givens::GivensRotation;
use nalgebra::linalg::{Cholesky, Hessenberg, Schur, SymmetricEigen};
use nalgebra::{DMatrix, DVector, Vector2};
use std::cmp::Ordering;

const ZERO: C64 = C64::new(0.0, 0.0);
const ONE: C64 = C64::new(1.0, 0.0);

/// Controls the shift-invert Krylov-Schur iteration.
#[derive(Clone, Debug, PartialEq)]
pub struct EigenOptions {
    /// Number of finite eigenpairs requested.
    pub nev: usize,
    /// Arnoldi subspace size. The default size is capped at the pencil dimension.
    pub ncv: usize,
    /// Relative convergence tolerance in the shift-invert problem.
    pub tol: f64,
    /// Maximum number of restarts after the initial Arnoldi expansion.
    pub max_restarts: usize,
    /// Seed for the initial and breakdown replacement vectors.
    pub seed: u64,
}

impl EigenOptions {
    /// Use the default subspace size, tolerance, restart budget and seed for `nev`.
    pub fn new(nev: usize) -> Self {
        Self {
            nev,
            ncv: default_ncv(nev),
            tol: 1e-12,
            max_restarts: 300,
            seed: 0x5EED_E16E_0000_0001,
        }
    }
}

fn default_ncv(nev: usize) -> usize {
    nev.saturating_mul(2).saturating_add(10)
}

/// A finite eigenpair of the original pencil.
#[derive(Clone, Debug, PartialEq)]
pub struct EigenPair {
    /// Eigenvalue in the original pencil.
    pub value: C64,
    /// Unit eigenvector phased to have a positive real largest component.
    pub vector: Vec<C64>,
    /// Residual measured with the original operators.
    pub relative_residual: f64,
}

/// The wanted Ritz pairs and iteration statistics.
#[derive(Clone, Debug, PartialEq)]
pub struct EigenResult {
    /// Finite eigenpairs ordered by increasing distance to the shift.
    pub pairs: Vec<EigenPair>,
    /// Number of completed restarts.
    pub restarts: usize,
    /// Number of applications of the shift-invert operator.
    pub operator_applications: usize,
    /// Whether all requested eigenpairs met the convergence test.
    pub converged: bool,
}

/// Compute eigenpairs of `A x = lambda B x` nearest `sigma`.
///
/// `shifted_inverse` must factor `A - sigma B`. The optional start vector must
/// be nonzero. The best available finite Ritz pairs are returned on exhaustion
/// of the restart budget.
pub fn shift_invert_eigs(
    a: &dyn LinearOperator<C64>,
    b: &dyn LinearOperator<C64>,
    shifted_inverse: &dyn LinearSolver<C64>,
    sigma: C64,
    opts: &EigenOptions,
    v0: Option<&[C64]>,
) -> Result<EigenResult> {
    let n = a.nrows();
    if a.ncols() != n
        || b.nrows() != n
        || b.ncols() != n
        || shifted_inverse.n() != n
        || v0.is_some_and(|v| v.len() != n)
    {
        return Err(FemError::Invalid("eigenproblem dimension mismatch".into()));
    }
    let m = if opts.ncv == default_ncv(opts.nev) {
        opts.ncv.min(n)
    } else {
        opts.ncv
    };
    if opts.nev == 0 || m > n || m.saturating_sub(opts.nev) < 2 {
        return Err(FemError::Invalid(
            "require 0 < nev and nev + 2 <= ncv <= n".into(),
        ));
    }
    if !sigma.is_finite() || !opts.tol.is_finite() {
        return Err(FemError::Numerical(
            "nonfinite shift or eigenvalue tolerance".into(),
        ));
    }
    if opts.tol <= 0.0 {
        return Err(FemError::Invalid(
            "eigenvalue tolerance must be positive".into(),
        ));
    }
    if n.checked_mul(m)
        .is_none_or(|len| len > isize::MAX as usize / size_of::<C64>())
    {
        return Err(FemError::Refused(
            "Arnoldi basis size overflows allocation limits".into(),
        ));
    }

    let mut seed = opts.seed;
    let mut basis = DMatrix::zeros(n, m);
    let mut h = DMatrix::zeros(m, m);
    let mut next = DVector::zeros(n);
    let mut rhs = DVector::zeros(n);
    let mut coefficients = vec![ZERO; m];
    if let Some(v) = v0 {
        check_finite(v, "start vector")?;
        next.as_mut_slice().copy_from_slice(v);
        if next.iter().all(|&x| x == ZERO) {
            return Err(FemError::Invalid("start vector must be nonzero".into()));
        }
        normalize(next.as_mut_slice())?;
    } else {
        replenish(&mut next, &basis, &mut coefficients[..0], &mut seed)?;
    }

    let keep = opts.nev + (m - opts.nev) / 2;
    let mut start = 0;
    let mut operator_applications = 0;
    for restarts in 0..=opts.max_restarts {
        let mut h_norm = norm(h.as_slice());
        let mut beta = 0.0;
        for j in start..m {
            basis.set_column(j, &next);
            b.apply(next.as_slice(), rhs.as_mut_slice())?;
            check_finite(rhs.as_slice(), "B applied to Arnoldi vector")?;
            shifted_inverse.solve(rhs.as_slice(), next.as_mut_slice())?;
            operator_applications += 1;

            let mut column = h.column_mut(j);
            let projection = &mut column.as_mut_slice()[..=j];
            orthogonalize(
                &basis,
                next.as_mut_slice(),
                projection,
                &mut coefficients[..=j],
            );
            h_norm = h_norm.hypot(norm(projection));
            beta = norm(next.as_slice());
            if !beta.is_finite() || !h_norm.is_finite() {
                return Err(FemError::Numerical("nonfinite Arnoldi projection".into()));
            }

            if beta == 0.0 || beta < 1e-14 * h_norm || j + 1 == n {
                beta = 0.0;
                if j + 1 < m {
                    replenish(&mut next, &basis, &mut coefficients[..=j], &mut seed)?;
                }
            } else {
                next.unscale_mut(beta);
                if j + 1 < m {
                    h[(j + 1, j)] = C64::new(beta, 0.0);
                    h_norm = h_norm.hypot(beta);
                }
            }
        }

        let (mut q, mut s) = schur(h)?;
        reorder_schur(&mut q, &mut s)?;
        let converged = (0..opts.nev).all(|i| {
            let theta = s[(i, i)];
            theta != ZERO && beta * q[(m - 1, i)].norm() <= opts.tol * theta.norm()
        });
        if converged || restarts == opts.max_restarts {
            return Ok(EigenResult {
                pairs: extract_pairs(a, b, sigma, opts.nev, &basis, &q, &s)?,
                restarts,
                operator_applications,
                converged,
            });
        }

        // T V Q = V Q S + v_next beta e_last^T Q. Truncating to the
        // leading Schur vectors retains this relation with one residual row.
        let retained_basis = &basis * q.columns(0, keep);
        basis.columns_mut(0, keep).copy_from(&retained_basis);
        h = DMatrix::zeros(m, m);
        h.view_mut((0, 0), (keep, keep))
            .copy_from(&s.view((0, 0), (keep, keep)));
        for j in 0..keep {
            h[(keep, j)] = q[(m - 1, j)] * beta;
        }
        if beta == 0.0 {
            replenish(&mut next, &basis, &mut coefficients[..keep], &mut seed)?;
        }
        start = keep;
    }
    Err(FemError::Numerical(
        "Krylov-Schur iteration ended without Ritz pairs".into(),
    ))
}

/// Compute the unsorted eigenvalues of `B^{-1} A` for a row-major dense pencil.
pub fn dense_generalized_eigenvalues(n: usize, a: &[C64], b: &[C64]) -> Result<Vec<C64>> {
    let (a, b) = dense_pencil(n, a, b)?;
    let reduced = b
        .lu()
        .solve(&a)
        .ok_or_else(|| FemError::Numerical("singular dense B".into()))?;
    let (_, s) = schur(reduced)?;
    Ok(s.diagonal().as_slice().to_vec())
}

/// Compute the ascending real eigenvalues of a row-major Hermitian pencil
/// with positive-definite `B`, using a Cholesky reduction.
pub fn dense_hermitian_generalized(n: usize, a: &[C64], b: &[C64]) -> Result<Vec<f64>> {
    let (a, b) = dense_pencil(n, a, b)?;
    check_hermitian(&a, "A")?;
    check_hermitian(&b, "B")?;
    if n == 0 {
        return Ok(Vec::new());
    }
    let lower = Cholesky::new(b)
        .ok_or_else(|| FemError::Numerical("dense B is not positive definite".into()))?
        .unpack();
    let reduction_failed = || FemError::Numerical("dense Cholesky reduction failed".into());
    let left = lower
        .solve_lower_triangular(&a)
        .ok_or_else(reduction_failed)?;
    // Taking the adjoint reduces the right solve to another lower-triangular solve.
    let reduced = lower
        .solve_lower_triangular(&left.adjoint())
        .ok_or_else(reduction_failed)?
        .adjoint();
    check_finite(reduced.as_slice(), "Cholesky-reduced pencil")?;
    let eig =
        SymmetricEigen::try_new(reduced, f64::EPSILON, n.saturating_mul(100)).ok_or_else(|| {
            FemError::Numerical("dense Hermitian eigensolver failed to converge".into())
        })?;
    let mut values = eig.eigenvalues.as_slice().to_vec();
    if values.iter().any(|v| !v.is_finite()) {
        return Err(FemError::Numerical(
            "nonfinite dense Hermitian eigenvalue".into(),
        ));
    }
    values.sort_by(f64::total_cmp);
    Ok(values)
}

fn dense_pencil(n: usize, a: &[C64], b: &[C64]) -> Result<(DMatrix<C64>, DMatrix<C64>)> {
    if n.checked_mul(n) != Some(a.len()) || a.len() != b.len() {
        return Err(FemError::Invalid(
            "dense pencil matrices must each have n*n entries".into(),
        ));
    }
    check_finite(a, "dense A")?;
    check_finite(b, "dense B")?;
    Ok((
        DMatrix::from_row_slice(n, n, a),
        DMatrix::from_row_slice(n, n, b),
    ))
}

fn check_hermitian(matrix: &DMatrix<C64>, name: &str) -> Result<()> {
    for j in 0..matrix.ncols() {
        for i in 0..=j {
            let x = matrix[(i, j)];
            let y = matrix[(j, i)].conj();
            if (x - y).norm() > 8.0 * f64::EPSILON * component_scale(&[x, y]) {
                return Err(FemError::Invalid(format!("dense {name} must be Hermitian")));
            }
        }
    }
    Ok(())
}

fn check_finite(values: &[C64], name: &str) -> Result<()> {
    if values.iter().any(|&v| !v.is_finite()) {
        return Err(FemError::Numerical(format!("nonfinite {name}")));
    }
    Ok(())
}

fn component_scale(values: &[C64]) -> f64 {
    values
        .iter()
        .fold(0.0_f64, |scale, x| scale.max(x.re.abs()).max(x.im.abs()))
}

fn norm(values: &[C64]) -> f64 {
    let scale = component_scale(values);
    if !scale.is_finite() || values.iter().any(|&x| !x.is_finite()) {
        return f64::NAN;
    }
    if scale == 0.0 {
        return 0.0;
    }
    scale
        * values
            .iter()
            .map(|&x| (x / scale).norm_sqr())
            .sum::<f64>()
            .sqrt()
}

fn normalize(values: &mut [C64]) -> Result<()> {
    check_finite(values, "eigenvector")?;
    let scale = component_scale(values);
    if scale == 0.0 {
        return Err(FemError::Numerical("zero eigenvector norm".into()));
    }
    for x in values.iter_mut() {
        *x /= scale;
    }
    let length = values.iter().map(|x| x.norm_sqr()).sum::<f64>().sqrt();
    for x in values {
        *x /= length;
    }
    Ok(())
}

fn random_component(seed: &mut u64) -> f64 {
    *seed = seed.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = *seed;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^= z >> 31;
    (z >> 11) as f64 * (2.0 / (1_u64 << 53) as f64) - 1.0
}

fn replenish(
    vector: &mut DVector<C64>,
    basis: &DMatrix<C64>,
    scratch: &mut [C64],
    seed: &mut u64,
) -> Result<()> {
    let mut projection = vec![ZERO; scratch.len()];
    for _ in 0..8 {
        for x in vector.iter_mut() {
            *x = C64::new(random_component(seed), random_component(seed));
        }
        let initial_norm = norm(vector.as_slice());
        projection.fill(ZERO);
        orthogonalize(basis, vector.as_mut_slice(), &mut projection, scratch);
        if norm(vector.as_slice()) > 1e-14 * initial_norm {
            return normalize(vector.as_mut_slice());
        }
    }
    Err(FemError::Numerical(
        "could not replenish the Arnoldi basis".into(),
    ))
}

fn orthogonalize(
    basis: &DMatrix<C64>,
    vector: &mut [C64],
    projection: &mut [C64],
    scratch: &mut [C64],
) {
    for _ in 0..2 {
        for (j, coefficient) in scratch.iter_mut().enumerate() {
            *coefficient = basis
                .column(j)
                .iter()
                .zip(vector.iter())
                .map(|(v, x)| v.conj() * x)
                .sum();
        }
        for (j, (projected, &coefficient)) in projection.iter_mut().zip(scratch.iter()).enumerate()
        {
            *projected += coefficient;
            for (x, v) in vector.iter_mut().zip(basis.column(j).iter()) {
                *x -= v * coefficient;
            }
        }
    }
}

fn schur(h: DMatrix<C64>) -> Result<(DMatrix<C64>, DMatrix<C64>)> {
    check_finite(h.as_slice(), "Schur input")?;
    let limit = h.nrows().saturating_mul(100).max(1);
    // The double-shift iteration can stall on tightly clustered complex Ritz
    // values. Restart the decomposition with single shifts on the same matrix.
    let (q, s) = Schur::try_new(h.clone(), f64::EPSILON, limit)
        .map(Schur::unpack)
        .or_else(|| single_shift_schur(h, limit))
        .ok_or_else(|| {
            FemError::Numerical("complex Schur decomposition failed to converge".into())
        })?;
    check_finite(q.as_slice(), "Schur vectors")?;
    check_finite(s.as_slice(), "Schur form")?;
    Ok((q, s))
}

fn single_shift_schur(mut h: DMatrix<C64>, limit: usize) -> Option<(DMatrix<C64>, DMatrix<C64>)> {
    let scale = component_scale(h.as_slice());
    h.unscale_mut(scale);
    let (mut q, mut s) = Hessenberg::new(h).unpack();
    let mut end = s.nrows() - 1;
    let mut steps = 0;
    let mut since_deflation = 0_usize;
    while end > 0 {
        let start = (1..=end)
            .rev()
            .find(|&i| negligible_subdiagonal(&s, i))
            .unwrap_or(0);
        if start > 0 {
            s[(start, start - 1)] = ZERO;
        }
        if start == end {
            end -= 1;
            since_deflation = 0;
            continue;
        }
        if steps == limit {
            return None;
        }
        steps += 1;
        since_deflation += 1;
        let d = s[(end, end)];
        let c = s[(end, end - 1)];
        let shift = if since_deflation.is_multiple_of(10) {
            // An exceptional shift disrupts a stalled or cycling QR sweep.
            d + C64::new(0.75, 0.5) * c.norm()
        } else {
            let delta = (s[(end - 1, end - 1)] - d) * 0.5;
            let bc = s[(end - 1, end)] * c;
            let root = (delta * delta + bc).sqrt();
            let plus = delta + root;
            let minus = delta - root;
            d + if plus.norm() < minus.norm() {
                plus
            } else {
                minus
            }
        };

        let n = s.nrows();
        let mut x = s[(start, start)] - shift;
        let mut y = s[(start + 1, start)];
        for k in start..end {
            let scale = component_scale(&[x, y]);
            if y != ZERO {
                let (rotation, _) = GivensRotation::cancel_y(&Vector2::new(x / scale, y / scale))?;
                let first = if k == start { start } else { k - 1 };
                rotation.rotate(&mut s.fixed_rows_mut::<2>(k).columns_mut(first, n - first));
                let inverse = rotation.inverse();
                inverse.rotate_rows(&mut s.fixed_columns_mut::<2>(k));
                inverse.rotate_rows(&mut q.fixed_columns_mut::<2>(k));
                if k > start {
                    s[(k + 1, k - 1)] = ZERO;
                }
            }
            if k + 1 < end {
                x = s[(k + 1, k)];
                y = s[(k + 2, k)];
            }
        }
    }
    s.scale_mut(scale);
    Some((q, s))
}

fn negligible_subdiagonal(s: &DMatrix<C64>, i: usize) -> bool {
    let c = s[(i, i - 1)].norm();
    let a = s[(i - 1, i - 1)];
    let d = s[(i, i)];
    if c <= f64::MIN_POSITIVE {
        return true;
    }
    if c > f64::EPSILON * (a.norm() + d.norm()) {
        return false;
    }
    // Ahues–Tisseur deflation test also accounts for a large superdiagonal
    // and protects the eigenvalues of a nearly defective 2x2 block.
    let b = s[(i - 1, i)].norm();
    let ab = b.max(c);
    let ba = b.min(c);
    let gap = (a - d).norm();
    let aa = d.norm().max(gap);
    let bb = d.norm().min(gap);
    let scale = aa + ab;
    ba * (ab / scale) <= (f64::EPSILON * bb * (aa / scale)).max(f64::MIN_POSITIVE)
}

fn schur_priority(x: C64, y: C64) -> Ordering {
    x.norm()
        .total_cmp(&y.norm())
        .then_with(|| x.re.total_cmp(&y.re))
        .then_with(|| x.im.total_cmp(&y.im))
}

fn reorder_schur(q: &mut DMatrix<C64>, s: &mut DMatrix<C64>) -> Result<()> {
    for i in 1..s.nrows() {
        let mut j = i;
        while j > 0 && schur_priority(s[(j, j)], s[(j - 1, j - 1)]).is_gt() {
            swap_schur(q, s, j - 1);
            j -= 1;
        }
    }
    check_finite(s.as_slice(), "reordered Schur form")?;
    check_finite(q.as_slice(), "reordered Schur vectors")
}

fn swap_schur(q: &mut DMatrix<C64>, s: &mut DMatrix<C64>, i: usize) {
    let j = i + 1;
    let a = s[(i, i)];
    let d = s[(j, j)];
    let x = s[(i, j)];
    let scale = component_scale(&[x, a, d]);
    // The first column of the unitary Givens rotation is an eigenvector
    // of the 2x2 block for d, so G^H S G is triangular in reversed order.
    let (u, v) = if scale == 0.0 {
        (ZERO, ONE)
    } else {
        let u = x / scale;
        let v = d / scale - a / scale;
        let length = u.norm().hypot(v.norm());
        if length == 0.0 {
            (ZERO, ONE)
        } else {
            (u / length, v / length)
        }
    };
    for r in 0..=j {
        let (x, y) = (s[(r, i)], s[(r, j)]);
        s[(r, i)] = x * u + y * v;
        s[(r, j)] = -x * v.conj() + y * u.conj();
    }
    for c in i..s.ncols() {
        let (x, y) = (s[(i, c)], s[(j, c)]);
        s[(i, c)] = u.conj() * x + v.conj() * y;
        s[(j, c)] = -v * x + u * y;
    }
    s[(i, i)] = d;
    s[(j, i)] = ZERO;
    s[(j, j)] = a;
    for r in 0..q.nrows() {
        let (x, y) = (q[(r, i)], q[(r, j)]);
        q[(r, i)] = x * u + y * v;
        q[(r, j)] = -x * v.conj() + y * u.conj();
    }
}

fn triangular_eigenvector(s: &DMatrix<C64>, i: usize, scale: f64) -> DVector<C64> {
    let mut z = DVector::zeros(i + 1);
    z[i] = ONE;
    let theta = s[(i, i)] / scale;
    for j in (0..i).rev() {
        let rhs: C64 = (j + 1..=i).map(|k| (s[(j, k)] / scale) * z[k]).sum();
        let diagonal = theta - s[(j, j)] / scale;
        // Regularize an exactly repeated or underflow-sized pivot for a
        // defective block. A zero RHS permits a free component to stay zero.
        let pivot = if diagonal.norm() < f64::MIN_POSITIVE {
            C64::new(f64::EPSILON, 0.0)
        } else {
            diagonal
        };
        let pivot_scale = component_scale(&[pivot]);
        let scaled_pivot = pivot / pivot_scale;
        let rhs = (rhs * scaled_pivot.conj()) / scaled_pivot.norm_sqr();
        let rescale = rhs.norm().max(pivot_scale);
        z[j] = rhs / rescale;
        for k in j + 1..=i {
            z[k] *= pivot_scale / rescale;
        }
    }
    z
}

fn extract_pairs(
    a: &dyn LinearOperator<C64>,
    b: &dyn LinearOperator<C64>,
    sigma: C64,
    nev: usize,
    basis: &DMatrix<C64>,
    q: &DMatrix<C64>,
    s: &DMatrix<C64>,
) -> Result<Vec<EigenPair>> {
    let scale = component_scale(s.as_slice());
    let mut pairs = Vec::with_capacity(nev);
    let mut ax = vec![ZERO; a.nrows()];
    let mut bx = vec![ZERO; b.nrows()];
    for i in 0..nev {
        let theta = s[(i, i)];
        if theta == ZERO {
            break;
        }
        let theta_scale = component_scale(&[theta]);
        let scaled_theta = theta / theta_scale;
        let offset = (scaled_theta.conj() / scaled_theta.norm_sqr()) / theta_scale;
        let value = sigma + offset;
        if !value.is_finite() {
            return Err(FemError::Numerical("nonfinite mapped eigenvalue".into()));
        }

        let z = triangular_eigenvector(s, i, scale);
        let mut vector = (basis * (q.columns(0, i + 1) * z)).as_slice().to_vec();
        normalize(&mut vector)?;
        let mut largest = 0;
        for j in 1..vector.len() {
            if vector[j].norm_sqr() > vector[largest].norm_sqr() {
                largest = j;
            }
        }
        let modulus = vector[largest].norm();
        let phase = vector[largest].conj() / modulus;
        for x in &mut vector {
            *x *= phase;
        }
        vector[largest] = C64::new(modulus, 0.0);

        a.apply(&vector, &mut ax)?;
        b.apply(&vector, &mut bx)?;
        let denominator = norm(&bx) * if value == ZERO { 1.0 } else { value.norm() };
        for (r, x) in ax.iter_mut().zip(&bx) {
            *r -= value * x;
        }
        let relative_residual = norm(&ax) / denominator;
        if !denominator.is_finite() || !relative_residual.is_finite() {
            return Err(FemError::Numerical(
                "nonfinite relative eigenpair residual".into(),
            ));
        }
        pairs.push(EigenPair {
            value,
            vector,
            relative_residual,
        });
    }
    pairs.sort_by(|x, y| {
        (x.value - sigma)
            .norm()
            .total_cmp(&(y.value - sigma).norm())
            .then_with(|| x.value.re.total_cmp(&y.value.re))
            .then_with(|| x.value.im.total_cmp(&y.value.im))
    });
    Ok(pairs)
}
/// Build a mass-orthogonal block Krylov basis and test the leading requested
/// Ritz vectors. Independent starting directions allow exact multiplicities.
#[cfg(feature = "harp-lu")]
#[allow(clippy::too_many_arguments)]
pub(crate) fn symmetric_block_ritz(
    n: usize,
    nev: usize,
    ncv: usize,
    cycles: usize,
    mut apply: impl FnMut(&[f64], &mut [f64]) -> Result<()>,
    mass: impl Fn(&[f64], &mut [f64]) -> Result<()>,
    priority: impl Fn(f64, f64) -> Option<f64>,
    mut certify: impl FnMut(f64, &[f64]) -> Result<Option<EigenPair>>,
) -> Result<Option<Vec<EigenPair>>> {
    if n.checked_mul(ncv)
        .is_none_or(|len| len > isize::MAX as usize / size_of::<f64>())
    {
        return Err(FemError::Refused(
            "cavity Krylov basis exceeds allocation limits".into(),
        ));
    }
    let mut basis = DMatrix::zeros(n, ncv);
    let mut mass_basis = DMatrix::zeros(n, ncv);
    let mut projected = DMatrix::zeros(ncv, ncv);
    let mut x = DVector::zeros(n);
    let mut mx = DVector::zeros(n);
    let mut image = DVector::zeros(n);
    let mut seed = EigenOptions::new(nev).seed;
    let mut columns = 0;

    // A filtered starting block avoids putting a gradient component of order
    // one into the trial space. Krylov expansions stay in the physical range.
    for _ in 0..nev {
        for value in x.iter_mut() {
            *value = random_component(&mut seed);
        }
        apply(x.as_slice(), image.as_mut_slice())?;
        if append_mass_orthogonal(
            &mut basis,
            &mut mass_basis,
            columns,
            &mut image,
            &mut mx,
            &mass,
        )? {
            columns += 1;
        }
    }

    for _ in 0..cycles {
        for j in 0..ncv {
            if j == columns {
                break;
            }
            apply(basis.column(j).as_slice(), image.as_mut_slice())?;
            for i in 0..=j {
                let value = mass_basis.column(i).dot(&image);
                projected[(i, j)] = value;
                projected[(j, i)] = value;
            }
            if columns < ncv
                && append_mass_orthogonal(
                    &mut basis,
                    &mut mass_basis,
                    columns,
                    &mut image,
                    &mut mx,
                    &mass,
                )?
            {
                columns += 1;
            }
        }
        if columns < nev {
            return Ok(None);
        }
        let eig = SymmetricEigen::try_new(
            projected.view((0, 0), (columns, columns)).into_owned(),
            f64::EPSILON,
            columns.saturating_mul(100),
        )
        .ok_or_else(|| FemError::Numerical("filtered cavity Ritz decomposition failed".into()))?;
        let scale = eig.eigenvalues.amax();
        let mut order: Vec<_> = eig
            .eigenvalues
            .iter()
            .enumerate()
            .map(|(i, &theta)| (i, priority(theta, scale)))
            .collect();
        order.sort_by(|&(i, a), &(j, b)| match (a, b) {
            (Some(a), Some(b)) => a.total_cmp(&b),
            (Some(_), None) => Ordering::Less,
            (None, Some(_)) => Ordering::Greater,
            (None, None) => eig.eigenvalues[j]
                .abs()
                .total_cmp(&eig.eigenvalues[i].abs()),
        });

        let vectors = basis.columns(0, columns);
        if order[nev - 1].1.is_some() {
            let mut pairs = Vec::with_capacity(nev);
            for &(i, _) in &order[..nev] {
                let ritz = vectors * eig.eigenvectors.column(i);
                if let Some(pair) = certify(eig.eigenvalues[i], ritz.as_slice())? {
                    pairs.push(pair);
                }
            }
            if pairs.len() == nev {
                return Ok(Some(pairs));
            }
        }

        // Restart with the wanted Ritz block and a small guard block. Applying
        // the operator to each retained direction admits its own residual.
        if columns < ncv {
            // The Krylov space exhausted its numerical rank.
            break;
        }
        let keep = (nev + nev.min(8)).min(ncv - 1);
        let coeff = DMatrix::from_fn(columns, keep, |row, col| {
            eig.eigenvectors[(row, order[col].0)]
        });
        let retained = vectors * &coeff;
        let retained_mass = mass_basis.columns(0, columns) * coeff;
        basis.columns_mut(0, keep).copy_from(&retained);
        mass_basis.columns_mut(0, keep).copy_from(&retained_mass);
        columns = keep;
    }
    Ok(None)
}

#[cfg(feature = "harp-lu")]
fn append_mass_orthogonal(
    basis: &mut DMatrix<f64>,
    mass_basis: &mut DMatrix<f64>,
    columns: usize,
    x: &mut DVector<f64>,
    mx: &mut DVector<f64>,
    mass: &impl Fn(&[f64], &mut [f64]) -> Result<()>,
) -> Result<bool> {
    let initial_norm = x.norm();
    if !initial_norm.is_finite() {
        return Err(FemError::Numerical(
            "nonfinite filtered cavity Krylov vector".into(),
        ));
    }
    for _ in 0..2 {
        for j in 0..columns {
            let coefficient = mass_basis.column(j).dot(x);
            x.axpy(-coefficient, &basis.column(j), 1.0);
        }
    }
    if x.norm() <= (64.0 * f64::EPSILON) * initial_norm {
        return Ok(false);
    }
    mass(x.as_slice(), mx.as_mut_slice())?;
    let norm_squared = x.dot(mx);
    if !norm_squared.is_finite() || norm_squared <= 0.0 {
        return Err(FemError::Numerical(
            "cavity mass is not positive on its Krylov subspace".into(),
        ));
    }
    let norm = norm_squared.sqrt();
    x.unscale_mut(norm);
    mx.unscale_mut(norm);
    basis.set_column(columns, x);
    mass_basis.set_column(columns, mx);
    Ok(true)
}
