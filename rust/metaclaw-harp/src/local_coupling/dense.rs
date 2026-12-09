//! Shared bounded FP64 dense algebra for the closed-PEC descriptor, response,
//! reduction and hybrid-coupling ports (`local_descriptor.py`, `local_step.py`,
//! `response.py`, `reduction.py`, `interface.py`, `reduction_embedding.py`).
//!
//! Matrices are row-major. Products use sequential left-to-right reductions;
//! BLAS/LAPACK accumulation order differs, so preparation agrees with NumPy to
//! roundoff, not bitwise. LU uses LAPACK `dgetrf` pivot selection (first index
//! of the largest magnitude), and the condition estimate ports `dgecon`/`dlacn2`
//! with unscaled triangular solves (the `dlatrs` path taken without overflow).
use nalgebra::{
    Complex, DMatrix,
    linalg::{SVD, SymmetricEigen},
};

/// Refusal kinds mirroring the Python exceptions of the ported modules.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LocalError {
    /// Python `ValueError`/`TypeError`: invalid input or failed admission.
    Value(&'static str),
    /// Python `MemoryError`: a declared bounded-resource admission failed.
    Memory(&'static str),
    /// Python `FloatingPointError`/`ArithmeticError`/`LinAlgError`.
    Arithmetic(&'static str),
}
impl core::fmt::Display for LocalError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::Value(m) => write!(f, "value: {m}"),
            Self::Memory(m) => write!(f, "memory: {m}"),
            Self::Arithmetic(m) => write!(f, "arithmetic: {m}"),
        }
    }
}
impl std::error::Error for LocalError {}
pub type LocalResult<T> = core::result::Result<T, LocalError>;

pub(crate) const MAX_DECOMPOSITION_ITERATIONS: usize = 100_000;

/// Row-major real matrix with owned storage.
#[derive(Clone, Debug, PartialEq)]
pub struct Dense {
    rows: usize,
    cols: usize,
    data: Vec<f64>,
}
impl Dense {
    pub fn new(rows: usize, cols: usize, data: Vec<f64>) -> LocalResult<Self> {
        if rows.checked_mul(cols) != Some(data.len()) {
            return Err(LocalError::Value(
                "matrix data length disagrees with its shape",
            ));
        }
        Ok(Self { rows, cols, data })
    }
    pub fn zeros(rows: usize, cols: usize) -> Self {
        Self {
            rows,
            cols,
            data: vec![0.; rows * cols],
        }
    }
    pub fn identity(n: usize) -> Self {
        let mut out = Self::zeros(n, n);
        for i in 0..n {
            out.data[i * n + i] = 1.;
        }
        out
    }
    /// NumPy `np.eye(rows, cols)`.
    pub fn eye(rows: usize, cols: usize) -> Self {
        let mut out = Self::zeros(rows, cols);
        for i in 0..rows.min(cols) {
            out.data[i * cols + i] = 1.;
        }
        out
    }
    pub fn diagonal_matrix(values: &[f64]) -> Self {
        let n = values.len();
        let mut out = Self::zeros(n, n);
        for (i, v) in values.iter().enumerate() {
            out.data[i * n + i] = *v;
        }
        out
    }
    pub fn rows(&self) -> usize {
        self.rows
    }
    pub fn cols(&self) -> usize {
        self.cols
    }
    pub fn shape(&self) -> (usize, usize) {
        (self.rows, self.cols)
    }
    pub fn data(&self) -> &[f64] {
        &self.data
    }
    pub fn into_data(self) -> Vec<f64> {
        self.data
    }
    pub fn get(&self, i: usize, j: usize) -> f64 {
        self.data[i * self.cols + j]
    }
    pub fn set(&mut self, i: usize, j: usize, value: f64) {
        self.data[i * self.cols + j] = value;
    }
    pub fn row(&self, i: usize) -> &[f64] {
        &self.data[i * self.cols..(i + 1) * self.cols]
    }
    pub fn column(&self, j: usize) -> Vec<f64> {
        (0..self.rows).map(|i| self.get(i, j)).collect()
    }
    pub fn is_finite(&self) -> bool {
        self.data.iter().all(|x| x.is_finite())
    }
    pub fn transpose(&self) -> Self {
        let mut out = Self::zeros(self.cols, self.rows);
        for i in 0..self.rows {
            for j in 0..self.cols {
                out.data[j * self.rows + i] = self.data[i * self.cols + j];
            }
        }
        out
    }
    pub fn matmul(&self, other: &Self) -> Self {
        assert_eq!(self.cols, other.rows, "matmul inner dimension");
        let mut out = Self::zeros(self.rows, other.cols);
        for i in 0..self.rows {
            for j in 0..other.cols {
                let mut value = 0.;
                for k in 0..self.cols {
                    value += self.data[i * self.cols + k] * other.data[k * other.cols + j];
                }
                out.data[i * other.cols + j] = value;
            }
        }
        out
    }
    pub fn matvec(&self, x: &[f64]) -> Vec<f64> {
        assert_eq!(self.cols, x.len(), "matvec dimension");
        (0..self.rows)
            .map(|i| {
                let mut value = 0.;
                for (a, b) in self.row(i).iter().zip(x) {
                    value += a * b;
                }
                value
            })
            .collect()
    }
    /// `self.T @ x`.
    pub fn tmatvec(&self, x: &[f64]) -> Vec<f64> {
        assert_eq!(self.rows, x.len(), "transpose matvec dimension");
        let mut out = vec![0.; self.cols];
        for (j, value) in out.iter_mut().enumerate() {
            for (i, xi) in x.iter().enumerate() {
                *value += self.data[i * self.cols + j] * xi;
            }
        }
        out
    }
    pub fn map(&self, f: impl Fn(f64) -> f64) -> Self {
        Self {
            rows: self.rows,
            cols: self.cols,
            data: self.data.iter().map(|x| f(*x)).collect(),
        }
    }
    pub fn zip_map(&self, other: &Self, f: impl Fn(f64, f64) -> f64) -> Self {
        assert_eq!(self.shape(), other.shape(), "elementwise shape");
        Self {
            rows: self.rows,
            cols: self.cols,
            data: self
                .data
                .iter()
                .zip(&other.data)
                .map(|(a, b)| f(*a, *b))
                .collect(),
        }
    }
    pub fn add(&self, other: &Self) -> Self {
        self.zip_map(other, |a, b| a + b)
    }
    pub fn sub(&self, other: &Self) -> Self {
        self.zip_map(other, |a, b| a - b)
    }
    pub fn scale(&self, s: f64) -> Self {
        self.map(|x| s * x)
    }
    /// Columns `0..count`.
    pub fn leading_columns(&self, count: usize) -> Self {
        let mut out = Self::zeros(self.rows, count);
        for i in 0..self.rows {
            out.data[i * count..(i + 1) * count]
                .copy_from_slice(&self.data[i * self.cols..i * self.cols + count]);
        }
        out
    }
    pub fn frobenius(&self) -> f64 {
        norm2(&self.data)
    }
    /// Induced 1-norm: maximum absolute column sum.
    pub fn norm1(&self) -> f64 {
        let mut best = 0f64;
        for j in 0..self.cols {
            let mut sum = 0.;
            for i in 0..self.rows {
                sum += self.data[i * self.cols + j].abs();
            }
            best = best.max(sum);
        }
        best
    }
    pub(crate) fn to_nalgebra(&self) -> DMatrix<f64> {
        DMatrix::from_row_slice(self.rows, self.cols, &self.data)
    }
    /// Spectral norm (largest singular value).
    pub fn norm2(&self) -> LocalResult<f64> {
        Ok(singular_values(self)?.first().copied().unwrap_or(0.))
    }
}

pub fn norm2(values: &[f64]) -> f64 {
    values.iter().map(|x| x * x).sum::<f64>().sqrt()
}

/// Ascending eigenvalues of a symmetric matrix (`scipy.linalg.eigvalsh`).
pub fn symmetric_eigenvalues(a: &Dense) -> LocalResult<Vec<f64>> {
    if a.rows != a.cols || !a.is_finite() {
        return Err(LocalError::Value("finite square symmetric matrix required"));
    }
    if a.rows == 0 {
        return Ok(Vec::new());
    }
    let eigen =
        SymmetricEigen::try_new(a.to_nalgebra(), f64::EPSILON, MAX_DECOMPOSITION_ITERATIONS)
            .ok_or(LocalError::Arithmetic(
                "symmetric eigensolver did not converge",
            ))?;
    let mut values: Vec<f64> = eigen.eigenvalues.iter().copied().collect();
    values.sort_by(f64::total_cmp);
    Ok(values)
}

/// Descending singular values (`scipy.linalg.svdvals`).
pub fn singular_values(a: &Dense) -> LocalResult<Vec<f64>> {
    if !a.is_finite() {
        return Err(LocalError::Value("finite matrix required"));
    }
    if a.rows == 0 || a.cols == 0 {
        return Ok(Vec::new());
    }
    let svd = SVD::try_new(
        a.to_nalgebra(),
        false,
        false,
        f64::EPSILON,
        MAX_DECOMPOSITION_ITERATIONS,
    )
    .ok_or(LocalError::Arithmetic("SVD did not converge"))?;
    let mut values: Vec<f64> = svd.singular_values.iter().copied().collect();
    values.sort_by(|a, b| b.total_cmp(a));
    Ok(values)
}

/// Thin SVD left vectors and descending singular values. Column signs are a
/// library convention: callers must use only sign/phase-invariant subspaces.
pub fn thin_svd(a: &Dense) -> LocalResult<(Dense, Vec<f64>)> {
    if !a.is_finite() || a.rows == 0 || a.cols == 0 {
        return Err(LocalError::Value("finite nonempty matrix required"));
    }
    let svd = SVD::try_new(
        a.to_nalgebra(),
        true,
        false,
        f64::EPSILON,
        MAX_DECOMPOSITION_ITERATIONS,
    )
    .ok_or(LocalError::Arithmetic("SVD did not converge"))?;
    let u = svd
        .u
        .ok_or(LocalError::Arithmetic("SVD left vectors missing"))?;
    let mut order: Vec<usize> = (0..svd.singular_values.len()).collect();
    order.sort_by(|&a, &b| svd.singular_values[b].total_cmp(&svd.singular_values[a]));
    let mut out = Dense::zeros(a.rows, order.len());
    for (k, &j) in order.iter().enumerate() {
        for i in 0..a.rows {
            out.data[i * order.len() + k] = u[(i, j)];
        }
    }
    Ok((out, order.iter().map(|&j| svd.singular_values[j]).collect()))
}

/// NumPy `matrix_rank`: count of singular values above `smax*max(m,n)*eps`.
pub fn matrix_rank(a: &Dense) -> LocalResult<usize> {
    let s = singular_values(a)?;
    let tol = s.first().copied().unwrap_or(0.) * a.rows.max(a.cols) as f64 * f64::EPSILON;
    Ok(s.iter().filter(|&&v| v > tol).count())
}

/// Lower Cholesky factor (row-major, upper triangle zero).
pub fn cholesky_lower(a: &Dense) -> LocalResult<Dense> {
    if a.rows != a.cols {
        return Err(LocalError::Value("square matrix required"));
    }
    let n = a.rows;
    let lower = super::cholesky(&a.data, n)
        .map_err(|_| LocalError::Arithmetic("matrix is not positive definite"))?;
    Dense::new(n, n, lower)
}

/// Solve `L L^T x = b` for one or more right-hand columns (row-major b).
pub fn cholesky_solve(lower: &Dense, b: &Dense) -> Dense {
    let n = lower.rows;
    let cols = b.cols;
    let mut x = b.data.clone();
    for c in 0..cols {
        for i in 0..n {
            let mut v = x[i * cols + c];
            for j in 0..i {
                v -= lower.data[i * n + j] * x[j * cols + c];
            }
            x[i * cols + c] = v / lower.data[i * n + i];
        }
        for i in (0..n).rev() {
            let mut v = x[i * cols + c];
            for j in i + 1..n {
                v -= lower.data[j * n + i] * x[j * cols + c];
            }
            x[i * cols + c] = v / lower.data[i * n + i];
        }
    }
    Dense {
        rows: n,
        cols,
        data: x,
    }
}

/// Solve the upper-triangular system `U x = b` (row-major b).
pub fn solve_upper(u: &Dense, b: &Dense) -> LocalResult<Dense> {
    let n = u.rows;
    if u.cols != n || b.rows != n {
        return Err(LocalError::Value("triangular solve dimensions disagree"));
    }
    let cols = b.cols;
    let mut x = b.data.clone();
    for c in 0..cols {
        for i in (0..n).rev() {
            let mut v = x[i * cols + c];
            for j in i + 1..n {
                v -= u.data[i * n + j] * x[j * cols + c];
            }
            if u.data[i * n + i] == 0. {
                return Err(LocalError::Arithmetic("singular triangular matrix"));
            }
            x[i * cols + c] = v / u.data[i * n + i];
        }
    }
    Ok(Dense {
        rows: n,
        cols,
        data: x,
    })
}

/// Partial-pivot LU (`dgetrf` pivoting; packed unit-lower L and upper U).
#[derive(Clone, Debug)]
pub struct Lu {
    n: usize,
    lu: Vec<f64>,
    /// Row exchanged with row k at step k (LAPACK `ipiv`, zero-based).
    piv: Vec<usize>,
}
impl Lu {
    pub fn factor(a: &Dense) -> LocalResult<Self> {
        if a.rows != a.cols {
            return Err(LocalError::Value("square matrix required"));
        }
        let n = a.rows;
        let mut lu = a.data.clone();
        let mut piv = vec![0; n];
        for k in 0..n {
            let mut p = k;
            let mut best = lu[k * n + k].abs();
            for i in k + 1..n {
                let v = lu[i * n + k].abs();
                if v > best {
                    best = v;
                    p = i;
                }
            }
            piv[k] = p;
            if p != k {
                for j in 0..n {
                    lu.swap(k * n + j, p * n + j);
                }
            }
            let pivot = lu[k * n + k];
            if pivot == 0. {
                return Err(LocalError::Arithmetic("exactly singular LU pivot"));
            }
            for i in k + 1..n {
                let f = lu[i * n + k] / pivot;
                lu[i * n + k] = f;
                if f != 0. {
                    for j in k + 1..n {
                        lu[i * n + j] -= f * lu[k * n + j];
                    }
                }
            }
        }
        Ok(Self { n, lu, piv })
    }
    pub fn dimension(&self) -> usize {
        self.n
    }
    pub fn packed(&self) -> &[f64] {
        &self.lu
    }
    pub fn pivots(&self) -> &[usize] {
        &self.piv
    }
    /// Solve `A X = B`.
    pub fn solve(&self, b: &Dense) -> Dense {
        let n = self.n;
        let cols = b.cols;
        let mut x = b.data.clone();
        for k in 0..n {
            let p = self.piv[k];
            if p != k {
                for c in 0..cols {
                    x.swap(k * cols + c, p * cols + c);
                }
            }
        }
        for c in 0..cols {
            for i in 0..n {
                let mut v = x[i * cols + c];
                for j in 0..i {
                    v -= self.lu[i * n + j] * x[j * cols + c];
                }
                x[i * cols + c] = v;
            }
            for i in (0..n).rev() {
                let mut v = x[i * cols + c];
                for j in i + 1..n {
                    v -= self.lu[i * n + j] * x[j * cols + c];
                }
                x[i * cols + c] = v / self.lu[i * n + i];
            }
        }
        Dense {
            rows: n,
            cols,
            data: x,
        }
    }
    pub fn solve_vector(&self, b: &[f64]) -> Vec<f64> {
        self.solve(&Dense {
            rows: b.len(),
            cols: 1,
            data: b.to_vec(),
        })
        .data
    }
    fn lower_solve(&self, x: &mut [f64], transpose: bool) {
        let n = self.n;
        if transpose {
            for i in (0..n).rev() {
                let mut v = x[i];
                for j in i + 1..n {
                    v -= self.lu[j * n + i] * x[j];
                }
                x[i] = v;
            }
        } else {
            for i in 0..n {
                let mut v = x[i];
                for j in 0..i {
                    v -= self.lu[i * n + j] * x[j];
                }
                x[i] = v;
            }
        }
    }
    fn upper_solve(&self, x: &mut [f64], transpose: bool) {
        let n = self.n;
        if transpose {
            for i in 0..n {
                let mut v = x[i];
                for j in 0..i {
                    v -= self.lu[j * n + i] * x[j];
                }
                x[i] = v / self.lu[i * n + i];
            }
        } else {
            for i in (0..n).rev() {
                let mut v = x[i];
                for j in i + 1..n {
                    v -= self.lu[i * n + j] * x[j];
                }
                x[i] = v / self.lu[i * n + i];
            }
        }
    }
    /// LAPACK `dgecon(norm='1')`: reciprocal 1-norm condition estimate.
    pub fn reciprocal_condition(&self, anorm: f64) -> f64 {
        let n = self.n;
        if n == 0 {
            return 1.;
        }
        if anorm == 0. || !anorm.is_finite() {
            return 0.;
        }
        let mut estimator = Lacn2::new(n);
        let mut x = vec![0.; n];
        loop {
            let kase = estimator.next(&mut x);
            match kase {
                0 => break,
                1 => {
                    self.lower_solve(&mut x, false);
                    self.upper_solve(&mut x, false);
                }
                _ => {
                    self.upper_solve(&mut x, true);
                    self.lower_solve(&mut x, true);
                }
            }
            if x.iter().any(|v| !v.is_finite()) {
                return 0.;
            }
        }
        let ainvnm = estimator.est;
        if ainvnm == 0. {
            0.
        } else {
            (1. / ainvnm) / anorm
        }
    }
}

/// LAPACK `dlacn2` reverse-communication 1-norm estimator (ITMAX=5).
pub(crate) struct Lacn2 {
    n: usize,
    jump: u8,
    j: usize,
    iter: usize,
    isgn: Vec<i8>,
    v: Vec<f64>,
    pub(crate) est: f64,
}
fn first_max_abs(x: &[f64]) -> usize {
    let mut best = 0;
    for (i, v) in x.iter().enumerate() {
        if v.abs() > x[best].abs() {
            best = i;
        }
    }
    best
}
fn asum(x: &[f64]) -> f64 {
    x.iter().map(|v| v.abs()).sum()
}
impl Lacn2 {
    pub(crate) fn new(n: usize) -> Self {
        Self {
            n,
            jump: 0,
            j: 0,
            iter: 0,
            isgn: vec![0; n],
            v: vec![0.; n],
            est: 0.,
        }
    }
    /// Returns kase: 0 done, 1 apply A, 2 apply A^T, overwriting `x`.
    pub(crate) fn next(&mut self, x: &mut [f64]) -> u8 {
        let n = self.n;
        let sign = |v: f64| if v >= 0. { 1. } else { -1. };
        match self.jump {
            0 => {
                x.fill(1. / n as f64);
                self.jump = 1;
                1
            }
            1 => {
                if n == 1 {
                    self.v[0] = x[0];
                    self.est = x[0].abs();
                    return 0;
                }
                self.est = asum(x);
                for i in 0..n {
                    x[i] = sign(x[i]);
                    self.isgn[i] = x[i] as i8;
                }
                self.jump = 2;
                2
            }
            2 => {
                self.j = first_max_abs(x);
                self.iter = 2;
                self.unit(x)
            }
            3 => {
                self.v.copy_from_slice(x);
                let old = self.est;
                self.est = asum(&self.v);
                let repeated = (0..n).all(|i| sign(x[i]) as i8 == self.isgn[i]);
                if repeated || self.est <= old {
                    return self.alternating(x);
                }
                for i in 0..n {
                    x[i] = sign(x[i]);
                    self.isgn[i] = x[i] as i8;
                }
                self.jump = 4;
                2
            }
            4 => {
                let last = self.j;
                self.j = first_max_abs(x);
                if x[last] != x[self.j].abs() && self.iter < 5 {
                    self.iter += 1;
                    return self.unit(x);
                }
                self.alternating(x)
            }
            _ => {
                let temp = 2. * (asum(x) / (3 * n) as f64);
                if temp > self.est {
                    self.v.copy_from_slice(x);
                    self.est = temp;
                }
                0
            }
        }
    }
    fn unit(&mut self, x: &mut [f64]) -> u8 {
        x.fill(0.);
        x[self.j] = 1.;
        self.jump = 3;
        1
    }
    fn alternating(&mut self, x: &mut [f64]) -> u8 {
        let mut alt = 1.;
        for (i, v) in x.iter_mut().enumerate() {
            *v = alt * (1. + i as f64 / (self.n - 1) as f64);
            alt = -alt;
        }
        self.jump = 5;
        1
    }
}

pub type C64 = Complex<f64>;

/// Row-major complex matrix, used for frequency responses and ROM algebra.
#[derive(Clone, Debug, PartialEq)]
pub struct CDense {
    pub rows: usize,
    pub cols: usize,
    pub data: Vec<C64>,
}
impl CDense {
    pub fn zeros(rows: usize, cols: usize) -> Self {
        Self {
            rows,
            cols,
            data: vec![C64::new(0., 0.); rows * cols],
        }
    }
    pub fn from_real(a: &Dense) -> Self {
        Self {
            rows: a.rows,
            cols: a.cols,
            data: a.data.iter().map(|&x| C64::new(x, 0.)).collect(),
        }
    }
    pub fn get(&self, i: usize, j: usize) -> C64 {
        self.data[i * self.cols + j]
    }
    pub fn matmul(&self, other: &Self) -> Self {
        assert_eq!(self.cols, other.rows, "complex matmul inner dimension");
        let mut out = Self::zeros(self.rows, other.cols);
        for i in 0..self.rows {
            for j in 0..other.cols {
                let mut value = C64::new(0., 0.);
                for k in 0..self.cols {
                    value += self.data[i * self.cols + k] * other.data[k * other.cols + j];
                }
                out.data[i * other.cols + j] = value;
            }
        }
        out
    }
    pub fn transpose(&self) -> Self {
        let mut out = Self::zeros(self.cols, self.rows);
        for i in 0..self.rows {
            for j in 0..self.cols {
                out.data[j * self.rows + i] = self.data[i * self.cols + j];
            }
        }
        out
    }
    pub fn adjoint(&self) -> Self {
        let mut out = self.transpose();
        for v in &mut out.data {
            *v = v.conj();
        }
        out
    }
    pub fn is_finite(&self) -> bool {
        self.data
            .iter()
            .all(|z| z.re.is_finite() && z.im.is_finite())
    }
    pub fn frobenius(&self) -> f64 {
        self.data.iter().map(|z| z.norm_sqr()).sum::<f64>().sqrt()
    }
    pub(crate) fn to_nalgebra(&self) -> DMatrix<C64> {
        DMatrix::from_row_slice(self.rows, self.cols, &self.data)
    }
    /// Descending singular values.
    pub fn singular_values(&self) -> LocalResult<Vec<f64>> {
        if !self.is_finite() {
            return Err(LocalError::Value("finite complex matrix required"));
        }
        if self.rows == 0 || self.cols == 0 {
            return Ok(Vec::new());
        }
        let svd = SVD::try_new(
            self.to_nalgebra(),
            false,
            false,
            f64::EPSILON,
            MAX_DECOMPOSITION_ITERATIONS,
        )
        .ok_or(LocalError::Arithmetic("complex SVD did not converge"))?;
        let mut values: Vec<f64> = svd.singular_values.iter().copied().collect();
        values.sort_by(|a, b| b.total_cmp(a));
        Ok(values)
    }
    /// Thin left singular vectors (descending order); phases are conventions.
    pub fn thin_left_singular(&self) -> LocalResult<(Self, Vec<f64>)> {
        if !self.is_finite() || self.rows == 0 || self.cols == 0 {
            return Err(LocalError::Value("finite nonempty complex matrix required"));
        }
        let svd = SVD::try_new(
            self.to_nalgebra(),
            true,
            false,
            f64::EPSILON,
            MAX_DECOMPOSITION_ITERATIONS,
        )
        .ok_or(LocalError::Arithmetic("complex SVD did not converge"))?;
        let u = svd
            .u
            .ok_or(LocalError::Arithmetic("complex SVD vectors missing"))?;
        let mut order: Vec<usize> = (0..svd.singular_values.len()).collect();
        order.sort_by(|&a, &b| svd.singular_values[b].total_cmp(&svd.singular_values[a]));
        let mut out = Self::zeros(self.rows, order.len());
        for (k, &j) in order.iter().enumerate() {
            for i in 0..self.rows {
                out.data[i * order.len() + k] = u[(i, j)];
            }
        }
        Ok((out, order.iter().map(|&j| svd.singular_values[j]).collect()))
    }
    /// Partial-pivot complex solve `A X = B` (LAPACK `zgesv` pivoting, |re|+|im|).
    pub fn solve(&self, b: &Self) -> LocalResult<Self> {
        let n = self.rows;
        if self.cols != n || b.rows != n {
            return Err(LocalError::Value("complex solve dimensions disagree"));
        }
        let cols = b.cols;
        let mut a = self.data.clone();
        let mut x = b.data.clone();
        let cabs1 = |z: C64| z.re.abs() + z.im.abs();
        for k in 0..n {
            let mut p = k;
            for i in k + 1..n {
                if cabs1(a[i * n + k]) > cabs1(a[p * n + k]) {
                    p = i;
                }
            }
            if a[p * n + k] == C64::new(0., 0.) {
                return Err(LocalError::Arithmetic("singular complex matrix"));
            }
            if p != k {
                for j in 0..n {
                    a.swap(k * n + j, p * n + j);
                }
                for j in 0..cols {
                    x.swap(k * cols + j, p * cols + j);
                }
            }
            let pivot = a[k * n + k];
            for i in k + 1..n {
                let f = a[i * n + k] / pivot;
                a[i * n + k] = f;
                for j in k + 1..n {
                    let t = a[k * n + j];
                    a[i * n + j] -= f * t;
                }
                for j in 0..cols {
                    let t = x[k * cols + j];
                    x[i * cols + j] -= f * t;
                }
            }
        }
        for c in 0..cols {
            for i in (0..n).rev() {
                let mut v = x[i * cols + c];
                for j in i + 1..n {
                    v -= a[i * n + j] * x[j * cols + c];
                }
                x[i * cols + c] = v / a[i * n + i];
            }
        }
        let out = Self {
            rows: n,
            cols,
            data: x,
        };
        if !out.is_finite() {
            return Err(LocalError::Arithmetic("nonfinite complex solution"));
        }
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn lu_condition_matches_exact_small_inverse_norm() {
        let a = Dense::new(2, 2, vec![4., 1., 2., 3.]).unwrap();
        let lu = Lu::factor(&a).unwrap();
        // inv = [[3,-1],[-2,4]]/10 -> 1-norm 0.5; ||A||_1 = 6.
        let rcond = lu.reciprocal_condition(a.norm1());
        assert!((1. / rcond - 3.).abs() < 1e-12);
        let x = lu.solve_vector(&[1., 2.]);
        assert!((4. * x[0] + x[1] - 1.).abs() < 1e-15);
    }
}
