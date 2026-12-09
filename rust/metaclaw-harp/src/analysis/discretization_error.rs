//! Rung 2: three-grid GCI and nested-grid port-voltage residual estimates.
//!
//! Port of `python/metaclaw_solvers/harp/discretization_error.py`. These are
//! discretization diagnostics, not continuum accuracy certificates. The
//! adjoint uses a bilinear transpose (not a Hermitian transpose), since the
//! complex voltage is a linear functional. Factors follow the
//! `solve(rhs, trans='N'|'T')` protocol through [`TransposeSolve`].
//!
//! Arithmetic follows the reference expression by expression: NumPy's
//! complex-by-real scalar division (Smith's algorithm), SciPy's `brentq`, the
//! Python two-argument `min`/`max` tie rules and the SciPy sparse product
//! orders that affect single-term values. Sums of several terms (sparse
//! products, dot products, norms, the 3x3 LAPACK solve) agree to roundoff.

use serde_json::{Value, json};

use super::pyfmt::{float_repr, format_g, max2, min2, numpy_max};
use super::{AnalysisError, C64, ErrorKind};
use crate::physical::PhysicalMesh;

const EPS: f64 = f64::EPSILON;

/// Default `safety` of [`grid_convergence`].
pub const DEFAULT_SAFETY: f64 = 1.25;
/// Default admitted observed-order interval of [`grid_convergence`].
pub const DEFAULT_P_BOUNDS: [f64; 2] = [0.5, 4.0];
/// Default admission limits of [`goal_oriented_estimate`].
pub const DEFAULT_RESIDUAL_LIMIT: f64 = 0.1;
pub const DEFAULT_CORRECTION_LIMIT: f64 = 0.5;

fn value_error(message: impl Into<String>) -> AnalysisError {
    AnalysisError::new(ErrorKind::Value, message)
}

/// NumPy complex128 / float64 scalar division (Smith's algorithm with a zero
/// imaginary divisor): `re * (1/r)` rather than `re / r`.
fn div_real(z: C64, r: f64) -> C64 {
    let (in2r, in2i) = (r, 0.0_f64);
    if in2r.abs() >= in2i.abs() {
        if in2r.abs() == 0. && in2i.abs() == 0. {
            return C64::new(z.re / in2r.abs(), z.im / in2r.abs());
        }
        let rat = in2i / in2r;
        let scl = 1.0 / (in2r + in2i * rat);
        C64::new((z.re + z.im * rat) * scl, (z.im - z.re * rat) * scl)
    } else {
        // Unreachable for a real divisor unless it is NaN.
        let rat = in2r / in2i;
        let scl = 1.0 / (in2i + in2r * rat);
        C64::new((z.re * rat + z.im) * scl, (z.im * rat - z.re) * scl)
    }
}

fn cabs(z: C64) -> f64 {
    z.re.hypot(z.im)
}

/// Three ordered samples (coarse, medium, fine) for [`grid_convergence`].
#[derive(Clone, Copy, Debug)]
pub enum GciValues<'a> {
    Real(&'a [f64]),
    Complex(&'a [C64]),
}

/// A real or complex sample value; the kind follows the input values.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Scalar {
    Real(f64),
    Complex(C64),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GciStatus {
    Asymptotic,
    Oscillatory,
    Divergent,
    OrderOutOfBounds,
}

impl GciStatus {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Asymptotic => "asymptotic",
            Self::Oscillatory => "oscillatory",
            Self::Divergent => "divergent",
            Self::OrderOutOfBounds => "order_out_of_bounds",
        }
    }
}

/// The reference result dictionary of `grid_convergence`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GridConvergence {
    pub observed_order: f64,
    pub extrapolated: Scalar,
    pub gci_fine: f64,
    pub asymptotic_ratio: f64,
    pub status: GciStatus,
}

fn signbit(x: f64) -> bool {
    x.is_sign_negative()
}

/// SciPy `optimize.brentq` (C `brentq` and its Python wrapper, including the
/// NaN guard) with `maxiter` iterations.
pub fn brentq(
    f: &mut dyn FnMut(f64) -> f64,
    xa: f64,
    xb: f64,
    xtol: f64,
    rtol: f64,
    maxiter: usize,
) -> Result<f64, AnalysisError> {
    if xtol <= 0. {
        return Err(value_error(format!(
            "xtol too small ({} <= 0)",
            format_g(xtol)
        )));
    }
    if rtol < 4. * EPS {
        return Err(value_error(format!(
            "rtol too small ({} < {})",
            format_g(rtol),
            format_g(4. * EPS)
        )));
    }
    let mut eval = |x: f64| -> Result<f64, AnalysisError> {
        let fx = f(x);
        if fx.is_nan() {
            return Err(value_error(format!(
                "The function value at x={} is NaN; solver cannot continue.",
                float_repr(x)
            )));
        }
        Ok(fx)
    };
    let (mut xpre, mut xcur) = (xa, xb);
    let (mut xblk, mut fblk, mut spre, mut scur) = (0., 0., 0., 0.);
    let mut fpre = eval(xpre)?;
    let mut fcur = eval(xcur)?;
    if fpre == 0. {
        return Ok(xpre);
    }
    if fcur == 0. {
        return Ok(xcur);
    }
    if signbit(fpre) == signbit(fcur) {
        return Err(value_error("f(a) and f(b) must have different signs"));
    }
    for _ in 0..maxiter {
        if fpre != 0. && fcur != 0. && signbit(fpre) != signbit(fcur) {
            xblk = xpre;
            fblk = fpre;
            scur = xcur - xpre;
            spre = scur;
        }
        if fblk.abs() < fcur.abs() {
            xpre = xcur;
            xcur = xblk;
            xblk = xpre;
            fpre = fcur;
            fcur = fblk;
            fblk = fpre;
        }
        let delta = (xtol + rtol * xcur.abs()) / 2.;
        let sbis = (xblk - xcur) / 2.;
        if fcur == 0. || sbis.abs() < delta {
            return Ok(xcur);
        }
        if spre.abs() > delta && fcur.abs() < fpre.abs() {
            let stry = if xpre == xblk {
                -fcur * (xcur - xpre) / (fcur - fpre)
            } else {
                let dpre = (fpre - fcur) / (xpre - xcur);
                let dblk = (fblk - fcur) / (xblk - xcur);
                -fcur * (fblk * dblk - fpre * dpre) / (dblk * dpre * (fblk - fpre))
            };
            let a = spre.abs();
            let b = 3. * sbis.abs() - delta;
            if 2. * stry.abs() < if a < b { a } else { b } {
                spre = scur;
                scur = stry;
            } else {
                spre = sbis;
                scur = sbis;
            }
        } else {
            spre = sbis;
            scur = sbis;
        }
        xpre = xcur;
        fpre = fcur;
        if scur.abs() > delta {
            xcur += scur;
        } else {
            xcur += if sbis > 0. { delta } else { -delta };
        }
        fcur = eval(xcur)?;
    }
    Err(AnalysisError::new(
        ErrorKind::Runtime,
        format!("Failed to converge after {maxiter} iterations."),
    ))
}

/// Absolute Roache GCI, with inputs ordered coarse, medium, fine.
///
/// Celik et al., J. Fluids Eng. 130, 078001 (2008), eqs. 3--7. A bracketed
/// Brent iteration solves the generalized observed-order equation. Complex
/// difference magnitudes determine p. Every rejected branch returns the finest
/// value as extrapolated and safety times the full pairwise spread as its
/// error bar. The asymptotic ratio is algebraically one when p is fitted to
/// the same three magnitudes; it is not independent proof of an asymptotic
/// regime.
pub fn grid_convergence(
    values: GciValues<'_>,
    spacings: &[f64],
    safety: f64,
    p_bounds: &[f64],
) -> Result<GridConvergence, AnalysisError> {
    let finite_values = match values {
        GciValues::Real(v) => v.len() == 3 && v.iter().all(|x| x.is_finite()),
        GciValues::Complex(v) => {
            v.len() == 3 && v.iter().all(|z| z.re.is_finite() && z.im.is_finite())
        }
    };
    if !finite_values
        || spacings.len() != 3
        || spacings.iter().any(|h| !h.is_finite())
        || spacings.iter().any(|&h| h <= 0.)
        || spacings.windows(2).any(|w| w[1] - w[0] >= 0.)
    {
        return Err(value_error(
            "three finite values and positive strictly decreasing spacings required",
        ));
    }
    if !safety.is_finite()
        || safety < 1.
        || p_bounds.len() != 2
        || p_bounds.iter().any(|b| !b.is_finite())
        || !(0. < p_bounds[0] && p_bounds[0] < p_bounds[1])
    {
        return Err(value_error(
            "safety >= 1 and finite positive increasing p_bounds required",
        ));
    }
    const PAIRS: [(usize, usize); 3] = [(0, 1), (1, 2), (0, 2)];
    // Per-kind differences, magnitudes and alignment test.
    let (spread, ac, af, last, aligned) = match values {
        GciValues::Real(v) => {
            let mut spread = (v[0] - v[1]).abs();
            for &(i, j) in &PAIRS[1..] {
                spread = max2(spread, (v[i] - v[j]).abs());
            }
            let (dc, df) = (v[0] - v[1], v[1] - v[2]);
            let (ac, af) = (dc.abs(), df.abs());
            // The conjugate of a real value is itself; its imaginary part is
            // zero. Both unit factors are finite, so `> 0` negates `<= 0`.
            let aligned = ac != 0. && af != 0. && (dc / ac) * (df / af) > 0.;
            (spread, ac, af, Scalar::Real(v[2]), aligned)
        }
        GciValues::Complex(v) => {
            let mut spread = cabs(v[0] - v[1]);
            for &(i, j) in &PAIRS[1..] {
                spread = max2(spread, cabs(v[i] - v[j]));
            }
            let (dc, df) = (v[0] - v[1], v[1] - v[2]);
            let (ac, af) = (cabs(dc), cabs(df));
            let aligned = if ac == 0. || af == 0. {
                false
            } else {
                let direction = div_real(dc, ac) * div_real(df, af).conj();
                let largest =
                    numpy_max(&v.iter().map(|z| cabs(*z)).collect::<Vec<_>>()).unwrap_or(f64::NAN);
                // Subtraction can amplify FP64 noise by value/difference.
                let tolerance = min2(1e-6, 128. * EPS * max2(largest / min2(ac, af), 1.));
                !(direction.re <= 0. || direction.im.abs() > tolerance)
            };
            (spread, ac, af, Scalar::Complex(v[2]), aligned)
        }
    };
    let mut result = GridConvergence {
        observed_order: f64::NAN,
        extrapolated: last,
        gci_fine: safety * spread,
        asymptotic_ratio: f64::NAN,
        status: GciStatus::Divergent,
    };
    if spread == 0. {
        result.status = GciStatus::OrderOutOfBounds;
        return Ok(result);
    }
    if ac == 0. || af == 0. {
        return Ok(result);
    }
    if !aligned {
        result.status = GciStatus::Oscillatory;
        return Ok(result);
    }
    let h = spacings;
    let (lc, lf) = (h[0].ln() - h[1].ln(), h[1].ln() - h[2].ln());
    let log_ratio = ac.ln() - af.ln();
    // log(expm1(x)) without overflow when a refinement ratio/order is large.
    let log_expm1 = |x: f64| x + (-(-x).exp_m1()).ln();
    let mut equation = |p: f64| {
        if p == 0. {
            (lc / lf).ln() - log_ratio
        } else {
            p * lf + log_expm1(p * lc) - log_expm1(p * lf) - log_ratio
        }
    };
    if equation(0.) >= 0. {
        return Ok(result);
    }
    let mut upper = max2(8., 2. * p_bounds[1]);
    while equation(upper) < 0. {
        upper *= 2.;
    }
    let p = brentq(&mut equation, 0., upper, 1e-12, 1e-12, 100)?;
    result.observed_order = p;
    if !(p_bounds[0] <= p && p <= p_bounds[1]) {
        result.status = GciStatus::OrderOutOfBounds;
        return Ok(result);
    }
    let denominator = (p * lf).exp_m1();
    let fine_bar = safety * af / denominator;
    let medium_bar = safety * ac / (p * lc).exp_m1();
    result.extrapolated = match values {
        GciValues::Real(v) => Scalar::Real(v[2] - (v[1] - v[2]) / denominator),
        GciValues::Complex(v) => Scalar::Complex(v[2] - div_real(v[1] - v[2], denominator)),
    };
    result.gci_fine = fine_bar;
    result.asymptotic_ratio = medium_bar / ((p * lf).exp() * fine_bar);
    result.status = GciStatus::Asymptotic;
    Ok(result)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ResonanceFlag {
    Interior,
    AtWindowEdge,
}

impl ResonanceFlag {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Interior => "interior",
            Self::AtWindowEdge => "at_window_edge",
        }
    }
}

/// `(frequency_hz, db, flag)` of `resonance_frequency`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Resonance {
    pub frequency_hz: f64,
    pub db: f64,
    pub flag: ResonanceFlag,
}

/// LAPACK `dgesv` order for a 3x3 system: partial pivoting (first maximal
/// pivot), reciprocal column scaling, then unit-lower and upper solves.
fn solve3(mut a: [[f64; 3]; 3], mut b: [f64; 3]) -> Option<[f64; 3]> {
    for k in 0..3 {
        let mut p = k;
        for i in k + 1..3 {
            if a[i][k].abs() > a[p][k].abs() {
                p = i;
            }
        }
        if a[p][k] == 0. {
            return None;
        }
        a.swap(k, p);
        b.swap(k, p);
        let r = 1. / a[k][k];
        for row in a.iter_mut().skip(k + 1) {
            row[k] *= r;
        }
        for i in k + 1..3 {
            for j in k + 1..3 {
                a[i][j] -= a[i][k] * a[k][j];
            }
        }
    }
    for k in 0..3 {
        for i in k + 1..3 {
            b[i] -= a[i][k] * b[k];
        }
    }
    for k in (0..3).rev() {
        if b[k] != 0. {
            b[k] /= a[k][k];
            for i in 0..k {
                b[i] -= b[k] * a[i][k];
            }
        }
    }
    Some(b)
}

/// Local |S11| minimum, refined by a three-point parabola in dB.
///
/// The fit uses only samples inside the inclusive window. A boundary sample
/// (including a window with fewer than three samples) returns
/// `at_window_edge`. An exact zero returns its sampled frequency and -inf dB.
/// A nonconvex or out-of-bracket fit falls back to the sampled minimum with
/// the edge flag.
pub fn resonance_frequency(
    frequencies_hz: &[f64],
    s11_complex: &[C64],
    near_hz: f64,
    half_window_hz: f64,
) -> Result<Resonance, AnalysisError> {
    let f = frequencies_hz;
    if f.is_empty()
        || s11_complex.len() != f.len()
        || f.iter().any(|x| !x.is_finite())
        || s11_complex
            .iter()
            .any(|z| !z.re.is_finite() || !z.im.is_finite())
        || f.windows(2).any(|w| w[1] - w[0] <= 0.)
        || !near_hz.is_finite()
        || !half_window_hz.is_finite()
        || half_window_hz <= 0.
    {
        return Err(value_error(
            "finite increasing frequencies, matching S11 and a positive finite window required",
        ));
    }
    let selected: Vec<usize> = (0..f.len())
        .filter(|&i| (f[i] - near_hz).abs() <= half_window_hz)
        .collect();
    if selected.is_empty() {
        return Err(value_error("no frequency samples in the requested window"));
    }
    let fs: Vec<f64> = selected.iter().map(|&i| f[i]).collect();
    let magnitude: Vec<f64> = selected.iter().map(|&i| cabs(s11_complex[i])).collect();
    let mut i = 0;
    for (k, &m) in magnitude.iter().enumerate() {
        if m < magnitude[i] {
            i = k;
        }
    }
    let db = if magnitude[i] != 0. {
        20. * magnitude[i].log10()
    } else {
        f64::NEG_INFINITY
    };
    let edge = Resonance {
        frequency_hz: fs[i],
        db,
        flag: ResonanceFlag::AtWindowEdge,
    };
    if i == 0 || i == fs.len() - 1 {
        return Ok(edge);
    }
    if magnitude[i] == 0. {
        return Ok(Resonance {
            flag: ResonanceFlag::Interior,
            ..edge
        });
    }
    let scale = max2(fs[i] - fs[i - 1], fs[i + 1] - fs[i]);
    let x = [
        (fs[i - 1] - fs[i]) / scale,
        // (f[i] - f[i]) / scale of a finite sample and positive scale.
        0. / scale,
        (fs[i + 1] - fs[i]) / scale,
    ];
    let rows = x.map(|t| [t * t, t, 1.]);
    let rhs = [
        20. * magnitude[i - 1].log10(),
        20. * magnitude[i].log10(),
        20. * magnitude[i + 1].log10(),
    ];
    let [a, b, c] =
        solve3(rows, rhs).ok_or_else(|| AnalysisError::new(ErrorKind::Value, "Singular matrix"))?;
    let vertex = if a > 0. { -b / (2. * a) } else { f64::NAN };
    if !(x[0] <= vertex && vertex <= x[2]) {
        return Ok(edge);
    }
    Ok(Resonance {
        frequency_hz: fs[i] + scale * vertex,
        db: c + b * vertex + a * (vertex * vertex),
        flag: ResonanceFlag::Interior,
    })
}

/// Compressed sparse row matrix with sorted column indices in each row.
#[derive(Clone, Debug, PartialEq)]
pub struct Csr<T> {
    pub rows: usize,
    pub cols: usize,
    pub indptr: Vec<usize>,
    pub indices: Vec<usize>,
    pub data: Vec<T>,
}

impl<T: Copy + core::ops::Add<Output = T>> Csr<T> {
    /// Sum duplicate entries and sort each row, as SciPy's COO-to-CSR does.
    /// Explicit zeros are retained. Out-of-range entries are refused.
    pub fn from_triplets(
        rows: usize,
        cols: usize,
        triplets: &[(usize, usize, T)],
    ) -> Result<Self, AnalysisError> {
        if triplets.iter().any(|&(r, c, _)| r >= rows || c >= cols) {
            return Err(value_error("sparse entry outside the matrix shape"));
        }
        let mut order: Vec<usize> = (0..triplets.len()).collect();
        order.sort_by_key(|&k| (triplets[k].0, triplets[k].1));
        let mut indptr = vec![0; rows + 1];
        let mut indices: Vec<usize> = Vec::with_capacity(triplets.len());
        let mut data: Vec<T> = Vec::with_capacity(triplets.len());
        let mut last: Option<(usize, usize)> = None;
        for k in order {
            let (r, c, v) = triplets[k];
            if last == Some((r, c)) {
                let end = data.len() - 1;
                data[end] = data[end] + v;
            } else {
                indices.push(c);
                data.push(v);
                indptr[r + 1] += 1;
                last = Some((r, c));
            }
        }
        for r in 0..rows {
            indptr[r + 1] += indptr[r];
        }
        Ok(Self {
            rows,
            cols,
            indptr,
            indices,
            data,
        })
    }

    pub fn nnz(&self) -> usize {
        self.data.len()
    }

    /// Structural validity: row pointers, sorted in-range column indices.
    pub fn is_valid(&self) -> bool {
        self.indptr.len() == self.rows + 1
            && self.indptr[0] == 0
            && self.indptr.windows(2).all(|w| w[0] <= w[1])
            && self.indptr[self.rows] == self.indices.len()
            && self.indices.len() == self.data.len()
            && (0..self.rows).all(|r| {
                let row = &self.indices[self.indptr[r]..self.indptr[r + 1]];
                row.iter().all(|&c| c < self.cols) && row.windows(2).all(|w| w[0] < w[1])
            })
    }

    pub fn transpose(&self) -> Self {
        let mut triplets = Vec::with_capacity(self.nnz());
        for r in 0..self.rows {
            for k in self.indptr[r]..self.indptr[r + 1] {
                triplets.push((self.indices[k], r, self.data[k]));
            }
        }
        Self::from_triplets(self.cols, self.rows, &triplets)
            .expect("transposed entries remain in range")
    }
}

impl Csr<f64> {
    /// SciPy `csr_matmat`: row sums accumulate in the left operand's stored
    /// order, and exact-zero results are dropped.
    pub fn matmul(&self, other: &Self) -> Self {
        assert_eq!(self.cols, other.rows, "sparse product shapes");
        let mut sums = vec![0.; other.cols];
        let mut touched = vec![false; other.cols];
        let mut indptr = vec![0];
        let (mut indices, mut data) = (Vec::new(), Vec::new());
        for r in 0..self.rows {
            let mut columns = Vec::new();
            for k in self.indptr[r]..self.indptr[r + 1] {
                let (j, v) = (self.indices[k], self.data[k]);
                for kk in other.indptr[j]..other.indptr[j + 1] {
                    let c = other.indices[kk];
                    sums[c] += v * other.data[kk];
                    if !touched[c] {
                        touched[c] = true;
                        columns.push(c);
                    }
                }
            }
            columns.sort_unstable();
            for c in columns {
                if sums[c] != 0. {
                    indices.push(c);
                    data.push(sums[c]);
                }
                sums[c] = 0.;
                touched[c] = false;
            }
            indptr.push(indices.len());
        }
        Self {
            rows: self.rows,
            cols: other.cols,
            indptr,
            indices,
            data,
        }
    }

    /// Real matrix times complex vector (SciPy upcasts to complex).
    pub fn mul_complex(&self, x: &[C64]) -> Vec<C64> {
        (0..self.rows)
            .map(|r| {
                let mut sum = C64::new(0., 0.);
                for k in self.indptr[r]..self.indptr[r + 1] {
                    sum += C64::new(self.data[k], 0.) * x[self.indices[k]];
                }
                sum
            })
            .collect()
    }
}

impl Csr<C64> {
    pub fn mul_vec(&self, x: &[C64]) -> Vec<C64> {
        (0..self.rows)
            .map(|r| {
                let mut sum = C64::new(0., 0.);
                for k in self.indptr[r]..self.indptr[r + 1] {
                    sum += self.data[k] * x[self.indices[k]];
                }
                sum
            })
            .collect()
    }
}

/// The native mesh facts the prolongation reads: node axes, the 31-slot
/// native layout, the native electric DOF count, electric masses and PEC bytes.
#[derive(Clone, Copy, Debug)]
pub struct EdgeMesh<'a> {
    pub axes: [&'a [f64]; 3],
    pub layout: &'a [i32],
    pub ne: usize,
    pub mass: &'a [f64],
    pub pec: &'a [u8],
}

impl<'a> EdgeMesh<'a> {
    pub fn from_physical(mesh: &'a PhysicalMesh) -> Self {
        Self {
            axes: [&mesh.axes[0], &mesh.axes[1], &mesh.axes[2]],
            layout: &mesh.layout.v,
            ne: mesh.layout.count(true),
            mass: &mesh.mass,
            pec: &mesh.pec,
        }
    }
}

/// Provenance dictionary of the prolongation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ProlongationProvenance {
    pub coarse_edges: usize,
    pub fine_edges: usize,
    pub fine_pec_edges: usize,
}

impl ProlongationProvenance {
    pub const STATE: &'static str = "e = sqrt(electric_mass) * physical_E";
    pub const INTERPOLATION: &'static str = "componentwise multilinear on staggered Yee samples";
    pub const BOUNDARY: &'static str =
        "axial linear extrapolation; transverse outer PEC zero endpoints; fine PEC rows zero";
    pub const ORDERING: &'static str = "native layout, Ex/Ey/Ez blocks, C order";

    pub fn to_json(&self) -> Value {
        json!({
            "state": Self::STATE,
            "interpolation": Self::INTERPOLATION,
            "boundary": Self::BOUNDARY,
            "ordering": Self::ORDERING,
            "nested_nodes": true,
            "coarse_edges": self.coarse_edges,
            "fine_edges": self.fine_edges,
            "fine_pec_edges": self.fine_pec_edges,
        })
    }
}

fn searchsorted(a: &[f64], key: f64, right: bool) -> usize {
    let (mut lo, mut hi) = (0, a.len());
    while lo < hi {
        let mid = lo + ((hi - lo) >> 1);
        if (right && a[mid] <= key) || (!right && a[mid] < key) {
            lo = mid + 1;
        } else {
            hi = mid;
        }
    }
    lo
}

fn component_grid(axis: &[f64], along: bool) -> Vec<f64> {
    if along {
        axis.windows(2).map(|w| (w[0] + w[1]) / 2.).collect()
    } else {
        axis[1..axis.len() - 1].to_vec()
    }
}

/// Per-row `(column, weight)` entries of a sparse interpolation matrix.
type WeightRows = Vec<Vec<(usize, f64)>>;

/// Per-row `(column, weight)` entries of SciPy `_linear_weights`; when
/// `trim` the first and last source columns are dropped (zero PEC traces).
fn linear_weights(
    source: &[f64],
    target: &[f64],
    trim: bool,
) -> Result<(WeightRows, usize), AnalysisError> {
    if source.len() < 2 {
        return Err(value_error(
            "at least two coarse samples per component axis required",
        ));
    }
    let rows = target
        .iter()
        .map(|&t| {
            let left = (searchsorted(source, t, true) as isize - 1)
                .clamp(0, source.len() as isize - 2) as usize;
            let fraction = (t - source[left]) / (source[left + 1] - source[left]);
            let mut row = Vec::with_capacity(2);
            for (column, weight) in [(left, 1. - fraction), (left + 1, fraction)] {
                if !trim {
                    row.push((column, weight));
                } else if column >= 1 && column + 1 < source.len() {
                    row.push((column - 1, weight));
                }
            }
            row
        })
        .collect();
    Ok((rows, if trim { source.len() - 2 } else { source.len() }))
}

/// Native all-edge energy-state prolongation and its provenance.
///
/// `P = diag(sqrt(mass_f)) I_physical diag(1/sqrt(mass_c))`, where
/// `I_physical` is componentwise multilinear interpolation of staggered Yee
/// samples in C-order native layout. Linear one-sided extrapolation along the
/// component axis handles new edge centres beyond the coarse centre hull.
/// Transverse outer-wall samples are zero interpolation endpoints. Fine PEC
/// rows are zero. Interpolation across material or PEC discontinuities need
/// not be accurate; consistency of smooth fields is not a convergence claim.
pub fn prolongation(
    coarse: &EdgeMesh<'_>,
    fine: &EdgeMesh<'_>,
) -> Result<(Csr<f64>, ProlongationProvenance), AnalysisError> {
    for (c, f) in coarse.axes.iter().zip(&fine.axes) {
        if c.len() < 3 || f.len() < 3 || c.iter().chain(f.iter()).any(|x| !x.is_finite()) {
            return Err(value_error("finite one-dimensional nested axes required"));
        }
        // 64 ulps of the domain coordinate scale accommodates regenerated nested axes.
        // Every coordinate is finite here, so plain folds equal np.max/np.ptp.
        let largest = f.iter().map(|x| x.abs()).fold(0., f64::max);
        let highest = f.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let lowest = f.iter().copied().fold(f64::INFINITY, f64::min);
        let tolerance = 64. * EPS * max2(largest, highest - lowest);
        let distance_bad = c.iter().any(|&x| {
            let position = searchsorted(f, x, false).min(f.len() - 1);
            let previous = position.saturating_sub(1);
            let distance = (f[position] - x).abs().min((f[previous] - x).abs());
            distance > tolerance
        });
        if c.windows(2).any(|w| w[1] - w[0] <= 0.)
            || f.windows(2).any(|w| w[1] - w[0] <= 0.)
            || (c[0] - f[0]).abs() > tolerance
            || (c[c.len() - 1] - f[f.len() - 1]).abs() > tolerance
            || distance_bad
        {
            return Err(value_error(
                "nested axes with identical domain bounds required",
            ));
        }
    }
    let mut triplets: Vec<(usize, usize, f64)> = Vec::new();
    let (mut row_offset, mut col_offset) = (0usize, 0usize);
    for component in 0..3 {
        let grids = [coarse, fine]
            .map(|mesh| [0, 1, 2].map(|q| component_grid(mesh.axes[q], q == component)));
        let mut weights = Vec::with_capacity(3);
        for (q, (coarse_grid, fine_grid)) in grids[0].iter().zip(&grids[1]).enumerate() {
            weights.push(if q == component {
                linear_weights(coarse_grid, fine_grid, false)?
            } else {
                linear_weights(coarse.axes[q], fine_grid, true)?
            });
        }
        for (mesh, grid) in [coarse, fine].iter().zip(&grids) {
            let expected = grid.each_ref().map(|a| a.len() as i64);
            let actual = mesh
                .layout
                .get(4 + 3 * component..7 + 3 * component)
                .map(|s| [s[0] as i64, s[1] as i64, s[2] as i64]);
            if actual != Some(expected) {
                return Err(value_error(
                    "mesh layout does not match the native staggered grid",
                ));
            }
        }
        let fine_sizes = [0, 1, 2].map(|q| weights[q].0.len());
        let coarse_sizes = [0, 1, 2].map(|q| weights[q].1);
        for (i0, row0) in weights[0].0.iter().enumerate() {
            for (i1, row1) in weights[1].0.iter().enumerate() {
                for (i2, row2) in weights[2].0.iter().enumerate() {
                    let row = (i0 * fine_sizes[1] + i1) * fine_sizes[2] + i2;
                    for &(j0, w0) in row0 {
                        for &(j1, w1) in row1 {
                            for &(j2, w2) in row2 {
                                let col = (j0 * coarse_sizes[1] + j1) * coarse_sizes[2] + j2;
                                triplets.push((row_offset + row, col_offset + col, (w0 * w1) * w2));
                            }
                        }
                    }
                }
            }
        }
        row_offset += fine_sizes.iter().product::<usize>();
        col_offset += coarse_sizes.iter().product::<usize>();
    }
    let scale_c: Vec<f64> = coarse.mass.iter().map(|m| m.sqrt()).collect();
    let scale_f: Vec<f64> = fine.mass.iter().map(|m| m.sqrt()).collect();
    if scale_c
        .iter()
        .chain(&scale_f)
        .any(|&s| s <= 0. || !s.is_finite())
    {
        return Err(value_error("positive finite electric masses required"));
    }
    if scale_c.len() != col_offset || scale_f.len() != row_offset || fine.pec.len() != row_offset {
        return Err(value_error(
            "electric mass and PEC arrays must match the native staggered grid",
        ));
    }
    let inverse_c: Vec<f64> = scale_c.iter().map(|s| 1. / s).collect();
    let mut scaled = Vec::with_capacity(triplets.len());
    for (r, c, p) in triplets {
        let left = if fine.pec[r] != 0 { 0. } else { scale_f[r] };
        let first = left * p;
        if first == 0. {
            continue;
        }
        let value = first * inverse_c[c];
        if value != 0. {
            scaled.push((r, c, value));
        }
    }
    let matrix = Csr::from_triplets(row_offset, col_offset, &scaled)?;
    let provenance = ProlongationProvenance {
        coarse_edges: coarse.ne,
        fine_edges: fine.ne,
        fine_pec_edges: fine.pec.iter().filter(|&&b| b != 0).count(),
    };
    Ok((matrix, provenance))
}

/// Factor protocol of `PardisoFactor.solve(rhs, trans='N'|'T')`.
pub trait TransposeSolve {
    /// Solve `A x = rhs` (`transpose == false`) or `A^T x = rhs` (bilinear,
    /// never conjugated).
    fn solve(&self, rhs: &[C64], transpose: bool) -> Result<Vec<C64>, AnalysisError>;
}

/// The assembled-operator facts `goal_oriented_estimate` reads.
#[derive(Clone, Copy, Debug)]
pub struct GoalOperator<'a> {
    /// `context.dt` and `context.frequency`.
    pub dt: f64,
    pub frequency: f64,
    /// `context.mesh.ne`.
    pub native_edges: usize,
    pub theta: f64,
    pub omega: f64,
    pub cosine: f64,
    /// A `distributed_edges` port plan is present.
    pub distributed: bool,
    /// Real orthonormal lift, native edges x reduced states.
    pub lift: &'a Csr<f64>,
    pub projected_g: &'a [f64],
    /// Reduced complex operator and right-hand side.
    pub matrix: &'a Csr<C64>,
    pub rhs: &'a [C64],
}

/// The reference result dictionary of `goal_oriented_estimate`.
#[derive(Clone, Debug, PartialEq)]
pub struct GoalEstimate {
    pub j_coarse: C64,
    pub j_prolongated: C64,
    pub correction: C64,
    pub j_est: C64,
    pub admitted: bool,
    pub rejection_reasons: Vec<String>,
    pub relative_residual: f64,
    pub correction_ratio: f64,
    pub s11_coarse: C64,
    pub s11_prolongated: C64,
    pub s11_est: C64,
    pub prolonged_state: Vec<C64>,
    pub fine_residual: Vec<C64>,
    pub fine_adjoint: Vec<C64>,
    pub exact_adjoint: bool,
    pub frequency_hz: f64,
    pub dt_seconds: [f64; 2],
    pub temporal_discretization_change: bool,
}

impl GoalEstimate {
    pub const ADJOINT: &'static str = "bilinear transpose; no conjugation";
}

fn check_clock(op: &GoalOperator<'_>) -> Result<(), AnalysisError> {
    let (dt, frequency) = (op.dt, op.frequency);
    let theta = 2. * core::f64::consts::PI * frequency * dt;
    if !theta.is_finite()
        || !(0. < theta && theta < core::f64::consts::PI)
        || dt <= 0.
        || frequency <= 0.
    {
        return Err(value_error(
            "each operator must retain its own valid discrete-time clock",
        ));
    }
    let actual = [op.theta, op.omega, op.cosine];
    let expected = [theta, 2. * (theta / 2.).sin() / dt, (theta / 2.).cos()];
    // np.allclose(actual, expected, rtol=32 eps, atol=0).
    let close = actual.iter().zip(&expected).all(|(&a, &e)| {
        if a.is_infinite() || e.is_infinite() {
            a == e
        } else {
            (a - e).abs() <= 32. * EPS * e.abs()
        }
    });
    if !close {
        return Err(value_error(
            "operator clock differs from its assembly; reassemble at its own dt",
        ));
    }
    if op.distributed {
        return Err(value_error(
            "the legacy port-voltage goal (S11 = 2V - 1) does not apply to a distributed_edges port",
        ));
    }
    Ok(())
}

fn check_shapes(op: &GoalOperator<'_>) -> Result<(), AnalysisError> {
    let n = op.matrix.rows;
    if !op.matrix.is_valid()
        || !op.lift.is_valid()
        || op.matrix.cols != n
        || op.rhs.len() != n
        || op.projected_g.len() != n
        || op.lift.cols != n
        || op.lift.rows != op.native_edges
    {
        return Err(value_error(
            "operator lift, matrix, source and port arrays have inconsistent shapes",
        ));
    }
    Ok(())
}

fn real_dot(g: &[f64], x: &[C64]) -> C64 {
    let mut sum = C64::new(0., 0.);
    for (a, b) in g.iter().zip(x) {
        sum += C64::new(*a, 0.) * b;
    }
    sum
}

fn norm(x: &[C64]) -> f64 {
    let (mut re, mut im) = (0., 0.);
    for z in x {
        re += z.re * z.re;
        im += z.im * z.im;
    }
    (re + im).sqrt()
}

/// Estimate fine-grid port voltage using a prolonged coarse adjoint.
///
/// The dual-weighted residual is a first-order estimate, admitted only when
/// the prolonged state explains the fine source
/// (`||r_f|| <= residual_limit*||b_f||`) and the correction is a perturbation
/// (`|correction| <= correction_limit*|J(P u_c)|`). Passing `fine_factor`
/// replaces `P z_c` by the exact fine transpose solve; the residual correction
/// is then an algebraic identity for any `P` and is always admitted. Unequal
/// dt is supported; the result then includes temporal as well as spatial
/// discretization change. Matching geometry/materials/source remains the
/// caller's responsibility.
#[allow(clippy::too_many_arguments)]
pub fn goal_oriented_estimate(
    coarse: &GoalOperator<'_>,
    fine: &GoalOperator<'_>,
    p: &Csr<f64>,
    coarse_factor: &dyn TransposeSolve,
    fine_factor: Option<&dyn TransposeSolve>,
    residual_limit: f64,
    correction_limit: f64,
) -> Result<GoalEstimate, AnalysisError> {
    check_clock(coarse)?;
    check_clock(fine)?;
    if coarse.frequency != fine.frequency {
        return Err(value_error(
            "operators must use the same physical frequency",
        ));
    }
    if p.rows != fine.native_edges || p.cols != coarse.native_edges || !p.is_valid() {
        return Err(value_error(
            "P must map coarse native edges to fine native edges",
        ));
    }
    if p.data.iter().any(|x| !x.is_finite()) {
        return Err(value_error("finite prolongation coefficients required"));
    }
    check_shapes(coarse)?;
    check_shapes(fine)?;
    let transfer = fine.lift.transpose().matmul(p).matmul(coarse.lift);
    let uc = coarse_factor.solve(coarse.rhs, false)?;
    let gc: Vec<f64> = coarse
        .projected_g
        .iter()
        .map(|g| coarse.cosine * g)
        .collect();
    let gf: Vec<f64> = fine.projected_g.iter().map(|g| fine.cosine * g).collect();
    let gc_complex: Vec<C64> = gc.iter().map(|&g| C64::new(g, 0.)).collect();
    let zc = coarse_factor.solve(&gc_complex, true)?;
    let n_f = fine.matrix.rows;
    if uc.len() != coarse.matrix.rows || zc.len() != coarse.matrix.rows {
        return Err(value_error("coarse factor solution has the wrong length"));
    }
    let prolonged = transfer.mul_complex(&uc);
    let zf = match fine_factor {
        None => transfer.mul_complex(&zc),
        Some(factor) => {
            let gf_complex: Vec<C64> = gf.iter().map(|&g| C64::new(g, 0.)).collect();
            factor.solve(&gf_complex, true)?
        }
    };
    if zf.len() != n_f {
        return Err(value_error("fine factor solution has the wrong length"));
    }
    let applied = fine.matrix.mul_vec(&prolonged);
    let residual: Vec<C64> = fine.rhs.iter().zip(&applied).map(|(b, a)| b - a).collect();
    let jc = real_dot(&gc, &uc);
    let jp = real_dot(&gf, &prolonged);
    let mut correction = C64::new(0., 0.);
    for (z, r) in zf.iter().zip(&residual) {
        correction += z * r;
    }
    let estimate = jp + correction;
    let relative_residual = norm(&residual) / norm(fine.rhs);
    let correction_ratio = if jp != C64::new(0., 0.) {
        cabs(correction) / cabs(jp)
    } else {
        f64::INFINITY
    };
    let mut reasons = Vec::new();
    if fine_factor.is_none() {
        if relative_residual > residual_limit {
            reasons.push("prolonged state leaves the fine source unexplained".to_string());
        }
        if correction_ratio > correction_limit {
            reasons
                .push("correction is not a perturbation of the prolonged functional".to_string());
        }
    }
    let s11 = |j: C64| C64::new(2., 0.) * j - C64::new(1., 0.);
    Ok(GoalEstimate {
        j_coarse: jc,
        j_prolongated: jp,
        correction,
        j_est: estimate,
        admitted: reasons.is_empty(),
        rejection_reasons: reasons,
        relative_residual,
        correction_ratio,
        s11_coarse: s11(jc),
        s11_prolongated: s11(jp),
        s11_est: s11(estimate),
        prolonged_state: prolonged,
        fine_residual: residual,
        fine_adjoint: zf,
        exact_adjoint: fine_factor.is_some(),
        frequency_hz: fine.frequency,
        dt_seconds: [coarse.dt, fine.dt],
        temporal_discretization_change: coarse.dt != fine.dt,
    })
}

/// Exact fine-adjoint residual identity; no fine forward solve is needed.
pub fn goal_oriented_estimate_exact(
    coarse: &GoalOperator<'_>,
    fine: &GoalOperator<'_>,
    p: &Csr<f64>,
    coarse_factor: &dyn TransposeSolve,
    fine_factor: &dyn TransposeSolve,
) -> Result<GoalEstimate, AnalysisError> {
    goal_oriented_estimate(
        coarse,
        fine,
        p,
        coarse_factor,
        Some(fine_factor),
        DEFAULT_RESIDUAL_LIMIT,
        DEFAULT_CORRECTION_LIMIT,
    )
}
