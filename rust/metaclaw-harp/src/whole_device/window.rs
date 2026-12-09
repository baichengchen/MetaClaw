//! Original native staggered finite-window response, distinct from harmonic
//! S parameters. Full eigenvector mixing and the Fourier endpoint term remain.
//! All decomposition/source/roundoff gates are numerical admission only.
use super::preparation::{AffineCoefficients, PreparationError};
use super::response::Complex64;
use nalgebra::{
    DMatrix, DVector,
    linalg::{Cholesky, SVD},
};
use std::time::Instant;
mod eigen;
mod fourier;
const MAX_WORKSPACE_BYTES: usize = 2 * 1024 * 1024 * 1024;
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WindowError {
    Preparation(PreparationError),
    Shape,
    Unsupported,
    NonFinite,
    Budget,
    Cancelled,
    Closed,
    Nonconvergence,
    Decomposition,
    Unstable,
    SourceCoverage,
    Denominator,
    Roundoff,
}
impl From<PreparationError> for WindowError {
    fn from(e: PreparationError) -> Self {
        Self::Preparation(e)
    }
}
#[derive(Clone, Copy, Debug)]
pub struct Limits {
    pub maximum_samples: usize,
    pub maximum_workspace_bytes: usize,
    pub decomposition_iterations: usize,
}
impl Default for Limits {
    fn default() -> Self {
        Self {
            maximum_samples: 1_000_000,
            maximum_workspace_bytes: 256 * 1024 * 1024,
            decomposition_iterations: 100_000,
        }
    }
}
pub struct StaggeredMap {
    pub state: Vec<f64>,
    pub source: Vec<f64>,
    pub output: Vec<f64>,
    pub direct: f64,
}
fn real_rows(a: &DMatrix<f64>) -> Vec<f64> {
    (0..a.nrows())
        .flat_map(|i| (0..a.ncols()).map(move |j| a[(i, j)]))
        .collect()
}
fn finite(z: Complex64) -> bool {
    z.re.is_finite() && z.im.is_finite()
}
fn check(c: &mut impl FnMut() -> bool) -> Result<(), WindowError> {
    if c() {
        Err(WindowError::Cancelled)
    } else {
        Ok(())
    }
}
/// Exact projected antenna_yee.hpp midpoint terminal and E/H split.
pub fn staggered_map(
    model: &AffineCoefficients,
    width: f64,
    dt: f64,
    electric_rank: usize,
) -> Result<StaggeredMap, WindowError> {
    map_with_limits(model, width, dt, electric_rank, Limits::default())
}
fn base_workspace(rank: usize, samples: usize) -> Result<usize, WindowError> {
    rank.checked_mul(rank)
        .and_then(|n| n.checked_mul(512))
        .and_then(|n| samples.checked_mul(24).and_then(|m| n.checked_add(m)))
        .ok_or(WindowError::Budget)
}
fn map_with_limits(
    model: &AffineCoefficients,
    width: f64,
    dt: f64,
    electric_rank: usize,
    limits: Limits,
) -> Result<StaggeredMap, WindowError> {
    let n = model.rank();
    let ne = electric_rank;
    let nh = n.saturating_sub(ne);
    if !dt.is_finite() || dt <= 0. {
        return Err(WindowError::NonFinite);
    }
    if ne == 0 || nh == 0 {
        return Err(WindowError::Shape);
    }
    if base_workspace(n, 0)? > limits.maximum_workspace_bytes {
        return Err(WindowError::Budget);
    }
    let mut m = vec![0.; n * n];
    let mut r = m.clone();
    model.assemble_into(width, &mut m, &mut r)?;
    for i in 0..n {
        for j in 0..n {
            if (i < ne) != (j < ne) {
                if m[i * n + j] != 0. || r[i * n + j] != 0. {
                    return Err(WindowError::Unsupported);
                }
            } else if model.skew()[i * n + j] != 0. {
                return Err(WindowError::Unsupported);
            }
            if i >= ne && j >= ne && r[i * n + j] != 0. {
                return Err(WindowError::Unsupported);
            }
        }
    }
    if model.terminal()[ne..].iter().any(|&x| x != 0.) {
        return Err(WindowError::Unsupported);
    }
    let me = DMatrix::from_fn(ne, ne, |i, j| m[i * n + j]);
    let mh = DMatrix::from_fn(nh, nh, |i, j| m[(ne + i) * n + ne + j]);
    let curl = DMatrix::from_fn(nh, ne, |i, j| -model.skew()[(ne + i) * n + j]);
    let b = DVector::from_column_slice(&model.terminal()[..ne]);
    let damping = DMatrix::from_fn(ne, ne, |i, j| r[i * n + j] + b[i] * b[j] / model.z0());
    let step_h = Cholesky::new(mh)
        .ok_or(WindowError::Decomposition)?
        .solve(&(&curl * dt));
    let lhs = Cholesky::new(&me + &damping * (0.5 * dt)).ok_or(WindowError::Decomposition)?;
    let ee = lhs.solve(&(&me - &damping * (0.5 * dt) - (curl.transpose() * dt) * &step_h));
    let eh = lhs.solve(&(curl.transpose() * dt));
    let drive = lhs.solve(&(&b * (dt / model.z0())));
    let a = DMatrix::from_fn(n, n, |i, j| match (i < ne, j < ne) {
        (true, true) => ee[(i, j)],
        (true, false) => eh[(i, j - ne)],
        (false, true) => -step_h[(i - ne, j)],
        (false, false) => f64::from(i == j),
    });
    let source = (0..n)
        .map(|i| if i < ne { drive[i] } else { 0. })
        .collect::<Vec<_>>();
    let output = (0..n)
        .map(|j| {
            0.5 * (0..ne)
                .map(|i| b[i] * (f64::from(i == j) + a[(i, j)]))
                .sum::<f64>()
        })
        .collect::<Vec<_>>();
    let direct = 0.5 * b.dot(&drive);
    let state = real_rows(&a);
    if state
        .iter()
        .chain(&source)
        .chain(&output)
        .chain(core::iter::once(&direct))
        .any(|x| !x.is_finite())
    {
        return Err(WindowError::NonFinite);
    }
    Ok(StaggeredMap {
        state,
        source,
        output,
        direct,
    })
}
#[derive(Clone, Copy, Debug)]
pub struct Diagnostics {
    pub eigenvector_condition: f64,
    pub eigen_relative_defect: f64,
    pub backward_error: f64,
    pub window_amplified_backward: f64,
    pub minimum_source_coverage: f64,
    pub source_coverage_floor: f64,
    pub maximum_s11_roundoff: f64,
}
/// Last factorization attempt, including rejected attempts. This does not
/// bypass any spectral gate or make an unadmitted factorization executable.
#[derive(Clone, Copy, Debug, Default)]
pub struct FactorAttempt {
    pub eigenvector_condition: Option<f64>,
    pub eigen_relative_defect: Option<f64>,
    pub backward_error: Option<f64>,
    pub window_amplified_backward: Option<f64>,
}
struct Factors {
    width: f64,
    values: Vec<Complex64>,
    beta: Vec<Complex64>,
    alpha: Vec<Complex64>,
    direct: f64,
    diagnostics: Diagnostics,
}
fn spectral(a: DMatrix<Complex64>, iterations: usize) -> Result<(f64, f64), WindowError> {
    let svd = SVD::try_new(a, false, false, f64::EPSILON, iterations)
        .ok_or(WindowError::Nonconvergence)?;
    if svd.singular_values.iter().any(|x| !x.is_finite()) {
        return Err(WindowError::NonFinite);
    }
    Ok((
        svd.singular_values.iter().copied().fold(0f64, f64::max),
        svd.singular_values
            .iter()
            .copied()
            .fold(f64::INFINITY, f64::min),
    ))
}
impl Factors {
    // Explicit model/window/cancellation/diagnostic owners have distinct roles.
    #[allow(clippy::too_many_arguments)]
    fn prepare(
        model: &AffineCoefficients,
        width: f64,
        dt: f64,
        ne: usize,
        samples: usize,
        limits: Limits,
        cancel: &mut impl FnMut() -> bool,
        attempt: &mut FactorAttempt,
    ) -> Result<Self, WindowError> {
        let map = map_with_limits(model, width, dt, ne, limits)?;
        let n = model.rank();
        check(cancel)?;
        let a = DMatrix::from_fn(n, n, |i, j| Complex64::new(map.state[i * n + j], 0.));
        let mut eigen = eigen::decompose(
            DMatrix::from_row_slice(n, n, &map.state),
            limits.decomposition_iterations,
            cancel,
        )?;
        eigen::refine(&a, &mut eigen, cancel)?;
        let values = eigen.values;
        let vectors = eigen.vectors;
        let (largest, smallest) = spectral(vectors.clone(), limits.decomposition_iterations)?;
        let condition = largest / smallest;
        let defect = &a * &vectors - DMatrix::from_fn(n, n, |i, j| vectors[(i, j)] * values[j]);
        let relative_defect = defect.norm() / (a.norm() * vectors.norm()).max(f64::MIN_POSITIVE);
        attempt.eigenvector_condition = Some(condition);
        attempt.eigen_relative_defect = Some(relative_defect);
        if !condition.is_finite()
            || condition > 1e8
            || !relative_defect.is_finite()
            || relative_defect > 1e-12
        {
            return Err(WindowError::Decomposition);
        }
        let perturbation = vectors
            .transpose()
            .lu()
            .solve(&defect.transpose())
            .ok_or(WindowError::Decomposition)?
            .transpose();
        let backward = spectral(perturbation, limits.decomposition_iterations)?.0
            / spectral(a, limits.decomposition_iterations)?.0;
        let amplified = samples as f64 * backward * condition;
        attempt.backward_error = Some(backward);
        attempt.window_amplified_backward = Some(amplified);
        if !amplified.is_finite() || amplified > 1e-8 {
            return Err(WindowError::Decomposition);
        }
        if values.iter().any(|z| !finite(*z) || z.norm() > 1. + 1e-10) {
            return Err(WindowError::Unstable);
        }
        let beta = vectors
            .clone()
            .lu()
            .solve(&DVector::from_iterator(
                n,
                map.source.iter().map(|&v| Complex64::new(v, 0.)),
            ))
            .ok_or(WindowError::Decomposition)?;
        let alpha: Vec<_> = (0..n)
            .map(|j| {
                (0..n).fold(Complex64::default(), |s, i| {
                    s + map.output[i] * vectors[(i, j)]
                })
            })
            .collect();
        if beta.iter().chain(&alpha).any(|z| !finite(*z)) {
            return Err(WindowError::NonFinite);
        }
        check(cancel)?;
        Ok(Self {
            width,
            values,
            beta: beta.iter().copied().collect(),
            alpha,
            direct: map.direct,
            diagnostics: Diagnostics {
                eigenvector_condition: condition,
                eigen_relative_defect: relative_defect,
                backward_error: backward,
                window_amplified_backward: amplified,
                minimum_source_coverage: 0.,
                source_coverage_floor: 0.,
                maximum_s11_roundoff: 0.,
            },
        })
    }
}
#[derive(Clone, Copy, Debug)]
pub struct Timings {
    pub factorization_s: f64,
    pub endpoint_s: f64,
    pub spectrum_s: f64,
    pub total_s: f64,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SourceTransform {
    DirectDft,
    UniformCzt,
}
pub struct Spectrum {
    pub frequencies_hz: Vec<f64>,
    pub source_voltage: Vec<Complex64>,
    pub voltage: Vec<Complex64>,
    pub current: Vec<Complex64>,
    pub s11: Vec<Complex64>,
    pub impedance: Vec<Option<Complex64>>,
    pub diagnostics: Diagnostics,
    pub timings: Timings,
    pub fresh_solve_count: u64,
    pub factor_cache_hit: bool,
    pub samples: usize,
    pub active_source_samples: usize,
    pub dt: f64,
    pub source_transform: SourceTransform,
    /// Conservative array/decomposition/FFT workspace admission, not host RSS.
    pub workspace_estimate_bytes: usize,
}
pub struct NativeWindowSession<'a> {
    model: &'a AffineCoefficients,
    electric_rank: usize,
    dt: f64,
    source: Box<[f64]>,
    active: usize,
    limits: Limits,
    cache: Option<Factors>,
    count: u64,
    closed: bool,
    last_factor_attempt: FactorAttempt,
}
impl<'a> NativeWindowSession<'a> {
    pub fn prepare(
        model: &'a AffineCoefficients,
        electric_rank: usize,
        dt: f64,
        source: &[f64],
        limits: Limits,
    ) -> Result<Self, WindowError> {
        if electric_rank == 0 || electric_rank >= model.rank() || source.is_empty() {
            return Err(WindowError::Shape);
        }
        if !dt.is_finite() || dt <= 0. || source.iter().any(|x| !x.is_finite()) {
            return Err(WindowError::NonFinite);
        }
        let bytes = base_workspace(model.rank(), source.len())?;
        if source.len() > limits.maximum_samples
            || limits.maximum_samples > 1_000_000
            || limits.maximum_workspace_bytes < bytes
            || limits.maximum_workspace_bytes > MAX_WORKSPACE_BYTES
            || limits.decomposition_iterations == 0
            || limits.decomposition_iterations > 100_000
        {
            return Err(WindowError::Budget);
        }
        let active = source.iter().rposition(|&x| x != 0.).map_or(0, |i| i + 1);
        Ok(Self {
            model,
            electric_rank,
            dt,
            source: source.into(),
            active,
            limits,
            cache: None,
            count: 0,
            closed: false,
            last_factor_attempt: FactorAttempt::default(),
        })
    }
    pub fn fresh_solve_count(&self) -> u64 {
        self.count
    }
    pub fn last_factor_attempt(&self) -> FactorAttempt {
        self.last_factor_attempt
    }
    pub fn close(&mut self) {
        self.cache = None;
        self.source = Box::new([]);
        self.closed = true;
    }
    /// Full finite-source sum: FFT-backed CZT for uniform frequency rosters,
    /// direct DFT otherwise. Every successful call recomputes its endpoint and
    /// source spectrum; only immutable eigen factors may be reused.
    pub fn evaluate(
        &mut self,
        width: f64,
        frequencies: &[f64],
        family_id: &str,
        mut cancel: impl FnMut() -> bool,
    ) -> Result<Spectrum, WindowError> {
        let start = Instant::now();
        if self.closed {
            return Err(WindowError::Closed);
        }
        check(&mut cancel)?;
        self.model.check_query(family_id, width, frequencies)?;
        if frequencies.len() > 10001 || frequencies.windows(2).any(|p| p[0] >= p[1]) {
            return Err(WindowError::Shape);
        }
        let workspace = base_workspace(self.model.rank(), self.source.len())?
            .checked_add(fourier::workspace(self.active.max(1), frequencies)?)
            .ok_or(WindowError::Budget)?;
        if workspace > self.limits.maximum_workspace_bytes {
            return Err(WindowError::Budget);
        }
        let reused = self.cache.as_ref().is_some_and(|v| v.width == width);
        if !reused {
            self.last_factor_attempt = FactorAttempt::default();
            self.cache = Some(Factors::prepare(
                self.model,
                width,
                self.dt,
                self.electric_rank,
                self.source.len(),
                self.limits,
                &mut cancel,
                &mut self.last_factor_attempt,
            )?);
        }
        let f = self.cache.as_ref().ok_or(WindowError::Decomposition)?;
        let factorization = start.elapsed().as_secs_f64();
        let begin = Instant::now();
        let n = self.source.len();
        let mut endpoint = vec![Complex64::default(); self.model.rank()];
        for k in 0..self.active {
            if k % 1024 == 0 {
                check(&mut cancel)?;
            }
            for (i, q) in endpoint.iter_mut().enumerate() {
                *q = f.values[i] * *q + f.beta[i] * self.source[k];
            }
        }
        if n > self.active {
            for (i, q) in endpoint.iter_mut().enumerate() {
                *q *= f.values[i].powf((n - self.active) as f64);
            }
        }
        if endpoint.iter().any(|z| !finite(*z)) {
            return Err(WindowError::NonFinite);
        }
        check(&mut cancel)?;
        let endpoint_time = begin.elapsed().as_secs_f64();
        let begin = Instant::now();
        let source = &self.source[..self.active.max(1)];
        let l1 = source.iter().map(|v| v.abs()).sum::<f64>();
        let (source_dft, source_transform) =
            fourier::transform(source, frequencies, self.dt, &mut cancel)?;
        let coverage = if l1 > 0. {
            source_dft
                .iter()
                .map(|v| v.norm() / l1)
                .fold(f64::INFINITY, f64::min)
        } else {
            0.
        };
        let floor = 1e-6 * f.diagnostics.eigenvector_condition.max(1.);
        if !coverage.is_finite() || coverage < floor {
            return Err(WindowError::SourceCoverage);
        }
        let gamma = 8. * n as f64 * f64::EPSILON / (1. - 8. * n as f64 * f64::EPSILON);
        let errors: Vec<_> = f
            .values
            .iter()
            .enumerate()
            .map(|(i, lambda)| {
                gamma
                    * (f.beta[i].norm() * l1 * lambda.norm().max(1.).powf(n as f64)
                        + endpoint[i].norm())
            })
            .collect();
        let mut source_voltage = vec![];
        let mut voltage = vec![];
        let mut current = vec![];
        let mut s11 = vec![];
        let mut impedance = vec![];
        let mut maximum_roundoff = 0f64;
        for (&frequency, &u) in frequencies.iter().zip(&source_dft) {
            check(&mut cancel)?;
            let theta = core::f64::consts::TAU * frequency * self.dt;
            let z = Complex64::from_polar(1., theta);
            let phase = Complex64::from_polar(1., theta * (1. - n as f64));
            let mut y = f.direct * u;
            let mut error = 0.;
            for i in 0..f.values.len() {
                let denominator = z - f.values[i];
                if denominator.norm() <= 32. * f64::EPSILON {
                    return Err(WindowError::Denominator);
                }
                y += f.alpha[i] * ((f.beta[i] * u - endpoint[i] * phase) / denominator);
                error += f.alpha[i].norm() * errors[i] / denominator.norm();
            }
            let roundoff = 2. * error / u.norm();
            if !roundoff.is_finite() || roundoff > 1e-8 {
                return Err(WindowError::Roundoff);
            }
            maximum_roundoff = maximum_roundoff.max(roundoff);
            let factor = Complex64::from_polar(self.dt, -0.5 * theta);
            let vs = u * factor;
            let v = y * factor;
            let i = (vs - v) / self.model.z0();
            let s = 2. * y / u - Complex64::new(1., 0.);
            if [vs, v, i, s].iter().any(|z| !finite(*z)) {
                return Err(WindowError::NonFinite);
            }
            let pole = i.norm()
                <= 32. * f64::EPSILON * (vs.norm() / self.model.z0()).max(f64::MIN_POSITIVE);
            let z = if pole {
                None
            } else {
                let z = v / i;
                if !finite(z) {
                    return Err(WindowError::NonFinite);
                }
                Some(z)
            };
            source_voltage.push(vs);
            voltage.push(v);
            current.push(i);
            s11.push(s);
            impedance.push(z);
        }
        check(&mut cancel)?;
        let next = self.count.checked_add(1).ok_or(WindowError::Budget)?;
        let mut diagnostics = f.diagnostics;
        diagnostics.minimum_source_coverage = coverage;
        diagnostics.source_coverage_floor = floor;
        diagnostics.maximum_s11_roundoff = maximum_roundoff;
        let output = Spectrum {
            frequencies_hz: frequencies.to_vec(),
            source_voltage,
            voltage,
            current,
            s11,
            impedance,
            diagnostics,
            timings: Timings {
                factorization_s: factorization,
                endpoint_s: endpoint_time,
                spectrum_s: begin.elapsed().as_secs_f64(),
                total_s: start.elapsed().as_secs_f64(),
            },
            fresh_solve_count: next,
            factor_cache_hit: reused,
            samples: n,
            active_source_samples: self.active,
            dt: self.dt,
            source_transform,
            workspace_estimate_bytes: workspace,
        };
        self.count = next;
        Ok(output)
    }
}
