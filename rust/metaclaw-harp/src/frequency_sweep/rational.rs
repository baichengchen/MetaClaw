//! Bounded, scalar, real-system vector fitting in pole/residue form.
//!
//! Pole relocation follows the barycentric formulation of Gustavsen and
//! Semlyen: solve for numerator and denominator residues, then take the
//! eigenvalues of `diag(p) - 1*c^T`. All dimensional arithmetic is scaled by
//! the upper band angular frequency. SVD and Schur use the existing nalgebra
//! dependency. No normal equations or polynomial root expansion are used.
//!
//! A finite-grid passivity check is evidence on that grid, not a proof between
//! samples. Stable poles alone do not imply passivity. Neither a small residual
//! nor a successful fit is a physical qualification of an electromagnetic run.

use nalgebra::{DMatrix, SVD, Schur};
use std::fmt;

pub type C64 = nalgebra::Complex<f64>;
pub type FitResult<T> = Result<T, FitError>;

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FitError(pub String);
impl fmt::Display for FitError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}
impl std::error::Error for FitError {}

fn error(message: &str) -> FitError {
    FitError(message.to_owned())
}
fn finite(z: C64) -> bool {
    z.re.is_finite() && z.im.is_finite()
}

#[derive(Clone, Debug)]
pub struct FitOptions {
    pub band_hz: [f64; 2],
    /// Even order, with explicit conjugate pairs; bounded at 32.
    pub order: usize,
    pub relocation_iterations: usize,
    pub initial_damping_fraction: f64,
    pub rank_tolerance: f64,
    /// Maximum rows used by least squares; all samples still enter convolution.
    pub maximum_fit_rows: usize,
    pub passivity_points: usize,
    pub passivity_tolerance: f64,
}
impl FitOptions {
    pub fn validate(&self) -> FitResult<()> {
        if !self.band_hz.iter().all(|v| v.is_finite())
            || self.band_hz[0] <= 0.0
            || self.band_hz[1] <= self.band_hz[0]
            || self.order < 2
            || self.order > 32
            || !self.order.is_multiple_of(2)
            || !(1..=30).contains(&self.relocation_iterations)
            || !self.initial_damping_fraction.is_finite()
            || !(1e-7..=1.0).contains(&self.initial_damping_fraction)
            || !self.rank_tolerance.is_finite()
            || !(1e-15..=1e-3).contains(&self.rank_tolerance)
            || self.maximum_fit_rows < 4 * self.order + 2
            || self.maximum_fit_rows > 65_536
            || !(1025..=1_000_001).contains(&self.passivity_points)
            || !self.passivity_tolerance.is_finite()
            || !(0.0..=1e-3).contains(&self.passivity_tolerance)
        {
            return Err(error(
                "Rational sweep options are outside their supported bounds.",
            ));
        }
        Ok(())
    }
    pub fn for_band(band_hz: [f64; 2], order: usize) -> Self {
        Self {
            band_hz,
            order,
            relocation_iterations: 8,
            initial_damping_fraction: 0.01,
            rank_tolerance: 1e-12,
            maximum_fit_rows: 4096,
            passivity_points: 8193,
            passivity_tolerance: 1e-6,
        }
    }
    fn scale(&self) -> f64 {
        std::f64::consts::TAU * self.band_hz[1]
    }
}

#[derive(Clone, Copy, Debug)]
pub struct SpectralSample {
    pub frequency_hz: f64,
    pub s: C64,
}

#[derive(Clone, Debug)]
pub struct RationalModel {
    pub band_hz: [f64; 2],
    pub dt_s: Option<f64>,
    /// Poles in inverse seconds, negative real part, conjugate pairs.
    pub poles: Vec<C64>,
    /// Residues in inverse seconds, conjugate pairs.
    pub residues: Vec<C64>,
    pub direct: f64,
    pub diagnostics: FitDiagnostics,
}

#[derive(Clone, Debug, Default)]
pub struct FitDiagnostics {
    pub relocation_iterations: usize,
    pub least_squares_rows: usize,
    pub maximum_fit_error: f64,
    pub rms_fit_error: f64,
}

#[derive(Clone, Copy, Debug)]
pub struct Resonance {
    pub frequency_hz: f64,
    pub decay_rate_per_s: f64,
    pub q: f64,
}

#[derive(Clone, Copy, Debug)]
pub struct PassivityReport {
    pub stable: bool,
    pub sampled_passive: bool,
    /// Numerical bounded-real test on the whole imaginary axis, in addition
    /// to finite-band sampling. Ambiguous axis eigenvalues fail closed.
    pub bounded_real_passive: bool,
    pub hamiltonian_axis_separation: Option<f64>,
    pub maximum_singular_value: f64,
    pub worst_frequency_hz: f64,
    pub samples: usize,
}

impl RationalModel {
    pub fn validate(&self) -> FitResult<()> {
        if self.poles.is_empty()
            || self.poles.len() != self.residues.len()
            || !self.poles.len().is_multiple_of(2)
            || !self.direct.is_finite()
            || self.poles.iter().any(|p| !finite(*p) || p.re >= 0.0)
            || self.residues.iter().any(|r| !finite(*r))
            || !self.band_hz.iter().all(|f| f.is_finite())
            || self.band_hz[0] <= 0.0
            || self.band_hz[1] <= self.band_hz[0]
            || self
                .dt_s
                .is_some_and(|dt| !dt.is_finite() || dt <= 0.0 || dt * self.band_hz[1] >= 0.5)
        {
            return Err(error(
                "Rational model is non-finite, unstable, or malformed.",
            ));
        }
        for (p, r) in self
            .poles
            .as_chunks::<2>()
            .0
            .iter()
            .zip(self.residues.as_chunks::<2>().0)
        {
            if p[0] != p[1].conj() || r[0] != r[1].conj() {
                return Err(error(
                    "Rational model must describe a real causal response.",
                ));
            }
        }
        Ok(())
    }
    pub fn evaluate(&self, frequency_hz: f64) -> FitResult<C64> {
        self.validate()?;
        if !frequency_hz.is_finite()
            || frequency_hz < self.band_hz[0]
            || frequency_hz > self.band_hz[1]
        {
            return Err(error(
                "Rational sweep evaluation outside the fitted band is unsupported.",
            ));
        }
        let value = self.at_unchecked(frequency_hz);
        if !finite(value) {
            return Err(error("Rational sweep evaluation is non-finite."));
        }
        Ok(value)
    }
    fn at_unchecked(&self, frequency_hz: f64) -> C64 {
        let s = C64::new(0.0, std::f64::consts::TAU * frequency_hz);
        if let Some(dt) = self.dt_s {
            let z = (s * dt).exp();
            return self.poles.iter().zip(&self.residues).fold(
                C64::new(self.direct, 0.0),
                |value, (&p, &r)| {
                    let (a, b0, b1) = hold_coefficients(p, dt);
                    value + r * (b1 + (b0 + b1 * a) / (z - a))
                },
            );
        }
        self.poles
            .iter()
            .zip(&self.residues)
            .fold(C64::new(self.direct, 0.0), |value, (p, r)| {
                value + r / (s - p)
            })
    }
    /// Return (direct term, residues, poles) in the z domain.
    pub fn discrete_form(&self) -> FitResult<(C64, Vec<C64>, Vec<C64>)> {
        self.validate()?;
        let dt = self
            .dt_s
            .ok_or_else(|| error("Discrete form requires a time-domain fit."))?;
        let mut direct = C64::new(self.direct, 0.0);
        let mut residues = Vec::with_capacity(self.poles.len());
        let mut poles = Vec::with_capacity(self.poles.len());
        for (&p, &r) in self.poles.iter().zip(&self.residues) {
            let (a, b0, b1) = hold_coefficients(p, dt);
            if !finite(a) || a.norm() >= 1.0 || !finite(b0) || !finite(b1) {
                return Err(error("Discrete pole or hold coefficients are invalid."));
            }
            direct += r * b1;
            residues.push(r * (b0 + b1 * a));
            poles.push(a);
        }
        if !finite(direct) || residues.iter().any(|&r| !finite(r)) {
            return Err(error("Discrete transfer coefficients are non-finite."));
        }
        Ok((direct, residues, poles))
    }
    /// Return the equivalent transfer in s' = (z - 1)/(z + 1).
    pub fn bilinear_form(&self) -> FitResult<(C64, Vec<C64>, Vec<C64>)> {
        let (mut direct, mut residues, mut poles) = self.discrete_form()?;
        let one = C64::new(1.0, 0.0);
        for (a, r) in poles.iter_mut().zip(&mut residues) {
            let denominator = one + *a;
            direct -= *r / denominator;
            *r = 2.0 * *r / (denominator * denominator);
            *a = (*a - one) / denominator;
        }
        Ok((direct, residues, poles))
    }
    pub fn resonances(&self) -> FitResult<Vec<Resonance>> {
        self.validate()?;
        Ok(self
            .poles
            .iter()
            .filter(|p| p.im > 0.0)
            .map(|p| Resonance {
                frequency_hz: p.im / std::f64::consts::TAU,
                decay_rate_per_s: -p.re,
                q: p.im / (-2.0 * p.re),
            })
            .collect())
    }
    /// Scalar one-port sigma_max = |S|. Add pole-centred samples to avoid
    /// missing narrow high-Q peaks on the uniform grid.
    pub fn passivity_report(&self, points: usize, tolerance: f64) -> FitResult<PassivityReport> {
        self.validate()?;
        if !(1025..=1_000_001).contains(&points)
            || !tolerance.is_finite()
            || !(0.0..=1e-3).contains(&tolerance)
        {
            return Err(error(
                "Passivity sampling options are outside their supported bounds.",
            ));
        }
        let mut frequencies: Vec<f64> = (0..points)
            .map(|i| {
                self.band_hz[0]
                    + (self.band_hz[1] - self.band_hz[0]) * i as f64 / (points - 1) as f64
            })
            .collect();
        for p in &self.poles {
            if p.im <= 0.0 {
                continue;
            }
            for offset in [
                -8.0, -4.0, -2.0, -1.0, -0.5, -0.25, 0.0, 0.25, 0.5, 1.0, 2.0, 4.0, 8.0,
            ] {
                let f = (p.im + offset * -p.re) / std::f64::consts::TAU;
                if f >= self.band_hz[0] && f <= self.band_hz[1] {
                    frequencies.push(f);
                }
            }
        }
        let mut maximum = 0.0;
        let mut worst = self.band_hz[0];
        for &frequency in &frequencies {
            let sigma = self.at_unchecked(frequency).norm();
            if !sigma.is_finite() {
                return Err(error("Passivity evaluation is non-finite."));
            }
            if sigma > maximum {
                maximum = sigma;
                worst = frequency;
            }
        }
        let certificate = if self.dt_s.is_some() {
            let (direct, residues, poles) = self.bilinear_form()?;
            Self {
                direct: direct.re,
                residues,
                poles,
                dt_s: None,
                ..self.clone()
            }
            .bounded_real_test(1.0 + tolerance)
        } else {
            self.bounded_real_test(1.0 + tolerance)
        };
        let (bounded_real_passive, axis_separation) = certificate.unwrap_or((false, None));
        Ok(PassivityReport {
            stable: true,
            sampled_passive: maximum <= 1.0 + tolerance,
            bounded_real_passive,
            hamiltonian_axis_separation: axis_separation,
            maximum_singular_value: maximum,
            worst_frequency_hz: worst,
            samples: frequencies.len(),
        })
    }
    /// Boyd, Balakrishnan and Kabamba (1989), bounded-real Hamiltonian test.
    /// For stable A and gamma>|D|, a singular-value crossing at gamma exists
    /// precisely when this Hamiltonian has an imaginary-axis eigenvalue.
    /// A=diag(p), B_i=sqrt(|r_i|), C_i=r_i/B_i is a balanced realization.
    fn bounded_real_test(&self, gamma: f64) -> FitResult<(bool, Option<f64>)> {
        if self.direct.abs() >= gamma {
            return Ok((false, None));
        }
        let n = self.poles.len();
        let scale = self.poles.iter().fold(0f64, |m, p| m.max(p.norm()));
        let denominator = gamma * gamma - self.direct * self.direct;
        let residues: Vec<C64> = self.residues.iter().map(|r| r / scale).collect();
        let b: Vec<f64> = residues.iter().map(|r| r.norm().sqrt()).collect();
        let c: Vec<C64> = residues
            .iter()
            .zip(&b)
            .map(|(&r, &b)| if b == 0.0 { C64::new(0.0, 0.0) } else { r / b })
            .collect();
        let mut a = DMatrix::zeros(n, n);
        for i in 0..n {
            for j in 0..n {
                a[(i, j)] = b[i] * self.direct * c[j] / denominator;
                if i == j {
                    a[(i, j)] += self.poles[i] / scale;
                }
            }
        }
        let mut h = DMatrix::zeros(2 * n, 2 * n);
        for i in 0..n {
            for j in 0..n {
                h[(i, j)] = a[(i, j)];
                h[(i, n + j)] = C64::new(b[i] * b[j] / denominator, 0.0);
                h[(n + i, j)] = -gamma * gamma * c[i].conj() * c[j] / denominator;
                h[(n + i, n + j)] = -a[(j, i)].conj();
            }
        }
        let guard = 1e-9 * h.norm().max(1.0);
        let decomposition = Schur::try_new(h, f64::EPSILON, 100_000)
            .ok_or_else(|| error("Passivity Hamiltonian eigensolve did not converge."))?;
        let (_, t) = decomposition.unpack();
        let separation = (0..2 * n)
            .map(|i| t[(i, i)].re.abs())
            .fold(f64::INFINITY, f64::min);
        if !separation.is_finite() {
            return Err(error("Passivity Hamiltonian is non-finite."));
        }
        Ok((separation > guard, Some(separation)))
    }
    /// Exact response to a piecewise-linear incident wave with zero initial
    /// state. Useful for held-out time windows, never a Maxwell solve.
    pub fn predict_record(&self, dt_s: f64, incident: &[f64]) -> FitResult<Vec<f64>> {
        self.validate()?;
        validate_series(dt_s, incident, incident)?;
        let mut output: Vec<f64> = incident.iter().map(|x| self.direct * x).collect();
        for (p, r) in self.poles.iter().zip(&self.residues) {
            let filtered = convolution(*p, dt_s, incident);
            for (y, v) in output.iter_mut().zip(filtered) {
                *y += (r * v).re;
            }
        }
        if output.iter().any(|v| !v.is_finite()) {
            return Err(error("Rational time prediction is non-finite."));
        }
        Ok(output)
    }
}

fn initial_poles(options: &FitOptions) -> Vec<C64> {
    let half = options.order / 2;
    let low = options.band_hz[0] / options.band_hz[1];
    let mut poles = Vec::with_capacity(options.order);
    for i in 0..half {
        let omega = if half == 1 {
            (low + 1.0) * 0.5
        } else {
            low + (1.0 - low) * i as f64 / (half - 1) as f64
        };
        let p = C64::new(-options.initial_damping_fraction * omega, omega);
        poles.extend([p, p.conj()]);
    }
    poles
}

/// Column scaling and SVD avoid squaring the condition number. Rank-deficient
/// identification is refused rather than silently regularised.
fn least_squares(mut a: DMatrix<C64>, b: DMatrix<C64>, tolerance: f64) -> FitResult<Vec<C64>> {
    let mut scales = vec![0.0; a.ncols()];
    for j in 0..a.ncols() {
        scales[j] = a.column(j).norm();
        if !scales[j].is_finite() || scales[j] <= f64::MIN_POSITIVE {
            return Err(error(
                "Rational identification has an unexcited coefficient.",
            ));
        }
        for i in 0..a.nrows() {
            a[(i, j)] /= scales[j];
        }
    }
    let svd = SVD::try_new(a, true, true, f64::EPSILON, 100_000)
        .ok_or_else(|| error("Rational least-squares decomposition did not converge."))?;
    let largest = svd.singular_values.iter().copied().fold(0.0, f64::max);
    let cutoff = largest * tolerance;
    if svd.singular_values.iter().any(|v| *v <= cutoff) {
        return Err(error("Rational identification is rank deficient."));
    }
    let x = svd
        .solve(&b, cutoff)
        .map_err(|_| error("Rational least-squares solve failed."))?;
    let answer: Vec<C64> = (0..scales.len()).map(|j| x[(j, 0)] / scales[j]).collect();
    if answer.iter().any(|v| !finite(*v)) {
        return Err(error("Rational coefficients are non-finite."));
    }
    Ok(answer)
}

fn pair_and_stabilize(mut roots: Vec<C64>) -> FitResult<Vec<C64>> {
    if roots.iter().any(|p| !finite(*p)) {
        return Err(error("Pole relocation is non-finite."));
    }
    roots.sort_by(|a, b| b.im.total_cmp(&a.im));
    let mut paired = Vec::with_capacity(roots.len());
    while !roots.is_empty() {
        let a = roots.remove(0);
        let nearest = roots
            .iter()
            .enumerate()
            .min_by(|(_, x), (_, y)| {
                (**x - a.conj())
                    .norm_sqr()
                    .total_cmp(&(**y - a.conj()).norm_sqr())
            })
            .map(|(i, _)| i)
            .ok_or_else(|| error("Pole relocation lost a conjugate partner."))?;
        let b = roots.remove(nearest);
        let mismatch = (a - b.conj()).norm();
        if mismatch > 1e-5 * (1.0 + a.norm() + b.norm()) {
            return Err(error(
                "Real-system pole relocation produced unmatched poles.",
            ));
        }
        let real = -((a.re + b.re) * 0.5).abs().max(1e-12);
        let imag = ((a.im - b.im) * 0.5).abs();
        // Distinct real roots cannot be represented as a conjugate pair by this
        // deliberately narrow oscillatory fitter.
        if imag <= 1e-12 {
            return Err(error(
                "Real-pole rational models are not supported by this sweep fitter.",
            ));
        }
        let p = C64::new(real, imag);
        paired.extend([p, p.conj()]);
    }
    Ok(paired)
}

fn relocate(poles: &[C64], denominator: &[C64]) -> FitResult<Vec<C64>> {
    let n = poles.len();
    let mut a = DMatrix::from_fn(n, n, |i, j| {
        if i == j {
            poles[i] - denominator[j]
        } else {
            -denominator[j]
        }
    });
    // A real system requires exactly conjugate coefficients, not a numerical
    // complex perturbation left over by least squares.
    for j in (0..n).step_by(2) {
        let c = (denominator[j] + denominator[j + 1].conj()) * 0.5;
        for i in 0..n {
            a[(i, j)] = if i == j { poles[i] - c } else { -c };
            a[(i, j + 1)] = if i == j + 1 {
                poles[i] - c.conj()
            } else {
                -c.conj()
            };
        }
    }
    let schur = Schur::try_new(a, f64::EPSILON, 100_000)
        .ok_or_else(|| error("Pole relocation eigensolve did not converge."))?;
    let (_, t) = schur.unpack();
    pair_and_stabilize((0..n).map(|i| t[(i, i)]).collect())
}

fn model(
    options: &FitOptions,
    poles: &[C64],
    coefficients: &[C64],
    rows: usize,
) -> FitResult<RationalModel> {
    let scale = options.scale();
    let mut residues = Vec::with_capacity(poles.len());
    for pair in coefficients[..poles.len()].as_chunks::<2>().0 {
        let r = (pair[0] + pair[1].conj()) * 0.5 * scale;
        residues.extend([r, r.conj()]);
    }
    let result = RationalModel {
        band_hz: options.band_hz,
        dt_s: None,
        poles: poles.iter().map(|p| p * scale).collect(),
        residues,
        direct: coefficients[poles.len()].re,
        diagnostics: FitDiagnostics {
            relocation_iterations: options.relocation_iterations,
            least_squares_rows: rows,
            ..FitDiagnostics::default()
        },
    };
    result.validate()?;
    Ok(result)
}

/// Fit scalar S samples. Mirror the positive-frequency data to constrain a
/// real impulse response. Multiport data must not be flattened into this API.
pub fn fit(samples: &[SpectralSample], options: &FitOptions) -> FitResult<RationalModel> {
    options.validate()?;
    if samples.len() < 2 * options.order + 2
        || samples.len() > options.maximum_fit_rows / 2
        || samples.iter().any(|v| {
            !v.frequency_hz.is_finite()
                || !finite(v.s)
                || v.frequency_hz < options.band_hz[0]
                || v.frequency_hz > options.band_hz[1]
        })
        || samples
            .windows(2)
            .any(|v| v[0].frequency_hz >= v[1].frequency_hz)
    {
        return Err(error(
            "Rational spectral samples must be finite, ordered, and span enough independent rows.",
        ));
    }
    let mut poles = initial_poles(options);
    let scale = options.scale();
    let n = poles.len();
    let rows = 2 * samples.len();
    let build = |poles: &[C64], relocating: bool| {
        let columns = n + 1 + if relocating { n } else { 0 };
        let mut a = DMatrix::zeros(rows, columns);
        let mut b = DMatrix::zeros(rows, 1);
        for (i, sample) in samples.iter().enumerate() {
            for sign in 0..2 {
                let row = 2 * i + sign;
                let f = if sign == 0 {
                    sample.frequency_hz
                } else {
                    -sample.frequency_hz
                };
                let y = if sign == 0 { sample.s } else { sample.s.conj() };
                let s = C64::new(0.0, std::f64::consts::TAU * f / scale);
                for (j, p) in poles.iter().enumerate() {
                    let basis = C64::new(1.0, 0.0) / (s - p);
                    a[(row, j)] = basis;
                    if relocating {
                        a[(row, n + 1 + j)] = -y * basis;
                    }
                }
                a[(row, n)] = C64::new(1.0, 0.0);
                b[(row, 0)] = y;
            }
        }
        (a, b)
    };
    for _ in 0..options.relocation_iterations {
        let (a, b) = build(&poles, true);
        let x = least_squares(a, b, options.rank_tolerance)?;
        poles = relocate(&poles, &x[n + 1..])?;
    }
    let (a, b) = build(&poles, false);
    let x = least_squares(a, b, options.rank_tolerance)?;
    let mut result = model(options, &poles, &x, rows)?;
    let mut sum = 0.0;
    for sample in samples {
        let residual = (result.at_unchecked(sample.frequency_hz) - sample.s).norm();
        result.diagnostics.maximum_fit_error = result.diagnostics.maximum_fit_error.max(residual);
        sum += residual * residual;
    }
    result.diagnostics.rms_fit_error = (sum / samples.len() as f64).sqrt();
    Ok(result)
}

fn validate_series(dt_s: f64, incident: &[f64], reflected: &[f64]) -> FitResult<()> {
    if !dt_s.is_finite()
        || dt_s <= 0.0
        || incident.len() != reflected.len()
        || incident.is_empty()
        || incident.iter().chain(reflected).any(|v| !v.is_finite())
    {
        return Err(error(
            "Port series must be finite, collocated, uniformly timed, and equally sized.",
        ));
    }
    Ok(())
}

/// Exact integration of a piecewise-linear input; recurrence coefficients are
/// prepared once per pole, and the recurrence allocates only its output.
fn hold_coefficients(p: C64, dt: f64) -> (C64, C64, C64) {
    let z = p * dt;
    let a = z.exp();
    let (b0, b1) = if z.norm() < 1e-3 {
        let mut b0 = C64::new(0.0, 0.0);
        let mut b1 = C64::new(0.0, 0.0);
        let mut power = C64::new(1.0, 0.0);
        let mut factorial = 1.0;
        for k in 0..12 {
            if k > 0 {
                factorial *= k as f64;
                power *= z;
            }
            b0 += power * (dt / (factorial * (k + 2) as f64));
            b1 += power * (dt / (factorial * (k + 1) as f64 * (k + 2) as f64));
        }
        (b0, b1)
    } else {
        (
            (a * (z - C64::new(1.0, 0.0)) + C64::new(1.0, 0.0)) / (p * p * dt),
            (a - C64::new(1.0, 0.0) - z) / (p * p * dt),
        )
    };
    (a, b0, b1)
}

fn convolution(p: C64, dt: f64, input: &[f64]) -> Vec<C64> {
    let (a, b0, b1) = hold_coefficients(p, dt);
    let mut filtered = vec![C64::new(0.0, 0.0); input.len()];
    for i in 1..input.len() {
        filtered[i] = a * filtered[i - 1] + b0 * input[i - 1] + b1 * input[i];
    }
    filtered
}

/// Time-domain vector fitting identifies a causal transfer from input/output
/// records directly. It does not divide truncated DFTs, which would lose the
/// endpoint term of a high-Q response. All convolutions start in zero state.
pub fn fit_time_series(
    dt_s: f64,
    incident: &[f64],
    reflected: &[f64],
    options: &FitOptions,
) -> FitResult<RationalModel> {
    options.validate()?;
    validate_series(dt_s, incident, reflected)?;
    let n = options.order;
    if incident.len() < 4 * n + 2 || incident.iter().fold(0f64, |m, v| m.max(v.abs())) == 0.0 {
        return Err(error(
            "Port record is too short or has no incident excitation.",
        ));
    }
    if incident[0] != 0.0 || reflected[0] != 0.0 {
        return Err(error(
            "Time-domain fitting requires an explicit zero-state first sample.",
        ));
    }
    if dt_s * options.band_hz[1] >= 0.5 {
        return Err(error(
            "Port sampling does not resolve the fitted band below Nyquist.",
        ));
    }
    let rows = incident.len().min(options.maximum_fit_rows);
    let indices: Vec<usize> = (0..rows)
        .map(|i| i * (incident.len() - 1) / (rows - 1))
        .collect();
    let scale = options.scale();
    let mut poles = Vec::with_capacity(n);
    let center = (options.band_hz[0] / options.band_hz[1] + 1.0) * 0.5;
    for pair in 0..n / 2 {
        let damping = [5e-4, 0.05, 0.5][pair.min(2)] * 1.5_f64.powi(pair.saturating_sub(2) as i32);
        let p = C64::new(-damping * center, center);
        poles.extend([p, p.conj()]);
    }
    let build = |poles: &[C64], relocating: bool| {
        let columns = n + 1 + if relocating { n } else { 0 };
        let mut a = DMatrix::zeros(rows, columns);
        let mut b = DMatrix::zeros(rows, 1);
        for (j, &p) in poles.iter().enumerate() {
            let u = convolution(p, dt_s * scale, incident);
            let y = if relocating {
                Some(convolution(p, dt_s * scale, reflected))
            } else {
                None
            };
            for (row, &i) in indices.iter().enumerate() {
                a[(row, j)] = u[i];
                if let Some(y) = &y {
                    a[(row, n + 1 + j)] = -y[i];
                }
            }
        }
        for (row, &i) in indices.iter().enumerate() {
            a[(row, n)] = C64::new(incident[i], 0.0);
            b[(row, 0)] = C64::new(reflected[i], 0.0);
        }
        (a, b)
    };
    for _ in 0..options.relocation_iterations {
        let (a, b) = build(&poles, true);
        let x = least_squares(a, b, options.rank_tolerance)?;
        poles = relocate(&poles, &x[n + 1..])?;
    }
    let (a, b) = build(&poles, false);
    let x = least_squares(a, b, options.rank_tolerance)?;
    let mut result = model(options, &poles, &x, rows)?;
    result.dt_s = Some(dt_s);
    result.discrete_form()?;
    let prediction = result.predict_record(dt_s, incident)?;
    let peak = incident.iter().fold(0f64, |m, v| m.max(v.abs()));
    let mut sum = 0.0;
    for (&prediction, &observed) in prediction.iter().zip(reflected) {
        let residual = (prediction - observed).abs() / peak;
        result.diagnostics.maximum_fit_error = result.diagnostics.maximum_fit_error.max(residual);
        sum += residual * residual;
    }
    result.diagnostics.rms_fit_error = (sum / incident.len() as f64).sqrt();
    Ok(result)
}

#[cfg(test)]
mod tests {
    use super::*;
    fn discrete_fixture() -> RationalModel {
        let f0 = 8e9;
        let q: f64 = 2000.0;
        let w = std::f64::consts::TAU * f0;
        let p = C64::new(-w / (2.0 * q), w * (1.0 - 0.25 / q.powi(2)).sqrt());
        let r = C64::new(0.4 * w / q, 0.0);
        RationalModel {
            band_hz: [0.997 * f0, 1.003 * f0],
            dt_s: Some(3e-12),
            poles: vec![p, p.conj()],
            residues: vec![r, r.conj()],
            direct: -0.5,
            diagnostics: FitDiagnostics::default(),
        }
    }
    #[test]
    fn discrete_evaluation_matches_decayed_dft() {
        let truth = discrete_fixture();
        let dt = truth.dt_s.unwrap();
        let f0 = 8e9;
        let n = (20.0 * 4000.0 / (std::f64::consts::TAU * f0 * dt)).ceil() as usize;
        let mut u = crate::prepare::gaussian_source(n, dt, 1.0, f0, 0.005 * f0, 0.0).unwrap();
        u[0] = 0.0;
        let y = truth.predict_record(dt, &u).unwrap();
        let options = FitOptions::for_band(truth.band_hz, 2);
        let fitted = fit_time_series(dt, &u[..n / 5], &y[..n / 5], &options).unwrap();
        let continuous = RationalModel {
            dt_s: None,
            ..fitted.clone()
        };
        let errors = std::thread::scope(|scope| {
            let mut jobs = Vec::new();
            for lane in 0..8 {
                let (u, y, fitted, continuous) = (&u, &y, &fitted, &continuous);
                jobs.push(scope.spawn(move || {
                    let mut errors = [0f64; 2];
                    for i in (lane..4097).step_by(8) {
                        let f = fitted.band_hz[0]
                            + (fitted.band_hz[1] - fitted.band_hz[0]) * i as f64 / 4096.0;
                        let step = C64::from_polar(1.0, -std::f64::consts::TAU * f * dt);
                        let mut phase = C64::new(1.0, 0.0);
                        let mut a = C64::new(0.0, 0.0);
                        let mut b = a;
                        for (&u, &y) in u.iter().zip(y) {
                            a += phase * u;
                            b += phase * y;
                            phase *= step;
                        }
                        let s = b / a;
                        errors[0] = errors[0].max((fitted.evaluate(f).unwrap() - s).norm());
                        errors[1] = errors[1].max((continuous.evaluate(f).unwrap() - s).norm());
                    }
                    errors
                }));
            }
            jobs.into_iter()
                .map(|job| job.join().unwrap())
                .fold([0f64; 2], |a, b| [a[0].max(b[0]), a[1].max(b[1])])
        });
        assert!(errors[0] <= 1e-8 && errors[1] >= 1e-4, "{errors:?}");
        assert!((fitted.resonances().unwrap()[0].q / 2000.0 - 1.0).abs() < 1e-6);
    }
    #[test]
    fn bilinear_map_identity() {
        let model = discrete_fixture();
        let (d, r, a) = model.discrete_form().unwrap();
        let (dp, rp, p) = model.bilinear_form().unwrap();
        let one = C64::new(1.0, 0.0);
        for theta in [0.01, 0.1, 0.151, 1.0, 3.0] {
            let z = C64::from_polar(1.0, theta);
            let s = (z - one) / (z + one);
            let hz = d + r.iter().zip(&a).map(|(&r, &a)| r / (z - a)).sum::<C64>();
            let hs = dp + rp.iter().zip(&p).map(|(&r, &p)| r / (s - p)).sum::<C64>();
            assert!((hz - hs).norm() <= 1e-12 * hz.norm().max(1.0));
        }
    }
    #[test]
    fn discrete_passivity_accepts_passive_rejects_scaled() {
        let mut model = discrete_fixture();
        let passive = model.passivity_report(8193, 1e-6).unwrap();
        assert!(
            passive.sampled_passive && passive.bounded_real_passive,
            "{passive:?}"
        );
        model.direct *= 2.5;
        model.residues.iter_mut().for_each(|r| *r *= 2.5);
        let active = model.passivity_report(8193, 1e-6).unwrap();
        assert!(
            !active.sampled_passive && !active.bounded_real_passive,
            "{active:?}"
        );
    }
    #[test]
    fn passivity_finds_narrow_peak() {
        let f = 8.000_031e9;
        let w = std::f64::consts::TAU * f;
        let p = C64::new(-w / 2e8, w);
        let r = C64::new(-1.1 * p.re, 0.0);
        let model = RationalModel {
            band_hz: [7.0e9, 9.0e9],
            dt_s: Some(3e-12),
            poles: vec![p, p.conj()],
            residues: vec![r, r.conj()],
            direct: 0.0,
            diagnostics: FitDiagnostics::default(),
        };
        let report = model.passivity_report(8193, 1e-6).unwrap();
        assert!(!report.sampled_passive && report.maximum_singular_value > 1.09);
    }
    fn fixture(q: f64) -> RationalModel {
        let omega = std::f64::consts::TAU * 1e9;
        let p = C64::new(-omega / (2.0 * q), omega);
        let r = C64::new(-p.re * 0.35, 0.0);
        RationalModel {
            band_hz: [0.8e9, 1.2e9],
            dt_s: None,
            poles: vec![p, p.conj()],
            residues: vec![r, r.conj()],
            direct: 0.1,
            diagnostics: FitDiagnostics::default(),
        }
    }
    #[test]
    fn vector_fit_relocates_high_q_poles_and_refuses_outside_band() {
        let truth = fixture(3000.0);
        let samples: Vec<_> = (0..501)
            .map(|i| {
                let f = 0.8e9 + 0.4e9 * i as f64 / 500.0;
                SpectralSample {
                    frequency_hz: f,
                    s: truth.evaluate(f).unwrap(),
                }
            })
            .collect();
        let fit = fit(&samples, &FitOptions::for_band(truth.band_hz, 2)).unwrap();
        assert!(
            fit.diagnostics.maximum_fit_error < 1e-9,
            "{:?}",
            fit.diagnostics
        );
        assert!((fit.resonances().unwrap()[0].q - 3000.0).abs() < 1e-5);
        assert!(fit.evaluate(1.3e9).is_err());
        assert!(fit.passivity_report(8193, 1e-6).unwrap().sampled_passive);
    }
    #[test]
    fn time_fit_recovers_undecayed_high_q_record() {
        let dt = 2e-11;
        let truth = RationalModel {
            dt_s: Some(dt),
            ..fixture(3000.0)
        };
        let mut u: Vec<f64> = (0..3000)
            .map(|i| {
                let t = i as f64 * dt;
                let x = (t - 1e-9) / 0.25e-9;
                (-x * x).exp() * (std::f64::consts::TAU * 1e9 * t).sin()
            })
            .collect();
        u[0] = 0.0;
        let y = truth.predict_record(dt, &u).unwrap();
        let fit = fit_time_series(dt, &u, &y, &FitOptions::for_band(truth.band_hz, 2)).unwrap();
        for f in [0.9e9, 1e9, 1.1e9] {
            assert!((fit.evaluate(f).unwrap() - truth.evaluate(f).unwrap()).norm() < 1e-7);
        }
        assert!(fit.diagnostics.maximum_fit_error < 1e-10);
    }
    #[test]
    fn active_response_and_unexcited_record_fail_closed() {
        let mut active = fixture(1000.0);
        active.direct = 1.5;
        assert!(!active.passivity_report(8193, 1e-6).unwrap().sampled_passive);
        assert!(
            fit_time_series(
                1e-11,
                &vec![0.0; 100],
                &vec![0.0; 100],
                &FitOptions::for_band([0.8e9, 1.2e9], 2)
            )
            .is_err()
        );
        active.poles[0].re = 1.0;
        assert!(active.validate().is_err());
    }
    #[test]
    fn bounded_real_test_checks_beyond_the_sampled_band() {
        let mut outside = fixture(1000.0);
        for p in &mut outside.poles {
            *p *= 2.0;
        }
        let alpha = -outside.poles[0].re;
        outside.residues = vec![C64::new(2.0 * alpha, 0.0); 2];
        let report = outside.passivity_report(8193, 1e-6).unwrap();
        assert!(report.sampled_passive);
        assert!(!report.bounded_real_passive, "{:?}", report);
        let mut allpass = fixture(3000.0);
        let p = allpass.poles[0];
        let a = -p.re;
        let r = C64::new(-2.0 * a, -2.0 * a * a / p.im);
        allpass.residues = vec![r, r.conj()];
        allpass.direct = 1.0;
        let report = allpass.passivity_report(8193, 1e-6).unwrap();
        assert!(report.sampled_passive);
        assert!(report.bounded_real_passive, "{:?}", report);
    }
}
