//! Reduced-only CPU harmonic response. One bounded complex Schur factorization
//! per new parameter, then the original descending all-coupling shifted solves.
//! No mode deletion, diagonal approximation, inverse, full-grid or basis import.
use super::accuracy::{AccuracyError, FrozenEvidence};
use super::preparation::{
    AffineCoefficients, PreparationError, QueryPreparation, WhitenedOperator,
};
use nalgebra::{Complex, DMatrix, linalg::Schur};
use std::time::Instant;

pub type Complex64 = Complex<f64>;
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ResponseError {
    Preparation(PreparationError),
    Budget,
    Closed,
    Cancelled,
    Nonconvergence,
    NonFinite,
    Singular,
    UnsupportedAccuracy,
    Accuracy(AccuracyError),
}
impl From<PreparationError> for ResponseError {
    fn from(value: PreparationError) -> Self {
        Self::Preparation(value)
    }
}
impl From<AccuracyError> for ResponseError {
    fn from(value: AccuracyError) -> Self {
        Self::Accuracy(value)
    }
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AccuracyPolicy {
    Diagnostic,
    EngineeringValidatedDomain,
    CertifiedPointwise,
}
#[derive(Clone, Copy, Debug)]
pub struct Limits {
    pub batch_size: usize,
    pub maximum_workspace_bytes: usize,
    pub schur_iterations: usize,
}
impl Default for Limits {
    fn default() -> Self {
        Self {
            batch_size: 32,
            maximum_workspace_bytes: 256 * 1024 * 1024,
            schur_iterations: 100_000,
        }
    }
}
#[derive(Clone, Copy, Debug)]
pub struct Timings {
    pub preparation_s: f64,
    pub shifted_solves_s: f64,
    pub residual_s: f64,
    pub output_s: f64,
    pub total_s: f64,
}
pub struct Spectrum {
    pub frequencies_hz: Vec<f64>,
    pub voltage: Vec<Complex64>,
    pub current: Vec<Complex64>,
    pub s11: Vec<Complex64>,
    /// Original explicit impedance-pole mask represented without a nonfinite
    /// numeric substitute. Some(z) iff current exceeds32eps/z0.
    pub impedance: Vec<Option<Complex64>>,
    /// State-major, frequency-minor reduced coordinates; no physical field basis.
    pub reduced_states: Option<Vec<Complex64>>,
    /// QR full-equation residual; never an output-error bound.
    pub residual_norm: Option<Vec<f64>>,
    pub requested_accuracy: AccuracyPolicy,
    pub frozen_empirical_domain_covered: bool,
    pub empirical_residual_guard_passed: bool,
    pub evidence_reference: Option<String>,
    pub fresh_solve_count: u64,
    pub same_operator_factors_reused: bool,
    pub schur_decompositions_this_query: usize,
    pub shifted_triangular_solves: usize,
    pub timings: Timings,
}
fn finite(z: Complex64) -> bool {
    z.re.is_finite() && z.im.is_finite()
}
fn divide(a: Complex64, b: Complex64) -> Result<Complex64, ResponseError> {
    // Smith complex division avoids overflow in |b|^2. All-coupling triangular
    // arithmetic remains binary64, matching std::complex's robust division.
    let z = if b.re.abs() >= b.im.abs() {
        let r = b.im / b.re;
        let d = b.re + b.im * r;
        Complex64::new((a.re + a.im * r) / d, (a.im - a.re * r) / d)
    } else {
        let r = b.re / b.im;
        let d = b.im + b.re * r;
        Complex64::new((a.re * r + a.im) / d, (a.im * r - a.re) / d)
    };
    if finite(z) {
        Ok(z)
    } else {
        Err(ResponseError::NonFinite)
    }
}
struct Factors {
    width: f64,
    lower: Vec<f64>,
    unitary: Vec<Complex64>,
    triangular: Vec<Complex64>,
    drive: Vec<Complex64>,
    observe: Vec<Complex64>,
    norm_t: f64,
}
impl Factors {
    fn prepare(
        op: &WhitenedOperator,
        model: &AffineCoefficients,
        limits: Limits,
    ) -> Result<Self, ResponseError> {
        let n = model.rank();
        let workspace = n
            .checked_mul(n)
            .and_then(|x| x.checked_mul(192))
            .ok_or(ResponseError::Budget)?;
        if workspace > limits.maximum_workspace_bytes {
            return Err(ResponseError::Budget);
        }
        let a = DMatrix::from_row_iterator(
            n,
            n,
            op.white_generator().iter().map(|&v| Complex64::new(v, 0.)),
        );
        let decomposition = Schur::try_new(a, f64::EPSILON, limits.schur_iterations)
            .ok_or(ResponseError::Nonconvergence)?;
        let (u, t) = decomposition.unpack();
        let mut unitary = Vec::with_capacity(n * n);
        let mut triangular = Vec::with_capacity(n * n);
        for i in 0..n {
            for j in 0..n {
                unitary.push(u[(i, j)]);
                triangular.push(t[(i, j)]);
            }
        }
        if unitary.iter().chain(&triangular).any(|&z| !finite(z)) {
            return Err(ResponseError::NonFinite);
        }
        let mut drive = vec![Complex64::default(); n];
        let mut observe = vec![Complex64::default(); n];
        for i in 0..n {
            for j in 0..n {
                drive[i] += unitary[j * n + i].conj() * op.white_port()[j];
                observe[i] += op.white_port()[j] * unitary[j * n + i];
            }
            drive[i] /= model.z0();
        }
        let norm_t = triangular
            .iter()
            .fold(0f64, |x, z| x.hypot(z.re).hypot(z.im));
        if !norm_t.is_finite() || drive.iter().chain(&observe).any(|&z| !finite(z)) {
            return Err(ResponseError::NonFinite);
        }
        Ok(Self {
            width: op.width(),
            lower: op.lower().into(),
            unitary,
            triangular,
            drive,
            observe,
            norm_t,
        })
    }
    fn shift(
        &self,
        frequency: f64,
        workspace: &mut [Complex64],
    ) -> Result<Complex64, ResponseError> {
        let n = self.drive.len();
        let omega = core::f64::consts::TAU * frequency;
        if !omega.is_finite() || omega <= 0. {
            return Err(ResponseError::NonFinite);
        }
        let threshold = 8. * f64::EPSILON * self.norm_t.max(omega);
        for i in (0..n).rev() {
            let diagonal = Complex64::new(0., omega) - self.triangular[i * n + i];
            if diagonal.norm() <= threshold {
                return Err(ResponseError::Singular);
            }
            let mut value = self.drive[i];
            for (j, &state) in workspace.iter().enumerate().skip(i + 1) {
                value += self.triangular[i * n + j] * state;
            }
            workspace[i] = divide(value, diagonal)?;
        }
        let value = self
            .observe
            .iter()
            .zip(workspace)
            .fold(Complex64::default(), |a, (&b, &mut c)| a + b * c);
        if finite(value) {
            Ok(value)
        } else {
            Err(ResponseError::NonFinite)
        }
    }
    fn state(
        &self,
        q: &[Complex64],
        temporary: &mut [Complex64],
        out: &mut [Complex64],
    ) -> Result<(), ResponseError> {
        let n = q.len();
        for (i, value) in temporary.iter_mut().enumerate() {
            *value = self.unitary[i * n..(i + 1) * n]
                .iter()
                .zip(q)
                .fold(Complex64::default(), |a, (&u, &v)| a + u * v);
        }
        for i in (0..n).rev() {
            let mut value = temporary[i];
            for (j, &previous) in out.iter().enumerate().skip(i + 1) {
                value -= self.lower[j * n + i] * previous;
            }
            out[i] = value / self.lower[i * n + i];
        }
        if out.iter().all(|&z| finite(z)) {
            Ok(())
        } else {
            Err(ResponseError::NonFinite)
        }
    }
}
/// Owns only reduced factors/workspaces. The immutable family borrow prevents
/// cross-model cache replacement. A cancelled or rejected query publishes no
/// Spectrum and does not increment fresh_solve_count.
pub struct OnlineSession<'a> {
    model: &'a AffineCoefficients,
    preparation: QueryPreparation<'a>,
    factors: Option<Factors>,
    limits: Limits,
    workspace: Vec<Complex64>,
    temporary: Vec<Complex64>,
    state: Vec<Complex64>,
    fresh_count: u64,
    closed: bool,
    evidence: Option<&'a FrozenEvidence<'a>>,
    residual_features: Vec<Complex64>,
    residual_products: Vec<Complex64>,
}
impl<'a> OnlineSession<'a> {
    pub fn new(model: &'a AffineCoefficients, limits: Limits) -> Result<Self, ResponseError> {
        if limits.batch_size == 0
            || limits.maximum_workspace_bytes == 0
            || limits.maximum_workspace_bytes > 512 * 1024 * 1024
            || limits.schur_iterations == 0
            || limits.schur_iterations > 100_000
        {
            return Err(ResponseError::Budget);
        }
        let n = model.rank();
        if n.checked_mul(48).ok_or(ResponseError::Budget)? > limits.maximum_workspace_bytes {
            return Err(ResponseError::Budget);
        }
        Ok(Self {
            model,
            preparation: QueryPreparation::new(model),
            factors: None,
            limits,
            workspace: vec![Complex64::default(); n],
            temporary: vec![Complex64::default(); n],
            state: vec![Complex64::default(); n],
            fresh_count: 0,
            closed: false,
            evidence: None,
            residual_features: Vec::new(),
            residual_products: Vec::new(),
        })
    }
    pub fn with_evidence(
        model: &'a AffineCoefficients,
        evidence: &'a FrozenEvidence<'a>,
        limits: Limits,
    ) -> Result<Self, ResponseError> {
        evidence.check_owner(model)?;
        let mut session = Self::new(model, limits)?;
        let columns = 1 + 5 * model.rank();
        if (columns * 2 + 3 * model.rank()) * 16 > limits.maximum_workspace_bytes {
            return Err(ResponseError::Budget);
        }
        session.evidence = Some(evidence);
        session.residual_features = vec![Complex64::default(); columns];
        session.residual_products = vec![Complex64::default(); columns];
        Ok(session)
    }
    pub fn fresh_solve_count(&self) -> u64 {
        self.fresh_count
    }
    #[allow(clippy::too_many_arguments)]
    pub fn evaluate(
        &mut self,
        family: &str,
        width: f64,
        frequencies: &[f64],
        accuracy: AccuracyPolicy,
        keep_states: bool,
        mut cancelled: impl FnMut() -> bool,
    ) -> Result<Spectrum, ResponseError> {
        self.evaluate_with_residual(
            family,
            width,
            frequencies,
            accuracy,
            keep_states,
            false,
            &mut cancelled,
        )
    }
    #[allow(clippy::too_many_arguments)]
    pub fn evaluate_with_residual(
        &mut self,
        family: &str,
        width: f64,
        frequencies: &[f64],
        accuracy: AccuracyPolicy,
        keep_states: bool,
        residual: bool,
        mut cancelled: impl FnMut() -> bool,
    ) -> Result<Spectrum, ResponseError> {
        let start = Instant::now();
        if self.closed {
            return Err(ResponseError::Closed);
        }
        if cancelled() {
            return Err(ResponseError::Cancelled);
        }
        if accuracy == AccuracyPolicy::CertifiedPointwise {
            return Err(ResponseError::UnsupportedAccuracy);
        }
        let needs_residual = residual || accuracy == AccuracyPolicy::EngineeringValidatedDomain;
        if accuracy == AccuracyPolicy::EngineeringValidatedDomain {
            self.evidence
                .ok_or(ResponseError::UnsupportedAccuracy)?
                .check_domain(width, frequencies)?;
        }
        if needs_residual && self.evidence.is_none() {
            return Err(AccuracyError::MissingFactor.into());
        }
        let n = self.model.rank();
        let nf = frequencies.len();
        // Admission includes returned spectra, optional states, resident work,
        // old factors and staged whitening/Schur factors. This conservative
        // owned-array allowance is not a process-RSS or allocator hard limit.
        let count = nf
            .checked_mul(80)
            .and_then(|v| v.checked_add(n * 256))
            .and_then(|v| {
                n.checked_mul(n)
                    .and_then(|s| s.checked_mul(384))
                    .and_then(|s| v.checked_add(s))
            })
            .and_then(|v| {
                if keep_states || needs_residual {
                    n.checked_mul(nf)
                        .and_then(|n| n.checked_mul(16))
                        .and_then(|s| v.checked_add(s))
                } else {
                    Some(v)
                }
            })
            .and_then(|v| {
                v.checked_add((self.residual_features.len() + self.residual_products.len()) * 16)
            })
            .and_then(|v| v.checked_add(nf * 8))
            .and_then(|v| {
                v.checked_add(
                    self.evidence
                        .and_then(|e| e.evidence_reference())
                        .map_or(0, str::len),
                )
            })
            .ok_or(ResponseError::Budget)?;
        if count > self.limits.maximum_workspace_bytes {
            return Err(ResponseError::Budget);
        }
        let query = self.preparation.prepare(family, width, frequencies)?;
        let reused = self.factors.as_ref().is_some_and(|f| f.width == width);
        if !reused {
            let staged = Factors::prepare(query.operator, self.model, self.limits)?;
            self.factors = Some(staged);
        }
        let preparation_s = start.elapsed().as_secs_f64();
        let factors = self.factors.as_ref().expect("admitted complete factors");
        let mut voltage = Vec::with_capacity(nf);
        let mut reduced_states = keep_states.then(|| vec![Complex64::default(); n * nf]);
        let mut residual_norm = needs_residual.then(|| Vec::with_capacity(nf));
        let solve_start = Instant::now();
        let mut residual_s = 0.;
        for begin in (0..nf).step_by(self.limits.batch_size) {
            if cancelled() {
                return Err(ResponseError::Cancelled);
            }
            for (k, &frequency) in frequencies
                .iter()
                .enumerate()
                .skip(begin)
                .take(self.limits.batch_size)
            {
                voltage.push(factors.shift(frequency, &mut self.workspace)?);
                if keep_states || needs_residual {
                    factors.state(&self.workspace, &mut self.temporary, &mut self.state)?;
                }
                if let Some(norms) = &mut residual_norm {
                    let residual_start = Instant::now();
                    let evidence = self.evidence.expect("admitted residual evidence");
                    let norm = evidence.residual_norm(
                        width,
                        frequency,
                        &self.state,
                        &mut self.residual_features,
                        &mut self.residual_products,
                    )?;
                    if accuracy == AccuracyPolicy::EngineeringValidatedDomain {
                        evidence.check_guard(norm)?;
                    }
                    norms.push(norm);
                    residual_s += residual_start.elapsed().as_secs_f64();
                }
                if let Some(states) = &mut reduced_states {
                    for i in 0..n {
                        states[i * nf + k] = self.state[i];
                    }
                }
            }
        }
        let shifted_solves_s = solve_start.elapsed().as_secs_f64() - residual_s;
        let output_start = Instant::now();
        let z0 = self.model.z0();
        let current: Vec<_> = voltage
            .iter()
            .map(|&v| (Complex64::new(1., 0.) - v) / z0)
            .collect();
        let s11: Vec<_> = voltage
            .iter()
            .map(|&v| 2. * v - Complex64::new(1., 0.))
            .collect();
        if current.iter().chain(&s11).any(|&z| !finite(z)) {
            return Err(ResponseError::NonFinite);
        }
        let impedance = voltage
            .iter()
            .zip(&current)
            .map(|(&v, &i)| {
                if i.norm() <= 32. * f64::EPSILON / z0 {
                    Ok(None)
                } else {
                    divide(v, i).map(Some)
                }
            })
            .collect::<Result<Vec<_>, _>>()?;
        if cancelled() {
            return Err(ResponseError::Cancelled);
        }
        self.fresh_count = self
            .fresh_count
            .checked_add(1)
            .ok_or(ResponseError::Budget)?;
        Ok(Spectrum {
            frequencies_hz: frequencies.into(),
            voltage,
            current,
            s11,
            impedance,
            reduced_states,
            residual_norm,
            requested_accuracy: accuracy,
            frozen_empirical_domain_covered: self
                .evidence
                .is_some_and(|e| e.covers_query(width, frequencies)),
            empirical_residual_guard_passed: accuracy == AccuracyPolicy::EngineeringValidatedDomain,
            evidence_reference: self
                .evidence
                .and_then(|e| e.evidence_reference())
                .map(str::to_owned),
            fresh_solve_count: self.fresh_count,
            same_operator_factors_reused: reused,
            schur_decompositions_this_query: usize::from(!reused),
            shifted_triangular_solves: nf,
            timings: Timings {
                preparation_s,
                shifted_solves_s,
                residual_s,
                output_s: output_start.elapsed().as_secs_f64(),
                total_s: start.elapsed().as_secs_f64(),
            },
        })
    }
    pub fn close(&mut self) {
        self.preparation.close();
        self.factors = None;
        self.workspace = Vec::new();
        self.temporary = Vec::new();
        self.state = Vec::new();
        self.residual_features = Vec::new();
        self.residual_products = Vec::new();
        self.closed = true;
    }
}
