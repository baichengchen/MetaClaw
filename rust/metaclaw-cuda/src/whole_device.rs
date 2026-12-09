//! Reduced-only CUDA harmonic response; disjoint from Direct time stepping.
//! All matrices remain complex128 and retain every off-diagonal coupling.
mod blas;
use metaclaw_contracts::{ApiError, ErrorCode};
use metaclaw_harp::whole_device::{
    accuracy::FrozenEvidence,
    electric::ElectricPlan,
    preparation::AffineCoefficients,
    response::{AccuracyPolicy, Complex64, Spectrum, Timings},
};
use std::{path::Path, time::Instant};
fn error(message: impl Into<String>) -> ApiError {
    ApiError::new(ErrorCode::InvalidInput, message)
}
fn mapped(e: impl core::fmt::Debug) -> ApiError {
    error(format!("whole-device admission: {e:?}"))
}
#[derive(Clone, Copy, Debug)]
pub enum Mode {
    Full,
    Electric { electric_rank: usize },
}
#[derive(Clone, Copy, Debug)]
pub struct Limits {
    pub batch_size: usize,
    pub maximum_device_bytes: usize,
    pub maximum_host_bytes: usize,
}
impl Default for Limits {
    fn default() -> Self {
        Self {
            batch_size: 32,
            maximum_device_bytes: 256 * 1024 * 1024,
            maximum_host_bytes: 256 * 1024 * 1024,
        }
    }
}
pub struct GpuSpectrum {
    pub response: Spectrum,
    pub dense_factorizations: usize,
    pub dense_solves: usize,
    pub factor_dimension: usize,
    pub batch_size: usize,
    pub cublas_version: i32,
    pub owned_device_bytes: usize,
    pub host_batch_assembly_s: f64,
    pub host_state_recovery_and_voltage_s: f64,
    /// Current slice assembles matrices, validates LU pivots, recovers magnetic
    /// states and computes outputs on the host. No CPU solve/fallback is used.
    pub numerical_scope: &'static str,
}
/// Resident reduced-only owner, no full-grid arrays or basis. CUDA LU uses the
/// same arena/fence mechanism as Direct while keeping its own disjoint context.
/// A failed native operation poisons this session; explicit close is required.
pub struct OnlineSession<'a> {
    model: &'a AffineCoefficients,
    evidence: Option<&'a FrozenEvidence<'a>>,
    electric: Option<ElectricPlan<'a>>,
    lu: Option<blas::LuBatch>,
    limits: Limits,
    fresh_count: u64,
    poisoned: bool,
    mass: Vec<f64>,
    loss: Vec<f64>,
    residual_features: Vec<Complex64>,
    residual_products: Vec<Complex64>,
    batch: usize,
}
impl<'a> OnlineSession<'a> {
    pub fn new(
        model: &'a AffineCoefficients,
        evidence: Option<&'a FrozenEvidence<'a>>,
        mode: Mode,
        limits: Limits,
        library: &Path,
        device: i32,
    ) -> Result<Self, ApiError> {
        if let Some(e) = evidence {
            e.check_owner(model).map_err(mapped)?;
        }
        if limits.batch_size == 0
            || limits.batch_size > 16384
            || limits.maximum_device_bytes > 512 * 1024 * 1024
            || limits.maximum_host_bytes > 512 * 1024 * 1024
            || limits.maximum_host_bytes == 0
        {
            return Err(error("reduced CUDA limits"));
        }
        if !library.is_absolute() || !library.is_file() {
            return Err(error("explicit installed cuBLAS library required"));
        }
        let electric = match mode {
            Mode::Full => None,
            Mode::Electric { electric_rank } => Some(
                ElectricPlan::prepare(model, electric_rank, limits.maximum_host_bytes)
                    .map_err(mapped)?,
            ),
        };
        let dimension = electric
            .as_ref()
            .map_or(model.rank(), ElectricPlan::electric_rank);
        // Original4 matrices/vectors per frequency admission, plus an explicit
        //4MiB library workspace and the actual pointer/pivot/info allocations.
        let per_frequency = 64 * dimension * dimension + 64 * model.rank();
        let batch = limits
            .batch_size
            .min(limits.maximum_device_bytes.saturating_sub(4 * 1024 * 1024) / per_frequency);
        if batch == 0 {
            return Err(error("reduced CUDA batch budget"));
        }
        let host_base = 128 * model.rank() * model.rank()
            + batch * (dimension * dimension + dimension) * 64
            + (1 + 5 * model.rank()) * 32;
        if host_base > limits.maximum_host_bytes {
            return Err(error("reduced CUDA host staging budget"));
        }
        let lu = blas::LuBatch::new(
            library,
            device,
            dimension,
            batch,
            limits.maximum_device_bytes,
        )?;
        let n = model.rank();
        Ok(Self {
            model,
            evidence,
            electric,
            lu: Some(lu),
            limits,
            fresh_count: 0,
            poisoned: false,
            mass: vec![0.; dimension * dimension],
            loss: vec![0.; dimension * dimension],
            residual_features: vec![Complex64::default(); 1 + 5 * n],
            residual_products: vec![Complex64::default(); 1 + 5 * n],
            batch,
        })
    }
    pub fn fresh_solve_count(&self) -> u64 {
        self.fresh_count
    }
    pub fn allocated_device_bytes(&self) -> usize {
        self.lu.as_ref().map_or(0, blas::LuBatch::allocated_bytes)
    }
    #[allow(clippy::too_many_arguments)]
    pub fn evaluate(
        &mut self,
        family: &str,
        width: f64,
        frequencies: &[f64],
        policy: AccuracyPolicy,
        keep_states: bool,
        residual: bool,
        mut cancelled: impl FnMut() -> bool,
    ) -> Result<GpuSpectrum, ApiError> {
        let start = Instant::now();
        if self.poisoned || self.lu.is_none() {
            return Err(error("reduced CUDA session closed or poisoned"));
        }
        if cancelled() {
            return Err(error("reduced CUDA query cancelled"));
        }
        self.model
            .check_query(family, width, frequencies)
            .map_err(mapped)?;
        if policy == AccuracyPolicy::CertifiedPointwise {
            return Err(error("pointwise certificate unavailable"));
        }
        let needs_residual = residual || policy == AccuracyPolicy::EngineeringValidatedDomain;
        if needs_residual && self.evidence.is_none() {
            return Err(error("residual evidence required"));
        }
        if policy == AccuracyPolicy::EngineeringValidatedDomain {
            self.evidence
                .expect("checked evidence")
                .check_domain(width, frequencies)
                .map_err(mapped)?;
        }
        let n = self.model.rank();
        let nf = frequencies.len();
        let d = self
            .electric
            .as_ref()
            .map_or(n, ElectricPlan::electric_rank);
        let bytes =
            128 * n * n + self.batch * (d * d + d) * 64 + (1 + 5 * n) * 32 + nf * (128 + 16 * n);
        if bytes > self.limits.maximum_host_bytes {
            return Err(error("reduced CUDA output/staging budget"));
        }
        if let Some(e) = &self.electric {
            e.assemble_into(width, &mut self.mass, &mut self.loss)
                .map_err(mapped)?;
        } else {
            self.model
                .assemble_into(width, &mut self.mass, &mut self.loss)
                .map_err(mapped)?;
        }
        let preparation_s = start.elapsed().as_secs_f64();
        let mut voltage = Vec::with_capacity(nf);
        let mut states = keep_states.then(|| vec![Complex64::default(); n * nf]);
        let mut norms = needs_residual.then(|| Vec::with_capacity(nf));
        let mut state = vec![Complex64::default(); n];
        let mut solve_s = 0.;
        let mut residual_s = 0.;
        let mut assembly_s = 0.;
        let mut recovery_s = 0.;
        for begin in (0..nf).step_by(self.batch) {
            if cancelled() {
                return Err(error("reduced CUDA query cancelled after completed batch"));
            }
            let stop = (begin + self.batch).min(nf);
            let count = stop - begin;
            let assembly_start = Instant::now();
            let mut matrices = Vec::with_capacity(d * d * count);
            let mut rhs = Vec::with_capacity(d * count);
            for &f in &frequencies[begin..stop] {
                let omega = core::f64::consts::TAU * f;
                for j in 0..d {
                    for i in 0..d {
                        let k = i * d + j;
                        let value = if let Some(e) = &self.electric {
                            Complex64::new(
                                -omega * omega * self.mass[k] + e.stiffness()[k],
                                omega * self.loss[k],
                            )
                        } else {
                            Complex64::new(
                                -self.model.skew()[k]
                                    + self.loss[k]
                                    + self.model.terminal()[i] * self.model.terminal()[j]
                                        / self.model.z0(),
                                omega * self.mass[k],
                            )
                        };
                        matrices.push(value);
                    }
                }
                for &b in &self.model.terminal()[..d] {
                    rhs.push(if self.electric.is_some() {
                        Complex64::new(0., omega * b / self.model.z0())
                    } else {
                        Complex64::new(b / self.model.z0(), 0.)
                    });
                }
            }
            let before = Instant::now();
            assembly_s += assembly_start.elapsed().as_secs_f64();
            self.poisoned = true;
            let solved = self
                .lu
                .as_mut()
                .expect("owned LU")
                .solve(&matrices, &rhs, count)?;
            self.poisoned = false;
            solve_s += before.elapsed().as_secs_f64();
            let recovery_start = Instant::now();
            let previous_residual_s = residual_s;
            for k in 0..count {
                state[..d].copy_from_slice(&solved[k * d..(k + 1) * d]);
                if let Some(e) = &self.electric {
                    let omega = core::f64::consts::TAU * frequencies[begin + k];
                    for i in 0..e.magnetic_rank() {
                        let value = e.transfer()[i * d..(i + 1) * d]
                            .iter()
                            .zip(&state[..d])
                            .fold(Complex64::default(), |a, (&b, &c)| a + b * c);
                        state[d + i] = Complex64::new(-value.im / omega, value.re / omega);
                    }
                }
                if state.iter().any(|z| !z.re.is_finite() || !z.im.is_finite()) {
                    return Err(error("nonfinite recovered CUDA state"));
                }
                voltage.push(
                    state
                        .iter()
                        .zip(self.model.terminal())
                        .fold(Complex64::default(), |a, (&b, &c)| a + b * c),
                );
                if let Some(output) = &mut states {
                    for i in 0..n {
                        output[i * nf + begin + k] = state[i];
                    }
                }
                if let Some(norms) = &mut norms {
                    let before = Instant::now();
                    let evidence = self.evidence.expect("admitted evidence");
                    let norm = evidence
                        .residual_norm(
                            width,
                            frequencies[begin + k],
                            &state,
                            &mut self.residual_features,
                            &mut self.residual_products,
                        )
                        .map_err(mapped)?;
                    if policy == AccuracyPolicy::EngineeringValidatedDomain {
                        evidence.check_guard(norm).map_err(mapped)?;
                    }
                    norms.push(norm);
                    residual_s += before.elapsed().as_secs_f64();
                }
            }
            recovery_s +=
                recovery_start.elapsed().as_secs_f64() - (residual_s - previous_residual_s);
        }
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
        let impedance: Vec<_> = voltage
            .iter()
            .zip(&current)
            .map(|(&v, &i)| {
                if i.norm() <= 32. * f64::EPSILON / z0 {
                    None
                } else {
                    Some(v / i)
                }
            })
            .collect();
        if voltage
            .iter()
            .chain(&current)
            .chain(&s11)
            .chain(impedance.iter().flatten())
            .any(|z| !z.re.is_finite() || !z.im.is_finite())
        {
            return Err(error("nonfinite CUDA response"));
        }
        if cancelled() {
            return Err(error("reduced CUDA query cancelled before publication"));
        }
        self.fresh_count = self
            .fresh_count
            .checked_add(1)
            .ok_or_else(|| error("counter overflow"))?;
        let lu = self.lu.as_ref().expect("live owner");
        Ok(GpuSpectrum {
            response: Spectrum {
                frequencies_hz: frequencies.into(),
                voltage,
                current,
                s11,
                impedance,
                reduced_states: states,
                residual_norm: norms,
                requested_accuracy: policy,
                frozen_empirical_domain_covered: self
                    .evidence
                    .is_some_and(|e| e.covers_query(width, frequencies)),
                empirical_residual_guard_passed: policy
                    == AccuracyPolicy::EngineeringValidatedDomain,
                evidence_reference: self
                    .evidence
                    .and_then(|e| e.evidence_reference())
                    .map(str::to_owned),
                fresh_solve_count: self.fresh_count,
                same_operator_factors_reused: false,
                schur_decompositions_this_query: 0,
                shifted_triangular_solves: 0,
                timings: Timings {
                    preparation_s,
                    shifted_solves_s: solve_s,
                    residual_s,
                    output_s: output_start.elapsed().as_secs_f64(),
                    total_s: start.elapsed().as_secs_f64(),
                },
            },
            dense_factorizations: nf,
            dense_solves: nf,
            factor_dimension: d,
            batch_size: self.batch,
            cublas_version: lu.version(),
            owned_device_bytes: lu.allocated_bytes(),
            host_batch_assembly_s: assembly_s,
            host_state_recovery_and_voltage_s: recovery_s,
            numerical_scope: "complex128 CUDA pivoted LU and solves; CPU assembly, pivot admission, magnetic recovery, QR residual and output extraction; no CPU solve fallback",
        })
    }
    pub fn close(mut self) -> Result<(), ApiError> {
        if let Some(lu) = self.lu.take() {
            lu.close()?;
        }
        Ok(())
    }
}
