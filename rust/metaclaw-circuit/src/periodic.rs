//! Full-state periodic DAE analyses for small bounded circuits.
//!
//! The implicit steps differentiate `q(x)` itself. Their exact
//! discrete linearization is also used for Floquet and periodic small-signal
//! analyses; no compact-device storage state may be hidden from `DaeModel`.
//! A converged time grid must still be refined by its caller. These dense
//! reference algorithms do not establish RF device or physical qualification.
use crate::numerics::diagnostics::{
    ContextGuard, DiagnosticPhase, DiagnosticSession, NewtonContext,
};
use crate::numerics::{NewtonOptions, jacobian, norm, solve_newton_with_jacobian};
use crate::{DaeModel, Error, Result, TimeSource, finite};
use nalgebra::{DMatrix, DVector, linalg::Schur};
use num_complex::Complex64;
use serde::{Deserialize, Serialize};
use std::f64::consts::TAU;
#[derive(Clone, Copy, Default)]
pub(crate) struct RunDiagnostics<'a> {
    pub session: Option<&'a DiagnosticSession>,
    pub period_s: Option<f64>,
    pub grid_steps: Option<usize>,
}
impl<'a> RunDiagnostics<'a> {
    pub(crate) fn grid(
        session: Option<&'a DiagnosticSession>,
        period_s: f64,
        steps: usize,
    ) -> Self {
        Self {
            session,
            period_s: Some(period_s),
            grid_steps: Some(steps),
        }
    }
    pub(crate) fn scope(
        self,
        phase: DiagnosticPhase,
        method: IntegrationMethod,
        step_index: Option<usize>,
        time_s: Option<f64>,
        step_s: Option<f64>,
    ) -> Option<ContextGuard<'a>> {
        self.session.map(|s| {
            s.scope(NewtonContext {
                phase,
                period_s: self.period_s,
                grid_steps: self.grid_steps,
                step_index,
                time_s,
                step_s,
                integration_method: Some(method),
            })
        })
    }
    pub(crate) fn mark(
        self,
        phase: DiagnosticPhase,
        method: IntegrationMethod,
        step_index: Option<usize>,
        time_s: Option<f64>,
        step_s: Option<f64>,
    ) {
        if let Some(s) = self.session {
            s.mark(NewtonContext {
                phase,
                period_s: self.period_s,
                grid_steps: self.grid_steps,
                step_index,
                time_s,
                step_s,
                integration_method: Some(method),
            });
        }
    }
}

const HARD_DIMENSION: usize = 128;
const HARD_STEPS: usize = 65_536;
const HARD_VALUES: usize = 4_194_304;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum IntegrationMethod {
    /// Second order for nonsingular full-state charge Jacobians. Algebraic
    /// circuits require BackwardEuler or explicitly constrained trapezoidal.
    Trapezoidal,
    /// First order, with algebraic constraints imposed at each new state.
    /// Admits index-1 DAEs when the full implicit step Jacobian is nonsingular.
    BackwardEuler,
    /// Second-order differential stepping and endpoint algebraic constraints,
    /// for a declared constant charge-row subspace. Initial projection preserves
    /// charge and is recorded; rank/subspace changes refuse explicitly.
    ConstrainedTrapezoidal,
    /// Explicit second-order L-stable TR-BDF2, retaining its intermediate
    /// constrained stage and enforcing the full endpoint charge equations.
    ConstrainedTrBdf2,
    /// Full-equation second-order L-stable TR-BDF2. The TR stage and BDF
    /// endpoint retain every q/f row without charge inversion or projection.
    /// Off-manifold shooting trials use this discrete extension directly;
    /// accepted orbits require closure and fresh full state/source equations.
    TrBdf2,
}
impl IntegrationMethod {
    /// The exact stage fraction used by this implemented integrator.
    pub fn stage_fraction(self) -> Option<f64> {
        if self.is_tr_bdf2() {
            Some(trbdf2::GAMMA)
        } else {
            None
        }
    }
    pub(crate) fn is_tr_bdf2(self) -> bool {
        matches!(self, Self::ConstrainedTrBdf2 | Self::TrBdf2)
    }
}
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TimeOptions {
    pub newton: NewtonOptions,
    pub method: IntegrationMethod,
    /// Explicit physical scale per full state coordinate. Empty means unit
    /// scales for already normalized models; no unit is guessed from a value.
    pub state_scales: Vec<f64>,
    /// Explicit source/current-equation scales for dimensionless Newton norms.
    /// Empty means unit equation scales.
    pub equation_scales: Vec<f64>,
    pub maximum_dimension: usize,
    pub maximum_steps: usize,
    pub maximum_saved_values: usize,
    pub maximum_state_magnitude: f64,
    #[serde(default)]
    pub charge_rank: Option<usize>,
    /// Optional independent physical equation-output directions for the
    /// declared charge subspace. Supply symbolic incidence/storage directions
    /// when actual charge derivatives are too disparate to resolve by SVD.
    /// Each vector has one entry per full equation; this never deletes charge.
    #[serde(default)]
    pub charge_row_basis: Vec<Vec<f64>>,
    #[serde(default = "default_subspace_tolerance")]
    pub charge_subspace_tolerance: f64,
    /// Opt-in maximum norm of |A|*ulp(x) for a coordinate-quantization-limited
    /// constrained step. Acceptance requires every full Newton correction to
    /// fit one coordinate ULP; raw residuals remain visible in the trajectory.
    #[serde(default)]
    pub maximum_certified_roundoff: Option<f64>,
    /// Backing-matrix/profile storage cap for linear analyses. Streaming
    /// monodromy requires only bounded per-step workspace. Never auto-raised.
    #[serde(default = "default_linear_workspace")]
    pub maximum_linear_workspace_bytes: usize,
    /// Explicit stochastic primitive capacity. Defaults to the original64;
    /// larger composed models may opt in up to128 without dropping channels.
    #[serde(default = "default_noise_channels")]
    pub maximum_noise_channels: usize,
}
fn default_noise_channels() -> usize {
    64
}
fn default_linear_workspace() -> usize {
    HARD_VALUES * std::mem::size_of::<f64>()
}
fn default_subspace_tolerance() -> f64 {
    1e-9
}
impl Default for TimeOptions {
    fn default() -> Self {
        Self {
            newton: NewtonOptions::default(),
            method: IntegrationMethod::Trapezoidal,
            state_scales: Vec::new(),
            equation_scales: Vec::new(),
            maximum_dimension: 64,
            maximum_steps: 16_384,
            maximum_saved_values: 1_048_576,
            maximum_state_magnitude: 1e12,
            charge_rank: None,
            charge_row_basis: Vec::new(),
            charge_subspace_tolerance: default_subspace_tolerance(),
            maximum_certified_roundoff: None,
            maximum_linear_workspace_bytes: default_linear_workspace(),
            maximum_noise_channels: default_noise_channels(),
        }
    }
}
impl TimeOptions {
    fn admit(&self, dimension: usize, steps: usize) -> Result<()> {
        self.newton.validate()?;
        if dimension == 0
            || steps == 0
            || self.maximum_dimension == 0
            || self.maximum_dimension > HARD_DIMENSION
            || dimension > self.maximum_dimension
            || self.maximum_steps == 0
            || self.maximum_steps > HARD_STEPS
            || steps > self.maximum_steps
            || self.maximum_saved_values > HARD_VALUES
            || (steps + 1).checked_mul(dimension).ok_or(Error::Budget)? > self.maximum_saved_values
        {
            return Err(Error::Budget);
        }
        if !self.maximum_state_magnitude.is_finite() || self.maximum_state_magnitude <= 0. {
            return Err(Error::InvalidInput("state magnitude bound".into()));
        }
        if !self.charge_subspace_tolerance.is_finite()
            || !(1e-13..=1e-5).contains(&self.charge_subspace_tolerance)
            || self.charge_rank.is_some_and(|r| r > dimension)
            || (matches!(
                self.method,
                IntegrationMethod::ConstrainedTrapezoidal | IntegrationMethod::ConstrainedTrBdf2
            ) && self.charge_rank.is_none())
        {
            return Err(Error::InvalidInput(
                "declared charge rank/subspace tolerance".into(),
            ));
        }
        if self.maximum_linear_workspace_bytes == 0
            || self.maximum_linear_workspace_bytes > 1_073_741_824
        {
            return Err(Error::Budget);
        }
        if !(1..=128).contains(&self.maximum_noise_channels) {
            return Err(Error::Budget);
        }
        if self
            .maximum_certified_roundoff
            .is_some_and(|x| !x.is_finite() || x <= 0.)
            || (self.maximum_certified_roundoff.is_some()
                && self.method != IntegrationMethod::ConstrainedTrapezoidal)
        {
            return Err(Error::InvalidInput(
                "explicit constrained-step roundoff cap".into(),
            ));
        }
        for scales in [&self.state_scales, &self.equation_scales] {
            if !scales.is_empty() && scales.len() != dimension {
                return Err(Error::Dimension);
            }
            if scales.iter().any(|s| !s.is_finite() || *s <= 0.) {
                return Err(Error::InvalidInput("state/equation scales".into()));
            }
        }
        if !self.charge_row_basis.is_empty()
            && (self.charge_rank != Some(self.charge_row_basis.len())
                || self
                    .charge_row_basis
                    .iter()
                    .any(|v| v.len() != dimension || v.iter().any(|x| !x.is_finite())))
        {
            return Err(Error::InvalidInput("declared charge output basis".into()));
        }
        Ok(())
    }
    fn check_state(&self, state: &[f64]) -> Result<()> {
        finite(state)?;
        if state.iter().any(|v| v.abs() > self.maximum_state_magnitude) {
            return Err(Error::Budget);
        }
        Ok(())
    }
    fn state_scale(&self, i: usize) -> f64 {
        self.state_scales.get(i).copied().unwrap_or(1.)
    }
    fn equation_scale(&self, i: usize) -> f64 {
        self.equation_scales.get(i).copied().unwrap_or(1.)
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Trajectory {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub periodic_reference: Option<crate::PeriodicReferenceAdmission>,
    pub method: IntegrationMethod,
    pub start_time_s: f64,
    pub step_s: f64,
    /// Includes both interval endpoints. Every coordinate is a model state.
    pub states: Vec<Vec<f64>>,
    pub maximum_step_equation_residual: f64,
    pub nonlinear_iterations: usize,
    #[serde(default)]
    pub initial_projection: Option<InitialProjection>,
    #[serde(default)]
    pub roundoff: Option<RoundoffCertificate>,
    /// One actual intermediate state per macro step for stage-aware methods.
    /// Older/single-stage methods keep this empty; no interpolation is implied.
    #[serde(default)]
    pub stage_states: Vec<Vec<f64>>,
}
/// A linearized floating-coordinate backward-error record. It is neither an
/// interval proof for arbitrary nonlinear functions nor a physical error bound.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct RoundoffCertificate {
    pub quantization_limited_steps: usize,
    pub maximum_raw_scaled_residual: f64,
    pub maximum_coordinate_residual_bound: f64,
    pub maximum_correction_to_ulp_ratio: f64,
    pub maximum_corrected_scaled_residual: f64,
}
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct InitialProjection {
    pub supplied_state: Vec<f64>,
    pub scaled_state_change: f64,
    pub scaled_charge_change: f64,
    pub algebraic_residual: f64,
    pub declared_charge_rank: usize,
    /// Fresh execution evidence is deliberately absent from saved JSON.
    #[serde(skip)]
    pub(crate) execution: Option<projection::Execution>,
}
impl Trajectory {
    pub fn duration_s(&self) -> f64 {
        self.step_s * self.states.len().saturating_sub(1) as f64
    }
}
fn values(model: &impl DaeModel, state: &[f64]) -> Result<(Vec<f64>, Vec<f64>)> {
    let n = model.dimension();
    if state.len() != n {
        return Err(Error::Dimension);
    }
    finite(state)?;
    let mut q = vec![0.; n];
    let mut f = vec![0.; n];
    model.charge(state, &mut q)?;
    model.current(state, &mut f)?;
    finite(&q)?;
    finite(&f)?;
    Ok((q, f))
}
fn charge_increment(model: &impl DaeModel, from: &[f64], to: &[f64]) -> Result<Vec<f64>> {
    let mut delta = vec![0.; model.dimension()];
    let witness = model.charge_increment_with_witness(from, to, &mut delta)?;
    if witness.is_none() {
        model.charge_increment(from, to, &mut delta)?;
    }
    finite(&delta)?;
    let mut old = vec![0.; delta.len()];
    let mut new = vec![0.; delta.len()];
    model.charge(from, &mut old)?;
    model.charge(to, &mut new)?;
    finite(&old)?;
    finite(&new)?;
    if let Some(witness) = witness {
        witness.validate_against(&old, &new, &delta)?;
    } else {
        check_increment(&delta, &old, &new)?;
    }
    Ok(delta)
}
fn check_increment(delta: &[f64], old: &[f64], new: &[f64]) -> Result<()> {
    finite(delta)?;
    for row in 0..delta.len() {
        // The stable hook must still represent the original q(x). Permit only
        // the rounding of finite evaluations, never a model/tolerance change.
        let rounding = 16. * f64::EPSILON * (old[row].abs() + new[row].abs() + delta[row].abs());
        if (delta[row] - (new[row] - old[row])).abs() > rounding {
            return Err(Error::InvalidInput(
                "charge increment differs from original charge".into(),
            ));
        }
    }
    Ok(())
}
fn forcing(source: &impl TimeSource, time: f64, n: usize) -> Result<Vec<f64>> {
    if !time.is_finite() {
        return Err(Error::NonFinite);
    }
    let mut s = vec![0.; n];
    source.value(time, &mut s)?;
    finite(&s)?;
    Ok(s)
}
fn model_jacobian(
    model: &impl DaeModel,
    state: &[f64],
    charge: bool,
    options: &TimeOptions,
) -> Result<DMatrix<f64>> {
    let n = model.dimension();
    if let Some(entries) = model.analytic_jacobian(state)? {
        crate::derivatives::validate_entries(&entries)?;
        if entries.dimension != n {
            return Err(Error::Dimension);
        }
        let mut result = DMatrix::zeros(n, n);
        for (r, c, v) in if charge {
            entries.charge
        } else {
            entries.current
        } {
            result[(r, c)] += v;
        }
        finite(result.as_slice())?;
        return Ok(result);
    }
    let z: Vec<_> = state
        .iter()
        .enumerate()
        .map(|(i, x)| x / options.state_scale(i))
        .collect();
    let mut result = jacobian(&z, options.newton.difference_step, |z| {
        let x: Vec<_> = z
            .iter()
            .enumerate()
            .map(|(i, x)| x * options.state_scale(i))
            .collect();
        let (q, f) = values(model, &x)?;
        Ok(if charge { q } else { f })
    })?;
    for i in 0..n {
        for j in 0..n {
            result[(i, j)] /= options.state_scale(j);
        }
    }
    finite(result.as_slice())?;
    Ok(result)
}

/// Uniform implicit integration. No startup or step is omitted. Algebraic
/// states require BE or explicit constrained TR; no silent method fallback.
/// Its algebraic constraints start at the first new state: the supplied initial
/// algebraic values are not automatically a solved DC operating point.
pub fn transient(
    model: &impl DaeModel,
    source: &impl TimeSource,
    initial: &[f64],
    start_time_s: f64,
    duration_s: f64,
    steps: usize,
    options: &TimeOptions,
) -> Result<Trajectory> {
    transient_with_context(
        model,
        source,
        initial,
        start_time_s,
        duration_s,
        steps,
        options,
        None,
    )
}
#[allow(clippy::too_many_arguments)]
pub(crate) fn periodic_reference_trajectory(
    model: &impl DaeModel,
    source: &impl TimeSource,
    initial: &[f64],
    start: f64,
    period: f64,
    steps: usize,
    options: &TimeOptions,
    context: &crate::PeriodicReferenceContext,
) -> Result<Trajectory> {
    periodic_reference_trajectory_diagnostics(
        model,
        source,
        initial,
        start,
        period,
        steps,
        options,
        context,
        RunDiagnostics::default(),
    )
}
#[allow(clippy::too_many_arguments)]
pub(crate) fn periodic_reference_trajectory_diagnostics(
    model: &impl DaeModel,
    source: &impl TimeSource,
    initial: &[f64],
    start: f64,
    period: f64,
    steps: usize,
    options: &TimeOptions,
    context: &crate::PeriodicReferenceContext,
    run: RunDiagnostics<'_>,
) -> Result<Trajectory> {
    context.validate_actual(start, period, steps, options.method)?;
    if let Some(binding) = &context.physical_spectral {
        binding.validate_options(options)?;
        if source.physical_periodic_binding() != Some(binding.as_ref()) {
            return Err(Error::Unsupported(
                "finite physical reference requires its actual bound Fourier source".into(),
            ));
        }
    }
    if !matches!(
        context.purpose,
        crate::PeriodicPurpose::DrivenShooting | crate::PeriodicPurpose::DrivenContinuation
    ) {
        return Err(Error::InvalidInput(
            "periodic integration requires an actual driven-grid purpose".into(),
        ));
    }
    transient_with_context_diagnostics(
        model,
        source,
        initial,
        start,
        period,
        steps,
        options,
        Some(context),
        run,
    )
}
#[allow(clippy::too_many_arguments)]
fn transient_with_context(
    model: &impl DaeModel,
    source: &impl TimeSource,
    initial: &[f64],
    start_time_s: f64,
    duration_s: f64,
    steps: usize,
    options: &TimeOptions,
    context: Option<&crate::PeriodicReferenceContext>,
) -> Result<Trajectory> {
    transient_with_context_diagnostics(
        model,
        source,
        initial,
        start_time_s,
        duration_s,
        steps,
        options,
        context,
        RunDiagnostics::default(),
    )
}
#[allow(clippy::too_many_arguments)]
fn transient_with_context_diagnostics(
    model: &impl DaeModel,
    source: &impl TimeSource,
    initial: &[f64],
    start_time_s: f64,
    duration_s: f64,
    steps: usize,
    options: &TimeOptions,
    context: Option<&crate::PeriodicReferenceContext>,
    run: RunDiagnostics<'_>,
) -> Result<Trajectory> {
    if options.method.is_tr_bdf2() {
        return trbdf2::integrate_diagnostics(
            model,
            source,
            initial,
            start_time_s,
            duration_s,
            steps,
            options,
            context,
            run,
        );
    }
    if options.method == IntegrationMethod::ConstrainedTrapezoidal {
        return constrained::integrate_diagnostics(
            model,
            source,
            initial,
            start_time_s,
            duration_s,
            steps,
            options,
            context.map(crate::periodic_reference::ConstrainedContext::Grid),
            run,
        );
    }
    integrate_diagnostics(
        model,
        source,
        initial,
        start_time_s,
        duration_s,
        steps,
        options,
        None,
        context,
        run,
    )
}
#[derive(Debug, Serialize)]
pub struct SparseTrajectory {
    pub trajectory: Trajectory,
    pub symbolic_analyses: usize,
    pub numeric_factorizations: usize,
    pub solver_identity: &'static str,
}
#[derive(Debug, Serialize)]
pub struct SparseTransientFailure {
    pub error: String,
    pub symbolic_analyses: usize,
    pub numeric_factorizations: usize,
    pub solver_identity: &'static str,
}
/// Explicit sparse backward-Euler integration with analytic COO only. One
/// graph order is retained across all steps; failures retain actual counters.
pub fn transient_sparse(
    model: &impl DaeModel,
    source: &impl TimeSource,
    initial: &[f64],
    start_time_s: f64,
    duration_s: f64,
    steps: usize,
    options: &TimeOptions,
) -> std::result::Result<SparseTrajectory, SparseTransientFailure> {
    let symbolic = std::cell::RefCell::new(None::<crate::sparse::SymbolicAnalysis>);
    let result = (|| -> Result<Trajectory> {
        if options.method != IntegrationMethod::BackwardEuler {
            return Err(Error::Unsupported(
                "sparse transient requires explicit backward Euler".into(),
            ));
        }
        options.admit(model.dimension(), steps)?;
        if initial.len() != model.dimension() {
            return Err(Error::Dimension);
        }
        let Some(entries) = model.analytic_jacobian(initial)? else {
            return Err(Error::Unsupported(
                "sparse transient requires analytic charge/current COO".into(),
            ));
        };
        crate::derivatives::validate_entries(&entries)?;
        if entries.dimension != model.dimension() {
            return Err(Error::Dimension);
        }
        integrate(
            model,
            source,
            initial,
            start_time_s,
            duration_s,
            steps,
            options,
            Some(&symbolic),
            None,
        )
    })();
    let owner = symbolic.into_inner();
    let analyses = owner.as_ref().map_or(0, |s| s.analysis_count);
    let factors = owner.as_ref().map_or(0, |s| s.factorization_count);
    match result {
        Ok(trajectory) => Ok(SparseTrajectory {
            trajectory,
            symbolic_analyses: analyses,
            numeric_factorizations: factors,
            solver_identity: crate::sparse::SOLVER_ID,
        }),
        Err(error) => Err(SparseTransientFailure {
            error: error.to_string(),
            symbolic_analyses: analyses,
            numeric_factorizations: factors,
            solver_identity: crate::sparse::SOLVER_ID,
        }),
    }
}
#[allow(clippy::too_many_arguments)]
fn integrate(
    model: &impl DaeModel,
    source: &impl TimeSource,
    initial: &[f64],
    start_time_s: f64,
    duration_s: f64,
    steps: usize,
    options: &TimeOptions,
    symbolic: Option<&std::cell::RefCell<Option<crate::sparse::SymbolicAnalysis>>>,
    context: Option<&crate::PeriodicReferenceContext>,
) -> Result<Trajectory> {
    integrate_diagnostics(
        model,
        source,
        initial,
        start_time_s,
        duration_s,
        steps,
        options,
        symbolic,
        context,
        RunDiagnostics::default(),
    )
}
#[allow(clippy::too_many_arguments)]
fn integrate_diagnostics(
    model: &impl DaeModel,
    source: &impl TimeSource,
    initial: &[f64],
    start_time_s: f64,
    duration_s: f64,
    steps: usize,
    options: &TimeOptions,
    symbolic: Option<&std::cell::RefCell<Option<crate::sparse::SymbolicAnalysis>>>,
    context: Option<&crate::PeriodicReferenceContext>,
    run: RunDiagnostics<'_>,
) -> Result<Trajectory> {
    let periodic_reference = crate::periodic_reference::admit_grid(
        model,
        context,
        start_time_s,
        duration_s,
        steps,
        options.method,
    )?;
    let n = model.dimension();
    options.admit(n, steps)?;
    if initial.len() != n {
        return Err(Error::Dimension);
    }
    options.check_state(initial)?;
    if !start_time_s.is_finite()
        || !duration_s.is_finite()
        || duration_s <= 0.
        || !(start_time_s + duration_s).is_finite()
    {
        return Err(Error::InvalidInput(
            "finite positive integration interval".into(),
        ));
    }
    let h = duration_s / steps as f64;
    if h <= 0. || start_time_s + h == start_time_s {
        return Err(Error::InvalidInput(
            "unrepresentable integration step".into(),
        ));
    }
    let mut states = Vec::with_capacity(steps + 1);
    states.push(initial.to_vec());
    let (_, mut f_old) = values(model, initial)?;
    let mut s_old = forcing(source, start_time_s, n)?;
    let mut maximum_step_equation_residual = 0_f64;
    let mut nonlinear_iterations = 0;
    for step in 0..steps {
        let _diagnostic_scope = run.scope(
            DiagnosticPhase::ImplicitEndpoint,
            options.method,
            Some(step),
            Some(start_time_s + (step + 1) as f64 * h),
            Some(h),
        );
        if options.method == IntegrationMethod::Trapezoidal
            && !model_jacobian(model, states.last().expect("state"), true, options)?
                .lu()
                .is_invertible()
        {
            return Err(Error::Unsupported(
                "trapezoidal algebraic states; select backward Euler".into(),
            ));
        }
        let s = forcing(source, start_time_s + (step + 1) as f64 * h, n)?;
        let residual = |x: &[f64]| -> Result<Vec<f64>> {
            options.check_state(x)?;
            let (_, f) = values(model, x)?;
            let charge = charge_increment(model, states.last().expect("state"), x)?;
            Ok((0..n)
                .map(|i| {
                    charge[i] / h
                        + match options.method {
                            IntegrationMethod::Trapezoidal
                            | IntegrationMethod::ConstrainedTrapezoidal
                            | IntegrationMethod::ConstrainedTrBdf2
                            | IntegrationMethod::TrBdf2 => {
                                0.5 * (f[i] + f_old[i] - s[i] - s_old[i])
                            }
                            IntegrationMethod::BackwardEuler => f[i] - s[i],
                        }
                })
                .collect())
        };
        let guess: Vec<_> = states
            .last()
            .expect("initial state")
            .iter()
            .enumerate()
            .map(|(i, x)| x / options.state_scale(i))
            .collect();
        let scaled_residual = |z: &[f64]| {
            let x: Vec<_> = z
                .iter()
                .enumerate()
                .map(|(i, x)| x * options.state_scale(i))
                .collect();
            let mut r = residual(&x)?;
            for (i, v) in r.iter_mut().enumerate() {
                *v /= options.equation_scale(i);
            }
            Ok(r)
        };
        let solution = if let Some(symbolic) = symbolic {
            crate::numerics::solve_newton_with_step(
                &guess,
                &options.newton,
                scaled_residual,
                |z, rhs| {
                    let x = z
                        .iter()
                        .enumerate()
                        .map(|(i, v)| v * options.state_scale(i))
                        .collect::<Vec<_>>();
                    let Some(entries) = model.analytic_jacobian(&x)? else {
                        return Err(Error::Unsupported(
                            "sparse transient requires analytic charge/current COO".into(),
                        ));
                    };
                    crate::derivatives::validate_entries(&entries)?;
                    if entries.dimension != n {
                        return Err(Error::Dimension);
                    }
                    let numeric = entries
                        .charge
                        .into_iter()
                        .map(|(r, c, v)| (r, c, v / h))
                        .chain(entries.current)
                        .map(|(r, c, v)| {
                            (
                                r,
                                c,
                                Complex64::new(
                                    v * options.state_scale(c) / options.equation_scale(r),
                                    0.,
                                ),
                            )
                        })
                        .collect::<Vec<_>>();
                    let mut owner = symbolic.borrow_mut();
                    if owner.is_none() {
                        *owner = Some(crate::sparse::SymbolicAnalysis::analyze(
                            n,
                            &numeric.iter().map(|&(r, c, _)| (r, c)).collect::<Vec<_>>(),
                        )?);
                    }
                    let factor = owner
                        .as_mut()
                        .expect("persistent sparse time owner")
                        .factorize(&numeric)?;
                    let solved = factor.solve(
                        &rhs.iter()
                            .map(|&v| Complex64::new(v, 0.))
                            .collect::<Vec<_>>(),
                    )?;
                    if solved.iter().any(|v| v.im != 0.) {
                        return Err(Error::NonFinite);
                    }
                    Ok(solved.iter().map(|v| v.re).collect())
                },
            )?
        } else {
            crate::numerics::solve_newton_with_jacobian_diagnostics(
                &guess,
                &options.newton,
                scaled_residual,
                |z| {
                    let x = z
                        .iter()
                        .enumerate()
                        .map(|(i, v)| v * options.state_scale(i))
                        .collect::<Vec<_>>();
                    let Some(entries) = model.analytic_jacobian(&x)? else {
                        return jacobian(z, options.newton.difference_step, scaled_residual);
                    };
                    crate::derivatives::validate_entries(&entries)?;
                    if entries.dimension != n {
                        return Err(Error::Dimension);
                    }
                    let mut result = DMatrix::zeros(n, n);
                    for (r, c, v) in entries.charge {
                        result[(r, c)] += v / h;
                    }
                    let factor = match options.method {
                        IntegrationMethod::Trapezoidal
                        | IntegrationMethod::ConstrainedTrapezoidal
                        | IntegrationMethod::ConstrainedTrBdf2
                        | IntegrationMethod::TrBdf2 => 0.5,
                        IntegrationMethod::BackwardEuler => 1.,
                    };
                    for (r, c, v) in entries.current {
                        result[(r, c)] += factor * v;
                    }
                    for r in 0..n {
                        for c in 0..n {
                            result[(r, c)] =
                                result[(r, c)] * options.state_scale(c) / options.equation_scale(r);
                        }
                    }
                    finite(result.as_slice())?;
                    Ok(result)
                },
                run.session,
            )?
        };
        let state: Vec<_> = solution
            .state
            .iter()
            .enumerate()
            .map(|(i, x)| x * options.state_scale(i))
            .collect();
        // Check the original equations again; Newton's iteration residual is
        // not substituted for this independently evaluated step residual.
        let checked = residual(&state)?;
        maximum_step_equation_residual = maximum_step_equation_residual.max(norm(&checked));
        nonlinear_iterations += solution.iterations;
        let (_, f) = values(model, &state)?;
        f_old = f;
        s_old = s;
        states.push(state);
    }
    if options.method == IntegrationMethod::Trapezoidal
        && !model_jacobian(model, states.last().expect("state"), true, options)?
            .lu()
            .is_invertible()
    {
        return Err(Error::Unsupported("trapezoidal charge rank changed".into()));
    }
    Ok(Trajectory {
        periodic_reference,
        method: options.method,
        start_time_s,
        step_s: h,
        states,
        maximum_step_equation_residual,
        nonlinear_iterations,
        initial_projection: None,
        roundoff: None,
        stage_states: Vec::new(),
    })
}

mod constrained;
mod domain;
mod linear;
mod network_noise;
mod noise;
mod noise_model;
mod projection;
pub(crate) use noise_model::validate_psd as validate_noise_psd;
mod oscillator_noise;
mod prepared;
mod shooting;
mod termination_noise;
mod trbdf2;

pub use domain::{
    SampledOperatingDomain, sampled_operating_domain, sampled_trajectory_operating_domain,
    visit_nonuniform_samples, visit_trajectory_samples,
};
pub use linear::{FloquetResult, PeriodicResponse, floquet, periodic_small_signal};
pub use network_noise::{NetworkNoise, ScaledNoise};
pub use noise::{
    AdditiveWhiteNoise, NoiseSource, PeriodicNoise, PhaseDiffusion, autonomous_phase_diffusion,
    periodic_noise,
};
pub use noise_model::{CyclostationaryNoiseResult, NoiseModel, cyclostationary_noise};
pub use oscillator_noise::{OscillatorNoiseResult, autonomous_phase_noise};
pub use prepared::{PeriodicLinearStatistics, PreparedPeriodicLinearization};
pub use shooting::{
    PeriodicOrbit, ShootingOptions, autonomous_pss, driven_pss, driven_pss_observed,
};
/// Fresh full-equation, source and intermediate-stage readback without
/// allocating a prepared variational operator.
pub fn validate_periodic_orbit(
    model: &impl DaeModel,
    orbit: &PeriodicOrbit,
    options: &TimeOptions,
) -> Result<()> {
    shooting::validate_orbit(model, orbit, options)
}
pub use termination_noise::TerminatedNoise;
