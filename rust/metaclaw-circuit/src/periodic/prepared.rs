//! Reusable full-state variational operator and periodic complex forcing.
use super::{
    linear::{LinearStep, equation_relative_error, linear_steps},
    *,
};
use nalgebra::{Dyn, LU};

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct PeriodicLinearStatistics {
    pub variational_builds: usize,
    pub variational_steps: usize,
    pub boundary_factorizations: usize,
    pub right_hand_sides: usize,
    pub matrix_workspace_bytes: usize,
}
/// Immutable model + freshly equation-bound orbit. Frequency changes refactor
/// only the Floquet boundary; independent and modulated sources reuse all steps.
pub struct PreparedPeriodicLinearization<'a, M: DaeModel> {
    model: &'a M,
    orbit: &'a PeriodicOrbit,
    steps: Vec<LinearStep>,
    monodromy: DMatrix<f64>,
    boundary: Option<BoundaryFactor>,
    statistics: PeriodicLinearStatistics,
    workspace_cap: usize,
}
struct BoundaryFactor {
    frequency: f64,
    matrix: DMatrix<Complex64>,
    lu: LU<Complex64, Dyn, Dyn>,
}
fn complex(matrix: &DMatrix<f64>) -> DMatrix<Complex64> {
    matrix.map(|v| Complex64::new(v, 0.))
}
impl<'a, M: DaeModel> PreparedPeriodicLinearization<'a, M> {
    pub fn new(model: &'a M, orbit: &'a PeriodicOrbit, options: &TimeOptions) -> Result<Self> {
        if orbit
            .trajectory
            .periodic_reference
            .as_ref()
            .is_some_and(|a| a.context.physical_spectral.is_some())
        {
            return Err(Error::Unsupported("finite physical periodic reference/v1 does not admit PAC/noise without independent C/G and sideband coverage".into()));
        }
        let steps = linear_steps(model, orbit, options)?;
        let n = model.dimension();
        let mut monodromy = DMatrix::identity(n, n);
        for step in &steps {
            monodromy = &step.transition * monodromy;
        }
        finite(monodromy.as_slice())?;
        let statistics = PeriodicLinearStatistics {
            variational_builds: 1,
            variational_steps: steps.len(),
            matrix_workspace_bytes: super::linear::workspace_bytes(
                n,
                steps.len(),
                orbit.trajectory.method,
            )?,
            ..Default::default()
        };
        Ok(Self {
            model,
            orbit,
            steps,
            monodromy,
            boundary: None,
            statistics,
            workspace_cap: options.maximum_linear_workspace_bytes,
        })
    }
    pub fn statistics(&self) -> &PeriodicLinearStatistics {
        &self.statistics
    }
    pub(super) fn steps(&self) -> &[LinearStep] {
        &self.steps
    }
    pub(super) fn monodromy(&self) -> &DMatrix<f64> {
        &self.monodromy
    }
    pub fn response(
        &mut self,
        excitation: &[Complex64],
        offset_hz: f64,
        sidebands: &[i32],
    ) -> Result<PeriodicResponse> {
        if excitation.len() != self.model.dimension() {
            return Err(Error::Dimension);
        }
        let profile = vec![excitation.to_vec(); self.steps.len() + 1];
        self.modulated_response(&profile, offset_hz, sidebands)
    }
    /// Samples of b(t) in b(t)*exp(+j2pi offset*t), including both period
    /// endpoints. Its time-varying injection is differentiated independently
    /// from the circuit's full stored/internal state.
    pub fn modulated_response(
        &mut self,
        profile: &[Vec<Complex64>],
        offset_hz: f64,
        sidebands: &[i32],
    ) -> Result<PeriodicResponse> {
        let stages = if self.orbit.trajectory.method.is_tr_bdf2() {
            let first = profile.first().ok_or(Error::Dimension)?;
            if profile.iter().any(|p| p != first) {
                return Err(Error::Unsupported(
                    "stage-aware periodic modulation requires actual intermediate samples".into(),
                ));
            }
            vec![first.clone(); self.steps.len()]
        } else {
            Vec::new()
        };
        self.modulated_response_staged(profile, &stages, offset_hz, sidebands)
    }
    /// Actual intermediate injection samples for a stage-aware method. No
    /// interpolation between endpoints can substitute for device noise/state.
    pub fn modulated_response_staged(
        &mut self,
        profile: &[Vec<Complex64>],
        stage_profile: &[Vec<Complex64>],
        offset_hz: f64,
        sidebands: &[i32],
    ) -> Result<PeriodicResponse> {
        let n = self.model.dimension();
        let count = self.steps.len();
        let h = self.orbit.trajectory.step_s;
        if profile.len() != count + 1 || profile.iter().any(|v| v.len() != n) {
            return Err(Error::Dimension);
        }
        let staged = self.orbit.trajectory.method.is_tr_bdf2();
        let buffers = (count + 1)
            .checked_add(if staged { count } else { 0 })
            .and_then(|v| v.checked_mul(n))
            .and_then(|v| v.checked_mul(8 * std::mem::size_of::<Complex64>()))
            .ok_or(Error::Budget)?;
        if self
            .statistics
            .matrix_workspace_bytes
            .checked_add(buffers)
            .ok_or(Error::Budget)?
            > self.workspace_cap
        {
            return Err(Error::Budget);
        }
        if (staged && (stage_profile.len() != count || stage_profile.iter().any(|p| p.len() != n)))
            || (!staged && !stage_profile.is_empty())
        {
            return Err(Error::Dimension);
        }
        if stage_profile
            .iter()
            .flatten()
            .any(|z| !z.re.is_finite() || !z.im.is_finite())
        {
            return Err(Error::NonFinite);
        }
        if profile
            .iter()
            .flatten()
            .any(|v| !v.re.is_finite() || !v.im.is_finite())
            || !offset_hz.is_finite()
        {
            return Err(Error::NonFinite);
        }
        if sidebands.is_empty()
            || sidebands.len() > 257
            || sidebands
                .iter()
                .enumerate()
                .any(|(i, k)| sidebands[..i].contains(k))
            || sidebands
                .iter()
                .any(|k| k.unsigned_abs() as usize >= count / 2)
            || offset_hz.abs() * h >= 0.5
            || sidebands
                .iter()
                .any(|k| (offset_hz + *k as f64 / self.orbit.period_s).abs() * h >= 0.5)
        {
            return Err(Error::InvalidInput(
                "modulated PAC sidebands/Nyquist".into(),
            ));
        }
        let mut frequencies = vec![offset_hz];
        frequencies.extend(
            sidebands
                .iter()
                .map(|k| offset_hz + *k as f64 / self.orbit.period_s),
        );
        self.model.admit_frequencies(&frequencies)?;
        let endpoints = profile[0]
            .iter()
            .zip(&profile[count])
            .map(|(a, b)| (*a - *b).norm_sqr())
            .sum::<f64>()
            .sqrt();
        let profile_scale = profile.iter().flatten().fold(0_f64, |a, b| a.max(b.norm()));
        if endpoints > 1e-10 * profile_scale.max(f64::MIN_POSITIVE) {
            return Err(Error::InvalidInput(
                "nonperiodic modulation coupling".into(),
            ));
        }
        if self.orbit.autonomous
            && (std::f64::consts::PI * offset_hz * self.orbit.period_s)
                .sin()
                .abs()
                < 1e-7
        {
            return Err(Error::Unsupported(
                "autonomous neutral-mode PAC pole; use phase noise".into(),
            ));
        }
        let phase = |t: f64| Complex64::from_polar(1., TAU * offset_hz * t);
        let forcing = |i: usize, step: &LinearStep| {
            let intermediate = if staged {
                Some(
                    DVector::from_column_slice(&stage_profile[i])
                        * phase((i as f64 + super::trbdf2::GAMMA) * h),
                )
            } else {
                None
            };
            step.forcing(
                &(DVector::from_column_slice(&profile[i]) * phase(i as f64 * h)),
                &(DVector::from_column_slice(&profile[i + 1]) * phase((i + 1) as f64 * h)),
                intermediate.as_ref(),
            )
        };
        let mut driven = DVector::zeros(n);
        for (i, step) in self.steps.iter().enumerate() {
            driven = complex(&step.transition) * driven + complex(&step.force) * forcing(i, step)?;
        }
        if self
            .boundary
            .as_ref()
            .is_none_or(|boundary| boundary.frequency != offset_hz)
        {
            let matrix =
                DMatrix::identity(n, n) * phase(self.orbit.period_s) - complex(&self.monodromy);
            let lu = matrix.clone().lu();
            if !lu.is_invertible() {
                return Err(Error::Singular);
            }
            self.boundary = Some(BoundaryFactor {
                frequency: offset_hz,
                matrix,
                lu,
            });
            self.statistics.boundary_factorizations += 1;
        }
        self.statistics.right_hand_sides += 1;
        let BoundaryFactor { matrix, lu, .. } = self.boundary.as_ref().ok_or(Error::Singular)?;
        let initial = lu.solve(&driven).ok_or(Error::Singular)?;
        let residual = matrix * &initial - &driven;
        let relative = residual.norm()
            / (matrix.norm() * initial.norm() + driven.norm()).max(f64::MIN_POSITIVE);
        if !relative.is_finite()
            || initial
                .iter()
                .any(|v| !v.re.is_finite() || !v.im.is_finite())
        {
            return Err(Error::NonFinite);
        }
        if relative > 1e-9 {
            return Err(Error::NonConverged {
                stage: "prepared PAC Floquet boundary".into(),
                residual: relative,
            });
        }
        let mut state = initial.clone();
        let mut history = vec![state.as_slice().to_vec()];
        let mut stage_history = Vec::new();
        let mut max_error = 0_f64;
        for (i, step) in self.steps.iter().enumerate() {
            let force = forcing(i, step)?;
            if let Some(stage) = &step.stage {
                let old_source = DVector::from_column_slice(&profile[i]) * phase(i as f64 * h);
                let stage_source = DVector::from_column_slice(&stage_profile[i])
                    * phase((i as f64 + super::trbdf2::GAMMA) * h);
                let intermediate = complex(&stage.transition) * &state
                    + complex(&stage.old_force) * &old_source
                    + complex(&stage.stage_force) * &stage_source;
                let lhs = complex(&stage.left) * &intermediate;
                let rhs = complex(&stage.right) * &state;
                let source = complex(&stage.source_maps.0) * old_source
                    + complex(&stage.source_maps.1) * stage_source;
                let stage_error = (&lhs - &rhs - &source).norm()
                    / (lhs.norm() + rhs.norm() + source.norm()).max(f64::MIN_POSITIVE);
                if !stage_error.is_finite() || stage_error > 1e-9 {
                    return Err(Error::NonConverged {
                        stage: "PAC actual intermediate charge/current equations".into(),
                        residual: stage_error,
                    });
                }
                max_error = max_error.max(stage_error);
                stage_history.push(intermediate.as_slice().to_vec());
            }
            let next = complex(&step.transition) * &state + complex(&step.force) * &force;
            max_error = max_error.max(equation_relative_error(step, &state, &next, &force)?);
            state = next;
            history.push(state.as_slice().to_vec());
        }
        let closure = (&state - &initial * phase(self.orbit.period_s)).norm()
            / (state.norm() + initial.norm()).max(f64::MIN_POSITIVE);
        if !closure.is_finite() {
            return Err(Error::NonFinite);
        }
        if closure > 1e-8 {
            return Err(Error::NonConverged {
                stage: "modulated PAC Bloch closure".into(),
                residual: closure,
            });
        }
        let mut outputs = Vec::with_capacity(sidebands.len());
        for &order in sidebands {
            let frequency = offset_hz + order as f64 / self.orbit.period_s;
            let mut value = vec![Complex64::default(); n];
            for (i, x) in history.iter().enumerate() {
                let weight = if i == 0 || i == count { 0.5 } else { 1. };
                let coefficient =
                    Complex64::from_polar(weight / count as f64, -TAU * frequency * i as f64 * h);
                for row in 0..n {
                    value[row] += x[row] * coefficient;
                }
            }
            outputs.push(value);
        }
        Ok(PeriodicResponse {
            offset_hz,
            sideband_orders: sidebands.to_vec(),
            sideband_states: outputs,
            linearized_states: history,
            linearized_stage_states: stage_history,
            bloch_closure_norm: closure,
            maximum_equation_relative_residual: max_error,
        })
    }
}
