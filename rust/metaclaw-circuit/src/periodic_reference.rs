//! Typed admission for sampled periodic numerical references.
//! A finite grid policy never proves absence of continuous spectral tails.
use crate::{
    DaeModel, Error, Result,
    periodic::{IntegrationMethod, TimeOptions, Trajectory},
};
use serde::{Deserialize, Serialize};

#[derive(Clone, Copy, Debug, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum PeriodicPurpose {
    DrivenShooting,
    DrivenContinuation,
    Variational,
    Floquet,
    InitialConstrainedTrBdf2Stage,
}
/// An internal TR-BDF2 stage carries its validated parent grid, not a fictitious
/// one-step period and not unrestricted time-domain admission.
pub(crate) enum ConstrainedContext<'a> {
    Grid(&'a PeriodicReferenceContext),
    InitialTrBdf2Stage(&'a PeriodicReferenceContext),
}
pub(crate) fn admit_constrained(
    model: &impl DaeModel,
    context: Option<ConstrainedContext<'_>>,
    start: f64,
    duration: f64,
    count: usize,
    method: IntegrationMethod,
) -> Result<Option<PeriodicReferenceAdmission>> {
    match context {
        None => admit_grid(model, None, start, duration, count, method),
        Some(ConstrainedContext::Grid(c)) => {
            admit_grid(model, Some(c), start, duration, count, method)
        }
        Some(ConstrainedContext::InitialTrBdf2Stage(parent)) => {
            parent.validate()?;
            if parent.method != IntegrationMethod::ConstrainedTrBdf2
                || method != IntegrationMethod::ConstrainedTrapezoidal
                || count != 1
                || start != parent.start_time_s
                || duration
                    != parent
                        .method
                        .stage_fraction()
                        .ok_or_else(|| Error::Unsupported("missing actual stage fraction".into()))?
                        * (parent.period_s / parent.steps as f64)
            {
                return Err(Error::InvalidInput(
                    "stale TR-BDF2 initial-stage context".into(),
                ));
            }
            let mut stage = parent.clone();
            stage.purpose = PeriodicPurpose::InitialConstrainedTrBdf2Stage;
            model.admit_periodic_reference(&stage)?;
            // This private temporary trajectory is not a full periodic grid.
            // The enclosing complete TR-BDF2 trajectory retains its admission.
            Ok(None)
        }
    }
}
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct PeriodicReferenceContext {
    pub start_time_s: f64,
    pub period_s: f64,
    pub steps: usize,
    pub method: IntegrationMethod,
    pub purpose: PeriodicPurpose,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub physical_spectral: Option<Box<crate::periodic_spectral::PhysicalPeriodicBinding>>,
}
impl PeriodicReferenceContext {
    pub fn validate(&self) -> Result<()> {
        if !self.start_time_s.is_finite()
            || !self.period_s.is_finite()
            || self.period_s <= 0.
            || !(self.start_time_s + self.period_s).is_finite()
            || self.period_s / self.steps.max(1) as f64 == 0.
        {
            return Err(Error::InvalidInput(
                "finite representable periodic reference interval".into(),
            ));
        }
        if self.steps == 0 || self.steps > 65536 {
            return Err(Error::Budget);
        }
        self.maximum_represented_frequency_hz()?;
        if let Some(binding) = &self.physical_spectral {
            binding.validate_context(self)?;
        }
        Ok(())
    }
    /// Endpoint and actual TR-BDF2 stages have2N sample slots. Conservatively
    /// admit every integer Fourier bin up toN/T, without a uniform-grid or
    /// continuous-tail theorem for those nonuniform stage positions.
    pub fn maximum_represented_frequency_hz(&self) -> Result<f64> {
        if !self.period_s.is_finite() || self.period_s <= 0. {
            return Err(Error::InvalidInput(
                "positive finite periodic reference period".into(),
            ));
        }
        if self.steps == 0 || self.steps > 65536 {
            return Err(Error::Budget);
        }
        let slots = self
            .steps
            .checked_mul(
                if matches!(
                    self.method,
                    IntegrationMethod::TrBdf2 | IntegrationMethod::ConstrainedTrBdf2
                ) {
                    2
                } else {
                    1
                },
            )
            .ok_or(Error::Budget)?;
        let f = (slots / 2) as f64 / self.period_s;
        if !f.is_finite() {
            return Err(Error::NonFinite);
        }
        Ok(f)
    }
    pub fn validate_actual(
        &self,
        start: f64,
        period: f64,
        steps: usize,
        method: IntegrationMethod,
    ) -> Result<()> {
        self.validate()?;
        if self.start_time_s != start
            || self.period_s != period
            || self.steps != steps
            || self.method != method
        {
            return Err(Error::InvalidInput(
                "stale or mismatched periodic reference context".into(),
            ));
        }
        Ok(())
    }
}
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct PeriodicModelContract {
    pub model_identity: String,
    pub thermal_profile: String,
    pub numerical_region: serde_json::Value,
    pub maximum_admitted_frequency_hz: f64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub parameter_binding: Option<serde_json::Value>,
}
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct PeriodicReferenceAdmission {
    pub context: PeriodicReferenceContext,
    pub model_contracts: Vec<PeriodicModelContract>,
    pub maximum_represented_frequency_hz: f64,
    pub actual_stage_fraction: Option<f64>,
    pub representation_policy: String,
    pub sampled_numerical_reference_only: bool,
    pub continuous_spectral_tail_proved: bool,
    pub physical_qualified: bool,
}
impl PeriodicReferenceAdmission {
    pub fn finite(
        context: &PeriodicReferenceContext,
        model_contracts: Vec<PeriodicModelContract>,
    ) -> Result<Self> {
        context.validate()?;
        Ok(Self {
            context: context.clone(),
            model_contracts,
            maximum_represented_frequency_hz: context.maximum_represented_frequency_hz()?,
            actual_stage_fraction: context.method.stage_fraction(),
            representation_policy: if context.physical_spectral.is_some() {
                "finite-physical-spectrum/v1 conditional precheck; tail audits pending; numeric grid is not physical band; no continuous-tail proof".into()
            } else {
                "integer Fourier bins for endpoint grid; TR-BDF2 actual stages conservatively use2N slots; no continuous-tail proof".into()
            },
            sampled_numerical_reference_only: true,
            continuous_spectral_tail_proved: false,
            physical_qualified: false,
        })
    }
}

pub(crate) fn admit_grid(
    model: &impl DaeModel,
    context: Option<&PeriodicReferenceContext>,
    start: f64,
    period: f64,
    steps: usize,
    method: IntegrationMethod,
) -> Result<Option<PeriodicReferenceAdmission>> {
    if let Some(context) = context {
        context.validate_actual(start, period, steps, method)?;
        let admitted = model.admit_periodic_reference(context)?;
        if let Some(binding) = &context.physical_spectral {
            let value = admitted.as_ref().ok_or_else(|| {
                Error::Unsupported("missing finite physical model contract".into())
            })?;
            if binding.expected_model_contracts.is_empty()
                || value.model_contracts != binding.expected_model_contracts
            {
                return Err(Error::Unsupported(
                    "stale finite physical model/parameter contract".into(),
                ));
            }
        }
        Ok(admitted)
    } else {
        model.admit_time_domain()?;
        Ok(None)
    }
}
/// Recompute admission from the actual saved grid before any q/f callback.
pub(crate) fn admit_trajectory(
    model: &impl DaeModel,
    trajectory: &Trajectory,
    options: &TimeOptions,
    purpose: PeriodicPurpose,
) -> Result<()> {
    let Some(saved) = &trajectory.periodic_reference else {
        return model.admit_time_domain();
    };
    if !matches!(
        saved.context.purpose,
        PeriodicPurpose::DrivenShooting | PeriodicPurpose::DrivenContinuation
    ) {
        return Err(Error::InvalidInput(
            "saved trajectory has no actual driven integration purpose".into(),
        ));
    }
    let mut context = saved.context.clone();
    context.purpose = purpose;
    context.validate()?;
    if let Some(binding) = &context.physical_spectral {
        binding.validate_options(options)?;
    }
    if trajectory.states.len().checked_sub(1) != Some(context.steps)
        || trajectory.start_time_s != context.start_time_s
        || trajectory.step_s != context.period_s / context.steps as f64
        || trajectory.method != context.method
        || options.method != context.method
    {
        return Err(Error::InvalidInput(
            "stale periodic trajectory grid/method context".into(),
        ));
    }
    let fresh = model.admit_periodic_reference(&context)?.ok_or_else(|| {
        Error::Unsupported("saved finite periodic context does not match this model".into())
    })?;
    let mut expected = saved.clone();
    expected.context.purpose = purpose;
    if fresh != expected {
        return Err(Error::Unsupported(
            "stale periodic model or region contract".into(),
        ));
    }
    Ok(())
}
