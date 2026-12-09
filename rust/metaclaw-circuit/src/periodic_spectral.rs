//! Versioned finite physical-spectrum references. Numerical grids are not bands.
//! Every qualification is finite; no continuous or infinite-tail theorem is made.
use crate::{DaeModel, Error, PeriodicModelContract, Result, TimeSource, hb};
use num_complex::Complex64 as Z;
use serde::{Deserialize, Serialize};
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct FiniteSpectralControls {
    pub reported_modes: Vec<Vec<i32>>,
    pub maximum_audit_samples: usize,
    pub maximum_audit_workspace_bytes: usize,
}
impl FiniteSpectralControls {
    pub fn validate(&self) -> Result<()> {
        if self.reported_modes.is_empty()
            || self.reported_modes.len() > 4096
            || self.maximum_audit_samples < 64
            || self.maximum_audit_samples > 65536
            || self.maximum_audit_workspace_bytes == 0
            || self.maximum_audit_workspace_bytes > 512 * 1024 * 1024
        {
            return Err(Error::InvalidInput(
                "finite spectral reference resources/report modes".into(),
            ));
        }
        Ok(())
    }
}
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct SparseSourceCoefficient {
    pub equation: usize,
    pub mode_index: usize,
    pub re: f64,
    pub im: f64,
}
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct PhysicalPeriodicBinding {
    pub schema: String,
    pub period_s: f64,
    pub grids: [usize; 3],
    pub dimension: usize,
    pub state_scales: Vec<f64>,
    pub equation_scales: Vec<f64>,
    pub lattice: hb::Lattice,
    pub harmonic_ids: Vec<i64>,
    pub physical_frequencies_hz: Vec<f64>,
    pub source: Vec<SparseSourceCoefficient>,
    pub controls: FiniteSpectralControls,
    pub expected_model_contracts: Vec<PeriodicModelContract>,
}
impl PhysicalPeriodicBinding {
    pub fn validate(&self) -> Result<()> {
        self.controls.validate()?;
        if self.expected_model_contracts.iter().any(|c| {
            c.model_identity.is_empty()
                || !c.maximum_admitted_frequency_hz.is_finite()
                || c.maximum_admitted_frequency_hz <= 0.
                || c.parameter_binding
                    .as_ref()
                    .is_none_or(serde_json::Value::is_null)
        }) {
            return Err(Error::Unsupported(
                "finite spectral reference requires each actual model/parameter binding".into(),
            ));
        }
        if self.state_scales.len() != self.dimension
            || self.equation_scales.len() != self.dimension
            || self
                .state_scales
                .iter()
                .chain(&self.equation_scales)
                .any(|s| !s.is_finite() || *s <= 0.)
        {
            return Err(Error::InvalidInput(
                "actual spectral reference coordinate scales".into(),
            ));
        }
        if self.schema != "metaclaw.finite-physical-periodic-reference/1"
            || !self.period_s.is_finite()
            || self.period_s <= 0.
            || self.dimension == 0
            || self.dimension > 256
            || self.grids[0] < 16
            || self.grids[0].checked_mul(2) != Some(self.grids[1])
            || self.grids[1].checked_mul(2) != Some(self.grids[2])
            || self.grids[2] > 65536
        {
            return Err(Error::InvalidInput(
                "finite physical periodic binding".into(),
            ));
        }
        let limits = binding_limits();
        let modes = self.lattice.modes_accelerated(&limits)?;
        let frequencies = self.lattice.frequencies_accelerated(&limits)?;
        if frequencies != self.physical_frequencies_hz || modes.len() != self.harmonic_ids.len() {
            return Err(Error::InvalidInput(
                "stale physical lattice frequency binding".into(),
            ));
        }
        let mut maximum = 0u64;
        let mut ids = std::collections::BTreeSet::new();
        for (f, k) in frequencies.iter().zip(&self.harmonic_ids) {
            let cycles = f * self.period_s;
            if !cycles.is_finite()
                || (cycles - *k as f64).abs() > 1e-10 * cycles.abs().max(1.)
                || !ids.insert(*k)
            {
                return Err(Error::Unsupported(
                    "noncommensurate/ambiguous physical periodic lattice".into(),
                ));
            }
            maximum = maximum.max(k.unsigned_abs());
        }
        if maximum
            .checked_mul(2)
            .is_none_or(|k| k >= self.grids[2] as u64)
        {
            return Err(Error::Unsupported(
                "finest periodic grid does not resolve every physical HB harmonic".into(),
            ));
        }
        for mode in &self.controls.reported_modes {
            let j = modes
                .iter()
                .position(|m| m == mode)
                .ok_or(Error::Dimension)?;
            if self.harmonic_ids[j]
                .unsigned_abs()
                .checked_mul(2)
                .is_none_or(|k| k >= self.grids[0] as u64)
            {
                return Err(Error::Unsupported(
                    "coarse grid does not resolve every reported harmonic".into(),
                ));
            }
        }
        let mut seen = std::collections::BTreeSet::new();
        for c in &self.source {
            if c.equation >= self.dimension
                || c.mode_index >= modes.len()
                || !c.re.is_finite()
                || !c.im.is_finite()
                || !seen.insert((c.equation, c.mode_index))
            {
                return Err(Error::InvalidInput(
                    "finite physical source coefficients".into(),
                ));
            }
        }
        let values = self
            .source
            .iter()
            .map(|c| ((c.equation, c.mode_index), Z::new(c.re, c.im)))
            .collect::<std::collections::BTreeMap<_, _>>();
        for c in &self.source {
            let opposite = values
                .get(&(c.equation, modes.len() - 1 - c.mode_index))
                .copied()
                .unwrap_or_default();
            if c.re != opposite.re || c.im != -opposite.im {
                return Err(Error::InvalidInput("nonreal bound source spectrum".into()));
            }
        }
        Ok(())
    }
    pub fn validate_context(&self, c: &crate::PeriodicReferenceContext) -> Result<()> {
        self.validate()?;
        if c.period_s != self.period_s
            || !self.grids.contains(&c.steps)
            || !c.method.is_tr_bdf2()
            || !((c.start_time_s / self.period_s) - (c.start_time_s / self.period_s).round())
                .abs()
                .is_finite()
            || ((c.start_time_s / self.period_s) - (c.start_time_s / self.period_s).round()).abs()
                > 1e-10
        {
            return Err(Error::InvalidInput(
                "stale finite physical grid/method/phase binding".into(),
            ));
        }
        Ok(())
    }
    pub fn validate_options(&self, options: &crate::periodic::TimeOptions) -> Result<()> {
        let state = if options.state_scales.is_empty() {
            vec![1.; self.dimension]
        } else {
            options.state_scales.clone()
        };
        let equation = if options.equation_scales.is_empty() {
            vec![1.; self.dimension]
        } else {
            options.equation_scales.clone()
        };
        if state != self.state_scales || equation != self.equation_scales {
            return Err(Error::InvalidInput(
                "stale periodic reference normalization scales".into(),
            ));
        }
        Ok(())
    }
    pub fn value(&self, t: f64, out: &mut [f64]) -> Result<()> {
        if out.len() != self.dimension || !t.is_finite() {
            return Err(Error::Dimension);
        }
        out.fill(0.);
        for c in &self.source {
            let phase = Z::from_polar(
                1.,
                std::f64::consts::TAU * self.physical_frequencies_hz[c.mode_index] * t,
            );
            out[c.equation] += (Z::new(c.re, c.im) * phase).re;
        }
        crate::finite(out)
    }
    pub fn maximum_physical_frequency_hz(&self) -> f64 {
        self.physical_frequencies_hz
            .iter()
            .map(|f| f.abs())
            .fold(0., f64::max)
    }
}
pub fn binding_limits() -> hb::AcceleratedLimits {
    hb::AcceleratedLimits {
        maximum_order_per_axis: 1023,
        maximum_states: 256,
        maximum_unknowns: 262144,
        maximum_modes: 16383,
        maximum_samples: 262144,
        maximum_workspace_bytes: 2 * 1024 * 1024 * 1024,
    }
}
#[derive(Clone, Debug)]
pub struct BoundPeriodicSource {
    binding: PhysicalPeriodicBinding,
}
impl BoundPeriodicSource {
    pub fn from_hb(
        model: &impl DaeModel,
        lattice: &hb::Lattice,
        source: &hb::Spectrum,
        period_s: f64,
        base_steps: usize,
        options: &crate::periodic::TimeOptions,
        controls: FiniteSpectralControls,
    ) -> Result<Self> {
        let frequencies = lattice.frequencies_accelerated(&binding_limits())?;
        let count = frequencies.len();
        let n = model.dimension();
        if source.dimension != n
            || source.coefficients.len() != n.checked_mul(count).ok_or(Error::Budget)?
        {
            return Err(Error::Dimension);
        }
        let ids = frequencies
            .iter()
            .map(|f| {
                let v = f * period_s;
                if !v.is_finite() || v.abs() > (1u64 << 53) as f64 {
                    return Err(Error::NonFinite);
                }
                Ok(v.round() as i64)
            })
            .collect::<Result<Vec<_>>>()?;
        let mut terms = Vec::new();
        for row in 0..n {
            for j in 0..count {
                let c = source.coefficients[row * count + j];
                let b = source.coefficients[row * count + count - 1 - j];
                if !c.re.is_finite() || !c.im.is_finite() {
                    return Err(Error::NonFinite);
                }
                if c.re != b.re || c.im != -b.im {
                    return Err(Error::InvalidInput("real finite periodic source".into()));
                }
                if c.re != 0. || c.im != 0. {
                    terms.push(SparseSourceCoefficient {
                        equation: row,
                        mode_index: j,
                        re: c.re,
                        im: c.im,
                    });
                }
            }
        }
        let mut binding = PhysicalPeriodicBinding {
            schema: "metaclaw.finite-physical-periodic-reference/1".into(),
            period_s,
            grids: [
                base_steps,
                base_steps.checked_mul(2).ok_or(Error::Budget)?,
                base_steps.checked_mul(4).ok_or(Error::Budget)?,
            ],
            dimension: n,
            state_scales: if options.state_scales.is_empty() {
                vec![1.; n]
            } else {
                options.state_scales.clone()
            },
            equation_scales: if options.equation_scales.is_empty() {
                vec![1.; n]
            } else {
                options.equation_scales.clone()
            },
            lattice: lattice.clone(),
            harmonic_ids: ids,
            physical_frequencies_hz: frequencies,
            source: terms,
            controls,
            expected_model_contracts: Vec::new(),
        };
        binding.validate()?;
        model.admit_frequencies(&binding.physical_frequencies_hz)?;
        let context = crate::PeriodicReferenceContext {
            start_time_s: 0.,
            period_s,
            steps: base_steps,
            method: options.method,
            purpose: crate::PeriodicPurpose::DrivenShooting,
            physical_spectral: Some(Box::new(binding.clone())),
        };
        let admitted = model.admit_periodic_reference(&context)?.ok_or_else(|| {
            Error::Unsupported(
                "finite spectral reference requires actual model-band contracts".into(),
            )
        })?;
        if admitted.model_contracts.is_empty() {
            return Err(Error::Unsupported(
                "missing physical spectral model contracts".into(),
            ));
        }
        binding.expected_model_contracts = admitted.model_contracts;
        let band = binding
            .expected_model_contracts
            .iter()
            .map(|c| c.maximum_admitted_frequency_hz)
            .fold(f64::INFINITY, f64::min);
        if band == f64::MAX {
            return Err(Error::Unsupported("a lumped mathematical model binding alone supplies no declared finite physical band".into()));
        }
        binding.validate()?;
        audit::audit_grid_size(&binding, band)?;
        Ok(Self { binding })
    }
    pub fn binding(&self) -> &PhysicalPeriodicBinding {
        &self.binding
    }
}
impl TimeSource for BoundPeriodicSource {
    fn value(&self, t: f64, out: &mut [f64]) -> Result<()> {
        self.binding.value(t, out)
    }
    fn physical_periodic_binding(&self) -> Option<&PhysicalPeriodicBinding> {
        Some(&self.binding)
    }
}

mod audit;
mod polynomial;
pub use audit::{
    ActualGridObservation, FiniteSpectralEvidence, PolynomialAudit, SignalAudit, TailRow,
    audit_grid_size, verify_orbits,
};
pub(crate) use audit::{VerifiedOrbitWitness, require_verified};
pub use polynomial::FourierProjectionEvidence;

pub(crate) fn refuse_uncovered_sidebands(orbit: &crate::periodic::PeriodicOrbit) -> Result<()> {
    if orbit
        .trajectory
        .periodic_reference
        .as_ref()
        .is_some_and(|a| a.context.physical_spectral.is_some())
    {
        return Err(Error::Unsupported("finite physical periodic reference/v1 does not admit PAC/noise without independent C/G and sideband coverage".into()));
    }
    Ok(())
}
