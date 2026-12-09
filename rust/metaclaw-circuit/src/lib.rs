//! Bounded nonlinear circuit analyses and the passive EM/circuit boundary.
//! HARP remains the Maxwell owner. No device or physical domain is admitted
//! merely because these numerical algorithms return a converged state.
#![forbid(unsafe_code)]

pub mod adaptive;
pub mod adaptive_hb;
pub mod characterization;
pub mod charge_increment;
pub use charge_increment::ChargeIncrementWitness;
#[cfg(test)]
mod cir003_reference_tests;
pub mod continuation;
pub mod coupling;
pub mod derivatives;
pub mod devices;
pub mod envelope;
pub mod hb;
pub mod job;
pub mod krylov;
pub mod linear;
pub mod microstrip;
pub mod microstrip_corner;
pub mod microstrip_step;
pub mod microstrip_tee;
pub mod native;
pub mod network;
pub mod numerics;
pub mod periodic;
pub mod periodic_reference;
pub mod periodic_spectral;
pub use periodic_reference::{
    PeriodicModelContract, PeriodicPurpose, PeriodicReferenceAdmission, PeriodicReferenceContext,
};
pub mod rf;
pub mod sampled_network;
pub mod scattering;
pub mod sparse;
pub mod spice;
pub mod state_probes;
pub use state_probes::{LinearStateProbe, StateProbeTerm};
pub mod thermal;
pub mod transmission_line;

/// Physical-coordinate derivatives. Duplicate COO entries add; rows are
/// charge/current equations and columns are exposed state coordinates.
#[derive(Clone, Debug)]
pub struct JacobianEntries {
    pub dimension: usize,
    pub charge: Vec<(usize, usize, f64)>,
    pub current: Vec<(usize, usize, f64)>,
}

pub type Result<T> = std::result::Result<T, Error>;

/// Physical model-domain evidence; it does not establish silicon qualification.
#[derive(Clone, Debug, serde::Serialize, serde::Deserialize)]
pub struct OperatingLimit {
    pub device_id: String,
    pub within_model_domain: bool,
    pub observations: serde_json::Value,
}

#[derive(Clone, Debug, PartialEq)]
pub enum Error {
    InvalidInput(String),
    Dimension,
    NonFinite,
    NonConverged {
        stage: String,
        residual: f64,
    },
    Singular,
    Budget,
    Unsupported(String),
    AnalysisFailure {
        stage: String,
        receipt: serde_json::Value,
    },
}
impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::AnalysisFailure { stage, .. } => {
                write!(f, "{stage}; numerical failure receipt retained")
            }
            _ => write!(f, "{self:?}"),
        }
    }
}
impl std::error::Error for Error {}

/// Full exposed circuit state, including compact-device storage coordinates.
/// The equation is d charge(x)/dt + current(x) = source(t).
/// Values and residuals use the caller's declared SI state/equation scales.
/// Implementations must keep parameters fixed while immutably borrowed by a
/// prepared analysis. Parameter changes require a new model/analysis session.
pub trait DaeModel {
    fn dimension(&self) -> usize;
    /// Exact additive complex Jacobian relative to G+j*omega*C. Entries use
    /// physical equation/state units and include fixed sparsity slots even
    /// when their value is zero. Ordinary local DAEs return no correction.
    fn frequency_jacobian_correction(
        &self,
        _frequency_hz: f64,
    ) -> Result<Vec<(usize, usize, num_complex::Complex64)>> {
        Ok(Vec::new())
    }
    /// A nonlocal frequency operator must refuse a local-DAE HB solve unless
    /// that specific harmonic realization has been implemented.
    fn admit_harmonic_balance(&self) -> Result<()> {
        Ok(())
    }
    /// Fixed model-bound derived coordinates. Empty preserves the legacy path.
    /// HB synthesizes weighted coefficient differences before the FFT.
    fn linear_state_probes(&self) -> Result<Vec<LinearStateProbe>> {
        Ok(Vec::new())
    }
    /// Same physical current, using the declared derived coordinates. A model
    /// that declares probes must implement both this and the matching Jacobian.
    fn current_with_probes(&self, state: &[f64], probes: &[f64], out: &mut [f64]) -> Result<()> {
        if !probes.is_empty() {
            return Err(Error::Unsupported("missing probe-aware current".into()));
        }
        self.current(state, out)
    }
    fn analytic_jacobian_with_probes(
        &self,
        state: &[f64],
        probes: &[f64],
    ) -> Result<Option<JacobianEntries>> {
        if !probes.is_empty() {
            return Err(Error::Unsupported(
                "missing probe-aware analytic Jacobian".into(),
            ));
        }
        self.analytic_jacobian(state)
    }
    fn charge(&self, x: &[f64], out: &mut [f64]) -> Result<()>;
    /// Optional exact q(x)-q(reference)-C(reference)*(x-reference). Returning
    /// false selects the generic charge-increment/analytic-matrix fallback.
    /// Implementations can cancel their linear storage before mixing it with
    /// much smaller nonlinear device charges. No charge term is discarded.
    fn nonlinear_charge_remainder(
        &self,
        _reference: &[f64],
        _state: &[f64],
        _out: &mut [f64],
    ) -> Result<bool> {
        Ok(false)
    }
    /// Exact mathematical charge difference q(to)-q(from). Models may evaluate
    /// linear storage as C*(to-from) to avoid subtracting large DC charges.
    /// The default preserves legacy charge evaluation; no charge is omitted.
    fn charge_increment(&self, from: &[f64], to: &[f64], out: &mut [f64]) -> Result<()> {
        let n = self.dimension();
        if from.len() != n || to.len() != n || out.len() != n {
            return Err(Error::Dimension);
        }
        finite(from)?;
        finite(to)?;
        let mut old = vec![0.; n];
        self.charge(from, &mut old)?;
        self.charge(to, out)?;
        for (new, old) in out.iter_mut().zip(old) {
            *new -= old;
        }
        finite(out)
    }
    /// Optional source-built primitive/assembly arithmetic witness. None must
    /// leave out untouched and selects the exact legacy increment/check path.
    /// Witness fields are private; no request supplies a rounding allowance.
    fn charge_increment_with_witness(
        &self,
        _from: &[f64],
        _to: &[f64],
        _out: &mut [f64],
    ) -> Result<Option<ChargeIncrementWitness>> {
        Ok(None)
    }
    fn current(&self, x: &[f64], out: &mut [f64]) -> Result<()>;
    /// None explicitly requests the checked numerical derivative reference.
    fn analytic_jacobian(&self, _state: &[f64]) -> Result<Option<JacobianEntries>> {
        Ok(None)
    }
    /// Full physical state/time derivative. Empty means no compact-device
    /// operating-domain declaration, never a foundry qualification.
    fn operating_limits(&self, _state: &[f64], _derivative: &[f64]) -> Result<Vec<OperatingLimit>> {
        Ok(Vec::new())
    }
    /// Solver-bound spectral admission, not merely constructor-time checking.
    fn admit_frequencies(&self, frequencies_hz: &[f64]) -> Result<()> {
        finite(frequencies_hz)
    }
    fn admit_time_domain(&self) -> Result<()> {
        Ok(())
    }
    /// Optional finite sampled-periodic numerical reference. Legacy models
    /// retain their original unrestricted time-domain admission and JSON.
    fn admit_periodic_reference(
        &self,
        context: &PeriodicReferenceContext,
    ) -> Result<Option<PeriodicReferenceAdmission>> {
        context.validate()?;
        self.admit_time_domain()?;
        Ok(None)
    }
    fn admit_envelope(&self) -> Result<()> {
        Ok(())
    }
    /// Admit every retained carrier plus/minus each declared envelope offset.
    /// This does not admit arbitrary transient waveforms or held source jumps.
    fn admit_envelope_band(&self, carriers_hz: &[f64], offsets_hz: &[f64]) -> Result<()> {
        self.admit_envelope()?;
        finite(carriers_hz)?;
        finite(offsets_hz)?;
        if carriers_hz.is_empty() || offsets_hz.is_empty() {
            return Err(Error::InvalidInput(
                "explicit carrier and envelope bands required".into(),
            ));
        }
        let count = carriers_hz
            .len()
            .checked_mul(offsets_hz.len())
            .and_then(|n| n.checked_mul(2))
            .ok_or(Error::Budget)?;
        if count > 65_536 {
            return Err(Error::Budget);
        }
        let mut frequencies = Vec::with_capacity(count);
        for carrier in carriers_hz {
            for offset in offsets_hz {
                frequencies.push(carrier + offset);
                frequencies.push(carrier - offset);
            }
        }
        finite(&frequencies)?;
        self.admit_frequencies(&frequencies)
    }
}
pub trait TimeSource {
    /// Opt-in canonical Fourier source; arbitrary unbound closures retain legacy admission.
    fn physical_periodic_binding(&self) -> Option<&periodic_spectral::PhysicalPeriodicBinding> {
        None
    }
    fn value(&self, time_s: f64, out: &mut [f64]) -> Result<()>;
}
impl<F> TimeSource for F
where
    F: Fn(f64, &mut [f64]) -> Result<()>,
{
    fn value(&self, time_s: f64, out: &mut [f64]) -> Result<()> {
        self(time_s, out)
    }
}

pub fn finite(values: &[f64]) -> Result<()> {
    if values.iter().all(|v| v.is_finite()) {
        Ok(())
    } else {
        Err(Error::NonFinite)
    }
}
