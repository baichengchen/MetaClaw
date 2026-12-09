//! Source-local typed numerical jobs. No implicit installed/runtime admission.
use crate::{
    DaeModel, Error, Result, TimeSource,
    coupling::{Binding, CoupledModel, CouplingResourceLimits, PassiveStateSpace, TerminalPair},
    envelope, hb,
    network::{Network, ScaledModel},
    periodic,
};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
mod output;
mod periodic_jobs;
pub use output::{EnvelopeOutput, PeriodicOutput};
mod advanced_limits;
mod fourier_guess;
mod fourier_guess_builder;
mod operating_limits;
mod refined_hb;
pub use fourier_guess::{
    FourierGuessEvidence, FourierGuessOrigin, FourierGuessProvenance, FourierGuessTarget,
    PhysicalFourierGuess,
};
pub use periodic_jobs::{AutonomousRfRequest, NoiseRequest, PacProbe, PeriodicRfRequest};
pub use refined_hb::HarmonicObservation;

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Coefficient {
    pub equation: usize,
    pub mode: Vec<i32>,
    pub re: f64,
    pub im: f64,
}
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Cosine {
    pub equation: usize,
    pub frequency_hz: f64,
    pub peak: f64,
    pub phase_rad: f64,
}
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RfTurnOn {
    pub start_s: f64,
    pub duration_s: f64,
}
impl RfTurnOn {
    fn validate(&self) -> Result<()> {
        if !self.start_s.is_finite()
            || self.start_s < 0.
            || !self.duration_s.is_finite()
            || self.duration_s <= 0.
            || !(self.start_s + self.duration_s).is_finite()
        {
            return Err(Error::InvalidInput(
                "finite RF turn-on start/duration".into(),
            ));
        }
        Ok(())
    }
    /// C2 quintic envelope. DC forcing is outside this RF-only amplitude.
    pub fn amplitude(&self, time_s: f64) -> Result<f64> {
        self.validate()?;
        if !time_s.is_finite() {
            return Err(Error::NonFinite);
        }
        if time_s <= self.start_s {
            return Ok(0.);
        }
        if time_s >= self.start_s + self.duration_s {
            return Ok(1.);
        }
        let s = (time_s - self.start_s) / self.duration_s;
        Ok(s * s * s * (10. + s * (-15. + 6. * s)))
    }
}
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Waveform {
    pub dc: Vec<f64>,
    pub cosines: Vec<Cosine>,
    #[serde(default)]
    pub rf_turn_on: Option<RfTurnOn>,
}
impl Waveform {
    fn validate(&self, n: usize) -> Result<()> {
        if self.dc.len() != n || self.cosines.len() > 256 {
            return Err(Error::Dimension);
        }
        crate::finite(&self.dc)?;
        if let Some(ramp) = &self.rf_turn_on {
            ramp.validate()?;
        }
        for tone in &self.cosines {
            if tone.equation >= n
                || !tone.frequency_hz.is_finite()
                || tone.frequency_hz <= 0.
                || !tone.peak.is_finite()
                || !tone.phase_rad.is_finite()
            {
                return Err(Error::InvalidInput("time-source term".into()));
            }
        }
        Ok(())
    }
}
impl TimeSource for Waveform {
    fn value(&self, t: f64, out: &mut [f64]) -> Result<()> {
        self.validate(out.len())?;
        if !t.is_finite() {
            return Err(Error::NonFinite);
        }
        out.copy_from_slice(&self.dc);
        let amplitude = self
            .rf_turn_on
            .as_ref()
            .map(|r| r.amplitude(t))
            .transpose()?
            .unwrap_or(1.);
        for tone in &self.cosines {
            out[tone.equation] += amplitude
                * tone.peak
                * (std::f64::consts::TAU * tone.frequency_hz * t + tone.phase_rad).cos();
        }
        crate::finite(out)
    }
}
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct EnvelopeDrive {
    pub time_s: f64,
    pub coefficients: Vec<Coefficient>,
}
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum Analysis {
    /// Frequency-only passive sample composition. No DC/causal model is inferred.
    SampledScattering {
        ports: Vec<crate::scattering::Port>,
        frequencies_hz: Vec<f64>,
        sampled_networks: Vec<crate::sampled_network::SampledNetwork>,
        #[serde(default)]
        options: crate::numerics::NewtonOptions,
    },
    HbRefined {
        lattice: hb::Lattice,
        source: Vec<Coefficient>,
        initial_physical_state: Vec<f64>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        initial_fourier_guess: Option<Box<PhysicalFourierGuess>>,
        options: hb::AcceleratedOptions,
        aft_tolerance: f64,
        harmonic_tolerance: f64,
        #[serde(default)]
        higher_orders: Option<Vec<usize>>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        refinement_ladder: Option<Vec<Vec<usize>>>,
        require_model_limits: bool,
        observations: Vec<HarmonicObservation>,
    },
    PowerCharacterization {
        request: crate::characterization::Request,
    },
    BandlimitedEnvelope {
        lattice: hb::Lattice,
        drive: envelope::BandlimitedDrive,
        options: envelope::BandlimitedOptions,
        #[serde(default)]
        output: Option<EnvelopeOutput>,
    },
    PeriodicRf {
        request: PeriodicRfRequest,
    },
    AutonomousRf {
        request: AutonomousRfRequest,
    },
    Dc {
        source: Vec<f64>,
        initial: Vec<f64>,
        #[serde(default)]
        backend: crate::linear::LinearBackend,
        #[serde(default)]
        options: crate::numerics::NewtonOptions,
        #[serde(
            default = "legacy_linear_states",
            skip_serializing_if = "is_legacy_linear_states"
        )]
        maximum_states: usize,
    },
    Ac {
        dc_source: Vec<f64>,
        initial: Vec<f64>,
        frequencies_hz: Vec<f64>,
        /// Complex peak source phasors, exp(+j omega t), in physical SI units.
        excitation: Vec<hb::Fourier>,
        #[serde(default)]
        backend: crate::linear::LinearBackend,
        #[serde(default)]
        options: crate::numerics::NewtonOptions,
        #[serde(
            default = "legacy_linear_states",
            skip_serializing_if = "is_legacy_linear_states"
        )]
        maximum_states: usize,
    },
    Hb {
        lattice: hb::Lattice,
        source: Vec<Coefficient>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        initial_physical_state: Option<Vec<f64>>,
        #[serde(default)]
        options: hb::Options,
    },
    HbAccelerated {
        lattice: hb::Lattice,
        source: Vec<Coefficient>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        initial_physical_state: Option<Vec<f64>>,
        #[serde(default)]
        options: hb::AcceleratedOptions,
    },
    Scattering {
        ports: Vec<crate::scattering::Port>,
        dc_source: Vec<f64>,
        initial: Vec<f64>,
        frequencies_hz: Vec<f64>,
        #[serde(default)]
        options: crate::numerics::NewtonOptions,
    },
    HbSweep {
        lattice: hb::Lattice,
        dc_source: Vec<Coefficient>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        initial_physical_state: Option<Vec<f64>>,
        rf_source: Vec<Coefficient>,
        parameters: Vec<f64>,
        options: crate::continuation::HarmonicOptions,
    },
    Envelope {
        lattice: hb::Lattice,
        initial_source: Vec<Coefficient>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        initial_physical_state: Option<Vec<f64>>,
        sequence: Vec<EnvelopeDrive>,
        options: envelope::Options,
    },
    EnvelopeAccelerated {
        lattice: hb::Lattice,
        initial_source: Vec<Coefficient>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        initial_physical_state: Option<Vec<f64>>,
        sequence: Vec<EnvelopeDrive>,
        options: envelope::AcceleratedOptions,
    },
    Transient {
        source: Waveform,
        initial: Vec<f64>,
        duration_s: f64,
        steps: usize,
        #[serde(default)]
        options: periodic::TimeOptions,
    },
    TransientSparse {
        source: Waveform,
        initial: Vec<f64>,
        duration_s: f64,
        steps: usize,
        options: periodic::TimeOptions,
    },
    AdaptiveTransient {
        source: Waveform,
        initial: Vec<f64>,
        duration_s: f64,
        /// Absolute state tolerances in the request's physical SI coordinates.
        options: crate::adaptive::Options,
    },
    DrivenPss {
        source: Waveform,
        initial: Vec<f64>,
        period_s: f64,
        steps_per_period: usize,
        options: periodic::ShootingOptions,
    },
}
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct EmBlock {
    pub realization: PassiveStateSpace,
    pub terminals: Vec<TerminalPair>,
    pub binding: Binding,
    /// Explicit consumer admission; omitted legacy JSON retains the old bounds.
    #[serde(default, skip_serializing_if = "em_resources_are_default")]
    pub resources: CouplingResourceLimits,
}
fn em_resources_are_default(limits: &CouplingResourceLimits) -> bool {
    *limits == CouplingResourceLimits::default()
}
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Request {
    pub schema: String,
    #[serde(default, skip_serializing_if = "is_false")]
    pub require_operating_limits: bool,
    pub network: Network,
    pub state_scales: Vec<f64>,
    pub equation_scales: Vec<f64>,
    pub em: Option<EmBlock>,
    pub analysis: Analysis,
}
fn is_false(value: &bool) -> bool {
    !*value
}
fn legacy_linear_states() -> usize {
    128
}
fn is_legacy_linear_states(value: &usize) -> bool {
    *value == 128
}
enum ModelKind {
    Lumped(Network),
    Coupled(Box<CoupledModel<Network>>),
}

struct Model {
    kind: ModelKind,
    limit_context: Option<(operating_limits::Guard, Network)>,
}
impl DaeModel for Model {
    fn frequency_jacobian_correction(
        &self,
        f: f64,
    ) -> Result<Vec<(usize, usize, num_complex::Complex64)>> {
        match &self.kind {
            ModelKind::Lumped(m) => m.frequency_jacobian_correction(f),
            ModelKind::Coupled(m) => m.frequency_jacobian_correction(f),
        }
    }
    fn admit_harmonic_balance(&self) -> Result<()> {
        match &self.kind {
            ModelKind::Lumped(m) => m.admit_harmonic_balance(),
            ModelKind::Coupled(m) => m.admit_harmonic_balance(),
        }
    }

    fn linear_state_probes(&self) -> Result<Vec<crate::LinearStateProbe>> {
        match &self.kind {
            ModelKind::Lumped(m) => m.linear_state_probes(),
            ModelKind::Coupled(m) => m.linear_state_probes(),
        }
    }
    fn current_with_probes(&self, x: &[f64], probes: &[f64], out: &mut [f64]) -> Result<()> {
        match &self.kind {
            ModelKind::Lumped(m) => m.current_with_probes(x, probes, out),
            ModelKind::Coupled(m) => m.current_with_probes(x, probes, out),
        }
    }
    fn analytic_jacobian_with_probes(
        &self,
        x: &[f64],
        probes: &[f64],
    ) -> Result<Option<crate::JacobianEntries>> {
        match &self.kind {
            ModelKind::Lumped(m) => m.analytic_jacobian_with_probes(x, probes),
            ModelKind::Coupled(m) => m.analytic_jacobian_with_probes(x, probes),
        }
    }
    fn nonlinear_charge_remainder(
        &self,
        reference: &[f64],
        state: &[f64],
        out: &mut [f64],
    ) -> Result<bool> {
        match &self.kind {
            ModelKind::Lumped(m) => m.nonlinear_charge_remainder(reference, state, out),
            ModelKind::Coupled(m) => m.nonlinear_charge_remainder(reference, state, out),
        }
    }
    fn operating_limits(
        &self,
        state: &[f64],
        derivative: &[f64],
    ) -> Result<Vec<crate::OperatingLimit>> {
        let reports = match &self.kind {
            ModelKind::Lumped(m) => m.operating_limits(state, derivative),
            ModelKind::Coupled(m) => m.operating_limits(state, derivative),
        }?;
        match &self.limit_context {
            Some((guard, network)) => guard.complete_reports(network, state, derivative, reports),
            None => Ok(reports),
        }
    }
    fn dimension(&self) -> usize {
        match &self.kind {
            ModelKind::Lumped(m) => m.dimension(),
            ModelKind::Coupled(m) => m.dimension(),
        }
    }
    fn admit_frequencies(&self, f: &[f64]) -> Result<()> {
        match &self.kind {
            ModelKind::Lumped(m) => m.admit_frequencies(f),
            ModelKind::Coupled(m) => m.admit_frequencies(f),
        }
    }
    fn admit_time_domain(&self) -> Result<()> {
        match &self.kind {
            ModelKind::Lumped(m) => m.admit_time_domain(),
            ModelKind::Coupled(m) => m.admit_time_domain(),
        }
    }
    fn admit_periodic_reference(
        &self,
        context: &crate::PeriodicReferenceContext,
    ) -> Result<Option<crate::PeriodicReferenceAdmission>> {
        match &self.kind {
            ModelKind::Lumped(m) => m.admit_periodic_reference(context),
            ModelKind::Coupled(m) => m.admit_periodic_reference(context),
        }
    }
    fn admit_envelope(&self) -> Result<()> {
        match &self.kind {
            ModelKind::Lumped(m) => m.admit_envelope(),
            ModelKind::Coupled(m) => m.admit_envelope(),
        }
    }
    fn admit_envelope_band(&self, carriers: &[f64], offsets: &[f64]) -> Result<()> {
        match &self.kind {
            ModelKind::Lumped(m) => m.admit_envelope_band(carriers, offsets),
            ModelKind::Coupled(m) => m.admit_envelope_band(carriers, offsets),
        }
    }
    fn charge(&self, x: &[f64], out: &mut [f64]) -> Result<()> {
        match &self.kind {
            ModelKind::Lumped(m) => m.charge(x, out),
            ModelKind::Coupled(m) => m.charge(x, out),
        }
    }
    fn charge_increment(&self, from: &[f64], to: &[f64], out: &mut [f64]) -> Result<()> {
        match &self.kind {
            ModelKind::Lumped(m) => m.charge_increment(from, to, out),
            ModelKind::Coupled(m) => m.charge_increment(from, to, out),
        }
    }
    fn charge_increment_with_witness(
        &self,
        from: &[f64],
        to: &[f64],
        out: &mut [f64],
    ) -> Result<Option<crate::ChargeIncrementWitness>> {
        match &self.kind {
            ModelKind::Lumped(m) => m.charge_increment_with_witness(from, to, out),
            ModelKind::Coupled(m) => m.charge_increment_with_witness(from, to, out),
        }
    }
    fn current(&self, x: &[f64], out: &mut [f64]) -> Result<()> {
        match &self.kind {
            ModelKind::Lumped(m) => m.current(x, out),
            ModelKind::Coupled(m) => m.current(x, out),
        }
    }
    fn analytic_jacobian(&self, x: &[f64]) -> Result<Option<crate::JacobianEntries>> {
        match &self.kind {
            ModelKind::Lumped(m) => m.analytic_jacobian(x),
            ModelKind::Coupled(m) => m.analytic_jacobian(x),
        }
    }
}
fn harmonic_source(
    model: &ScaledModel<Model>,
    lattice: &hb::Lattice,
    terms: &[Coefficient],
) -> Result<hb::Spectrum> {
    harmonic_source_bounded(model, lattice, terms, None)
}
fn harmonic_source_bounded(
    model: &ScaledModel<Model>,
    lattice: &hb::Lattice,
    terms: &[Coefficient],
    limits: Option<&hb::AcceleratedLimits>,
) -> Result<hb::Spectrum> {
    if terms.len() > 4096 {
        return Err(Error::Budget);
    }
    let mut source = match limits {
        Some(limits) => hb::Spectrum::zeros_accelerated(model.dimension(), lattice, limits)?,
        None => hb::Spectrum::zeros(model.dimension(), lattice)?,
    };
    let modes = match limits {
        Some(limits) => lattice.modes_accelerated(limits)?,
        None => lattice.modes()?,
    };
    let count = modes.len();
    let mut used = std::collections::BTreeSet::new();
    for term in terms {
        if term.equation >= model.dimension() {
            return Err(Error::Dimension);
        }
        let index = modes
            .iter()
            .position(|mode| mode == &term.mode)
            .ok_or_else(|| Error::InvalidInput("source mode outside harmonic lattice".into()))?;
        let canonical = index.min(count - 1 - index);
        if !used.insert((term.equation, canonical)) {
            return Err(Error::InvalidInput(
                "duplicate harmonic source/conjugate".into(),
            ));
        }
        let value = hb::Fourier {
            re: term.re / model.equation_scales[term.equation],
            im: term.im / model.equation_scales[term.equation],
        };
        match limits {
            Some(limits) => {
                source.set_accelerated(lattice, limits, term.equation, &term.mode, value)?
            }
            None => source.set(lattice, term.equation, &term.mode, value)?,
        }
    }
    Ok(source)
}
fn physical_spectrum(
    model: &ScaledModel<Model>,
    spectrum: &hb::Spectrum,
    lattice: &hb::Lattice,
) -> Result<hb::Spectrum> {
    physical_spectrum_count(model, spectrum, lattice.mode_count()?)
}
fn physical_spectrum_count(
    model: &ScaledModel<Model>,
    spectrum: &hb::Spectrum,
    count: usize,
) -> Result<hb::Spectrum> {
    let mut physical = spectrum.clone();
    if physical.dimension != model.dimension()
        || physical.coefficients.len()
            != physical.dimension.checked_mul(count).ok_or(Error::Budget)?
    {
        return Err(Error::Dimension);
    }
    for state in 0..physical.dimension {
        for bin in 0..count {
            let c = &mut physical.coefficients[state * count + bin];
            c.re *= model.state_scales[state];
            c.im *= model.state_scales[state];
        }
    }
    if physical
        .coefficients
        .iter()
        .any(|v| !v.re.is_finite() || !v.im.is_finite())
    {
        return Err(Error::NonFinite);
    }
    Ok(physical)
}
pub fn execute(request: Request) -> Result<Value> {
    execute_observed(request, None)
}
/// Explicit synchronous HB-only diagnostic observer; the request and result
/// schemas, model, controls, and default execution remain unchanged.
pub fn execute_with_hb_progress(
    request: Request,
    progress: &mut hb::ProgressSession<'_>,
) -> Result<Value> {
    if !matches!(&request.analysis, Analysis::HbRefined { .. }) {
        return Err(Error::Unsupported("HB progress requires hb_refined".into()));
    }
    execute_observed(request, Some(progress))
}
fn execute_observed(
    request: Request,
    progress: Option<&mut hb::ProgressSession<'_>>,
) -> Result<Value> {
    #[cfg(test)]
    {
        execute_internal(request, progress, None)
    }
    #[cfg(not(test))]
    {
        execute_internal(request, progress)
    }
}
fn execute_internal(
    request: Request,
    progress: Option<&mut hb::ProgressSession<'_>>,
    #[cfg(test)] manufactured_guard: Option<operating_limits::Guard>,
) -> Result<Value> {
    if request.schema != "metaclaw.circuit-request/1" {
        return Err(Error::InvalidInput("circuit request schema".into()));
    }
    let mosfet_models: Vec<_> = request.network.elements.iter().enumerate().filter_map(|(index, element)| {
        if let crate::network::Element::Mosfet { terminals, parameters } = element {
            Some(json!({"element_index":index,"terminals":terminals,
                "terminal_order":["drain","gate","source","bulk"],"parameters":parameters}))
        } else {
            None
        }
    }).collect();
    if !mosfet_models.is_empty()
        && (!matches!(&request.analysis, Analysis::Dc { .. } | Analysis::Ac { .. })
            || request.em.is_some() || request.require_operating_limits)
    {
        return Err(Error::Unsupported("generic MOS admits uncoupled DC and small-signal AC only".into()));
    }
    if (request.network.has_linear_sources() || request.network.has_current_controlled_sources())
        && !matches!(
            &request.analysis,
            Analysis::Dc { .. } | Analysis::Ac { .. } | Analysis::Scattering { .. }
        )
    {
        return Err(Error::Unsupported(
            "linear sources are admitted only for DC, AC and scattering".into(),
        ));
    }
    if request.network.has_transmission_lines()
        && !matches!(
            &request.analysis,
            Analysis::Dc { .. }
                | Analysis::Ac { .. }
                | Analysis::Scattering { .. }
                | Analysis::SampledScattering { .. }
        )
    {
        return Err(Error::Unsupported(
            "distributed transmission lines and microstrip discontinuities are admitted only for DC, AC, scattering and sampled scattering".into(),
        ));
    }
    let distributed_models = request.network.distributed_model_metadata()?;
    if let Analysis::SampledScattering {
        ports,
        frequencies_hz,
        sampled_networks,
        options,
    } = &request.analysis
    {
        if request.em.is_some() || request.require_operating_limits {
            return Err(Error::Unsupported(
                "sampled_scattering has no DC-valid EM block or semiconductor operating point"
                    .into(),
            ));
        }
        let scattering = crate::sampled_network::analyze(
            &request.network,
            &request.state_scales,
            &request.equation_scales,
            ports,
            frequencies_hz,
            sampled_networks,
            options,
        )?;
        let mut admission = json!({"maximum_singular_value":1.0+crate::sampled_network::PASSIVITY_TOLERANCE,"negative_admittance_relative_tolerance":crate::sampled_network::PASSIVITY_TOLERANCE,"interpolation":false,"extrapolation":false,"dc_inferred":false,"causality_qualified":false});
        if sampled_networks.iter().any(|block| {
            matches!(
                &block.source,
                crate::sampled_network::Source::TouchstoneFile { .. }
            )
        }) {
            admission["external_maximum_i_plus_s_condition"] =
                json!(crate::sampled_network::EXTERNAL_MAXIMUM_CONDITION);
        }
        return Ok(
            json!({"schema":"metaclaw.circuit-result/1","status":"numerical_converged","evidence_layer":"original-equation numerical solution","physical_qualified":false,"installed_runtime_admitted":false,
            "result":{"analysis":"sampled_scattering","scope":"linear_frequency_only","scattering":scattering,"sampled_networks":sampled_networks,
            "sample_admission":admission,"distributed_models":distributed_models}}),
        );
    }
    request.network.validate()?;
    let admitted_network_states = match &request.analysis {
        Analysis::Dc { maximum_states, .. } | Analysis::Ac { maximum_states, .. } => {
            if ![128, 256].contains(maximum_states) {
                return Err(Error::InvalidInput(
                    "linear maximum_states must be128 or256".into(),
                ));
            }
            *maximum_states
        }
        Analysis::HbAccelerated { options, .. } | Analysis::HbRefined { options, .. } => {
            options.limits.maximum_states
        }
        Analysis::Scattering { .. } => 256,
        _ => 128,
    };
    if request.network.dimension() > admitted_network_states.min(256) {
        return Err(Error::Unsupported(
            "physical network state count exceeds this job's explicit state admission".into(),
        ));
    }
    let guard = request
        .require_operating_limits
        .then(|| operating_limits::Guard::new(&request.network))
        .transpose()?;
    #[cfg(test)]
    let guard = manufactured_guard.or(guard);
    let noise_network = request.network.clone();
    let has_em = request.em.is_some();
    if guard.is_some()
        && has_em
        && !matches!(
            &request.analysis,
            Analysis::Dc { .. }
                | Analysis::Ac { .. }
                | Analysis::Scattering { .. }
                | Analysis::HbAccelerated { .. }
        )
    {
        return Err(Error::Unsupported(
            "guarded EM jobs require an explicitly advertised EM analysis route".into(),
        ));
    }
    let linear_state_limit = if request
        .em
        .as_ref()
        .is_some_and(|em| em.resources.maximum_passive_states > 128)
    {
        256
    } else {
        128
    };
    let model_kind = match request.em {
        Some(em) => {
            let frequencies=match &request.analysis {
                Analysis::Dc { .. } => vec![0.],
                Analysis::Ac { frequencies_hz, .. } | Analysis::Scattering {frequencies_hz,..} => {
                    let mut f=vec![0.];f.extend(frequencies_hz);f
                },
                Analysis::Hb{lattice,..}=>lattice.frequencies_hz()?,
                Analysis::HbAccelerated{lattice,options,..}=>lattice.frequencies_accelerated(&options.limits)?,
                Analysis::HbRefined{lattice,options,..}=>lattice.frequencies_accelerated(&options.limits)?,
                Analysis::HbSweep{lattice,..}=>lattice.frequencies_hz()?,
                Analysis::PowerCharacterization{request}=>request.lattice.frequencies_accelerated(&request.controls.harmonic_balance.limits)?,
                Analysis::BandlimitedEnvelope{lattice,options,..}=>lattice.frequencies_accelerated(&options.envelope.harmonic_balance.limits)?,
                Analysis::PeriodicRf{..}|Analysis::AutonomousRf{..}=>vec![0.],
                _=>return Err(Error::Unsupported("job EM coupling currently requires explicit harmonic coverage; use library full-state transient only after broadband admission".into())),
            };
            ModelKind::Coupled(Box::new(CoupledModel::new_with_limits(
                request.network,
                em.realization,
                em.terminals,
                em.binding,
                &frequencies,
                em.resources,
            )?))
        }
        None => ModelKind::Lumped(request.network),
    };
    let model = Model {
        kind: model_kind,
        limit_context: guard.as_ref().map(|g| (g.clone(), noise_network.clone())),
    };
    let model = ScaledModel {
        model,
        state_scales: request.state_scales,
        equation_scales: request.equation_scales,
    };
    model.validate()?;
    let mut limit_evidence = None;
    let supplied_initialization = guard.as_ref().and_then(|_| {
        advanced_limits::existing_initialization(&request.analysis, model.dimension())
    });
    let mut initialization = None;
    let mut guard_members = advanced_limits::Ledger::default();
    let mut result = match request.analysis {
        Analysis::HbRefined {
            lattice,
            source,
            initial_physical_state,
            initial_fourier_guess,
            options,
            aft_tolerance,
            harmonic_tolerance,
            higher_orders,
            refinement_ladder,
            require_model_limits,
            observations,
        } => {
            if higher_orders.is_some() && refinement_ladder.is_some() {
                return Err(Error::InvalidInput(
                    "choose a single order pair or an explicit refinement ladder".into(),
                ));
            }
            let physical_guess_dc = initial_fourier_guess.as_ref().map(|_| {
                source
                    .iter()
                    .filter(|c| c.mode.iter().all(|k| *k == 0))
                    .map(|c| (c.equation, c.re))
                    .collect::<Vec<_>>()
            });
            let source = harmonic_source_bounded(&model, &lattice, &source, Some(&options.limits))?;
            let dc = (0..model.dimension())
                .map(|row| {
                    source
                        .get_accelerated(
                            &lattice,
                            &options.limits,
                            row,
                            &vec![0; lattice.orders.len()],
                        )
                        .map(|v| v.re)
                })
                .collect::<Result<Vec<_>>>()?;
            let initial = scale_initial(&model, &initial_physical_state)?;
            let (seed, guess_evidence) = if let Some(guess) = initial_fourier_guess {
                if has_em {
                    return Err(Error::Unsupported("physically bound Fourier initial guesses currently require a lumped network; EM binding cannot be omitted".into()));
                }
                let mut physical_dc = vec![0.; model.dimension()];
                for (row, value) in physical_guess_dc.ok_or(Error::Dimension)? {
                    physical_dc[row] = value;
                }
                let (seed, evidence) = guess.prepare(
                    &model,
                    FourierGuessTarget {
                        network: &noise_network,
                        state_scales: &model.state_scales,
                        equation_scales: &model.equation_scales,
                        dc_source: &physical_dc,
                    },
                    &lattice,
                    &options.limits,
                )?;
                (seed, Some(evidence))
            } else {
                let point = crate::linear::operating_point(&model, &dc, &initial, &options.newton)?;
                let mut seed =
                    hb::Spectrum::zeros_accelerated(model.dimension(), &lattice, &options.limits)?;
                for (row, value) in point.state.iter().enumerate() {
                    seed.set_accelerated(
                        &lattice,
                        &options.limits,
                        row,
                        &vec![0; lattice.orders.len()],
                        hb::Fourier { re: *value, im: 0. },
                    )?;
                }
                (seed, None)
            };
            let solved = if let Some(ladder) = refinement_ladder {
                if higher_orders.is_some() {
                    return Err(Error::InvalidInput(
                        "choose a single order pair or an explicit refinement ladder".into(),
                    ));
                }
                crate::characterization::refinement::refine_ladder_observed(
                    &model,
                    &lattice,
                    &source,
                    &options,
                    Some(&seed),
                    &ladder,
                    [aft_tolerance, harmonic_tolerance],
                    progress,
                )?
            } else if let Some(orders) = higher_orders {
                crate::characterization::refinement::refine_to_observed(
                    &model,
                    &lattice,
                    &source,
                    &options,
                    Some(&seed),
                    &orders,
                    [aft_tolerance, harmonic_tolerance],
                    progress,
                )?
            } else {
                crate::characterization::refinement::refine_observed(
                    &model,
                    &lattice,
                    &source,
                    &options,
                    Some(&seed),
                    [aft_tolerance, harmonic_tolerance],
                    progress,
                )?
            };
            if let Some(g) = &guard {
                guard_members.push(advanced_limits::refinement(
                    g,
                    &model,
                    &noise_network,
                    &solved,
                    &options.limits,
                )?)?;
            }
            let domain = crate::characterization::check_operating_domain(
                &model,
                &solved,
                &options.limits,
                require_model_limits,
            )?;
            let observed = refined_hb::observe(
                &model,
                &noise_network,
                &lattice,
                &solved,
                &options,
                &observations,
            )?;
            let mut value = json!({"analysis":"hb_refined","physical_state_spectrum":physical_spectrum_count(&model,&solved.spectrum,solved.lattice.modes_accelerated(&options.limits)?.len())?,"observations":observed,"model_domain":domain,"numerical":solved});
            if let Some(evidence) = guess_evidence {
                value["initial_fourier_guess"] = serde_json::to_value(evidence)
                    .map_err(|e| Error::InvalidInput(e.to_string()))?;
            }
            value
        }
        Analysis::PowerCharacterization { request } => {
            if request.state_scales != model.state_scales
                || request.equation_scales != model.equation_scales
            {
                return Err(Error::InvalidInput(
                    "characterization scales must match the enclosing physical circuit contract"
                        .into(),
                ));
            }
            if request.dc_source.len() != model.dimension() {
                return Err(Error::Dimension);
            }
            crate::finite(&request.dc_source)?;
            periodic_jobs::validate_power_bindings(&noise_network, &request)?;
            let mut voltage_rows = std::collections::BTreeSet::new();
            for (index, element) in noise_network.elements.iter().enumerate() {
                if matches!(element, crate::network::Element::VoltageSource { .. }) {
                    voltage_rows.insert(noise_network.branch_equation(index)?);
                }
            }
            for (row, &value) in request
                .dc_source
                .iter()
                .enumerate()
                .skip(noise_network.node_count)
            {
                if value != 0. && !voltage_rows.contains(&row) {
                    return Err(Error::Unsupported(format!(
                        "DC forcing on row {row} has no admitted external power binding"
                    )));
                }
            }
            let current_supplies = request.dc_source[..noise_network.node_count]
                .iter()
                .enumerate()
                .filter(|(_, current)| **current != 0.)
                .map(|(node, &current)| crate::characterization::CurrentSupply {
                    voltage: crate::characterization::Port {
                        positive: node,
                        negative: None,
                    },
                    current_into_positive_a: current,
                })
                .collect::<Vec<_>>();
            let report = if let Some(g) = &guard {
                crate::characterization::execute_with_member_observer(
                    &model.model,
                    &request,
                    &current_supplies,
                    &mut |member| {
                        match member {
                            crate::characterization::AcceptedMember::Dc { case_id, state } => {
                                if state.len() < model.dimension() {
                                    return Err(Error::Dimension);
                                }
                                guard_members.push(advanced_limits::bound(g.point(&model,&noise_network,&state[..model.dimension()],"characterization_actual_dc"),json!({"kind":"characterization_dc","case_id":case_id,"source_reference":"analysis.request.dc_source"}))?)?;
                            }
                            crate::characterization::AcceptedMember::Harmonic {
                                case_id,
                                input_per_tone_dbm,
                                refined,
                            } => {
                                guard_members.push(advanced_limits::bound(advanced_limits::refinement(g,&model,&noise_network,refined,&request.controls.harmonic_balance.limits),json!({"kind":"characterization_hb","case_id":case_id,"input_per_tone_dbm":input_per_tone_dbm,"source_reference":"analysis.request"}))?)?;
                            }
                            crate::characterization::AcceptedMember::Orbits {
                                case_id,
                                input_per_tone_dbm,
                                orbits,
                                options,
                            } => {
                                if orbits.len() != 3 {
                                    return Err(Error::Dimension);
                                }
                                for (grid, orbit) in orbits.iter().enumerate() {
                                    guard_members.push(advanced_limits::bound(advanced_limits::trajectory(g,&model,&noise_network,&orbit.trajectory,options),json!({"kind":"characterization_orbit","case_id":case_id,"input_per_tone_dbm":input_per_tone_dbm,"grid":grid,"period_s":orbit.period_s,"steps":orbit.trajectory.states.len()-1,"source_reference":"analysis.request"}))?)?;
                                }
                            }
                        }
                        Ok(())
                    },
                )?
            } else {
                crate::characterization::execute_with_current_supplies(
                    &model.model,
                    &request,
                    &current_supplies,
                )?
            };
            json!({"analysis":"power_characterization","numerical":report})
        }
        Analysis::BandlimitedEnvelope {
            lattice,
            mut drive,
            mut options,
            output,
        } => {
            if drive.dimension != model.dimension() || options.state_scales != model.state_scales {
                return Err(Error::InvalidInput(
                    "envelope physical dimension/scales must match the enclosing circuit".into(),
                ));
            }
            if let Some(output) = &output {
                self::output::admit_envelope_output(
                    output,
                    model.dimension(),
                    &lattice,
                    &options.envelope.harmonic_balance.limits,
                    options.steps_per_period,
                )?;
            }
            for term in &mut drive.terms {
                let scale = *model
                    .equation_scales
                    .get(term.equation)
                    .ok_or(Error::Dimension)?;
                term.value.re /= scale;
                term.value.im /= scale;
            }
            if let Some(initial) = &options.initial_state {
                options.initial_state = Some(scale_initial(&model, initial)?);
            }
            options.state_scales.fill(1.);
            let report = envelope::solve_bandlimited(&model, &lattice, &drive, &options)?;
            if let Some(g) = &guard {
                guard_members.push(advanced_limits::bandlimited(
                    g,
                    &model,
                    &noise_network,
                    &report,
                    &options.envelope.harmonic_balance.limits,
                )?)?;
            }
            if let Some(output) = &output {
                let projected = self::output::envelope_output(
                    &report,
                    output,
                    &model.state_scales,
                    &options.envelope.harmonic_balance.limits,
                )?;
                if !report.completed {
                    return Err(Error::AnalysisFailure {
                        stage: report
                            .failure
                            .clone()
                            .unwrap_or_else(|| "bandlimited envelope refused".into()),
                        receipt: projected,
                    });
                }
                json!({"analysis":"bandlimited_envelope","output_projection":projected})
            } else {
                let solved = report
                    .accepted_report()
                    .ok_or_else(|| Error::AnalysisFailure {
                        stage: report
                            .failure
                            .clone()
                            .unwrap_or_else(|| "bandlimited envelope refused".into()),
                        receipt: json!(report),
                    })?;
                let accepted = report.accepted_lattice.as_ref().ok_or(Error::Dimension)?;
                let count = accepted
                    .modes_accelerated(&options.envelope.harmonic_balance.limits)?
                    .len();
                let physical=solved.points.iter().map(|p|Ok(json!({"time_s":p.time_s,"spectrum":physical_spectrum_count(&model,&p.spectrum,count)?}))).collect::<Result<Vec<_>>>()?;
                json!({"analysis":"bandlimited_envelope","physical_points":physical,"accepted_lattice":accepted,"numerical":report})
            }
        }
        Analysis::PeriodicRf { mut request } => {
            if let Some(g) = &guard
                && !g.is_empty()
            {
                request.require_model_limits = true;
            }
            let value = if guard.is_some() {
                periodic_jobs::driven_guarded(&model, &noise_network, request, true)?
            } else {
                periodic_jobs::driven(&model, &noise_network, request)?
            };
            if let Some(g) = &guard {
                guard_members.push(advanced_limits::periodic_receipt(g, &value)?)?;
            }
            value
        }
        Analysis::AutonomousRf { mut request } => {
            if let Some(g) = &guard
                && !g.is_empty()
            {
                request.require_model_limits = true;
            }
            let value = if guard.is_some() {
                periodic_jobs::autonomous_guarded(&model, &noise_network, request, true)?
            } else {
                periodic_jobs::autonomous(&model, &noise_network, request)?
            };
            if let Some(g) = &guard {
                guard_members.push(advanced_limits::periodic_receipt(g, &value)?)?;
            }
            value
        }
        Analysis::Dc {
            source,
            initial,
            backend,
            options,
            maximum_states: _,
        } => {
            if guard.is_some() {
                model.admit_frequencies(&[0.])?;
            }
            let initial = scale_initial(&model, &initial)?;
            let source = model.scale_source(&source)?;
            let (point, statistics) = crate::linear::operating_point_with_backend(
                &model, &source, &initial, &options, backend,
            )?;
            if !mosfet_models.is_empty() {
                require_referenced_dc(&model, &point.state, "MOS")?;
            } else if noise_network.has_transmission_lines() {
                require_referenced_dc(&model, &point.state, "transmission-line")?;
            }
            if let Some(guard) = &guard {
                limit_evidence = Some(guard.point(
                    &model,
                    &noise_network,
                    &point.state,
                    "dc_operating_point",
                )?);
            }
            json!({"analysis":"dc","physical_state":model.physical_state(&point.state)?,"numerical":point,"solver_statistics":statistics})
        }
        Analysis::Ac {
            dc_source,
            initial,
            frequencies_hz,
            excitation,
            backend,
            options,
            maximum_states,
        } => {
            if frequencies_hz.is_empty()
                || frequencies_hz.len() > 512
                || frequencies_hz.iter().any(|f| !f.is_finite() || *f <= 0.)
                || excitation.len() != model.dimension()
            {
                return Err(Error::InvalidInput("AC frequency/source roster".into()));
            }
            if frequencies_hz.windows(2).any(|p| p[1] <= p[0]) {
                return Err(Error::InvalidInput(
                    "AC frequencies must strictly increase".into(),
                ));
            }
            if guard.is_some() {
                let mut f = vec![0.];
                f.extend(&frequencies_hz);
                model.admit_frequencies(&f)?;
            }
            let initial = scale_initial(&model, &initial)?;
            let dc_source = model.scale_source(&dc_source)?;
            let point = crate::linear::operating_point(&model, &dc_source, &initial, &options)?;
            if !mosfet_models.is_empty() {
                require_referenced_dc(&model, &point.state, "MOS")?;
            }
            if let Some(guard) = &guard {
                limit_evidence = Some(guard.point(
                    &model,
                    &noise_network,
                    &point.state,
                    "ac_dc_operating_point",
                )?);
            }
            let source: Vec<_> = excitation
                .iter()
                .zip(&model.equation_scales)
                .map(|(v, s)| num_complex::Complex64::new(v.re / s, v.im / s))
                .collect();
            let mut prepared = crate::linear::PreparedLinearSession::with_backend_and_state_limit(
                &model,
                &point,
                &options,
                backend,
                linear_state_limit.max(maximum_states),
            )?;
            let mut responses = Vec::with_capacity(frequencies_hz.len());
            for frequency in frequencies_hz {
                let state = prepared.response(frequency, &source)?;
                let physical: Vec<_> = state
                    .iter()
                    .zip(&model.state_scales)
                    .map(|(v, s)| hb::Fourier {
                        re: v.re * s,
                        im: v.im * s,
                    })
                    .collect();
                if physical
                    .iter()
                    .any(|v| !v.re.is_finite() || !v.im.is_finite())
                {
                    return Err(Error::NonFinite);
                }
                responses.push(json!({"frequency_hz":frequency,"physical_state":physical}));
            }
            json!({"analysis":"ac","phasor_convention":"peak exp(+j omega t)","physical_operating_point":model.physical_state(&point.state)?,"responses":responses,"numerical_operating_point":point,"linear_statistics":prepared.statistics()})
        }
        Analysis::SampledScattering { .. } => {
            unreachable!("sampled frequency path returned before the DAE path")
        }
        Analysis::Scattering {
            ports,
            dc_source,
            initial,
            frequencies_hz,
            options,
        } => {
            let initial = scale_initial(&model, &initial)?;
            let dc_source = model.scale_source(&dc_source)?;
            let mut covered = vec![0.];
            covered.extend(&frequencies_hz);
            model.admit_frequencies(&covered)?;
            let point = crate::linear::operating_point(&model, &dc_source, &initial, &options)?;
            if let Some(guard) = &guard {
                limit_evidence = Some(guard.point(
                    &model,
                    &noise_network,
                    &point.state,
                    "scattering_dc_operating_point",
                )?);
            }
            let scattering = crate::scattering::analyze(
                &model,
                &point,
                &options,
                noise_network.node_count,
                &model.state_scales,
                &model.equation_scales,
                &ports,
                &frequencies_hz,
            )?;
            json!({"analysis":"scattering","physical_operating_point":model.physical_state(&point.state)?,"scattering":scattering,"numerical_operating_point":point})
        }
        Analysis::Hb {
            lattice,
            initial_physical_state,
            source,
            options,
        } => {
            let source = harmonic_source(&model, &lattice, &source)?;
            let (seed, receipt, bias) = advanced_limits::seed(
                &model,
                &noise_network,
                guard.as_ref(),
                &lattice,
                &source,
                initial_physical_state.as_deref(),
                &options.newton,
                &hb::AcceleratedLimits::default(),
            )?;
            initialization = receipt;
            if let Some(bias) = bias {
                guard_members.push(bias)?;
            }
            let solved = hb::solve(&model, &lattice, &source, &options, seed.as_ref())?;
            if let Some(g) = &guard {
                guard_members.push(advanced_limits::spectrum(
                    g,
                    &model,
                    &noise_network,
                    &lattice,
                    &solved.spectrum,
                    &hb::AcceleratedLimits::default(),
                    None,
                )?)?;
            }
            json!({"analysis":"hb","physical_state_spectrum":physical_spectrum(&model,&solved.spectrum,&lattice)?,"numerical":solved,"lattice":lattice})
        }
        Analysis::HbAccelerated {
            lattice,
            source,
            options,
            initial_physical_state,
        } => {
            if guard.is_some() || initial_physical_state.is_some() {
                model.admit_frequencies(&lattice.frequencies_accelerated(&options.limits)?)?;
            }
            let source = harmonic_source_bounded(&model, &lattice, &source, Some(&options.limits))?;
            let seed = if let Some(physical) = initial_physical_state {
                let initial = scale_initial(&model, &physical)?;
                let mode = vec![0; lattice.orders.len()];
                let dc = (0..model.dimension())
                    .map(|row| {
                        source
                            .get_accelerated(&lattice, &options.limits, row, &mode)
                            .map(|x| x.re)
                    })
                    .collect::<Result<Vec<_>>>()?;
                model.admit_frequencies(&[0.])?;
                let point = crate::linear::operating_point(&model, &dc, &initial, &options.newton)?;
                let mut seed =
                    hb::Spectrum::zeros_accelerated(model.dimension(), &lattice, &options.limits)?;
                for (row, value) in point.state.iter().enumerate() {
                    seed.set_accelerated(
                        &lattice,
                        &options.limits,
                        row,
                        &mode,
                        hb::Fourier { re: *value, im: 0. },
                    )?;
                }
                initialization = Some(
                    json!({"schema":"metaclaw.hb-dc-initialization/1","initial_physical_state_consumed":true,"initial_guess_only":true,"dc_residual_norm":point.residual_norm,"dc_iterations":point.iterations}),
                );
                Some(seed)
            } else {
                None
            };
            let report = hb::solve_accelerated(&model, &lattice, &source, &options, seed.as_ref())?;
            let Some(solved) = &report.solution else {
                return Err(Error::AnalysisFailure {
                    stage: report
                        .failure
                        .clone()
                        .unwrap_or_else(|| "accelerated HB failed".into()),
                    receipt: json!(report),
                });
            };
            if let Some(guard) = &guard {
                limit_evidence = Some(guard.harmonic(
                    &model,
                    &noise_network,
                    &lattice,
                    solved,
                    &options.limits,
                )?);
            }
            let count = lattice.modes_accelerated(&options.limits)?.len();
            json!({"analysis":"hb_accelerated","physical_state_spectrum":physical_spectrum_count(&model,&solved.spectrum,count)?,"numerical":report,"lattice":lattice})
        }
        Analysis::HbSweep {
            lattice,
            initial_physical_state,
            dc_source,
            rf_source,
            parameters,
            options,
        } => {
            let dc = harmonic_source(&model, &lattice, &dc_source)?;
            let rf = harmonic_source(&model, &lattice, &rf_source)?;
            let (seed, receipt, bias) = advanced_limits::seed(
                &model,
                &noise_network,
                guard.as_ref(),
                &lattice,
                &dc,
                initial_physical_state.as_deref(),
                &options.solver.newton,
                &hb::AcceleratedLimits::default(),
            )?;
            initialization = receipt;
            if let Some(bias) = bias {
                guard_members.push(bias)?;
            }
            let solved = crate::continuation::harmonic_sweep(
                &model,
                &lattice,
                &dc,
                &rf,
                &parameters,
                seed.as_ref(),
                &options,
            )
            .map_err(|failure| Error::AnalysisFailure {
                stage: failure.error.to_string(),
                receipt: json!(failure.partial),
            })?;
            if let Some(g) = &guard {
                if solved.points.is_empty() {
                    return Err(Error::Dimension);
                }
                for (index, point) in solved.points.iter().enumerate() {
                    guard_members.push(advanced_limits::bound(advanced_limits::spectrum(g,&model,&noise_network,&lattice,&point.spectrum,&hb::AcceleratedLimits::default(),None),json!({"kind":"hb_sweep_point","index":index,"parameter":point.parameter,"input_identity":point.input_identity,"seed_identity":point.seed_identity,"source_reference":format!("result.numerical.points[{index}].source")}))?)?;
                }
            }
            let physical=solved.points.iter().map(|point|Ok(json!({"parameter":point.parameter,"spectrum":physical_spectrum(&model,&point.spectrum,&lattice)?}))).collect::<Result<Vec<_>>>()?;
            json!({"analysis":"hb_sweep","physical_points":physical,"numerical":solved,"lattice":lattice})
        }
        Analysis::Envelope {
            lattice,
            initial_physical_state,
            initial_source,
            sequence,
            options,
        } => {
            let initial = harmonic_source(&model, &lattice, &initial_source)?;
            let sequence: Vec<_> = sequence
                .iter()
                .map(|p| {
                    Ok(envelope::SourcePoint {
                        time_s: p.time_s,
                        source: harmonic_source(&model, &lattice, &p.coefficients)?,
                    })
                })
                .collect::<Result<_>>()?;
            let (seed, receipt, bias) = advanced_limits::seed(
                &model,
                &noise_network,
                guard.as_ref(),
                &lattice,
                &initial,
                initial_physical_state.as_deref(),
                &options.initial_hb.newton,
                &hb::AcceleratedLimits::default(),
            )?;
            initialization = receipt;
            if let Some(bias) = bias {
                guard_members.push(bias)?;
            }
            let solved = envelope::solve_with_initial(
                &model,
                &lattice,
                &initial,
                &sequence,
                &options,
                seed.as_ref(),
            )?;
            if let Some(g) = &guard {
                guard_members.push(advanced_limits::envelope(
                    g,
                    &model,
                    &noise_network,
                    &lattice,
                    &solved.initial_hb.spectrum,
                    &solved.points,
                    &hb::AcceleratedLimits::default(),
                )?)?;
            }
            let physical:Vec<_>=solved.points.iter().map(|p|Ok(json!({"time_s":p.time_s,"spectrum":physical_spectrum(&model,&p.spectrum,&lattice)?}))).collect::<Result<_>>()?;
            json!({"analysis":"envelope","physical_points":physical,"numerical":solved,"lattice":lattice})
        }
        Analysis::EnvelopeAccelerated {
            lattice,
            initial_physical_state,
            initial_source,
            sequence,
            options,
        } => {
            let limits = &options.harmonic_balance.limits;
            let initial = harmonic_source_bounded(&model, &lattice, &initial_source, Some(limits))?;
            let sequence = sequence
                .iter()
                .map(|point| {
                    Ok(envelope::SourcePoint {
                        time_s: point.time_s,
                        source: harmonic_source_bounded(
                            &model,
                            &lattice,
                            &point.coefficients,
                            Some(limits),
                        )?,
                    })
                })
                .collect::<Result<Vec<_>>>()?;
            let (seed, receipt, bias) = advanced_limits::seed(
                &model,
                &noise_network,
                guard.as_ref(),
                &lattice,
                &initial,
                initial_physical_state.as_deref(),
                &options.harmonic_balance.newton,
                limits,
            )?;
            initialization = receipt;
            if let Some(bias) = bias {
                guard_members.push(bias)?;
            }
            let report = envelope::solve_accelerated_with_initial(
                &model,
                &lattice,
                &initial,
                &sequence,
                &options,
                seed.as_ref(),
            )?;
            if let Some(g) = &guard
                && let Some(initial) = &report.initial_hb.solution
            {
                guard_members.push(advanced_limits::envelope(
                    g,
                    &model,
                    &noise_network,
                    &lattice,
                    &initial.spectrum,
                    &report.points,
                    limits,
                )?)?;
            }
            if !report.completed {
                return Err(Error::AnalysisFailure {
                    stage: report
                        .failure
                        .clone()
                        .unwrap_or_else(|| "accelerated envelope failed".into()),
                    receipt: json!(report),
                });
            }
            let count = lattice.modes_accelerated(limits)?.len();
            let physical=report.points.iter().map(|point|Ok(json!({"time_s":point.time_s,"spectrum":physical_spectrum_count(&model,&point.spectrum,count)?}))).collect::<Result<Vec<_>>>()?;
            json!({"analysis":"envelope_accelerated","physical_points":physical,"numerical":report,"lattice":lattice})
        }
        Analysis::Transient {
            source,
            initial,
            duration_s,
            steps,
            options,
        } => {
            source.validate(model.dimension())?;
            let initial = scale_initial(&model, &initial)?;
            let forcing = |t: f64, out: &mut [f64]| {
                let mut physical = vec![0.; out.len()];
                source.value(t, &mut physical)?;
                out.copy_from_slice(&model.scale_source(&physical)?);
                Ok(())
            };
            let solved =
                periodic::transient(&model, &forcing, &initial, 0., duration_s, steps, &options)?;
            if let Some(g) = &guard {
                guard_members.push(advanced_limits::trajectory(
                    g,
                    &model,
                    &noise_network,
                    &solved,
                    &options,
                )?)?;
            }
            let physical: Vec<_> = solved
                .states
                .iter()
                .map(|x| model.physical_state(x))
                .collect::<Result<_>>()?;
            json!({"analysis":"transient","physical_states":physical,"numerical":solved})
        }
        Analysis::AdaptiveTransient {
            source,
            initial,
            duration_s,
            mut options,
        } => {
            source.validate(model.dimension())?;
            if let Some(ramp) = &source.rf_turn_on {
                if options
                    .breakpoints_s
                    .iter()
                    .any(|t| !t.is_finite() || *t <= 0. || *t >= duration_s)
                    || options.breakpoints_s.windows(2).any(|p| p[1] <= p[0])
                {
                    return Err(Error::InvalidInput("adaptive breakpoint ordering".into()));
                }
                for time in [ramp.start_s, ramp.start_s + ramp.duration_s] {
                    if time > 0. && time < duration_s {
                        options.breakpoints_s.push(time);
                    }
                }
                options.breakpoints_s.sort_by(f64::total_cmp);
                options.breakpoints_s.dedup();
            }
            let initial = scale_initial(&model, &initial)?;
            if options.absolute_state_tolerances.len() != model.dimension() {
                return Err(Error::Dimension);
            }
            for (tolerance, scale) in options
                .absolute_state_tolerances
                .iter_mut()
                .zip(&model.state_scales)
            {
                *tolerance /= scale;
            }
            let forcing = |t: f64, out: &mut [f64]| {
                let mut physical = vec![0.; out.len()];
                source.value(t, &mut physical)?;
                out.copy_from_slice(&model.scale_source(&physical)?);
                Ok(())
            };
            let mut actual_initial = None;
            let mut accepted_stages = advanced_limits::AcceptedStages::default();
            let integrated = if let Some(g) = &guard {
                crate::adaptive::integrate_with_observer(
                    &model,
                    &forcing,
                    &initial,
                    0.,
                    duration_s,
                    &options,
                    Some(&mut |trajectory| {
                        if actual_initial.is_none() {
                            actual_initial =
                                Some(trajectory.states.first().ok_or(Error::Dimension)?.clone());
                        }
                        accepted_stages.push(
                            trajectory,
                            advanced_limits::trajectory(
                                g,
                                &model,
                                &noise_network,
                                trajectory,
                                &options.time,
                            )?,
                        )?;
                        Ok(())
                    }),
                )
            } else {
                crate::adaptive::integrate(&model, &forcing, &initial, 0., duration_s, &options)
            };
            let solved=integrated.map_err(|failure|Error::AnalysisFailure{stage:failure.error.to_string(),receipt:if guard.is_some(){json!({"partial":failure.partial,"completed_adaptive_stage_evidence":accepted_stages.partial(),"guard_failure":match &failure.error{Error::AnalysisFailure{receipt,..}=>receipt.clone(),_=>Value::Null}})}else{json!(failure.partial)}})?;
            if let Some(g) = &guard {
                guard_members.push(accepted_stages.finish()?)?;
                guard_members.push(advanced_limits::adaptive(g, &model, &noise_network, &{
                    let mut points = solved.points.clone();
                    if let Some(initial) = actual_initial {
                        points.first_mut().ok_or(Error::Dimension)?.state = initial;
                    }
                    points
                })?)?;
            }
            let physical: Vec<_> = solved
                .points
                .iter()
                .map(|point| {
                    Ok(json!({"time_s":point.time_s,"state":model.physical_state(&point.state)?}))
                })
                .collect::<Result<_>>()?;
            json!({"analysis":"adaptive_transient","physical_points":physical,"numerical":solved})
        }
        Analysis::TransientSparse {
            source,
            initial,
            duration_s,
            steps,
            options,
        } => {
            source.validate(model.dimension())?;
            let initial = scale_initial(&model, &initial)?;
            let forcing = |t: f64, out: &mut [f64]| {
                let mut physical = vec![0.; out.len()];
                source.value(t, &mut physical)?;
                out.copy_from_slice(&model.scale_source(&physical)?);
                Ok(())
            };
            let solved = periodic::transient_sparse(
                &model, &forcing, &initial, 0., duration_s, steps, &options,
            )
            .map_err(|failure| Error::AnalysisFailure {
                stage: failure.error.clone(),
                receipt: json!(failure),
            })?;
            if let Some(g) = &guard {
                guard_members.push(advanced_limits::trajectory(
                    g,
                    &model,
                    &noise_network,
                    &solved.trajectory,
                    &options,
                )?)?;
            }
            let physical = solved
                .trajectory
                .states
                .iter()
                .map(|state| model.physical_state(state))
                .collect::<Result<Vec<_>>>()?;
            json!({"analysis":"transient_sparse","physical_states":physical,"numerical":solved})
        }
        Analysis::DrivenPss {
            source,
            initial,
            period_s,
            steps_per_period,
            options,
        } => {
            source.validate(model.dimension())?;
            if source.rf_turn_on.is_some() {
                return Err(Error::InvalidInput(
                    "finite RF turn-on belongs to transient; periodic source must be stationary"
                        .into(),
                ));
            }
            for tone in &source.cosines {
                let cycles = period_s * tone.frequency_hz;
                if !cycles.is_finite()
                    || (cycles - cycles.round()).abs() > 1e-10 * cycles.abs().max(1.)
                {
                    return Err(Error::InvalidInput(
                        "forcing is not periodic over requested PSS period".into(),
                    ));
                }
            }
            let initial = scale_initial(&model, &initial)?;
            let forcing = |t: f64, out: &mut [f64]| {
                let mut physical = vec![0.; out.len()];
                source.value(t, &mut physical)?;
                out.copy_from_slice(&model.scale_source(&physical)?);
                Ok(())
            };
            let solved = periodic::driven_pss(
                &model,
                &forcing,
                &initial,
                period_s,
                steps_per_period,
                &options,
            )?;
            if let Some(g) = &guard {
                guard_members.push(advanced_limits::trajectory(
                    g,
                    &model,
                    &noise_network,
                    &solved.trajectory,
                    &options.time,
                )?)?;
            }
            let stability = periodic::floquet(&model, &solved, &options.time)?;
            let multipliers: Vec<_> = stability
                .multipliers
                .iter()
                .map(|z| json!({"re":z.re,"im":z.im}))
                .collect();
            let physical: Vec<_> = solved
                .trajectory
                .states
                .iter()
                .map(|x| model.physical_state(x))
                .collect::<Result<_>>()?;
            json!({"analysis":"driven_pss","physical_states":physical,"numerical":solved,"floquet_multipliers":multipliers,"maximum_multiplier_magnitude":stability.maximum_multiplier_magnitude})
        }
    };
    if limit_evidence.is_none()
        && let Some(g) = &guard
    {
        limit_evidence = Some(advanced_limits::root_family(
            g,
            "all_actual_analysis_members",
            guard_members,
        )?);
    }
    if let Some(evidence) = limit_evidence {
        result
            .as_object_mut()
            .ok_or(Error::Dimension)?
            .insert("operating_limits".into(), evidence);
    }
    if !distributed_models.is_empty() {
        result
            .as_object_mut()
            .ok_or(Error::Dimension)?
            .insert("distributed_models".into(), json!(distributed_models));
    }
    if !mosfet_models.is_empty() {
        result
            .as_object_mut()
            .expect("circuit analysis result object")
            .insert("mosfet_models".into(), json!(mosfet_models));
    }
    if initialization.is_none() {
        initialization = supplied_initialization;
    }
    if let Some(evidence) = initialization {
        result
            .as_object_mut()
            .ok_or(Error::Dimension)?
            .insert("initialization".into(), evidence);
    }
    Ok(
        json!({"schema":"metaclaw.circuit-result/1","status":"numerical_converged","evidence_layer":"original-equation numerical solution","physical_qualified":false,"installed_runtime_admitted":false,"result":result}),
    )
}
fn require_referenced_dc(model: &ScaledModel<Model>, state: &[f64], family: &str) -> Result<()> {
    // Zero residual can occur at infinitely many voltages on a floating line
    // or MOS gate. Check physical-coordinate rank before claiming DC or
    // small-signal results at that bias.
    let entries = model
        .model
        .analytic_jacobian(&model.physical_state(state)?)?
        .ok_or_else(|| {
            Error::Unsupported(
                format!("{family} DC rank requires an analytic Jacobian"),
            )
        })?;
    crate::derivatives::validate_entries(&entries)?;
    let n = model.dimension();
    if entries.dimension != n {
        return Err(Error::Dimension);
    }
    let mut matrix = nalgebra::DMatrix::<f64>::zeros(n, n);
    for (row, column, value) in entries.current {
        matrix[(row, column)] += value;
    }
    for row in 0..n {
        let scale = matrix.row(row).iter().fold(0f64, |a, b| a.max(b.abs()));
        if scale > 0. {
            for column in 0..n {
                matrix[(row, column)] /= scale;
            }
        }
    }
    for column in 0..n {
        let scale = matrix
            .column(column)
            .iter()
            .fold(0f64, |a, b| a.max(b.abs()));
        if scale > 0. {
            for row in 0..n {
                matrix[(row, column)] /= scale;
            }
        }
    }
    crate::finite(matrix.as_slice())?;
    let singular = matrix
        .try_svd(false, false, f64::EPSILON, 4096)
        .ok_or_else(|| {
            Error::Unsupported("DC uniqueness rank estimate did not converge".into())
        })?
        .singular_values;
    let tolerance = 64. * f64::EPSILON * n as f64 * singular.max();
    if singular.min() <= tolerance {
        return Err(Error::Unsupported(format!("{family} DC bias is not uniquely referenced; add an explicit physical DC reference or load")));
    }
    Ok(())
}

fn scale_initial(model: &ScaledModel<Model>, physical: &[f64]) -> Result<Vec<f64>> {
    if physical.len() != model.dimension() {
        return Err(Error::Dimension);
    }
    crate::finite(physical)?;
    let state: Vec<_> = physical
        .iter()
        .zip(&model.state_scales)
        .map(|(v, s)| v / s)
        .collect();
    crate::finite(&state)?;
    Ok(state)
}

#[cfg(test)]
mod charge_witness_forwarding {
    use super::*;
    #[test]
    fn private_job_model_keeps_the_source_built_witness() {
        use crate::devices::vbic::standard::{StandardVbicParameters, ThermalProfile};
        let network = Network {
            node_count: 1,
            elements: vec![crate::network::Element::StandardVbic {
                terminals: [Some(0), None, None, None],
                parameters: Box::new(StandardVbicParameters::bfq790_2015(
                    ThermalProfile::Isothermal,
                )),
                ambient_temperature_k: 298.15,
            }],
        };
        let a = network.initial_state(&[0.7]).unwrap();
        let mut b = a.clone();
        b[0] += 0.0001;
        let model = Model {
            kind: ModelKind::Lumped(network),
            limit_context: None,
        };
        let mut qa = vec![0.; a.len()];
        let mut qb = qa.clone();
        let mut d = qa.clone();
        model.charge(&a, &mut qa).unwrap();
        model.charge(&b, &mut qb).unwrap();
        model
            .charge_increment_with_witness(&a, &b, &mut d)
            .unwrap()
            .unwrap()
            .validate_against(&qa, &qb, &d)
            .unwrap();
    }
}

#[cfg(test)]
#[path = "job/advanced_guard_tests.rs"]
mod advanced_guard_tests;
