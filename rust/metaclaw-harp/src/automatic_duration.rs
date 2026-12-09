//! Automatic simulation-duration policy, ported from the Python solver.
//!
//! Faithful port of `python/metaclaw_solvers/harp/automatic_duration.py` and
//! of the `Evaluator.evaluate_auto_duration` control flow (HARP-033).
//! Opt-in finite-window transient indicators on one continuous Direct
//! trajectory: stable complex S11 at every requested frequency and sampled
//! whole-grid E/H decay are numerical indicators, not a continuum, CPML-tail
//! or independent physical-accuracy certificate. Hints only delay
//! eligibility. No source waveform, normalization or admitted horizon is
//! changed. Window maxima and repeated passes avoid instantaneous
//! zero-crossing stops; unsampled transients remain outside this indicator's
//! guarantee. A maximum-duration stop is explicitly unconverged.
//!
//! [`Policy`], [`estimate_duration`] and [`Monitor`] are pure and
//! executor-agnostic: any executor that reads back the port DFT and the E/H
//! energies at the monitor's absolute step targets can drive them.
//! [`drive_direct`] is the CPU [`Direct`] equivalent of the Python Evaluator
//! loop. Arithmetic follows the Python/NumPy evaluation order (Python `max`
//! and `min` tie rules, NumPy complex division and NumPy's SIMD array `abs`),
//! so decisions agree bitwise for the same observations. Python's int/float
//! literal types are preserved in reports.
use crate::{
    compiled::GaussianSource,
    direct::{Direct, State},
    observe::Complex64,
    prepare::gaussian_source,
};
use serde_json::{Map, Number, Value, json};
use std::{fmt, time::Instant};

const PI: f64 = core::f64::consts::PI;
/// Reference impedance of Python `antenna_observables.observables` and of the
/// monitor's incident-wave normalization.
const Z0: f64 = 50.;
/// 2^64: the first f64 integer that no longer fits u64.
const TWO_64: f64 = 18_446_744_073_709_551_616.;
const FIELDS: [&str; 14] = [
    "min_ns",
    "initial_ns",
    "max_ns",
    "check_window_ns",
    "samples_per_window",
    "consecutive_passes",
    "s11_tolerance",
    "energy_decay_tolerance",
    "source_envelope_tolerance",
    "source_spectral_floor",
    "max_observations",
    "minimum_cycles",
    "history_hint_ns",
    "q_hint",
];
const ESTIMATE_SCOPE: &str =
    "initial duration heuristic only; measured stopping indicators still required";
const SAMPLING_COST_SCOPE: &str = "inclusive synchronized spectrum/energy readback, decision and callback; observation_wall_s is a subset";
const INDICATOR_SCOPE: &str = "sampled whole-grid normalized E/H energy and every-bin complex S11; not full physical certification";
/// `receipt['automatic_duration']['cost_scope']` of the Python Evaluator.
pub const RECEIPT_COST_SCOPE: &str = "all sample synchronization/readback/decision/callback time included in production_wall_s and evaluation wall time";
/// Python wording, kept verbatim for report parity.
pub const COMPLETED_STEPS_SCOPE: &str = "last advance acknowledged by Evaluator; a failing native call may have an unacknowledged partial return";

/// Python exception class of a refusal; the message is kept verbatim.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ErrorKind {
    /// `ValueError`: refused policy, schedule, clock or sample target.
    Value,
    /// `TypeError`: the policy is not an object or names an unknown field.
    Type,
    /// `ArithmeticError`: nonfinite or mismatched observation or state.
    Arithmetic,
    /// The caller's observation callback failed; its message is preserved.
    Callback,
    /// The executor's advance failed.
    Execution,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DurationError {
    pub kind: ErrorKind,
    pub message: String,
}
impl DurationError {
    fn new(kind: ErrorKind, message: impl Into<String>) -> Self {
        Self {
            kind,
            message: message.into(),
        }
    }
    fn value(message: impl Into<String>) -> Self {
        Self::new(ErrorKind::Value, message)
    }
    fn arithmetic(message: impl Into<String>) -> Self {
        Self::new(ErrorKind::Arithmetic, message)
    }
}
impl fmt::Display for DurationError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{:?}: {}", self.kind, self.message)
    }
}
impl std::error::Error for DurationError {}

/// Python `max(a, b)`: the first argument unless the second is greater.
fn py_max(a: f64, b: f64) -> f64 {
    if b > a { b } else { a }
}
/// Python `min(a, b)`: the first argument unless the second is smaller.
fn py_min(a: f64, b: f64) -> f64 {
    if b < a { b } else { a }
}
fn number(value: f64) -> Value {
    Number::from_f64(value).map_or(Value::Null, Value::Number)
}
/// Exact f64 integer as a JSON integer; Python ints beyond u64 parse as f64.
fn integer(value: f64) -> Value {
    if value < TWO_64 {
        json!(value as u64)
    } else {
        number(value)
    }
}

/// A policy-derived number that keeps its Python int/float literal type.
#[derive(Clone, Debug, PartialEq)]
pub struct Num {
    value: f64,
    literal: Number,
}
impl Num {
    fn float(value: f64) -> Option<Self> {
        Number::from_f64(value).map(|literal| Self { value, literal })
    }
    fn literal(n: &Number) -> Self {
        // Integer literals convert as Python float(int): round half to even.
        Self {
            value: n.as_f64().unwrap_or(f64::NAN),
            literal: n.clone(),
        }
    }
    pub fn value(&self) -> f64 {
        self.value
    }
    pub fn to_json(&self) -> Value {
        Value::Number(self.literal.clone())
    }
    /// Python `max(self, other)`.
    fn max<'a>(&'a self, other: &'a Self) -> &'a Self {
        if other.value > self.value {
            other
        } else {
            self
        }
    }
}

/// Immutable, validated `AutomaticDurationPolicy`.
#[derive(Clone, Debug, PartialEq)]
pub struct Policy {
    min_ns: Num,
    initial_ns: Num,
    max_ns: Num,
    check_window_ns: Num,
    samples_per_window: usize,
    consecutive_passes: usize,
    s11_tolerance: Num,
    energy_decay_tolerance: Num,
    source_envelope_tolerance: Num,
    source_spectral_floor: Num,
    max_observations: usize,
    minimum_cycles: Num,
    history_hint_ns: Option<Num>,
    q_hint: Option<Num>,
}

impl Default for Policy {
    fn default() -> Self {
        Self::from_json(&Value::Object(Map::new())).expect("Python defaults are admitted")
    }
}

impl Policy {
    /// `AutomaticDurationPolicy(**value)`: absent keys take Python defaults,
    /// unknown keys are a `TypeError`, and `__post_init__` checks run in the
    /// Python order so the first refusal and its message match.
    pub fn from_json(value: &Value) -> Result<Self, DurationError> {
        let Some(object) = value.as_object() else {
            return Err(DurationError::new(
                ErrorKind::Type,
                "automatic-duration policy must be a JSON object of AutomaticDurationPolicy fields",
            ));
        };
        if let Some(key) = object.keys().find(|k| !FIELDS.contains(&k.as_str())) {
            return Err(DurationError::new(
                ErrorKind::Type,
                format!(
                    "AutomaticDurationPolicy.__init__() got an unexpected keyword argument '{key}'"
                ),
            ));
        }
        let positive = |n: &Number| n.as_f64().is_some_and(|x| x.is_finite() && x > 0.);
        let real =
            |name: &str, default: f64, admit: &dyn Fn(&Number) -> bool, message: &str| match object
                .get(name)
            {
                None => Ok(Num::float(default).expect("finite default")),
                Some(Value::Number(n)) if admit(n) => Ok(Num::literal(n)),
                Some(_) => Err(DurationError::value(format!("{message}{name}"))),
            };
        let value_message = "positive finite automatic-duration policy value: ";
        let min_ns = real("min_ns", 0.5, &positive, value_message)?;
        let initial_ns = real("initial_ns", 1., &positive, value_message)?;
        let max_ns = real("max_ns", 10., &positive, value_message)?;
        let check_window_ns = real("check_window_ns", 0.1, &positive, value_message)?;
        let s11_tolerance = real("s11_tolerance", 1e-4, &positive, value_message)?;
        let minimum_cycles = real("minimum_cycles", 10., &positive, value_message)?;
        if !(min_ns.value <= initial_ns.value && initial_ns.value <= max_ns.value)
            || max_ns.value > 1e6
        {
            return Err(DurationError::value(
                "require min_ns <= initial_ns <= max_ns <=1e6",
            ));
        }
        let unit = |n: &Number| {
            n.as_f64()
                .is_some_and(|x| x.is_finite() && 0. < x && x < 1.)
        };
        let ratio_message = "finite automatic-duration ratio in (0,1): ";
        let energy_decay_tolerance = real("energy_decay_tolerance", 1e-5, &unit, ratio_message)?;
        let source_envelope_tolerance =
            real("source_envelope_tolerance", 1e-6, &unit, ratio_message)?;
        let source_spectral_floor = real("source_spectral_floor", 1e-6, &unit, ratio_message)?;
        // Python `type(x) is int`: a JSON integer literal, never a float or bool.
        let count = |name: &str, default: usize, low: i128, high: i128| match object.get(name) {
            None => Ok(default),
            Some(Value::Number(n))
                if n.as_i64()
                    .map(i128::from)
                    .or_else(|| n.as_u64().map(i128::from))
                    .is_some_and(|x| low <= x && x <= high) =>
            {
                Ok(n.as_u64().expect("bounded positive integer") as usize)
            }
            Some(_) => Err(DurationError::value(format!(
                "finite automatic-duration count: {name}"
            ))),
        };
        let samples_per_window = count("samples_per_window", 4, 2, 32)?;
        let consecutive_passes = count("consecutive_passes", 3, 2, 128)?;
        let max_observations = count("max_observations", 4096, 2, 4096)?;
        let hint = |name: &str| match object.get(name) {
            None | Some(Value::Null) => Ok(None),
            Some(Value::Number(n)) if positive(n) => Ok(Some(Num::literal(n))),
            Some(_) => Err(DurationError::value(format!(
                "optional positive finite hint: {name}"
            ))),
        };
        let history_hint_ns = hint("history_hint_ns")?;
        let q_hint = hint("q_hint")?;
        Ok(Self {
            min_ns,
            initial_ns,
            max_ns,
            check_window_ns,
            samples_per_window,
            consecutive_passes,
            s11_tolerance,
            energy_decay_tolerance,
            source_envelope_tolerance,
            source_spectral_floor,
            max_observations,
            minimum_cycles,
            history_hint_ns,
            q_hint,
        })
    }

    /// `dataclasses.asdict(policy)`, literal types preserved.
    pub fn to_json(&self) -> Value {
        json!({
            "min_ns": self.min_ns.to_json(),
            "initial_ns": self.initial_ns.to_json(),
            "max_ns": self.max_ns.to_json(),
            "check_window_ns": self.check_window_ns.to_json(),
            "samples_per_window": self.samples_per_window,
            "consecutive_passes": self.consecutive_passes,
            "s11_tolerance": self.s11_tolerance.to_json(),
            "energy_decay_tolerance": self.energy_decay_tolerance.to_json(),
            "source_envelope_tolerance": self.source_envelope_tolerance.to_json(),
            "source_spectral_floor": self.source_spectral_floor.to_json(),
            "max_observations": self.max_observations,
            "minimum_cycles": self.minimum_cycles.to_json(),
            "history_hint_ns": self.history_hint_ns.as_ref().map(Num::to_json),
            "q_hint": self.q_hint.as_ref().map(Num::to_json),
        })
    }

    pub fn min_ns(&self) -> f64 {
        self.min_ns.value
    }
    pub fn initial_ns(&self) -> f64 {
        self.initial_ns.value
    }
    pub fn max_ns(&self) -> f64 {
        self.max_ns.value
    }
    pub fn check_window_ns(&self) -> f64 {
        self.check_window_ns.value
    }
    pub fn samples_per_window(&self) -> usize {
        self.samples_per_window
    }
    pub fn consecutive_passes(&self) -> usize {
        self.consecutive_passes
    }
    pub fn s11_tolerance(&self) -> f64 {
        self.s11_tolerance.value
    }
    pub fn energy_decay_tolerance(&self) -> f64 {
        self.energy_decay_tolerance.value
    }
    pub fn source_envelope_tolerance(&self) -> f64 {
        self.source_envelope_tolerance.value
    }
    pub fn source_spectral_floor(&self) -> f64 {
        self.source_spectral_floor.value
    }
    pub fn max_observations(&self) -> usize {
        self.max_observations
    }
    pub fn minimum_cycles(&self) -> f64 {
        self.minimum_cycles.value
    }
    pub fn history_hint_ns(&self) -> Option<f64> {
        self.history_hint_ns.as_ref().map(Num::value)
    }
    pub fn q_hint(&self) -> Option<f64> {
        self.q_hint.as_ref().map(Num::value)
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct EstimateReason {
    pub basis: &'static str,
    pub ns: Num,
}

/// `estimate_duration` result: a capped heuristic, never a stop certificate.
#[derive(Clone, Debug, PartialEq)]
pub struct Estimate {
    pub initial_ns: Num,
    pub unclamped_ns: Num,
    pub capped: bool,
    pub reasons: Vec<EstimateReason>,
    pub lowest_frequency_hz: f64,
    pub pulse_envelope_end_ns: f64,
}
impl Estimate {
    pub fn to_json(&self) -> Value {
        json!({
            "initial_ns": self.initial_ns.to_json(),
            "unclamped_ns": self.unclamped_ns.to_json(),
            "capped": self.capped,
            "reasons": self.reasons.iter()
                .map(|r| json!({"basis": r.basis, "ns": r.ns.to_json()}))
                .collect::<Vec<_>>(),
            "lowest_frequency_hz": self.lowest_frequency_hz,
            "pulse_envelope_end_ns": self.pulse_envelope_end_ns,
            "scope": ESTIMATE_SCOPE,
        })
    }
}

fn admitted_frequencies(frequencies: &[f64]) -> bool {
    (1..=4096).contains(&frequencies.len())
        && frequencies.iter().all(|f| f.is_finite() && *f > 0.)
        && frequencies.windows(2).all(|w| w[1] - w[0] > 0.)
}

/// Reusable duration intuition, explicitly a heuristic rather than admission.
///
/// Counts minimum cycles after the analytic Gaussian envelope tail; optional
/// Q uses the lowest requested frequency and the energy-decay target. History
/// may increase the hint. All estimates are capped, never a stop certificate.
pub fn estimate_duration(
    policy: &Policy,
    frequencies_hz: &[f64],
    source_width_hz: f64,
) -> Result<Estimate, DurationError> {
    if !admitted_frequencies(frequencies_hz)
        || !source_width_hz.is_finite()
        || source_width_hz <= 0.
    {
        return Err(DurationError::value(
            "finite positive requested frequencies and source width required",
        ));
    }
    let sigma = 1. / (2. * PI * source_width_hz);
    let pulse_end_ns =
        (6. + (-2. * policy.source_envelope_tolerance.value.ln()).sqrt()) * sigma * 1e9;
    let lowest = frequencies_hz.iter().copied().fold(f64::INFINITY, f64::min);
    let declared = policy.min_ns.max(&policy.initial_ns);
    let mut rows: Vec<(&'static str, f64, Option<&Num>)> = vec![
        ("declared_initial_minimum", declared.value, Some(declared)),
        (
            "pulse_envelope_plus_lowest_frequency_cycles",
            pulse_end_ns + policy.minimum_cycles.value / lowest * 1e9,
            None,
        ),
    ];
    if let Some(hint) = &policy.history_hint_ns {
        rows.push(("history_hint_only", hint.value, Some(hint)));
    }
    if let Some(q) = &policy.q_hint {
        rows.push((
            "Q_energy_tail_hint_at_lowest_frequency",
            pulse_end_ns
                + q.value * (1. / policy.energy_decay_tolerance.value).ln() / (2. * PI * lowest)
                    * 1e9,
            None,
        ));
    }
    if !pulse_end_ns.is_finite() || pulse_end_ns <= 0. || rows.iter().any(|r| !r.1.is_finite()) {
        return Err(DurationError::value(
            "duration heuristic arithmetic exceeds finite range",
        ));
    }
    let reasons: Vec<EstimateReason> = rows
        .into_iter()
        .map(|(basis, value, literal)| EstimateReason {
            basis,
            ns: literal
                .cloned()
                .unwrap_or_else(|| Num::float(value).expect("finite heuristic")),
        })
        .collect();
    let mut proposed = &reasons[0].ns;
    for reason in &reasons[1..] {
        proposed = proposed.max(&reason.ns);
    }
    let proposed = proposed.clone();
    let initial_ns = if proposed.value < policy.max_ns.value {
        proposed.clone()
    } else {
        policy.max_ns.clone()
    };
    Ok(Estimate {
        initial_ns,
        capped: proposed.value > policy.max_ns.value,
        unclamped_ns: proposed,
        reasons,
        lowest_frequency_hz: lowest,
        pulse_envelope_end_ns: pulse_end_ns,
    })
}

/// Native clock, admitted allocation and pulse of the trajectory to monitor.
#[derive(Clone, Copy, Debug)]
pub struct MonitorParams<'a> {
    pub dt_s: f64,
    /// Already-allocated native horizon (Python `Evaluator.steps`).
    pub max_steps: usize,
    pub frequencies_hz: &'a [f64],
    pub source_width_hz: f64,
    pub source_frequency_hz: f64,
    pub source_amplitude: f64,
}

/// One synchronized sample at an absolute native step target.
#[derive(Clone, Copy, Debug)]
pub struct Observation<'a> {
    pub steps: usize,
    pub s11: &'a [Complex64],
    pub source_voltage: &'a [Complex64],
    pub incident_wave: &'a [Complex64],
    pub electric_energy: f64,
    pub magnetic_energy: f64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Reason {
    Sampling,
    SamplingWindow,
    WindowPassed,
    IncompleteWindow,
    NotEligible,
    SourceFloor,
    DecayPending,
    S11Unstable,
    IndicatorsConverged,
    MaximumExhausted,
    InvalidSample,
    CallbackFailed,
    EvaluationFailed,
}
impl Reason {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Sampling => "sampling",
            Self::SamplingWindow => "sampling_window",
            Self::WindowPassed => "window_passed",
            Self::IncompleteWindow => "incomplete_window",
            Self::NotEligible => "not_eligible",
            Self::SourceFloor => "source_floor",
            Self::DecayPending => "decay_pending",
            Self::S11Unstable => "s11_unstable",
            Self::IndicatorsConverged => "indicators_converged",
            Self::MaximumExhausted => "maximum_exhausted",
            Self::InvalidSample => "invalid_sample",
            Self::CallbackFailed => "callback_failed",
            Self::EvaluationFailed => "evaluation_failed",
        }
    }
}

/// One `decision_history` row; callbacks receive it by shared reference.
#[derive(Clone, Debug, PartialEq)]
pub struct Decision {
    pub steps: usize,
    pub duration_ns: f64,
    pub electric_energy: f64,
    pub magnetic_energy: f64,
    pub source_floor_min: f64,
    pub incident_floor_min: f64,
    pub s11_max_delta: Option<f64>,
    pub worst_frequency_hz: Option<f64>,
    pub electric_decay_ratio: Option<f64>,
    pub magnetic_decay_ratio: Option<f64>,
    pub window_complete: bool,
    pub consecutive_passes: usize,
    pub converged: bool,
    pub stop: bool,
    pub reason: Reason,
}
impl Decision {
    pub fn to_json(&self) -> Value {
        json!({
            "steps": self.steps,
            "duration_ns": self.duration_ns,
            "electric_energy": self.electric_energy,
            "magnetic_energy": self.magnetic_energy,
            "source_floor_min": self.source_floor_min,
            "incident_floor_min": self.incident_floor_min,
            "s11_max_delta": self.s11_max_delta,
            "worst_frequency_hz": self.worst_frequency_hz,
            "electric_decay_ratio": self.electric_decay_ratio,
            "magnetic_decay_ratio": self.magnetic_decay_ratio,
            "window_complete": self.window_complete,
            "consecutive_passes": self.consecutive_passes,
            "converged": self.converged,
            "stop": self.stop,
            "reason": self.reason.as_str(),
        })
    }
}

/// Per-sample observation callback (Python `on_observation`). An `Err`
/// propagates as [`ErrorKind::Callback`] and marks `callback_failed`; it can
/// never become a successful completion.
pub type ObservationCallback<'c> = dyn FnMut(&Decision) -> Result<(), String> + 'c;

#[derive(Clone, Debug)]
struct WindowSample {
    sample_s: f64,
    s11: Vec<Complex64>,
    electric: f64,
    magnetic: f64,
    source_level: f64,
    incident_level: f64,
    steps: usize,
}

/// Bounded pure decision state (Python `DurationMonitor`); observe accepts
/// only completed sample targets, in order.
#[derive(Clone, Debug)]
pub struct Monitor {
    policy: Policy,
    dt_s: f64,
    frequencies: Vec<f64>,
    max_steps: usize,
    /// Exact integers; a huge check window can exceed u64, as Python ints do.
    window_steps: f64,
    stride: f64,
    targets: Vec<usize>,
    pulse_end_s: f64,
    source_reference: f64,
    estimate: Estimate,
    eligible_s: f64,
    history: Vec<Decision>,
    window: Vec<WindowSample>,
    previous_s11: Option<Vec<Complex64>>,
    e_peak: f64,
    h_peak: f64,
    passes: usize,
    reason: Reason,
    converged: bool,
    failed: bool,
    observation_wall_s: f64,
    sampling_wall_s: f64,
}

impl Monitor {
    pub fn new(policy: Policy, params: &MonitorParams<'_>) -> Result<Self, DurationError> {
        let p = params;
        if [p.dt_s, p.source_width_hz, p.source_frequency_hz]
            .iter()
            .any(|v| !v.is_finite() || *v <= 0.)
        {
            return Err(DurationError::value(
                "finite positive native clock/pulse parameters required",
            ));
        }
        if !p.source_amplitude.is_finite() || p.source_amplitude == 0. {
            return Err(DurationError::value(
                "finite nonzero native source amplitude required",
            ));
        }
        if p.max_steps == 0 {
            return Err(DurationError::value(
                "admitted steps and optional callable observer required",
            ));
        }
        if !admitted_frequencies(p.frequencies_hz) {
            return Err(DurationError::value(
                "bounded positive requested frequencies required",
            ));
        }
        let highest = p
            .frequencies_hz
            .iter()
            .copied()
            .fold(f64::NEG_INFINITY, f64::max);
        if py_max(p.source_frequency_hz, highest) * p.dt_s >= 0.5 {
            return Err(DurationError::value(
                "native source center and every requested frequency must be strictly below Nyquist",
            ));
        }
        // Floor is deliberate: an unaligned physical cap must never be exceeded.
        let horizon = policy.max_ns.value * 1e-9 / p.dt_s;
        let window = policy.check_window_ns.value * 1e-9 / p.dt_s;
        if !horizon.is_finite() || !window.is_finite() {
            return Err(DurationError::value(
                "finite quantized horizon/window required",
            ));
        }
        let floor = horizon.floor();
        if floor < 1. || floor >= TWO_64 || floor as u64 > p.max_steps as u64 {
            return Err(DurationError::value(
                "already-allocated native horizon must cover the policy maximum",
            ));
        }
        let max_steps = floor as usize;
        let window_steps = py_max(1., window.ceil());
        let stride = py_max(
            1.,
            (window_steps / (policy.samples_per_window - 1) as f64).ceil(),
        );
        // Exact for allocations below 2^53, as Python's correctly rounded int/int.
        let count = (max_steps as f64 / stride).ceil();
        if count > policy.max_observations as f64 {
            return Err(DurationError::value(
                "sampling schedule exceeds finite observation cap",
            ));
        }
        let mut targets = Vec::with_capacity(count as usize);
        if stride < max_steps as f64 {
            let step = stride as usize;
            let mut target = step;
            while target < max_steps {
                targets.push(target);
                match target.checked_add(step) {
                    Some(next) => target = next,
                    None => break,
                }
            }
        }
        targets.push(max_steps);
        let sigma = 1. / (2. * PI * p.source_width_hz);
        let pulse_end_s = (6. + (-2. * policy.source_envelope_tolerance.value.ln()).sqrt()) * sigma;
        let source_reference = p.source_amplitude.abs() * sigma * (2. * PI).sqrt();
        if !source_reference.is_finite() || source_reference <= 0. {
            return Err(DurationError::value(
                "finite positive native pulse spectral reference required",
            ));
        }
        let estimate = estimate_duration(&policy, p.frequencies_hz, p.source_width_hz)?;
        let eligible_s = estimate.initial_ns.value * 1e-9;
        Ok(Self {
            policy,
            dt_s: p.dt_s,
            frequencies: p.frequencies_hz.to_vec(),
            max_steps,
            window_steps,
            stride,
            targets,
            pulse_end_s,
            source_reference,
            estimate,
            eligible_s,
            history: Vec::new(),
            window: Vec::new(),
            previous_s11: None,
            e_peak: 0.,
            h_peak: 0.,
            passes: 0,
            reason: Reason::Sampling,
            converged: false,
            failed: false,
            observation_wall_s: 0.,
            sampling_wall_s: 0.,
        })
    }

    pub fn policy(&self) -> &Policy {
        &self.policy
    }
    pub fn dt_s(&self) -> f64 {
        self.dt_s
    }
    pub fn frequencies(&self) -> &[f64] {
        &self.frequencies
    }
    /// Absolute native step targets; the last one is the floored policy cap.
    pub fn targets(&self) -> &[usize] {
        &self.targets
    }
    pub fn max_steps(&self) -> usize {
        self.max_steps
    }
    /// Exact integer number of steps in one check window (may exceed u64).
    pub fn window_steps(&self) -> f64 {
        self.window_steps
    }
    /// Exact integer sample stride in steps (may exceed u64).
    pub fn sample_stride_steps(&self) -> f64 {
        self.stride
    }
    pub fn pulse_end_s(&self) -> f64 {
        self.pulse_end_s
    }
    pub fn source_reference(&self) -> f64 {
        self.source_reference
    }
    pub fn first_eligible_s(&self) -> f64 {
        self.eligible_s
    }
    pub fn estimate(&self) -> &Estimate {
        &self.estimate
    }
    pub fn history(&self) -> &[Decision] {
        &self.history
    }
    /// Report convergence: settled indicators and no failure.
    pub fn converged(&self) -> bool {
        self.converged && !self.failed
    }
    pub fn failed(&self) -> bool {
        self.failed
    }
    pub fn stop_reason(&self) -> Reason {
        self.reason
    }
    pub fn is_terminal(&self) -> bool {
        self.failed || self.converged || self.reason == Reason::MaximumExhausted
    }
    pub fn observation_wall_s(&self) -> f64 {
        self.observation_wall_s
    }
    pub fn sampling_wall_s(&self) -> f64 {
        self.sampling_wall_s
    }
    /// Inclusive readback + decision time of one sample, for executors that
    /// perform their own synchronized readback (Python `observe_evaluator`).
    pub fn record_sampling_wall(&mut self, seconds: f64) {
        self.sampling_wall_s += seconds;
    }
    /// A readback failure outside [`Monitor::observe`] (Python
    /// `observe_evaluator`'s handler): failed, `invalid_sample` unless a
    /// callback already failed.
    pub fn sampling_failed(&mut self) {
        self.failed = true;
        if self.reason != Reason::CallbackFailed {
            self.reason = Reason::InvalidSample;
        }
    }

    pub fn observe(&mut self, observation: &Observation<'_>) -> Result<Decision, DurationError> {
        self.observe_inner(observation, None)
    }
    pub fn observe_with(
        &mut self,
        observation: &Observation<'_>,
        callback: &mut ObservationCallback<'_>,
    ) -> Result<Decision, DurationError> {
        self.observe_inner(observation, Some(callback))
    }

    fn observe_inner(
        &mut self,
        observation: &Observation<'_>,
        callback: Option<&mut ObservationCallback<'_>>,
    ) -> Result<Decision, DurationError> {
        let began = Instant::now();
        let result = self.decide(observation, callback);
        if result.is_err() {
            self.sampling_failed();
        }
        self.observation_wall_s += began.elapsed().as_secs_f64();
        result
    }

    fn decide(
        &mut self,
        o: &Observation<'_>,
        callback: Option<&mut ObservationCallback<'_>>,
    ) -> Result<Decision, DurationError> {
        if self.is_terminal() {
            return Err(DurationError::value(
                "automatic-duration monitor is terminal",
            ));
        }
        let index = self.history.len();
        if index >= self.targets.len() || o.steps != self.targets[index] {
            return Err(DurationError::value(
                "sample must match the next absolute native step target",
            ));
        }
        let nf = self.frequencies.len();
        if [o.s11, o.source_voltage, o.incident_wave]
            .iter()
            .any(|a| a.len() != nf || a.iter().any(|c| !c.re.is_finite() || !c.im.is_finite()))
        {
            return Err(DurationError::arithmetic(
                "nonfinite or mismatched automatic-duration spectra",
            ));
        }
        if [o.electric_energy, o.magnetic_energy]
            .iter()
            .any(|v| !v.is_finite() || *v < 0.)
        {
            return Err(DurationError::arithmetic(
                "finite nonnegative electric and magnetic energies required",
            ));
        }
        self.e_peak = py_max(self.e_peak, o.electric_energy);
        self.h_peak = py_max(self.h_peak, o.magnetic_energy);
        let source_level = min_abs(o.source_voltage) / self.source_reference;
        let incident_level = min_abs(o.incident_wave) / (self.source_reference / (2. * Z0.sqrt()));
        if !source_level.is_finite() || !incident_level.is_finite() {
            return Err(DurationError::arithmetic(
                "finite normalized source and incident spectral floors required",
            ));
        }
        let sample_s = (o.steps as f64 - 0.5) * self.dt_s; // Direct native midpoint source clock.
        self.window.push(WindowSample {
            sample_s,
            s11: o.s11.to_vec(),
            electric: o.electric_energy,
            magnetic: o.magnetic_energy,
            source_level,
            incident_level,
            steps: o.steps,
        });
        let mut row = Decision {
            steps: o.steps,
            duration_ns: o.steps as f64 * self.dt_s * 1e9,
            electric_energy: o.electric_energy,
            magnetic_energy: o.magnetic_energy,
            source_floor_min: source_level,
            incident_floor_min: incident_level,
            s11_max_delta: None,
            worst_frequency_hz: None,
            electric_decay_ratio: None,
            magnetic_decay_ratio: None,
            window_complete: false,
            consecutive_passes: self.passes,
            converged: false,
            stop: false,
            reason: Reason::SamplingWindow,
        };
        if self.window.len() == self.policy.samples_per_window {
            let first = &self.window[0];
            let last = &self.window[self.window.len() - 1];
            let span = last.steps - first.steps;
            let full_window = self.window_steps < TWO_64 && span as u64 >= self.window_steps as u64;
            row.window_complete = full_window;
            let mut spectra: Vec<&[Complex64]> = Vec::with_capacity(self.window.len() + 1);
            if let Some(previous) = &self.previous_s11 {
                spectra.push(previous);
            }
            spectra.extend(self.window.iter().map(|w| w.s11.as_slice()));
            let mut delta = vec![0.; nf];
            for (index, a) in spectra.iter().enumerate() {
                for b in &spectra[index + 1..] {
                    for f in 0..nf {
                        let d = numpy_abs(Complex64 {
                            re: a[f].re - b[f].re,
                            im: a[f].im - b[f].im,
                        });
                        if d > delta[f] {
                            delta[f] = d;
                        }
                    }
                }
            }
            let mut worst = 0;
            for f in 1..nf {
                if delta[f] > delta[worst] {
                    worst = f; // np.argmax: first maximum.
                }
            }
            let window_max = |pick: fn(&WindowSample) -> f64| {
                let mut value = pick(&self.window[0]);
                for w in &self.window[1..] {
                    value = py_max(value, pick(w));
                }
                value
            };
            let e_ratio = (self.e_peak > 0.).then(|| window_max(|w| w.electric) / self.e_peak);
            let h_ratio = (self.h_peak > 0.).then(|| window_max(|w| w.magnetic) / self.h_peak);
            let eligible = full_window
                && first.sample_s >= self.pulse_end_s
                && o.steps as f64 * self.dt_s >= self.eligible_s;
            let mut floor = py_min(first.source_level, first.incident_level);
            for w in &self.window[1..] {
                floor = py_min(floor, py_min(w.source_level, w.incident_level));
            }
            let floors = floor >= self.policy.source_spectral_floor.value;
            let decay = match (e_ratio, h_ratio) {
                (Some(e), Some(h)) => py_max(e, h) <= self.policy.energy_decay_tolerance.value,
                _ => false,
            };
            let stable =
                self.previous_s11.is_some() && delta[worst] <= self.policy.s11_tolerance.value;
            let passed = eligible && floors && decay && stable;
            self.passes = if passed { self.passes + 1 } else { 0 };
            row.s11_max_delta = Some(delta[worst]);
            row.worst_frequency_hz = Some(self.frequencies[worst]);
            row.electric_decay_ratio = e_ratio;
            row.magnetic_decay_ratio = h_ratio;
            row.consecutive_passes = self.passes;
            row.reason = if passed {
                Reason::WindowPassed
            } else if !full_window {
                Reason::IncompleteWindow
            } else if !eligible {
                Reason::NotEligible
            } else if !floors {
                Reason::SourceFloor
            } else if !decay {
                Reason::DecayPending
            } else {
                Reason::S11Unstable
            };
            self.previous_s11 = self.window.pop().map(|w| w.s11);
            self.window.clear();
            if self.passes >= self.policy.consecutive_passes {
                self.converged = true;
                row.stop = true;
                row.converged = true;
                row.reason = Reason::IndicatorsConverged;
            }
        }
        if o.steps == self.max_steps && !self.converged {
            row.stop = true;
            row.reason = Reason::MaximumExhausted;
        }
        self.reason = row.reason;
        self.history.push(row.clone());
        if let Some(callback) = callback
            && let Err(message) = callback(&row)
        {
            self.reason = Reason::CallbackFailed;
            return Err(DurationError::new(ErrorKind::Callback, message));
        }
        Ok(row)
    }

    /// Python `DurationMonitor.report()`; wall-clock fields are measurements.
    pub fn report(&self) -> Value {
        let last = self.history.last();
        json!({
            "policy": self.policy.to_json(),
            "converged": self.converged(),
            "initial_estimate": self.estimate.to_json(),
            "stop_reason": self.reason.as_str(),
            "failed": self.failed,
            "max_steps": self.max_steps,
            "actual_steps": last.map_or(0, |d| d.steps),
            "actual_duration_ns": last.map_or(0., |d| d.duration_ns),
            "sample_stride_steps": integer(self.stride),
            "pulse_envelope_end_ns": self.pulse_end_s * 1e9,
            "first_eligible_ns": self.eligible_s * 1e9,
            "observation_wall_s": self.observation_wall_s,
            "sampling_wall_s": self.sampling_wall_s,
            "sampling_cost_scope": SAMPLING_COST_SCOPE,
            "decision_history": self.history.iter().map(Decision::to_json).collect::<Vec<_>>(),
            "same_fresh_trajectory": true,
            "indicator_scope": INDICATOR_SCOPE,
        })
    }

    /// Python `evaluate_auto_duration`'s failure handler: mark the monitor
    /// failed (`evaluation_failed` unless a sample or callback already
    /// failed) and report the last executor-acknowledged step count.
    pub fn evaluation_failure_report(&mut self, completed_steps: usize) -> Value {
        self.failed = true;
        if !matches!(self.reason, Reason::CallbackFailed | Reason::InvalidSample) {
            self.reason = Reason::EvaluationFailed;
        }
        let mut report = self.report();
        report["actual_steps"] = json!(completed_steps);
        report["actual_duration_ns"] = number(completed_steps as f64 * self.dt_s * 1e9);
        report["completed_steps_scope"] = json!(COMPLETED_STEPS_SCOPE);
        report
    }
}

/// NumPy 1.26 `np.abs` of a complex128 array (`loops_unary_complex`).
///
/// Every array length and stride takes this SIMD kernel on CPUs with FMA3 or
/// AVX512F, the path the Python reference runs on: `larger * sqrt(fma(r, r,
/// 1))` with `r = smaller / larger`, not the C runtime `hypot` that a scalar
/// `abs(np.complex128)` uses. The fused multiply-add is required for parity.
pub fn numpy_abs(c: Complex64) -> f64 {
    let (mut re, mut im) = (c.re.abs(), c.im.abs());
    // inf + j*nan and nan + j*inf are inf; x + j*nan and nan + j*x are nan.
    if re == f64::INFINITY {
        im = f64::INFINITY;
    }
    if im == f64::INFINITY {
        re = f64::INFINITY;
    }
    if re.is_nan() || im.is_nan() {
        return f64::NAN;
    }
    let (larger, smaller) = if im > re { (im, re) } else { (re, im) };
    let ratio = if larger == 0. || smaller == f64::INFINITY {
        0.
    } else {
        smaller / larger
    };
    ratio.mul_add(ratio, 1.).sqrt() * larger
}

/// `np.min(np.abs(values))` for finite values.
fn min_abs(values: &[Complex64]) -> f64 {
    let mut out = f64::INFINITY;
    for c in values {
        let a = numpy_abs(*c);
        if a < out {
            out = a;
        }
    }
    out
}

/// NumPy `complex128` division (Smith's method with a reciprocal scale).
fn numpy_divide(a: Complex64, b: Complex64) -> Complex64 {
    let (br, bi) = (b.re.abs(), b.im.abs());
    if br >= bi {
        if br == 0. && bi == 0. {
            Complex64 {
                re: a.re / br,
                im: a.im / br,
            }
        } else {
            let rat = b.im / b.re;
            let scl = 1. / (b.re + b.im * rat);
            Complex64 {
                re: (a.re + a.im * rat) * scl,
                im: (a.im - a.re * rat) * scl,
            }
        }
    } else {
        let rat = b.re / b.im;
        let scl = 1. / (b.im + b.re * rat);
        Complex64 {
            re: (a.re * rat + a.im) * scl,
            im: (a.im * rat - a.re) * scl,
        }
    }
}

/// `observables(V, I)['s11']` and `['incident_wave']` at z0 = 50 ohm.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PortObservables {
    /// `nan+0j` where the power-wave excitation is invalid, as in Python.
    pub s11: Complex64,
    pub incident_wave: Complex64,
}

/// Python `antenna_observables.observables` for one bin, in NumPy order.
pub fn port_observables(voltage: Complex64, current: Complex64) -> PortObservables {
    let real = |x: f64| Complex64 { re: x, im: 0. };
    let finite = |c: Complex64| c.re.is_finite() && c.im.is_finite();
    let zi = Complex64 {
        re: current.re * Z0 - current.im * 0.,
        im: current.re * 0. + current.im * Z0,
    };
    let (av, az) = (numpy_abs(voltage), numpy_abs(zi));
    let scale = if av.is_nan() || az.is_nan() {
        f64::NAN
    } else {
        py_max(av, az)
    };
    let (vn, zn) = if scale > 0. {
        (
            numpy_divide(voltage, real(scale)),
            numpy_divide(zi, real(scale)),
        )
    } else {
        (Complex64::default(), Complex64::default())
    };
    let incident = Complex64 {
        re: vn.re + zn.re,
        im: vn.im + zn.im,
    };
    let valid = scale > 0. && numpy_abs(incident) > 0. && finite(voltage) && finite(current);
    let s11 = if valid {
        numpy_divide(
            Complex64 {
                re: vn.re - zn.re,
                im: vn.im - zn.im,
            },
            incident,
        )
    } else {
        Complex64 {
            re: f64::NAN,
            im: 0.,
        }
    };
    let wave = Complex64 {
        re: voltage.re + zi.re,
        im: voltage.im + zi.im,
    };
    PortObservables {
        s11,
        incident_wave: numpy_divide(wave, real(2. * Z0.sqrt())),
    }
}

/// `0.5 * sum(x^2)` in FP64, accumulated sequentially in index order.
pub fn grid_energy(field: &[f32]) -> f64 {
    0.5 * field.iter().fold(0., |sum, &x| {
        let v = f64::from(x);
        sum + v * v
    })
}

/// Python `observe_evaluator` readback: port DFT spectra and E/H energies.
#[derive(Clone, Debug, PartialEq)]
pub struct Readback {
    pub steps: usize,
    pub s11: Vec<Complex64>,
    pub source_voltage: Vec<Complex64>,
    pub incident_wave: Vec<Complex64>,
    pub electric_energy: f64,
    pub magnetic_energy: f64,
}
impl Readback {
    /// `port_dft[3f + {0,1,2}]` is the raw V, I and source DFT of bin `f`.
    pub fn from_state(state: &State, frequency_count: usize) -> Self {
        Self::from_parts(
            state.completed_steps,
            &state.port_dft[..frequency_count * 3],
            grid_energy(&state.e),
            grid_energy(&state.h),
        )
    }
    /// A synchronized compact device readback, with the same port arithmetic
    /// as the CPU readback. The caller validates complete V/I/source triples;
    /// [`Monitor::observe`] validates the resulting shape and finite values.
    pub fn from_parts(
        steps: usize,
        port_dft: &[Complex64],
        electric_energy: f64,
        magnetic_energy: f64,
    ) -> Self {
        let frequency_count = port_dft.len() / 3;
        let mut s11 = Vec::with_capacity(frequency_count);
        let mut source_voltage = Vec::with_capacity(frequency_count);
        let mut incident_wave = Vec::with_capacity(frequency_count);
        for f in 0..frequency_count {
            let ports = port_observables(port_dft[3 * f], port_dft[3 * f + 1]);
            s11.push(ports.s11);
            incident_wave.push(ports.incident_wave);
            source_voltage.push(port_dft[3 * f + 2]);
        }
        Self {
            steps,
            s11,
            source_voltage,
            incident_wave,
            electric_energy,
            magnetic_energy,
        }
    }
    pub fn observation(&self) -> Observation<'_> {
        Observation {
            steps: self.steps,
            s11: &self.s11,
            source_voltage: &self.source_voltage,
            incident_wave: &self.incident_wave,
            electric_energy: self.electric_energy,
            magnetic_energy: self.magnetic_energy,
        }
    }
}

/// A completed automatic-duration Direct run (stopped or exhausted).
#[derive(Clone, Debug)]
pub struct DriveOutcome {
    pub monitor: Monitor,
    pub completed_steps: usize,
    /// `(start, count)` of every Direct advance, contiguous from step 0.
    pub advances: Vec<(usize, usize)>,
}
impl DriveOutcome {
    /// Python `receipt['automatic_duration']`, including its cost scope.
    pub fn receipt_report(&self) -> Value {
        let mut report = self.monitor.report();
        report["cost_scope"] = json!(RECEIPT_COST_SCOPE);
        report
    }
}

/// A refused or failed run. `report` is absent when the monitor was never
/// constructed (refusal before propagation), as for the Python constructor.
#[derive(Clone, Debug)]
pub struct DriveFailure {
    pub error: DurationError,
    pub report: Option<Value>,
}

/// Python `Evaluator.evaluate_auto_duration` for the CPU Direct executor.
///
/// Advances one fresh trajectory to each monitor target, reads back the port
/// DFT and E/H energies, observes and stops at the first stop decision. The
/// source waveform, clock and normalization are unchanged. Afterwards it
/// applies the Python step-counter and finite-state checks. The caller then
/// reads `direct.state()` and must truncate per-step history to
/// `completed_steps`; unexecuted allocation is never a measured tail.
///
/// Rust-only refusals (fail closed): a non-fresh Direct (Rust has no reset;
/// construct a new Direct), a port reference other than 50 ohm, and source
/// parameters that do not reproduce the Direct pulse bit for bit.
pub fn drive_direct(
    direct: &mut Direct<'_>,
    policy: Policy,
    source: GaussianSource,
    mut callback: Option<&mut ObservationCallback<'_>>,
) -> Result<DriveOutcome, DriveFailure> {
    let config = *direct.config();
    let refuse = |message: &str| DriveFailure {
        error: DurationError::value(message),
        report: None,
    };
    if config.resistance != Z0 {
        return Err(refuse(
            "automatic-duration S11 readback requires the 50 ohm Direct port reference",
        ));
    }
    let bound = gaussian_source(
        config.pulse.len(),
        config.dt,
        source.amplitude,
        source.frequency_hz,
        source.width_hz,
        source.phase,
    )
    .is_ok_and(|pulse| {
        pulse.len() == config.pulse.len()
            && pulse
                .iter()
                .zip(config.pulse)
                .all(|(a, b)| a.to_bits() == b.to_bits())
    });
    if !bound {
        return Err(refuse(
            "automatic-duration source parameters must reproduce the Direct pulse",
        ));
    }
    if direct.state().completed_steps != 0 {
        return Err(refuse(
            "automatic duration requires a fresh Direct trajectory; construct a new Direct",
        ));
    }
    let mut monitor = Monitor::new(
        policy,
        &MonitorParams {
            dt_s: config.dt,
            max_steps: config.pulse.len(),
            frequencies_hz: config.frequencies,
            source_width_hz: source.width_hz,
            source_frequency_hz: source.frequency_hz,
            source_amplitude: source.amplitude,
        },
    )
    .map_err(|error| DriveFailure {
        error,
        report: None,
    })?;
    let fail = |monitor: &mut Monitor, completed: usize, error: DurationError| DriveFailure {
        error,
        report: Some(monitor.evaluation_failure_report(completed)),
    };
    let targets = monitor.targets.clone();
    let mut advances = Vec::with_capacity(targets.len());
    let nf = config.frequencies.len();
    for target in targets {
        let start = direct.state().completed_steps;
        if let Err(e) = direct.advance(target - start) {
            let error = DurationError::new(
                ErrorKind::Execution,
                format!("Direct advance failed: {e:?}"),
            );
            return Err(fail(&mut monitor, start, error));
        }
        advances.push((start, target - start));
        let began = Instant::now();
        let mut readback = Readback::from_state(direct.state(), nf);
        readback.electric_energy += direct.polarization_energy();
        let result = monitor.observe_inner(&readback.observation(), callback.as_deref_mut());
        monitor.record_sampling_wall(began.elapsed().as_secs_f64());
        match result {
            Ok(decision) if decision.stop => break,
            Ok(_) => {}
            Err(error) => return Err(fail(&mut monitor, target, error)),
        }
    }
    let state = direct.state();
    let completed = state.completed_steps;
    if state.port[4] != completed as f64 {
        let error = DurationError::arithmetic(
            "Native physical step counter differs from requested completed horizon",
        );
        return Err(fail(&mut monitor, completed, error));
    }
    for (name, field) in [
        ("e", &state.e),
        ("h", &state.h),
        ("he", &state.he),
        ("hh", &state.hh),
    ] {
        if field.iter().any(|x| !x.is_finite()) {
            let error = DurationError::arithmetic(format!(
                "Nonfinite antenna field or CPML history: {name}"
            ));
            return Err(fail(&mut monitor, completed, error));
        }
    }
    Ok(DriveOutcome {
        monitor,
        completed_steps: completed,
        advances,
    })
}
