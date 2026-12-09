//! Planar two-port evaluation, ported from the Python solver
//! (`python/metaclaw_solvers/harp/planar_two_port.py`, `harp-planar-two-port-direct/4`).
//!
//! Independent one-port views of one physical scene supply multiple
//! disjoint, power-conjugate legacy current-profile apertures. Each requested
//! excitation drives one aperture with the production midpoint Thevenin
//! terminal and terminates every other aperture with the same primitive at zero
//! source and its own real positive reference resistance. Terminal histories use the `(n+1/2)dt`
//! clock and the `exp(-i omega t)` Fourier sign; actual sampled Thevenin source
//! spectra divided by R form the Norton diagonal, and Kurokawa real-reference
//! power waves `a=(V+RI)/(2 sqrt(R))`, `b=(V-RI)/(2 sqrt(R))` give
//! `S = b a^-1`. Neither reciprocity nor losslessness is imposed.
//!
//! This port executes on the CPU in FP32 (the accepted Direct cell kernels) or
//! FP64 (the original REAL=double kernels). An explicitly registered binary
//! owner also executes the existing FP64 CUDA kernels, without CPU fallback.
//! It is not a modal microstrip
//! calibration and never awards physical qualification: the drawn aperture is
//! the source model, with zero de-embedding.
pub mod capture;
mod construct;
#[cfg(feature = "canonical-cuda")]
mod cuda;
mod executor;
mod extract;
mod report;
mod request;

pub use construct::{
    LegacyPortViews, OwnedCoefficients, Problem, SourceDrive, TerminalKind, TerminalSupport,
    construct, construct_legacy_views, prepare_legacy_port_views,
};
pub(crate) use construct::face_clock_bound;
pub use executor::{
    FieldCoefficients, MultiTerminal, MultiTerminalConfig, Real, Terminal, TwoTerminal,
    TwoTerminalConfig, UniformTerminal,
};
pub use extract::{
    ApertureObservation, NScattering, Scattering, ScatteringError, complex_divide,
    extract_scattering, extract_scattering_n, observe_aperture_history, single_column, spectra,
    spectra_n,
};
pub use report::{Excitation, LineModeSpectra, TwoPortRun, run_in_directory};
pub use request::{Admitted, DEVICE_SAMPLING, LEAN_KERNELS, Device, Execution, Precision, Settings, admit};

#[cfg(feature = "canonical-cuda")]
pub use cuda::{
    CudaExecutor, CudaFactory, LineProbeSpectra, estimated_device_bytes, register_cuda_factory,
    registered_cuda_factory,
};

#[cfg(not(feature = "canonical-cuda"))]
pub fn estimated_device_bytes(_: &Admitted<'_>) -> Result<usize, TwoPortError> {
    Err(TwoPortError::Unsupported(
        "CUDA two-port execution is unavailable in this build; enable feature canonical-cuda (no CPU fallback)".into(),
    ))
}

use crate::observe::Complex64;
use serde_json::Value;
use std::time::Instant;

/// Algorithm/contract revision of the Python composition reproduced here.
pub const IMPLEMENTATION: &str = "harp-planar-two-port-direct/4";
/// Identity of the Rust CPU executor that actually ran the propagation.
pub const EXECUTOR: &str = "metaclaw-harp-rust-two-terminal-direct/1";
pub const CUDA_EXECUTOR: &str = "metaclaw-harp-rust-two-terminal-cuda-fp64/1";
/// Per-owner context/module/graph reserve, matching the existing resident
/// driver's conservative 1 GiB policy. This is separate from exact payload.
pub const CUDA_CONTEXT_RESERVE_BYTES: usize = 1024 * 1024 * 1024;
/// Legacy port representation admitted by the passive terminal.
pub const LEGACY: &str = "uniform_current_profile_v1";
/// Legacy/default terminal reference resistance.
pub const RESISTANCE_OHM: f64 = 50.;

/// Failure classes, aligned with the Python exceptions the caller maps.
#[derive(Clone, Debug, PartialEq)]
pub enum TwoPortError {
    /// Request contradicts the admitted contract (Python `ValueError`).
    Rejected(String),
    /// Admitted by Python but not ported to this Rust CPU route.
    Unsupported(String),
    /// Caller cancellation before or between native chunks (`Cancelled`).
    Cancelled(String),
    /// Wall deadline exceeded between native chunks (`TimeoutError`).
    Timeout(String),
    /// Counted allocation exceeds the explicit memory budget (`MemoryError`).
    Memory(String),
    /// Nonfinite or invalid spectra, counters or extraction (`ArithmeticError`).
    Arithmetic(String),
    /// Artifact directory or file failure.
    Io(String),
}

impl TwoPortError {
    /// Stable machine-readable class for a worker transport.
    pub fn kind(&self) -> &'static str {
        match self {
            Self::Rejected(_) => "rejected",
            Self::Unsupported(_) => "unsupported",
            Self::Cancelled(_) => "cancelled",
            Self::Timeout(_) => "timeout",
            Self::Memory(_) => "memory",
            Self::Arithmetic(_) => "arithmetic",
            Self::Io(_) => "io",
        }
    }
    pub fn message(&self) -> &str {
        match self {
            Self::Rejected(m)
            | Self::Unsupported(m)
            | Self::Cancelled(m)
            | Self::Timeout(m)
            | Self::Memory(m)
            | Self::Arithmetic(m)
            | Self::Io(m) => m,
        }
    }
}

impl core::fmt::Display for TwoPortError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        write!(f, "{}: {}", self.kind(), self.message())
    }
}

impl std::error::Error for TwoPortError {}

pub(crate) fn rejected<T>(message: impl Into<String>) -> Result<T, TwoPortError> {
    Err(TwoPortError::Rejected(message.into()))
}

/// Progress sink receiving `(phase, fraction)`.
pub type Progress<'a> = &'a mut dyn FnMut(&str, f64);

/// Caller hooks. Both are polled before preparation and between bounded
/// native chunks (`chunk_steps`, or every step for `scalar_reference`).
#[derive(Default)]
pub struct Control<'a> {
    /// Receives `(phase, fraction)` exactly as the Python progress callback.
    pub progress: Option<Progress<'a>>,
    /// Returns true to cancel; the run then returns no S matrix.
    pub cancel: Option<&'a dyn Fn() -> bool>,
}

impl Control<'_> {
    fn notify(&mut self, log: &mut Vec<String>, phase: &str, fraction: f64) {
        log.push(format!("{phase} {fraction:.6}"));
        if let Some(progress) = self.progress.as_mut() {
            progress(phase, fraction);
        }
    }
    fn cancelled(&self) -> bool {
        self.cancel.is_some_and(|c| c())
    }
}

/// Execute the requested excitations and extract the two-port response.
///
/// `compiled` is the Filter Designer's compiled two-view request (the same
/// mapping `planar_two_port.run` consumes). No files are written; see
/// [`run_in_directory`] for the create-exclusive artifact variant.
pub fn run(compiled: &Value, mut control: Control<'_>) -> Result<TwoPortRun, TwoPortError> {
    let mut log = Vec::new();
    run_logged(compiled, &mut control, &mut log)
}

/// Execute one column of a complete request for the layout scheduler only.
/// The caller must reserve the original native allocation estimate before
/// calling this function. Ordinary `run` callers retain sequential execution.
/// The returned column is in the original port basis, including P2 histories.
pub(crate) fn run_excitation(
    compiled: &Value,
    driven: usize,
    mut control: Control<'_>,
) -> Result<TwoPortRun, TwoPortError> {
    let started = Instant::now();
    let mut admitted = admit(compiled)?;
    if driven >= admitted.cases.len()
        || admitted.settings.excitation_ports.len() != admitted.cases.len()
    {
        return rejected(
            "Independent excitation requires a complete request and an admitted port index",
        );
    }
    let clock = Clock {
        started,
        deadline_s: admitted.settings.max_wall_s,
    };
    clock.check(&control)?;
    let mut log = Vec::new();
    let mark = Instant::now();
    let problem = construct(&admitted)?;
    let mut timing = vec![("compile_views".into(), mark.elapsed().as_secs_f64())];
    let counted = problem.owned_bytes(admitted.settings.precision);
    if counted as f64 > admitted.settings.memory_limit_bytes {
        return Err(TwoPortError::Memory(format!(
            "Counted owned allocation {counted} bytes exceeds memory_limit_bytes"
        )));
    }
    let label = format!("P{}", driven + 1);
    admitted.settings.excitation_ports = vec![label.clone()];
    admitted.settings.effective["excitation_ports"] = serde_json::json!([label]);
    let solved = match admitted.settings.precision {
        Precision::Float32 => report::solve::<f32>(
            &admitted,
            &problem,
            &mut control,
            &mut log,
            &mut timing,
            &clock,
        ),
        Precision::Float64 => report::solve::<f64>(
            &admitted,
            &problem,
            &mut control,
            &mut log,
            &mut timing,
            &clock,
        ),
    }?;
    let original = admitted.settings.clone();
    admitted.settings.throughput_only = true;
    let mut finished = report::finish(&admitted, &problem, solved, counted, timing)?;
    finished.settings = original;
    clock.check(&control)?;
    finished
        .runtime_s
        .push(("total".into(), started.elapsed().as_secs_f64()));
    Ok(finished)
}

/// Reassemble independent columns in the original order with the same full
/// scattering extraction as `run`. Histories may already have been consumed
/// by the layout driver's observation-window check. Generic runtime phases
/// are summed task durations; the scheduler reports actual job wall time.
pub(crate) fn combine_excitations(
    compiled: &Value,
    columns: Vec<TwoPortRun>,
) -> Result<TwoPortRun, TwoPortError> {
    let admitted = admit(compiled)?;
    if admitted.settings.excitation_ports.len() != admitted.cases.len()
        || columns.len() != admitted.cases.len()
    {
        return rejected("Combining independent excitations requires a complete N-port request");
    }
    for (driven, column) in columns.iter().enumerate() {
        let label = format!("P{}", driven + 1);
        let mut expected_settings = admitted.settings.clone();
        expected_settings.excitation_ports = vec![label.clone()];
        expected_settings.effective["excitation_ports"] = serde_json::json!([label]);
        // Each queued column receives the remaining whole-job deadline.
        expected_settings.max_wall_s = column.settings.max_wall_s;
        expected_settings.effective["max_wall_s"] = column.settings.effective["max_wall_s"].clone();
        if column.design_revision != admitted.design_revision
            || column.compiler_version != admitted.compiler_version
            || column.dt.to_bits() != admitted.dt.to_bits()
            || column.steps != admitted.steps
            || column.cells != admitted.cells
            || column.frequencies != admitted.frequencies
            || column.reference_ohms != admitted.reference_ohms
            || column.settings != expected_settings
            || column.allocation_estimate != admitted.estimated_bytes
            || column.excitations.len() != 1
            || column.excitations[0].driven != driven
            || column.excitations[0].port != label
            || column.native_preparation.len() != 1
            || column.voltage.len() != admitted.frequencies.len()
            || column.source_current.len() != admitted.frequencies.len()
            || column.source_valid.len() != admitted.frequencies.len()
        {
            return rejected("Independent excitation identity does not match the complete request");
        }
    }
    let mut columns = columns.into_iter();
    let mut first = columns.next().unwrap();
    for (offset, second) in columns.enumerate() {
        let driven = offset + 1;
        if first.owned_bytes != second.owned_bytes || first.threads_used != second.threads_used {
            return rejected(
                "Independent excitations disagree on native allocation or executor threads",
            );
        }
        for f in 0..first.frequencies.len() {
            for port in 0..admitted.cases.len() {
                first.voltage[f][port][driven] = second.voltage[f][port][driven];
                first.source_current[f][port][driven] = second.source_current[f][port][driven];
            }
            first.source_valid[f][driven] = second.source_valid[f][driven];
        }
        first.excitations.extend(second.excitations);
        first.native_preparation.extend(second.native_preparation);
        for (phase, seconds) in second.runtime_s {
            if let Some((_, total)) = first.runtime_s.iter_mut().find(|(name, _)| *name == phase) {
                *total += seconds;
            } else {
                first.runtime_s.push((phase, seconds));
            }
        }
    }
    first.settings = admitted.settings;
    first.s_column = None;
    if !first.settings.throughput_only {
        let scattering = extract::extract_scattering_n(
            &first.voltage,
            &first.source_current,
            &first.reference_ohms,
            1e12,
        )
        .map_err(|error| {
            TwoPortError::Arithmetic(match error {
                ScatteringError::Invalid(message) => message.into(),
                ScatteringError::IllConditioned => {
                    "Incident basis ill-conditioned or rank deficient".into()
                }
            })
        })?;
        if scattering
            .s
            .iter()
            .flatten()
            .flatten()
            .any(|z| !z.re.is_finite() || !z.im.is_finite())
        {
            return Err(TwoPortError::Arithmetic(
                "Native two-port extraction produced nonfinite S".into(),
            ));
        }
        let (reciprocity, passivity) = extract::reciprocity_and_passivity_n(&scattering.s);
        first.scattering = Some(scattering);
        first.reciprocity_observed = Some(reciprocity);
        first.passivity_max_singular_value = Some(passivity);
    }
    Ok(first)
}

/// [`run`] returning the Python-compatible record (`TwoPortRun::to_json`).
pub fn run_json(compiled: &Value, control: Control<'_>) -> Result<Value, TwoPortError> {
    run(compiled, control).map(|r| r.to_json())
}

/// Wall deadline and cancellation, polled between bounded native chunks.
pub(crate) struct Clock {
    started: Instant,
    deadline_s: f64,
}

impl Clock {
    pub(crate) fn check(&self, control: &Control<'_>) -> Result<(), TwoPortError> {
        if control.cancelled() {
            return Err(TwoPortError::Cancelled(
                "Cancelled between native time steps".into(),
            ));
        }
        if self.started.elapsed().as_secs_f64() >= self.deadline_s {
            return Err(TwoPortError::Timeout(
                "Two-port native evaluation exceeded max_wall_s".into(),
            ));
        }
        Ok(())
    }
}

pub(crate) fn run_logged(
    compiled: &Value,
    control: &mut Control<'_>,
    log: &mut Vec<String>,
) -> Result<TwoPortRun, TwoPortError> {
    let started = Instant::now();
    let admitted = admit(compiled)?;
    if control.cancelled() {
        return Err(TwoPortError::Cancelled(
            "Cancelled before native preparation".into(),
        ));
    }
    let clock = Clock {
        started,
        deadline_s: admitted.settings.max_wall_s,
    };
    clock.check(control)?;
    control.notify(log, "prepare", 0.);
    let mut timing = Vec::new();
    let mark = Instant::now();
    let problem = construct(&admitted)?;
    timing.push(("compile_views".to_string(), mark.elapsed().as_secs_f64()));
    clock.check(control)?;
    let counted = problem.owned_bytes(admitted.settings.precision);
    if counted as f64 > admitted.settings.memory_limit_bytes {
        return Err(TwoPortError::Memory(format!(
            "Counted owned allocation {counted} bytes exceeds memory_limit_bytes"
        )));
    }
    let solved = match admitted.settings.precision {
        Precision::Float32 => {
            report::solve::<f32>(&admitted, &problem, control, log, &mut timing, &clock)?
        }
        Precision::Float64 => {
            report::solve::<f64>(&admitted, &problem, control, log, &mut timing, &clock)?
        }
    };
    let mark = Instant::now();
    let mut finished = report::finish(&admitted, &problem, solved, counted, timing)?;
    finished
        .runtime_s
        .push(("postprocess".into(), mark.elapsed().as_secs_f64()));
    clock.check(control)?;
    finished
        .runtime_s
        .push(("total".into(), started.elapsed().as_secs_f64()));
    control.notify(log, "completed", 1.);
    Ok(finished)
}

/// Complex `[re, im]` pair, the JSON encoding of every spectrum in this module.
pub(crate) fn pair(z: Complex64) -> Value {
    serde_json::json!([z.re, z.im])
}
