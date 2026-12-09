//! Opt-in checkpoint control of an existing resident Direct transient.
//!
//! No field kernel, stage order or per-step allocation is added. Existing
//! collocated V/I records are downloaded only at fit checkpoints. The native
//! owner remains the caller's responsibility and must be explicitly closed.
use metaclaw_contracts::{ApiError, ErrorCode};
use metaclaw_harp::frequency_sweep::time_record::{
    EarlyStopMonitor, EarlyStopPolicy, FitCheckpoint, PortTimeRecord,
};
use metaclaw_harp::frequency_sweep::tail::{TailCheckpoint, TailEstimate, TailStopMonitor, TailStopPolicy};
use std::time::Instant;

/// Minimal bridge also usable by other resident port-record owners.
pub trait PortTrajectory {
    fn sweep_resistance(&self) -> Option<f64>;
    fn advance_sweep(&mut self, steps: usize) -> Result<usize, ApiError>;
    /// Complete history buffer plus the number of committed rows; each row is
    /// [midpoint voltage, midpoint current entering network, source voltage].
    fn sweep_history(&self) -> Result<(usize, Vec<[f64; 3]>), ApiError>;
}

impl PortTrajectory for crate::float64::CudaNative {
    fn sweep_resistance(&self) -> Option<f64> {
        self.sweep_resistance()
    }
    fn advance_sweep(&mut self, steps: usize) -> Result<usize, ApiError> {
        self.advance(steps, || false)
    }
    fn sweep_history(&self) -> Result<(usize, Vec<[f64; 3]>), ApiError> {
        let output = self.outputs()?;
        Ok((output.completed_steps, output.history))
    }
}

#[derive(Debug)]
pub struct RationalRun {
    pub completed_steps: usize,
    pub stopped_by_model: bool,
    pub checkpoints: Vec<FitCheckpoint>,
    pub record: PortTimeRecord,
    /// All transient E/H steps, including unsuccessful fit windows.
    pub transient_steps: usize,
    /// Rational identification never applies a Maxwell operator.
    pub fit_operator_applications: usize,
    pub history_download_bytes: usize,
    pub snapshot_count: usize,
    pub fit_seconds: f64,
    pub total_seconds: f64,
}

#[derive(Debug)]
pub struct TailRun {
    pub completed_steps: usize,
    pub stopped_by_model: bool,
    pub checkpoints: Vec<TailCheckpoint>,
    pub record: PortTimeRecord,
    pub band_hz: [f64; 2],
    pub transient_steps: usize,
    pub fit_operator_applications: usize,
    pub history_download_bytes: usize,
    pub snapshot_count: usize,
    pub fit_seconds: f64,
    pub total_seconds: f64,
}

impl TailRun {
    pub fn estimate(&self, checkpoint: &TailCheckpoint) -> Option<TailEstimate<'_>> {
        let retained = self.checkpoints.iter().find(|row| row.samples == checkpoint.samples)?;
        Some(TailEstimate {
            dt_s: self.record.dt_s(),
            band_hz: self.band_hz,
            incident: self.record.incident().get(..retained.samples)?,
            reflected: self.record.reflected().get(..retained.samples)?,
            tail: retained.tail.as_ref()?,
        })
    }

    pub fn result_json(&self) -> Result<serde_json::Value, ApiError> {
        use serde_json::json;
        let rows: Vec<_> = self.checkpoints.iter().map(|row| json!({
            "steps": row.samples - 1,
            "exponentials": row.exponentials,
            "singular_value_ratios": row.singular_value_ratios,
            "fit_residual": row.fit_residual,
            "maximum_pole_modulus": row.maximum_pole_modulus,
            "tail_share": row.tail_share,
            "d_succ": row.successive_difference,
            "estimate": row.estimated_complex_error,
            "sigma": row.maximum_singular_value,
            "refusal": row.refusal,
        })).collect();
        let mut model = serde_json::Value::Null;
        let mut poles = serde_json::Value::Null;
        let mut resonances = serde_json::Value::Null;
        let mut passivity = serde_json::Value::Null;
        if let Some(checkpoint) = self.checkpoints.iter().find(|row| row.stop) {
            let estimate = self.estimate(checkpoint).ok_or_else(|| {
                ApiError::invalid("Stopped tail run has no admitted model.")
            })?;
            let pair = |z: metaclaw_harp::frequency_sweep::rational::C64| [z.re, z.im];
            model = json!({
                "dt_s": estimate.dt_s, "band_hz": estimate.band_hz,
                "window_start": estimate.tail.window_start, "window_len": estimate.tail.window_len,
                "poles_z": estimate.tail.poles_z.iter().copied().map(pair).collect::<Vec<_>>(),
                "amplitudes": estimate.tail.amplitudes.iter().copied().map(pair).collect::<Vec<_>>(),
            });
            poles = json!(estimate.poles_per_s().into_iter().map(pair).collect::<Vec<_>>());
            resonances = json!(estimate.resonances().iter().map(|r| json!({
                "frequency_hz": r.frequency_hz, "q": r.q, "decay_rate_per_s": r.decay_rate_per_s
            })).collect::<Vec<_>>());
            passivity = json!({
                "stable": true, "sampled_passive": true, "max_sigma_band": checkpoint.maximum_singular_value,
                "bounded_real_whole_circle": false, "axis_separation": null,
            });
        }
        Ok(json!({
            "stopped": self.stopped_by_model, "stop_steps": self.stopped_by_model.then_some(self.completed_steps),
            "transient_steps": self.transient_steps, "checkpoints": rows, "model": model,
            "poles_per_s": poles, "resonances": resonances, "passivity": passivity,
            "estimate_kind": "observed-record estimate, not a bound", "fit_seconds": self.fit_seconds,
            "history_download_bytes": self.history_download_bytes,
        }))
    }
}

impl RationalRun {
    /// Serialize the rational part of metaclaw.harp-frequency-sweep-result/1.
    pub fn result_json(&self) -> Result<serde_json::Value, ApiError> {
        use serde_json::json;
        let rows: Vec<_> = self
            .checkpoints
            .iter()
            .map(|c| {
                json!({
                    "steps": c.samples - 1,
                    "order": c.model.as_ref().map(|m| m.poles.len()),
                    "e_train": c.training_residual_error, "e_hold": c.holdout_residual_error,
                    "d_succ": c.successive_model_difference, "estimate": c.estimated_complex_error,
                    "refusal": c.refusal
                })
            })
            .collect();
        let mut model = serde_json::Value::Null;
        let mut resonances = serde_json::Value::Null;
        let mut passivity = serde_json::Value::Null;
        if let Some(c) = self.checkpoints.iter().find(|c| c.stop) {
            let invalid =
                |e: metaclaw_harp::frequency_sweep::rational::FitError| ApiError::invalid(e.0);
            let m = c
                .model
                .as_ref()
                .ok_or_else(|| ApiError::invalid("Stopped rational run has no admitted model."))?;
            let (d, rho, a) = m.discrete_form().map_err(invalid)?;
            let z = |c: metaclaw_harp::copper_edit::C64| [c.re, c.im];
            model = json!({"dt_s":m.dt_s,"band_hz":m.band_hz,"direct":m.direct,
                "poles_per_s":m.poles.iter().copied().map(z).collect::<Vec<_>>(),
                "residues_per_s":m.residues.iter().copied().map(z).collect::<Vec<_>>(),
                "discrete":{"D":z(d),"rho":rho.into_iter().map(z).collect::<Vec<_>>(),
                    "A":a.into_iter().map(z).collect::<Vec<_>>()}});
            resonances = json!(
                m.resonances()
                    .map_err(invalid)?
                    .iter()
                    .map(|r| json!({
                        "frequency_hz":r.frequency_hz,"q":r.q
                    }))
                    .collect::<Vec<_>>()
            );
            if let Some(p) = c.passivity {
                passivity = json!({"max_sigma_band":p.maximum_singular_value,
                    "worst_hz":p.worst_frequency_hz,"samples":p.samples,
                    "bounded_real_whole_circle":p.bounded_real_passive,
                    "axis_separation":p.hamiltonian_axis_separation});
            }
        }
        Ok(json!({"stopped":self.stopped_by_model,
            "stop_steps":self.stopped_by_model.then_some(self.completed_steps),
            "transient_steps":self.transient_steps,"checkpoints":rows,"model":model,
            "resonances":resonances,"passivity":passivity,
            "estimate_kind":"observed-record estimate, not a bound","fit_seconds":self.fit_seconds,
            "history_download_bytes":self.history_download_bytes}))
    }
}

/// Run a freshly reset native owner through complete checkpoint chunks. A
/// rejected fit continues the same transient; it never authorizes a stop.
/// This adapter admits exactly one collocated resistive port with real Z0.
/// `maximum_steps` must fit the native owner's already allocated pulse buffer.
pub fn run_rational_sweep(
    native: &mut impl PortTrajectory,
    dt_s: f64,
    reference_ohm: f64,
    maximum_steps: usize,
    policy: EarlyStopPolicy,
) -> Result<RationalRun, ApiError> {
    let invalid = |message: &str| ApiError::new(ErrorCode::InvalidInput, message);
    if !reference_ohm.is_finite() || reference_ohm <= 0.0 || maximum_steps == 0 {
        return Err(invalid(
            "Rational sweep requires a positive real port impedance and a bounded horizon.",
        ));
    }
    if native.sweep_resistance() != Some(reference_ohm) {
        return Err(invalid(
            "Frequency sweep supports exactly one lumped resistive port.",
        ));
    }
    policy.validate().map_err(|e| invalid(&e.to_string()))?;
    let started = Instant::now();
    let (initial_steps, initial_history) = native.sweep_history()?;
    if initial_steps != 0 || maximum_steps > initial_history.len() {
        return Err(invalid(
            "Rational sweep requires a fresh owner with an allocated full horizon.",
        ));
    }
    let mut downloaded = initial_history
        .len()
        .checked_mul(24)
        .ok_or_else(|| invalid("Rational sweep history byte count overflowed."))?;
    drop(initial_history);
    let sample_capacity = maximum_steps
        .checked_add(1)
        .ok_or_else(|| invalid("Rational sweep sample count overflowed."))?;
    let mut record =
        PortTimeRecord::new(dt_s, sample_capacity).map_err(|e| invalid(&e.to_string()))?;
    // The prepended zero precedes the first midpoint by one sample interval.
    // This common time-origin shift cancels from the incident/reflected ratio.
    record
        .push_waves(0, 0.0, 0.0)
        .map_err(|e| invalid(&e.to_string()))?;
    let mut monitor = EarlyStopMonitor::new(policy.clone()).map_err(|e| invalid(&e.to_string()))?;
    let mut checkpoints = Vec::new();
    let mut completed = 0;
    let mut fit_seconds = 0.0;
    let mut snapshots = 1;
    let mut stopped = false;
    let mut peak_source = 0.0_f64;
    while completed < maximum_steps {
        let target = policy.next_checkpoint(completed, dt_s).min(maximum_steps);
        let requested = target.saturating_sub(completed);
        if requested == 0 || native.advance_sweep(requested)? != requested {
            return Err(invalid(
                "Rational sweep native trajectory did not complete its requested chunk.",
            ));
        }
        let (steps, history) = native.sweep_history()?;
        snapshots += 1;
        downloaded = downloaded
            .checked_add(
                history
                    .len()
                    .checked_mul(24)
                    .ok_or_else(|| invalid("Rational sweep history byte count overflowed."))?,
            )
            .ok_or_else(|| invalid("Rational sweep history byte count overflowed."))?;
        if steps != target || history.len() < steps {
            return Err(invalid(
                "Rational sweep history is not bound to the committed native steps.",
            ));
        }
        for row in &history[completed..steps] {
            peak_source = peak_source.max(row[2].abs());
        }
        for row in &history[completed..steps] {
            let incident = row[0] + reference_ohm * row[1];
            let reflected = row[0] - reference_ohm * row[1];
            if !incident.is_finite() || !row[2].is_finite()
                || (incident - row[2]).abs() > 1e-14 * peak_source
            {
                return Err(invalid(
                    "Rational sweep requires a collocated Thevenin port record.",
                ));
            }
            record
                .push_waves(record.len(), row[2], reflected)
                .map_err(|e| invalid(&e.to_string()))?;
        }
        completed = steps;
        let fit_started = Instant::now();
        let checkpoint = monitor
            .checkpoint(&record)
            .map_err(|e| invalid(&e.to_string()))?;
        fit_seconds += fit_started.elapsed().as_secs_f64();
        if let Some(checkpoint) = checkpoint {
            stopped = checkpoint.stop;
            checkpoints.push(checkpoint);
        }
        if stopped {
            break;
        }
    }
    Ok(RationalRun {
        completed_steps: completed,
        stopped_by_model: stopped,
        checkpoints,
        record,
        transient_steps: completed,
        fit_operator_applications: 0,
        history_download_bytes: downloaded,
        snapshot_count: snapshots,
        fit_seconds,
        total_seconds: started.elapsed().as_secs_f64(),
    })
}

/// Advance a fresh Direct owner until two admitted tail estimates agree or the horizon is exhausted.
pub fn run_tail_sweep(
    native: &mut impl PortTrajectory,
    dt_s: f64,
    reference_ohm: f64,
    maximum_steps: usize,
    policy: TailStopPolicy,
) -> Result<TailRun, ApiError> {
    let invalid = |message: &str| ApiError::new(ErrorCode::InvalidInput, message);
    if !reference_ohm.is_finite() || reference_ohm <= 0.0 || maximum_steps == 0 {
        return Err(invalid(
            "Tail sweep requires a positive real port impedance and a bounded horizon.",
        ));
    }
    if native.sweep_resistance() != Some(reference_ohm) {
        return Err(invalid(
            "Frequency sweep supports exactly one lumped resistive port.",
        ));
    }
    policy.validate().map_err(|e| invalid(&e.to_string()))?;
    let started = Instant::now();
    let (initial_steps, initial_history) = native.sweep_history()?;
    if initial_steps != 0 || maximum_steps > initial_history.len() {
        return Err(invalid(
            "Tail sweep requires a fresh owner with an allocated full horizon.",
        ));
    }
    let mut downloaded = initial_history
        .len()
        .checked_mul(24)
        .ok_or_else(|| invalid("Tail sweep history byte count overflowed."))?;
    drop(initial_history);
    let sample_capacity = maximum_steps
        .checked_add(1)
        .ok_or_else(|| invalid("Tail sweep sample count overflowed."))?;
    let mut record =
        PortTimeRecord::new(dt_s, sample_capacity).map_err(|e| invalid(&e.to_string()))?;
    // The prepended zero precedes the first midpoint by one sample interval.
    // This common time-origin shift cancels from the incident/reflected ratio.
    record
        .push_waves(0, 0.0, 0.0)
        .map_err(|e| invalid(&e.to_string()))?;
    let mut monitor = TailStopMonitor::new(policy.clone()).map_err(|e| invalid(&e.to_string()))?;
    let mut checkpoints = Vec::new();
    let mut completed = 0;
    let mut fit_seconds = 0.0;
    let mut snapshots = 1;
    let mut stopped = false;
    let mut peak_source = 0.0_f64;
    while completed < maximum_steps {
        let target = policy.next_checkpoint(completed, dt_s).min(maximum_steps);
        let requested = target.saturating_sub(completed);
        if requested == 0 || native.advance_sweep(requested)? != requested {
            return Err(invalid(
                "Tail sweep native trajectory did not complete its requested chunk.",
            ));
        }
        let (steps, history) = native.sweep_history()?;
        snapshots += 1;
        downloaded = downloaded
            .checked_add(
                history
                    .len()
                    .checked_mul(24)
                    .ok_or_else(|| invalid("Tail sweep history byte count overflowed."))?,
            )
            .ok_or_else(|| invalid("Tail sweep history byte count overflowed."))?;
        if steps != target || history.len() < steps {
            return Err(invalid(
                "Tail sweep history is not bound to the committed native steps.",
            ));
        }
        for row in &history[completed..steps] {
            peak_source = peak_source.max(row[2].abs());
        }
        for row in &history[completed..steps] {
            let incident = row[0] + reference_ohm * row[1];
            let reflected = row[0] - reference_ohm * row[1];
            if !incident.is_finite() || !row[2].is_finite()
                || (incident - row[2]).abs() > 1e-14 * peak_source
            {
                return Err(invalid(
                    "Tail sweep requires a collocated Thevenin port record.",
                ));
            }
            record
                .push_waves(record.len(), row[2], reflected)
                .map_err(|e| invalid(&e.to_string()))?;
        }
        completed = steps;
        let fit_started = Instant::now();
        let checkpoint = monitor
            .checkpoint(&record)
            .map_err(|e| invalid(&e.to_string()))?;
        fit_seconds += fit_started.elapsed().as_secs_f64();
        if let Some(checkpoint) = checkpoint {
            stopped = checkpoint.stop;
            checkpoints.push(checkpoint);
        }
        if stopped {
            break;
        }
    }
    Ok(TailRun {
        completed_steps: completed,
        stopped_by_model: stopped,
        checkpoints,
        record,
        band_hz: policy.band_hz,
        transient_steps: completed,
        fit_operator_applications: 0,
        history_download_bytes: downloaded,
        snapshot_count: snapshots,
        fit_seconds,
        total_seconds: started.elapsed().as_secs_f64(),
    })
}
