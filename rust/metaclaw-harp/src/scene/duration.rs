//! Shared terminal-duration report admission for worker output and saved reopening.
use super::{PreparedScene, Result, SceneDeviceForward, ScenePlan};
use crate::automatic_duration::{Monitor, MonitorParams, RECEIPT_COST_SCOPE};
use serde_json::{Value, json};

impl ScenePlan {
    /// Build the policy monitor from immutable clock/source metadata only.
    /// Saved-result admission never needs to allocate a full mesh per forward.
    pub fn duration_monitor_for_forward(&self, index: usize) -> Result<Option<Monitor>> {
        if index >= self.forward_count() {
            return Err("forward index outside exact roster".into());
        }
        let frequencies = if self.sampled_loss {
            &self.frequencies[index..index + 1]
        } else {
            &self.frequencies
        };
        self.automatic_duration()
            .map(|policy| {
                Monitor::new(
                    policy.clone(),
                    &MonitorParams {
                        dt_s: self.dt,
                        max_steps: self.steps,
                        frequencies_hz: frequencies,
                        source_width_hz: self.source.width_hz,
                        source_frequency_hz: self.source.frequency_hz,
                        source_amplitude: self.source.amplitude,
                    },
                )
                .map_err(|error| error.message)
            })
            .transpose()
    }
    /// Validate a report against the actual prepared forward before publishing.
    pub fn validate_duration_report(
        &self,
        prepared: &PreparedScene,
        report: Option<&Value>,
        completed_steps: usize,
    ) -> Result<()> {
        self.validate_prepared_duration_report(
            prepared.dt,
            prepared.pulse.len(),
            prepared.forward_index,
            report,
            completed_steps,
        )
    }
    /// Validate the same terminal acknowledgement against compact device
    /// preparation without constructing full CPU coefficient arrays.
    pub fn validate_duration_report_device(
        &self,
        prepared: &SceneDeviceForward,
        report: Option<&Value>,
        completed_steps: usize,
    ) -> Result<()> {
        self.validate_prepared_duration_report(
            prepared.dt,
            prepared.pulse.len(),
            prepared.forward_index,
            report,
            completed_steps,
        )
    }
    fn validate_prepared_duration_report(
        &self,
        dt: f64,
        pulse_len: usize,
        forward_index: usize,
        report: Option<&Value>,
        completed_steps: usize,
    ) -> Result<()> {
        if dt != self.dt || pulse_len != self.steps {
            return Err("automatic-duration prepared clock differs from admitted plan".into());
        }
        self.validate_duration_report_for_forward(forward_index, report, completed_steps)
    }
    /// Validate terminal policy acknowledgement without preparing field arrays.
    pub fn validate_duration_report_for_forward(
        &self,
        index: usize,
        report: Option<&Value>,
        completed_steps: usize,
    ) -> Result<()> {
        let monitor = self.duration_monitor_for_forward(index)?;
        let frequencies = if self.sampled_loss {
            &self.frequencies[index..index + 1]
        } else {
            &self.frequencies
        };
        validate_report(
            monitor,
            frequencies,
            self.dt,
            self.steps,
            completed_steps,
            report,
        )
    }
}

fn validate_report(
    monitor: Option<Monitor>,
    frequencies: &[f64],
    dt: f64,
    max_steps: usize,
    steps: usize,
    report: Option<&Value>,
) -> Result<()> {
    let (monitor, report) = match (monitor, report) {
        (None, None) if steps == max_steps => return Ok(()),
        (Some(monitor), Some(report)) => (monitor, report),
        _ => return Err("native horizon lacks its admitted automatic-duration report".into()),
    };
    let expected = monitor.report();
    let object = report
        .as_object()
        .ok_or("automatic-duration report object required")?;
    if object.len() != expected.as_object().ok_or("monitor report")?.len() + 1
        || object
            .keys()
            .any(|key| key != "cost_scope" && expected.get(key).is_none())
        || report["cost_scope"] != RECEIPT_COST_SCOPE
        || report["failed"] != false
        || steps == 0
        || steps > monitor.max_steps()
        || report["actual_steps"].as_u64() != Some(steps as u64)
        || report["actual_duration_ns"] != json!(steps as f64 * dt * 1e9)
    {
        return Err("incomplete or mismatched automatic-duration report".into());
    }
    for key in [
        "policy",
        "initial_estimate",
        "max_steps",
        "sample_stride_steps",
        "pulse_envelope_end_ns",
        "first_eligible_ns",
        "sampling_cost_scope",
        "same_fresh_trajectory",
        "indicator_scope",
    ] {
        if report[key] != expected[key] {
            return Err(format!(
                "automatic-duration report differs from admitted {key}"
            ));
        }
    }
    for key in ["observation_wall_s", "sampling_wall_s"] {
        if report[key]
            .as_f64()
            .is_none_or(|v| !v.is_finite() || v < 0.)
        {
            return Err("invalid automatic-duration timing measurement".into());
        }
    }
    let history = report["decision_history"]
        .as_array()
        .filter(|rows| !rows.is_empty() && rows.len() <= monitor.targets().len())
        .ok_or("automatic-duration decision history required")?;
    for (index, row) in history.iter().enumerate() {
        let target = monitor.targets()[index];
        let terminal = index + 1 == history.len();
        let keys = [
            "steps",
            "duration_ns",
            "electric_energy",
            "magnetic_energy",
            "source_floor_min",
            "incident_floor_min",
            "s11_max_delta",
            "worst_frequency_hz",
            "electric_decay_ratio",
            "magnetic_decay_ratio",
            "window_complete",
            "consecutive_passes",
            "converged",
            "stop",
            "reason",
        ];
        if row
            .as_object()
            .is_none_or(|o| o.len() != keys.len() || keys.iter().any(|k| !o.contains_key(*k)))
            || row["steps"].as_u64() != Some(target as u64)
            || row["duration_ns"] != json!(target as f64 * dt * 1e9)
            || row["stop"] != terminal
            || !row["window_complete"].is_boolean()
            || row["consecutive_passes"].as_u64().is_none()
            || !row["converged"].is_boolean()
            || (!terminal && row["converged"] != false)
            || (!terminal
                && matches!(
                    row["reason"].as_str(),
                    Some("indicators_converged" | "maximum_exhausted")
                ))
            || !matches!(
                row["reason"].as_str(),
                Some(
                    "sampling_window"
                        | "window_passed"
                        | "incomplete_window"
                        | "not_eligible"
                        | "source_floor"
                        | "decay_pending"
                        | "s11_unstable"
                        | "indicators_converged"
                        | "maximum_exhausted"
                )
            )
        {
            return Err("automatic-duration history differs from the exact sample schedule".into());
        }
        for key in [
            "electric_energy",
            "magnetic_energy",
            "source_floor_min",
            "incident_floor_min",
        ] {
            if row[key].as_f64().is_none_or(|v| !v.is_finite() || v < 0.) {
                return Err("invalid automatic-duration sampled value".into());
            }
        }
        for key in [
            "s11_max_delta",
            "electric_decay_ratio",
            "magnetic_decay_ratio",
        ] {
            if !row[key].is_null() && row[key].as_f64().is_none_or(|v| !v.is_finite() || v < 0.) {
                return Err("invalid automatic-duration window indicator".into());
            }
        }
        if !row["worst_frequency_hz"].is_null()
            && row["worst_frequency_hz"]
                .as_f64()
                .is_none_or(|v| !frequencies.contains(&v))
        {
            return Err("foreign automatic-duration worst frequency".into());
        }
    }
    let last = history
        .last()
        .ok_or("automatic-duration terminal decision")?;
    if last["steps"].as_u64() != Some(steps as u64)
        || last["reason"] != report["stop_reason"]
        || last["converged"] != report["converged"]
        || match report["stop_reason"].as_str() {
            Some("indicators_converged") => {
                report["converged"] != true
                    || last["window_complete"] != true
                    || last["consecutive_passes"].as_u64()
                        < report["policy"]["consecutive_passes"].as_u64()
            }
            Some("maximum_exhausted") => {
                report["converged"] != false || steps != monitor.max_steps()
            }
            _ => true,
        }
    {
        return Err("automatic-duration report lacks a consistent terminal decision".into());
    }
    Ok(())
}
