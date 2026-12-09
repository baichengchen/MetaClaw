//! Deterministic measured preparation-time selection with frozen run plans
//! (`planner.py`). Costs refer to whole coupled candidate workloads; the
//! caller supplies independently qualified modes and disjoint calibration IDs.
//! Arithmetic follows the Python left-to-right sums exactly.
use super::error::{GenericError, GenericResult};
use serde_json::{Map, Value, json};
use std::time::Instant;

pub const MODES: [&str; 3] = ["explicit_bulk", "implicit_local", "reduced_response"];

#[derive(Clone, Debug, PartialEq)]
pub struct MeasuredRepresentation {
    pub mode: String,
    pub qualified: bool,
    pub prepare_seconds: f64,
    pub validate_seconds: f64,
    pub candidate_seconds: Vec<f64>,
    pub calibration_seconds: f64,
    pub invalidation_seconds: f64,
    pub reconstruction_seconds: f64,
    pub memory_bytes: u64,
    pub state_count: usize,
    pub interface_count: usize,
    pub rank: Option<usize>,
    pub calibration_case_ids: Vec<String>,
    pub rejection_reason: Option<String>,
    pub error: Option<f64>,
}

/// `statistics.median`.
pub fn median(values: &[f64]) -> f64 {
    let mut sorted = values.to_vec();
    sorted.sort_by(f64::total_cmp);
    let n = sorted.len();
    if n % 2 == 1 {
        sorted[n / 2]
    } else {
        (sorted[n / 2 - 1] + sorted[n / 2]) / 2.
    }
}

impl MeasuredRepresentation {
    /// `__post_init__` admission.
    pub fn validated(self) -> GenericResult<Self> {
        if !MODES.contains(&self.mode.as_str()) {
            return Err(GenericError::value("unknown region representation"));
        }
        let values = [
            self.prepare_seconds,
            self.validate_seconds,
            self.calibration_seconds,
            self.invalidation_seconds,
            self.reconstruction_seconds,
        ];
        if self.candidate_seconds.is_empty()
            || values
                .iter()
                .chain(&self.candidate_seconds)
                .any(|x| !x.is_finite() || *x < 0.)
        {
            return Err(GenericError::value(
                "finite measured nonnegative costs and actual samples required",
            ));
        }
        if self.calibration_case_ids.is_empty() || self.state_count < 1 {
            return Err(GenericError::value(
                "calibration identity and resource measurements required",
            ));
        }
        if self.rank.is_some_and(|r| r < 1 || r > self.state_count) {
            return Err(GenericError::value("invalid measured reduced dimension"));
        }
        if self.qualified && self.rejection_reason.is_some() {
            return Err(GenericError::value(
                "rejected representation cannot be qualified",
            ));
        }
        Ok(self)
    }

    pub fn total(
        &self,
        expected_reuses: u64,
        expected_invalidations: f64,
        reconstruction_count: u64,
    ) -> f64 {
        self.prepare_seconds
            + self.validate_seconds
            + self.calibration_seconds
            + expected_reuses as f64 * median(&self.candidate_seconds)
            + expected_invalidations * self.invalidation_seconds
            + reconstruction_count as f64 * self.reconstruction_seconds
    }

    /// `dataclasses.asdict`.
    pub fn to_json(&self) -> Map<String, Value> {
        let value = json!({
            "mode": self.mode, "qualified": self.qualified, "prepare_seconds": self.prepare_seconds,
            "validate_seconds": self.validate_seconds, "candidate_seconds": self.candidate_seconds,
            "calibration_seconds": self.calibration_seconds, "invalidation_seconds": self.invalidation_seconds,
            "reconstruction_seconds": self.reconstruction_seconds, "memory_bytes": self.memory_bytes,
            "state_count": self.state_count, "interface_count": self.interface_count, "rank": self.rank,
            "calibration_case_ids": self.calibration_case_ids, "rejection_reason": self.rejection_reason,
            "error": self.error
        });
        value.as_object().cloned().unwrap_or_default()
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct FrozenRegionPlan {
    pub region_id: String,
    pub representation: String,
    pub predicted_total_seconds: f64,
    pub expected_reuses: u64,
    pub expected_invalidations: f64,
    pub reconstruction_count: u64,
    pub memory_limit_bytes: u64,
    pub hysteresis_fraction: f64,
    pub decision_log: Vec<Map<String, Value>>,
    pub calibration_seconds: f64,
    pub adaptation_boundary: String,
    pub selection_context: String,
    pub measured_sunk_seconds: f64,
}

impl FrozenRegionPlan {
    pub fn to_dict(&self) -> Value {
        json!({
            "region_id": self.region_id, "representation": self.representation,
            "predicted_total_seconds": self.predicted_total_seconds, "expected_reuses": self.expected_reuses,
            "expected_invalidations": self.expected_invalidations, "reconstruction_count": self.reconstruction_count,
            "memory_limit_bytes": self.memory_limit_bytes, "hysteresis_fraction": self.hysteresis_fraction,
            "decision_log": self.decision_log, "calibration_seconds": self.calibration_seconds,
            "adaptation_boundary": self.adaptation_boundary, "selection_context": self.selection_context,
            "measured_sunk_seconds": self.measured_sunk_seconds
        })
    }
}

/// Workload/resource inputs of `select_representation`.
#[derive(Clone, Debug)]
pub struct Selection<'a> {
    pub expected_reuses: u64,
    pub memory_limit_bytes: u64,
    pub expected_invalidations: f64,
    pub reconstruction_count: u64,
    pub holdout_case_ids: &'a [String],
    pub hysteresis_fraction: f64,
    /// `None` is the prospective context; `Some(unpaid)` remaining-cost
    /// selection with the explicit unpaid seconds per option (mode order).
    pub unpaid_seconds: Option<Vec<(String, f64)>>,
    pub retained_memory_bytes: Option<u64>,
}
impl Default for Selection<'_> {
    fn default() -> Self {
        Self {
            expected_reuses: 1,
            memory_limit_bytes: 8 * 1024 * 1024 * 1024,
            expected_invalidations: 0.,
            reconstruction_count: 0,
            holdout_case_ids: &[],
            hysteresis_fraction: 0.05,
            unpaid_seconds: None,
            retained_memory_bytes: None,
        }
    }
}

pub fn select_representation(
    region_id: &str,
    measurements: &[MeasuredRepresentation],
    s: &Selection<'_>,
) -> GenericResult<FrozenRegionPlan> {
    if s.expected_reuses < 1
        || !s.expected_invalidations.is_finite()
        || s.expected_invalidations < 0.
        || s.memory_limit_bytes == 0
    {
        return Err(GenericError::value("invalid finite workload/resources"));
    }
    if !(0. ..1.).contains(&s.hysteresis_fraction) {
        return Err(GenericError::value("invalid frozen hysteresis"));
    }
    let mut modes: Vec<&str> = measurements.iter().map(|m| m.mode.as_str()).collect();
    modes.sort_unstable();
    modes.dedup();
    if modes.len() != measurements.len() {
        return Err(GenericError::value(
            "one measured option per representation required",
        ));
    }
    let remaining = s.unpaid_seconds.is_some();
    let unpaid = |mode: &str| -> Option<f64> {
        s.unpaid_seconds
            .as_ref()
            .and_then(|u| u.iter().find(|(m, _)| m == mode).map(|(_, v)| *v))
    };
    if let Some(u) = &s.unpaid_seconds {
        let mut keys: Vec<&str> = u.iter().map(|(m, _)| m.as_str()).collect();
        keys.sort_unstable();
        keys.dedup();
        if keys != modes
            || u.len() != keys.len()
            || u.iter().any(|(_, v)| !v.is_finite() || *v < 0.)
        {
            return Err(GenericError::value(
                "Remaining-cost selection requires explicit unpaid seconds for every prepared or rejected option",
            ));
        }
        if s.retained_memory_bytes.is_none() {
            return Err(GenericError::value(
                "Prepared alternatives require their combined live memory accounting",
            ));
        }
    }
    if s.retained_memory_bytes
        .is_some_and(|r| r > s.memory_limit_bytes)
    {
        return Err(GenericError::memory(
            "Simultaneously retained representations exceed whole-job memory cap",
        ));
    }
    if measurements.iter().any(|m| {
        m.calibration_case_ids
            .iter()
            .any(|id| s.holdout_case_ids.contains(id))
    }) {
        return Err(GenericError::value(
            "planner calibration overlaps benchmark holdouts",
        ));
    }
    let context = if remaining {
        "remaining"
    } else {
        "prospective"
    };
    let common = measurements
        .iter()
        .fold(0f64, |acc, m| acc + m.calibration_seconds);
    let sunk = measurements.iter().fold(0f64, |acc, m| {
        acc + (m.prepare_seconds + m.validate_seconds + m.calibration_seconds)
    });
    let mut ordered: Vec<&MeasuredRepresentation> = measurements.iter().collect();
    ordered.sort_by_key(|m| {
        MODES
            .iter()
            .position(|x| *x == m.mode)
            .unwrap_or(usize::MAX)
    });
    let mut logs = Vec::new();
    let mut eligible: Vec<(&MeasuredRepresentation, f64)> = Vec::new();
    for m in ordered {
        let cost = if remaining {
            unpaid(&m.mode).unwrap_or(0.)
                + s.expected_reuses as f64 * median(&m.candidate_seconds)
                + s.expected_invalidations * m.invalidation_seconds
                + s.reconstruction_count as f64 * m.reconstruction_seconds
        } else {
            m.total(
                s.expected_reuses,
                s.expected_invalidations,
                s.reconstruction_count,
            ) + common
                - m.calibration_seconds
        };
        let mut reason = m.rejection_reason.clone();
        if !m.qualified {
            reason = Some(reason.unwrap_or_else(|| "error_not_met".into()));
        } else if m.memory_bytes > s.memory_limit_bytes {
            reason = Some("memory_not_admitted".into());
        } else if m.mode == "reduced_response" && m.rank.is_none_or(|r| r >= m.state_count) {
            reason = Some("rank_too_large".into());
        } else {
            eligible.push((m, cost));
        }
        let mut row = m.to_json();
        row.insert("predicted_total_seconds".into(), json!(cost));
        row.insert("selection_context".into(), json!(context));
        row.insert("unpaid_seconds".into(), json!(unpaid(&m.mode)));
        row.insert("measured_all_options_sunk_seconds".into(), json!(sunk));
        row.insert(
            "retained_alternatives_memory_bytes".into(),
            json!(s.retained_memory_bytes),
        );
        row.insert("admitted".into(), json!(reason.is_none()));
        row.insert("reason".into(), json!(reason));
        logs.push(row);
    }
    if eligible.is_empty() {
        return Err(GenericError::value(
            "no numerically and resource-admitted representation",
        ));
    }
    let (mut selected, mut selected_cost) = eligible[0];
    for &(candidate, cost) in &eligible[1..] {
        if cost < selected_cost * (1. - s.hysteresis_fraction) {
            selected = candidate;
            selected_cost = cost;
        }
    }
    for row in &mut logs {
        if !row["reason"].is_null() {
            continue;
        }
        let mode = row["mode"].as_str().unwrap_or_default().to_string();
        if mode == selected.mode {
            let reason = match mode.as_str() {
                "explicit_bulk" => "explicit_cheapest",
                "implicit_local" => "hybrid_measured_cheapest",
                _ => "reduction_amortizes",
            };
            row.insert("reason".into(), json!(reason));
            row.insert("selected".into(), json!(true));
        } else {
            let reason = if mode == "reduced_response" {
                "insufficient_reuse"
            } else {
                "higher_measured_whole_job_cost"
            };
            row.insert("reason".into(), json!(reason));
            row.insert("selected".into(), json!(false));
        }
    }
    Ok(FrozenRegionPlan {
        region_id: region_id.into(),
        representation: selected.mode.clone(),
        predicted_total_seconds: selected_cost,
        expected_reuses: s.expected_reuses,
        expected_invalidations: s.expected_invalidations,
        reconstruction_count: s.reconstruction_count,
        memory_limit_bytes: s.memory_limit_bytes,
        hysteresis_fraction: s.hysteresis_fraction,
        decision_log: logs,
        calibration_seconds: common,
        adaptation_boundary: "between_candidates_only".into(),
        selection_context: context.into(),
        measured_sunk_seconds: sunk,
    })
}

/// `calibrate_representation`: measure actual preparation, validation and
/// fresh-state calibration calls. Callers synchronize inside callbacks.
#[allow(clippy::too_many_arguments)]
pub fn calibrate_representation<P>(
    mode: &str,
    prepare: impl FnOnce() -> P,
    mut evaluate: impl FnMut(&mut P, &str),
    validate: impl FnOnce(&P) -> bool,
    memory: impl FnOnce(&P) -> u64,
    calibration_case_ids: &[String],
    state_count: usize,
    interface_count: usize,
    rank: Option<usize>,
    invalidation_seconds: f64,
    reconstruction_seconds: f64,
) -> GenericResult<MeasuredRepresentation> {
    let started = Instant::now();
    let mut prepared = prepare();
    let prepare_time = started.elapsed().as_secs_f64();
    let started = Instant::now();
    let qualified = validate(&prepared);
    let validation_time = started.elapsed().as_secs_f64();
    let mut samples = Vec::new();
    for id in calibration_case_ids {
        let started = Instant::now();
        evaluate(&mut prepared, id);
        samples.push(started.elapsed().as_secs_f64());
    }
    MeasuredRepresentation {
        mode: mode.into(),
        qualified,
        prepare_seconds: prepare_time,
        validate_seconds: validation_time,
        calibration_seconds: samples.iter().fold(0., |a, b| a + b),
        candidate_seconds: samples,
        invalidation_seconds,
        reconstruction_seconds,
        memory_bytes: memory(&prepared),
        state_count,
        interface_count,
        rank,
        calibration_case_ids: calibration_case_ids.to_vec(),
        rejection_reason: (!qualified).then(|| "error_not_met".into()),
        error: None,
    }
    .validated()
}
