//! Bounded display projections after full-state numerical validation.
//! A preview is never a reusable orbit or an alternative convergence grid.
use super::{NoiseRequest, PacProbe};
use crate::{Error, Result, envelope, hb, periodic};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

pub const MAX_PROJECTED_OUTPUT_BYTES: usize = 12 * 1024 * 1024;
const METADATA_BYTES: usize = 2 * 1024 * 1024;
const COMPLEX_JSON_BYTES: usize = 192;
const REAL_JSON_BYTES: usize = 96;
fn default_intervals() -> usize {
    128
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct EnvelopeOutput {
    /// Output row order. Empty selects every original model coordinate.
    #[serde(default)]
    pub state_indices: Vec<usize>,
    #[serde(default = "default_intervals")]
    pub maximum_saved_intervals: usize,
}
impl Default for EnvelopeOutput {
    fn default() -> Self {
        Self {
            state_indices: Vec::new(),
            maximum_saved_intervals: default_intervals(),
        }
    }
}
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PeriodicOutput {
    #[serde(default)]
    pub state_indices: Vec<usize>,
    #[serde(default = "default_intervals")]
    pub maximum_saved_intervals: usize,
}
impl Default for PeriodicOutput {
    fn default() -> Self {
        Self {
            state_indices: Vec::new(),
            maximum_saved_intervals: default_intervals(),
        }
    }
}
fn rows(indices: &[usize], n: usize, intervals: usize) -> Result<Vec<usize>> {
    if n == 0 || n > 256 || !(1..=65_536).contains(&intervals) || indices.len() > n {
        return Err(Error::InvalidInput(
            "bounded output dimension/intervals".into(),
        ));
    }
    if indices
        .iter()
        .enumerate()
        .any(|(i, row)| *row >= n || indices[..i].contains(row))
    {
        return Err(Error::InvalidInput(
            "unique output state indices inside full model".into(),
        ));
    }
    Ok(if indices.is_empty() {
        (0..n).collect()
    } else {
        indices.to_vec()
    })
}
fn product(values: &[usize]) -> Result<usize> {
    values
        .iter()
        .try_fold(1usize, |a, b| a.checked_mul(*b).ok_or(Error::Budget))
}
fn bounded(bytes: usize) -> Result<usize> {
    if bytes > MAX_PROJECTED_OUTPUT_BYTES {
        Err(Error::Budget)
    } else {
        Ok(bytes)
    }
}
fn checked_value(value: Value) -> Result<Value> {
    let bytes = serde_json::to_vec_pretty(&value).map_err(|_| Error::NonFinite)?;
    bounded(bytes.len())?;
    Ok(value)
}
fn envelope_bytes(row_count: usize, modes: usize, axes: usize, intervals: usize) -> Result<usize> {
    let coefficients = product(&[
        intervals.checked_add(1).ok_or(Error::Budget)?,
        row_count,
        modes,
        COMPLEX_JSON_BYTES,
    ])?;
    let mode_map = product(&[
        modes,
        axes.checked_mul(16)
            .and_then(|v| v.checked_add(32))
            .ok_or(Error::Budget)?,
    ])?;
    bounded(
        METADATA_BYTES
            .checked_add(coefficients)
            .and_then(|v| v.checked_add(mode_map))
            .ok_or(Error::Budget)?,
    )
}
/// Predict the actual independent harmonic-refinement grid before computation.
pub fn admit_envelope_output(
    output: &EnvelopeOutput,
    n: usize,
    lattice: &hb::Lattice,
    limits: &hb::AcceleratedLimits,
    base_slow_steps: usize,
) -> Result<()> {
    let selected = rows(&output.state_indices, n, output.maximum_saved_intervals)?;
    let orders = lattice
        .orders
        .iter()
        .map(|k| {
            k.checked_mul(2)
                .and_then(|v| v.checked_add(1))
                .ok_or(Error::Budget)
        })
        .collect::<Result<Vec<_>>>()?;
    let high = hb::Lattice::new_accelerated(
        lattice.fundamentals_hz.clone(),
        orders,
        lattice.oversample.checked_mul(2).ok_or(Error::Budget)?,
        limits,
    )?;
    let mode_count = high.modes_accelerated(limits)?.len();
    let intervals = base_slow_steps
        .checked_mul(2)
        .ok_or(Error::Budget)?
        .min(output.maximum_saved_intervals);
    if intervals == 0 {
        return Err(Error::InvalidInput("positive envelope output grid".into()));
    }
    envelope_bytes(selected.len(), mode_count, high.orders.len(), intervals)?;
    Ok(())
}
fn physical_scales(scales: &[f64], n: usize) -> Result<()> {
    if scales.len() != n {
        return Err(Error::Dimension);
    }
    if scales.iter().any(|s| !s.is_finite() || *s <= 0.) {
        return Err(Error::InvalidInput(
            "finite positive output coordinate multipliers".into(),
        ));
    }
    Ok(())
}
fn initial_hb(part: &envelope::AcceleratedReport) -> Value {
    let hb = &part.initial_hb;
    json!({"completed":hb.solution.is_some(),"failure":hb.failure,"transform":hb.transform,"block_preconditioner":hb.block_preconditioner,"statistics":hb.statistics,
        "solution_summary":hb.solution.as_ref().map(|s|json!({"full_dimension":s.spectrum.dimension,"residual_norm":s.residual_norm,"newton_iterations":s.newton_iterations,"continuation_steps":s.continuation_steps,"nonlinear_samples":s.nonlinear_samples,"retained_modes":s.retained_modes})),"spectrum_values_in_response":false})
}
fn run_summary(role: &str, part: Option<&envelope::AcceleratedReport>) -> Value {
    match part {
        None => json!({"role":role,"executed":false}),
        Some(part) => {
            json!({"role":role,"executed":true,"completed":part.completed,"failure":part.failure,"failed_time_s":part.failed_time_s,"saved_slow_points_in_analysis":part.points.len(),"slow_derivative_order":part.slow_derivative_order,"nonlinear_samples_per_slow_step":part.nonlinear_samples_per_slow_step,"statistics":part.statistics,"initial_hb":initial_hb(part)})
        }
    }
}
/// Convert stored model-coordinate coefficients using explicit caller-provided
/// multipliers. No unit, scale or full-history claim is inferred from a value.
/// Incomplete runs return compact failure summaries and no accepted preview.
pub fn envelope_output(
    report: &envelope::BandlimitedReport,
    output: &EnvelopeOutput,
    physical_multipliers: &[f64],
    limits: &hb::AcceleratedLimits,
) -> Result<Value> {
    let n = report.drive.dimension;
    physical_scales(physical_multipliers, n)?;
    let selected = rows(&output.state_indices, n, output.maximum_saved_intervals)?;
    let mut value = json!({"schema":"metaclaw.envelope-period-preview/1","completed":report.completed,"failure":report.failure,"full_model_dimension":n,"full_history_in_response":false,"preview_is_full_analysis_state":false,"interpolation_error_bounded":false,"scientific_reconstruction_admitted":false,
        "selected_state_indices":selected,"coordinate_space":"physical model-coordinate units","accepted_period_preview":null,"source_slow_period_s":report.slow_period_s,"complete_wall_s":report.complete_wall_s,
        "runs":[run_summary("coarse",report.coarse.as_ref()),run_summary("slow_refined",report.refined.as_ref()),run_summary("aft_refined",report.aft_refined.as_ref()),run_summary("harmonic_and_aft_refined",report.order_refined.as_ref())],
        "indicators":{"coarse_closure_error_norm":report.coarse_closure_error_norm,"refined_closure_error_norm":report.refined_closure_error_norm,"coarse_tail_relative_rms":report.coarse_tail_relative_rms,"refined_tail_relative_rms":report.refined_tail_relative_rms,"grid_refinement_error_norm":report.grid_refinement_error_norm,"aft_refinement_error_norm":report.aft_refinement_error_norm,"harmonic_refinement_error_norm":report.harmonic_refinement_error_norm},
        "continuous_tail_error_bounded":report.continuous_tail_error_bounded,"physical_qualified":report.physical_qualified});
    if !report.completed {
        return checked_value(value);
    }
    if [
        &report.coarse,
        &report.refined,
        &report.aft_refined,
        &report.order_refined,
    ]
    .iter()
    .any(|p| {
        p.as_ref()
            .is_none_or(|p| !p.completed || p.initial_hb.solution.is_none())
    }) {
        return Err(Error::InvalidInput(
            "complete four-run envelope evidence required before projection".into(),
        ));
    }
    let accepted = report.accepted_report().ok_or(Error::Dimension)?;
    let lattice = report.accepted_lattice.as_ref().ok_or(Error::Dimension)?;
    let modes = lattice.modes_accelerated(limits)?;
    let full_intervals = report
        .coarse_steps_per_period
        .checked_mul(2)
        .ok_or(Error::Budget)?;
    if full_intervals == 0
        || accepted.points.len() < 2 * full_intervals
        || !accepted.points.len().is_multiple_of(full_intervals)
    {
        return Err(Error::Dimension);
    }
    let intervals = full_intervals.min(output.maximum_saved_intervals);
    let estimate = envelope_bytes(selected.len(), modes.len(), lattice.orders.len(), intervals)?;
    let start = accepted.points.len() - full_intervals;
    let mut points = Vec::with_capacity(intervals + 1);
    for sample in 0..=intervals {
        let phase = sample.checked_mul(full_intervals).ok_or(Error::Budget)? / intervals;
        let index = start + phase - 1;
        let point = &accepted.points[index];
        if point.spectrum.dimension != n
            || point.spectrum.coefficients.len()
                != n.checked_mul(modes.len()).ok_or(Error::Budget)?
        {
            return Err(Error::Dimension);
        }
        let mut coefficients = Vec::with_capacity(selected.len());
        for &row in &selected {
            let mut values = Vec::with_capacity(modes.len());
            for bin in 0..modes.len() {
                let z = point.spectrum.coefficients[row * modes.len() + bin];
                let re = z.re * physical_multipliers[row];
                let im = z.im * physical_multipliers[row];
                crate::finite(&[re, im])?;
                values.push(hb::Fourier { re, im });
            }
            coefficients.push(values);
        }
        points.push(json!({"accepted_point_index":index,"interval_index_within_full_period":phase,"time_s":point.time_s,"physical_coefficient_rows":coefficients,"original_full_state_residual_norm":point.residual_norm,"newton_iterations":point.newton_iterations}));
    }
    value["accepted_period_preview"] = json!({"accepted_lattice":lattice,"fast_modes":modes,"row_map":selected.iter().enumerate().map(|(row,index)|json!({"preview_row":row,"full_state_index":index})).collect::<Vec<_>>(),"full_period_intervals":full_intervals,"saved_intervals":intervals,"decimated":intervals<full_intervals,"period_start_time_s":accepted.points[start-1].time_s,"period_duration_s":report.slow_period_s,"samples":points});
    value["all_state_numerical_gates_completed_before_projection"] = json!(true);
    value["conservative_response_estimate_bytes"] = json!(estimate);
    checked_value(value)
}
fn periodic_bytes(
    rows: usize,
    intervals: usize,
    complex_results: usize,
    scalar_results: usize,
) -> Result<usize> {
    let samples = product(&[
        rows,
        intervals.checked_add(1).ok_or(Error::Budget)?,
        REAL_JSON_BYTES,
    ])?;
    let complex = product(&[complex_results, COMPLEX_JSON_BYTES])?;
    let scalars = product(&[scalar_results, REAL_JSON_BYTES])?;
    bounded(
        METADATA_BYTES
            .checked_add(samples)
            .and_then(|v| v.checked_add(complex))
            .and_then(|v| v.checked_add(scalars))
            .ok_or(Error::Budget)?,
    )
}
pub fn admit_periodic_output(
    output: &PeriodicOutput,
    n: usize,
    base_steps: usize,
    probes: &[PacProbe],
    noise: Option<&NoiseRequest>,
) -> Result<()> {
    let selected = rows(&output.state_indices, n, output.maximum_saved_intervals)?;
    let intervals = base_steps
        .checked_mul(4)
        .ok_or(Error::Budget)?
        .min(output.maximum_saved_intervals);
    if intervals == 0 {
        return Err(Error::InvalidInput("positive periodic output grid".into()));
    }
    let mut complex = 0usize;
    for probe in probes {
        complex = complex
            .checked_add(product(&[3, n, probe.output_orders.len()])?)
            .ok_or(Error::Budget)?;
    }
    if let Some(noise) = noise {
        let block = n
            .checked_mul(noise.output_orders.len())
            .ok_or(Error::Budget)?;
        complex = complex
            .checked_add(product(&[4, noise.offsets_hz.len(), block, block])?)
            .ok_or(Error::Budget)?;
    }
    periodic_bytes(selected.len(), intervals, complex, 0)?;
    Ok(())
}
pub fn admit_autonomous_output(
    output: &PeriodicOutput,
    n: usize,
    base_steps: usize,
    noise: Option<&NoiseRequest>,
) -> Result<()> {
    let selected = rows(&output.state_indices, n, output.maximum_saved_intervals)?;
    let intervals = base_steps
        .checked_mul(4)
        .ok_or(Error::Budget)?
        .min(output.maximum_saved_intervals);
    if intervals == 0 {
        return Err(Error::InvalidInput(
            "positive autonomous output grid".into(),
        ));
    }
    let scalars = noise.map_or(Ok(0), |noise| product(&[12, noise.offsets_hz.len()]))?;
    periodic_bytes(selected.len(), intervals, 0, scalars)?;
    Ok(())
}
/// `multipliers` is unity for physical-coordinate orbits, or the explicit
/// physical scales for normalized stored coordinates. This is display data.
pub fn periodic_output(
    orbits: &[periodic::PeriodicOrbit],
    output: &PeriodicOutput,
    multipliers: &[f64],
) -> Result<Value> {
    let n = multipliers.len();
    physical_scales(multipliers, n)?;
    let selected = rows(&output.state_indices, n, output.maximum_saved_intervals)?;
    let summaries = orbits.iter().map(|orbit|json!({"period_s":orbit.period_s,"method":orbit.trajectory.method,"full_model_dimension":n,"full_period_intervals":orbit.trajectory.states.len().saturating_sub(1),"retained_intermediate_states_in_analysis":orbit.trajectory.stage_states.len(),"recorded_endpoint_sources_in_analysis":orbit.source_samples.len(),"recorded_stage_sources_in_analysis":orbit.stage_source_samples.len(),"closure_norm":orbit.closure_norm,"continuation_norm":orbit.continuation_norm,"shooting_iterations":orbit.shooting_iterations,"nonlinear_iterations":orbit.trajectory.nonlinear_iterations,"maximum_step_equation_residual":orbit.trajectory.maximum_step_equation_residual,"roundoff":orbit.trajectory.roundoff})).collect::<Vec<_>>();
    let mut value = json!({"schema":"metaclaw.periodic-endpoint-preview/1","full_history_in_response":false,"preview_is_full_periodic_orbit":false,"interpolation_error_bounded":false,"scientific_reconstruction_admitted":false,"source_history_in_response":false,"stage_history_in_response":false,"full_model_dimension":n,"selected_state_indices":selected,"coordinate_space":"physical model-coordinate units","orbit_summaries":summaries,"finest_grid_preview":null});
    let Some(orbit) = orbits.last() else {
        return checked_value(value);
    };
    let count = orbit
        .trajectory
        .states
        .len()
        .checked_sub(1)
        .ok_or(Error::Dimension)?;
    if count == 0 {
        return Err(Error::Dimension);
    }
    let intervals = count.min(output.maximum_saved_intervals);
    let estimate = periodic_bytes(selected.len(), intervals, 0, 0)?;
    let mut points = Vec::with_capacity(intervals + 1);
    for sample in 0..=intervals {
        let index = sample.checked_mul(count).ok_or(Error::Budget)? / intervals;
        let state = &orbit.trajectory.states[index];
        if state.len() != n {
            return Err(Error::Dimension);
        }
        let values = selected
            .iter()
            .map(|&row| state[row] * multipliers[row])
            .collect::<Vec<_>>();
        crate::finite(&values)?;
        points.push(json!({"original_endpoint_index":index,"time_s":orbit.trajectory.start_time_s+index as f64*orbit.trajectory.step_s,"physical_values":values}));
    }
    value["finest_grid_preview"] = json!({"row_map":selected.iter().enumerate().map(|(row,index)|json!({"preview_row":row,"full_state_index":index})).collect::<Vec<_>>(),"full_period_intervals":count,"saved_intervals":intervals,"decimated":intervals<count,"period_s":orbit.period_s,"samples":points});
    value["conservative_preview_estimate_bytes"] = json!(estimate);
    checked_value(value)
}
