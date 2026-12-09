//! Stopping rule, adaptive driver and the uniform-refinement acceptance step
//! (Python `pass_converged`, `adapt`, `verify_by_uniform_refinement`).
use std::time::Instant;

use super::axis::{AxisSpec, GradedAxisReport, Grading, companion_axis, graded_axis};
use super::indicator::{System, directional_indicator};
use super::marking::{MarkOptions, MeshWork, mark, mesh_work};
use super::numeric::{C64, cabs, np_max, pairwise_sum, py_max};
use super::{Result, error};

/// Hindsight effectivity band of an admitted estimate.
pub const EFFECTIVITY_BAND: (f64, f64) = (0.25, 4.);
/// Largest admitted `|dJ_a| / |J|` per axis.
pub const CORRECTION_LIMIT: f64 = 0.5;

/// A discretization the driver can assemble on any tensor mesh (Python
/// `problem.frequencies` and `problem.assemble(axes, frequency)`).
pub trait AdaptiveProblem {
    fn frequencies(&self) -> &[f64];
    fn assemble(&self, axes: &[Vec<f64>; 3], frequency: f64) -> Result<System>;
}

/// Forward state and bilinear-transpose adjoint of a system (Python
/// `solutions`, default `direct_solutions`).
pub type Solutions<'a> = &'a dyn Fn(&System) -> Result<(Vec<C64>, Vec<C64>)>;

/// Python `adapt` keyword arguments.
#[derive(Clone, Debug, PartialEq)]
pub struct AdaptOptions {
    pub tol: f64,
    pub theta: f64,
    pub max_passes: usize,
    pub consecutive: usize,
    pub assumed_order: f64,
    pub order: usize,
    pub regularize: bool,
    pub active_axes: Vec<usize>,
    pub work_budget: Option<f64>,
    pub cell_budget: Option<u64>,
    pub grading: Grading,
}

impl AdaptOptions {
    pub fn new(tol: f64) -> Self {
        Self {
            tol,
            theta: 0.5,
            max_passes: 8,
            consecutive: 2,
            assumed_order: 1.,
            order: 3,
            regularize: true,
            active_axes: vec![0, 1, 2],
            work_budget: None,
            cell_budget: None,
            grading: Grading::default(),
        }
    }
}

/// Per-axis estimator summary of one pass and frequency.
#[derive(Clone, Debug, PartialEq)]
pub struct AxisEstimate {
    pub axis: usize,
    pub delta_s: C64,
    pub correction_ratio: f64,
    pub relative_residual: f64,
    pub cancellation: f64,
}

/// One frequency of a pass record.
#[derive(Clone, Debug, PartialEq)]
pub struct FrequencyRecord {
    pub frequency: f64,
    pub s: C64,
    pub axes: Vec<AxisEstimate>,
    pub error_estimate: f64,
    /// `(observed, predicted)` pass-to-pass change after the first refinement.
    pub hindsight: Option<(f64, f64)>,
    pub estimate_admitted: bool,
    pub rejection_reasons: Vec<String>,
}

/// Marking summary stored on the pass that triggered it.
#[derive(Clone, Debug, PartialEq)]
pub struct MarkingSummary {
    pub marks: Vec<(usize, usize)>,
    pub eta_marked: f64,
    pub eta_total: f64,
    pub work: f64,
    pub predicted_work: f64,
    pub trimmed: usize,
    pub reports: [Option<GradedAxisReport>; 3],
}

/// One adaptive pass.
#[derive(Clone, Debug, PartialEq)]
pub struct PassRecord {
    pub index: usize,
    pub nodes: [usize; 3],
    pub mesh_work: MeshWork,
    pub frequencies: Vec<FrequencyRecord>,
    pub converged_pass: bool,
    pub seconds: f64,
    pub marking: Option<MarkingSummary>,
}

/// Final driver state.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AdaptiveStatus {
    Converged,
    MaxPasses,
    BudgetExhausted,
    NothingMarkable,
}

impl AdaptiveStatus {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Converged => "converged",
            Self::MaxPasses => "max_passes",
            Self::BudgetExhausted => "budget_exhausted",
            Self::NothingMarkable => "nothing_markable",
        }
    }
}

/// Python `AdaptiveRun`.
#[derive(Clone, Debug, PartialEq)]
pub struct AdaptiveRun {
    pub status: AdaptiveStatus,
    pub passes: Vec<PassRecord>,
    pub axes: [Vec<f64>; 3],
    pub specs: [AxisSpec; 3],
    pub total_seconds: f64,
}

/// Both conditions at every frequency: an admitted estimate of the remaining
/// S error `<= tol`, and a pass-to-pass `|dS| <= tol`. A frequency missing
/// from `previous` (a `KeyError` in the original) is not converged.
pub fn pass_converged(
    record: &[FrequencyRecord],
    previous: Option<&[FrequencyRecord]>,
    tol: f64,
) -> bool {
    let Some(previous) = previous else {
        return false;
    };
    for entry in record {
        if !entry.estimate_admitted || entry.error_estimate > tol {
            return false;
        }
        let Some(before) = previous.iter().find(|p| p.frequency == entry.frequency) else {
            return false;
        };
        if cabs(entry.s - before.s) > tol {
            return false;
        }
    }
    true
}

fn anchors_of(specs: &[AxisSpec; 3]) -> [Option<Vec<f64>>; 3] {
    core::array::from_fn(|a| Some(specs[a].anchors.clone()))
}

fn g3(value: f64) -> String {
    // Python's '{:.3g}' for the magnitudes the rejection reasons quote.
    if value.is_nan() {
        return "nan".to_owned();
    }
    if value.is_infinite() {
        return if value > 0. { "inf" } else { "-inf" }.to_owned();
    }
    if value == 0. {
        return "0".to_owned();
    }
    let strip = |text: &str| -> String {
        if text.contains('.') {
            text.trim_end_matches('0').trim_end_matches('.').to_owned()
        } else {
            text.to_owned()
        }
    };
    let scientific = format!("{value:.2e}");
    let (mantissa, power) = scientific.split_once('e').unwrap_or((&scientific, "0"));
    let exponent: i32 = power.parse().unwrap_or(0);
    if !(-4..3).contains(&exponent) {
        let sign = if exponent < 0 { '-' } else { '+' };
        return format!("{}e{sign}{:02}", strip(mantissa), exponent.abs());
    }
    let decimals = (2 - exponent) as usize;
    strip(&format!("{value:.decimals$}"))
}

/// Refine pass by pass until the stopping rule holds `consecutive` times.
///
/// Per pass and frequency the remaining-error estimate is
/// `sum_a |dS_a| / (1 - 2**-assumed_order)` over the active axes'
/// semi-refined companions. It is admitted only if every axis keeps
/// `|dJ_a| <= 0.5 |J|` and, after the first refinement, the observed S change
/// lies within a factor four of the change predicted for the applied marks
/// (or both are below `tol/10`). This policy was declared with the
/// prototype; it is not qualified.
pub fn adapt(
    problem: &dyn AdaptiveProblem,
    specs: &[AxisSpec; 3],
    axes: Option<&[Vec<f64>; 3]>,
    options: &AdaptOptions,
    solutions: Solutions<'_>,
    mut on_pass: Option<&mut dyn FnMut(&PassRecord)>,
) -> Result<AdaptiveRun> {
    let started = Instant::now();
    if options.active_axes.iter().any(|&a| a > 2) {
        return Err(error("active axes must be 0, 1 or 2"));
    }
    let mut specs = specs.clone();
    let mut axes: [Vec<f64>; 3] = match axes {
        Some(a) => a.clone(),
        None if options.regularize => {
            let mut nodes: [Vec<f64>; 3] = Default::default();
            for a in 0..3 {
                let (n, s, _) = graded_axis(&specs[a], options.grading)?;
                nodes[a] = n;
                specs[a] = s;
            }
            nodes
        }
        None => core::array::from_fn(|a| specs[a].breaks.clone()),
    };
    let frequencies = problem.frequencies().to_vec();
    let mut passes: Vec<PassRecord> = Vec::new();
    let mut streak = 0;
    let mut predicted: Option<Vec<C64>> = None;
    let mut status = AdaptiveStatus::MaxPasses;
    let divisor = 1. - 2f64.powf(-options.assumed_order);
    for k in 0..options.max_passes {
        let began = Instant::now();
        let mut slab_eta: [Option<Vec<f64>>; 3] = core::array::from_fn(|a| {
            options
                .active_axes
                .contains(&a)
                .then(|| vec![0.; axes[a].len() - 1])
        });
        let mut slab_change: Vec<Vec<Vec<C64>>> = vec![vec![Vec::new(); 3]; frequencies.len()];
        let companions: [Option<Vec<f64>>; 3] = core::array::from_fn(|a| {
            options
                .active_axes
                .contains(&a)
                .then(|| companion_axis(&specs[a], &axes[a]))
        });
        let breaks = anchors_of(&specs);
        let mut entries = Vec::with_capacity(frequencies.len());
        for (fi, &f) in frequencies.iter().enumerate() {
            let system = problem.assemble(&axes, f)?;
            let (state, adjoint) = solutions(&system)?;
            let goal = system.goal(&state)?;
            let mut entry = FrequencyRecord {
                frequency: f,
                s: system.s(goal),
                axes: Vec::new(),
                error_estimate: 0.,
                hindsight: None,
                estimate_admitted: false,
                rejection_reasons: Vec::new(),
            };
            for &a in &options.active_axes {
                let mut fine_axes = axes.clone();
                fine_axes[a] = companions[a].clone().expect("active axis companion");
                let fine = problem.assemble(&fine_axes, f)?;
                let indicator = directional_indicator(
                    &system,
                    &fine,
                    &state,
                    &adjoint,
                    a,
                    options.order,
                    Some(&breaks),
                )?;
                let cancellation = pairwise_sum(&indicator.eta)
                    / py_max(pairwise_sum(&indicator.eta_absolute), 1e-300);
                entry.axes.push(AxisEstimate {
                    axis: a,
                    delta_s: system.s_scale * indicator.goal_change,
                    correction_ratio: indicator.correction_ratio,
                    relative_residual: indicator.relative_residual,
                    cancellation,
                });
                let magnitude = cabs(system.s_scale);
                if let Some(eta) = slab_eta[a].as_mut() {
                    for (e, x) in eta.iter_mut().zip(&indicator.eta) {
                        *e = np_max(*e, magnitude * x);
                    }
                }
                slab_change[fi][a] = indicator
                    .slab_change
                    .iter()
                    .map(|z| system.s_scale * z)
                    .collect();
            }
            let mut sum = 0.;
            for v in &entry.axes {
                sum += cabs(v.delta_s);
            }
            entry.error_estimate = sum / divisor;
            let mut reasons: Vec<String> = entry
                .axes
                .iter()
                .filter(|v| v.correction_ratio > CORRECTION_LIMIT)
                .map(|v| {
                    format!(
                        "axis {}: |dJ|/|J| {} > {}",
                        v.axis,
                        g3(v.correction_ratio),
                        CORRECTION_LIMIT
                    )
                })
                .collect();
            if let Some(predicted) = &predicted {
                let previous = &passes[passes.len() - 1].frequencies[fi];
                let observed = cabs(entry.s - previous.s);
                let expected = cabs(predicted[fi]);
                entry.hindsight = Some((observed, expected));
                if py_max(observed, expected) > options.tol / 10.
                    && !(EFFECTIVITY_BAND.0 * expected <= observed
                        && observed <= EFFECTIVITY_BAND.1 * expected)
                {
                    reasons.push(format!(
                        "observed |dS| {} vs predicted {} outside x4",
                        g3(observed),
                        g3(expected)
                    ));
                }
            }
            entry.estimate_admitted = reasons.is_empty();
            entry.rejection_reasons = reasons;
            entries.push(entry);
        }
        let converged = pass_converged(
            &entries,
            passes.last().map(|p| p.frequencies.as_slice()),
            options.tol,
        );
        streak = if converged { streak + 1 } else { 0 };
        passes.push(PassRecord {
            index: k,
            nodes: core::array::from_fn(|a| axes[a].len()),
            mesh_work: mesh_work(&axes),
            frequencies: entries,
            converged_pass: streak > 0,
            seconds: began.elapsed().as_secs_f64(),
            marking: None,
        });
        if let Some(callback) = on_pass.as_deref_mut() {
            callback(&passes[passes.len() - 1]);
        }
        if streak >= options.consecutive {
            status = AdaptiveStatus::Converged;
            break;
        }
        if k + 1 == options.max_passes {
            break;
        }
        let marked = mark(
            &slab_eta,
            &specs,
            &axes,
            MarkOptions {
                theta: options.theta,
                work_budget: options.work_budget,
                cell_budget: options.cell_budget,
                grading: options.grading,
                ..MarkOptions::default()
            },
            &mesh_work,
        )?;
        let last = passes.len() - 1;
        passes[last].marking = Some(MarkingSummary {
            marks: marked.marks.clone(),
            eta_marked: marked.eta_marked,
            eta_total: marked.eta_total,
            work: marked.work,
            predicted_work: marked.predicted_work,
            trimmed: marked.trimmed,
            reports: marked.reports.clone(),
        });
        if marked.marks.is_empty() {
            status = if marked.trimmed > 0 {
                AdaptiveStatus::BudgetExhausted
            } else {
                AdaptiveStatus::NothingMarkable
            };
            break;
        }
        predicted = Some(
            (0..frequencies.len())
                .map(|fi| {
                    let mut sum = C64::new(0., 0.);
                    for &(a, i) in &marked.marks {
                        sum += slab_change[fi][a][i];
                    }
                    sum
                })
                .collect(),
        );
        specs = marked.specs;
        axes = marked.axes;
    }
    Ok(AdaptiveRun {
        status,
        passes,
        axes,
        specs,
        total_seconds: started.elapsed().as_secs_f64(),
    })
}

/// One frequency of [`verify_by_uniform_refinement`].
#[derive(Clone, Debug, PartialEq)]
pub struct VerificationRecord {
    pub frequency: f64,
    pub s_fine: C64,
    pub change: f64,
    pub error_estimate: f64,
    pub verified: bool,
}

/// Result of [`verify_by_uniform_refinement`].
#[derive(Clone, Debug, PartialEq)]
pub struct Verification {
    pub nodes: [usize; 3],
    pub mesh_work: MeshWork,
    pub frequencies: Vec<VerificationRecord>,
    pub verified: bool,
}

/// Solve once on the companion of every active axis at once and compare.
///
/// Declared rule: the adapted error is taken as `|S_fine - S| / (1 - 2**-p)`,
/// and the mesh is verified iff that is `<= tol` at every frequency. This is
/// the acceptance step; the estimator is not. `s_values[i]` belongs to
/// `problem.frequencies()[i]`.
#[allow(clippy::too_many_arguments)]
pub fn verify_by_uniform_refinement(
    problem: &dyn AdaptiveProblem,
    specs: &[AxisSpec; 3],
    axes: &[Vec<f64>; 3],
    s_values: &[C64],
    tol: f64,
    assumed_order: f64,
    active_axes: &[usize],
    solutions: Solutions<'_>,
) -> Result<Verification> {
    let frequencies = problem.frequencies().to_vec();
    if s_values.len() != frequencies.len() {
        return Err(error("one S value per problem frequency required"));
    }
    let fine: [Vec<f64>; 3] = core::array::from_fn(|a| {
        if active_axes.contains(&a) {
            companion_axis(&specs[a], &axes[a])
        } else {
            axes[a].clone()
        }
    });
    let divisor = 1. - 2f64.powf(-assumed_order);
    let mut records = Vec::with_capacity(frequencies.len());
    for (&f, &s) in frequencies.iter().zip(s_values) {
        let system = problem.assemble(&fine, f)?;
        let (state, _) = solutions(&system)?;
        let value = system.s(system.goal(&state)?);
        let change = cabs(value - s);
        let estimate = change / divisor;
        records.push(VerificationRecord {
            frequency: f,
            s_fine: value,
            change,
            error_estimate: estimate,
            verified: estimate <= tol,
        });
    }
    Ok(Verification {
        nodes: core::array::from_fn(|a| fine[a].len()),
        mesh_work: mesh_work(&fine),
        verified: records.iter().all(|r| r.verified),
        frequencies: records,
    })
}
