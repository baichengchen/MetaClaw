//! Cost model and cost-aware Dorfler marking (Python `mesh_work`, `mark`).
use super::axis::{AxisSpec, GradedAxisReport, Grading, graded_axis, refine_spec};
use super::numeric::{array_min, diff};
use super::{Result, error};
use crate::cpml_admission::speed_of_light;

/// Cells, explicit steps per simulated second and their product.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MeshWork {
    pub cells: u64,
    pub steps_per_second: f64,
    pub work: f64,
    /// `ceil(duration * rate)` when a duration was given.
    pub steps: Option<u64>,
}

/// Python `mesh_work` keyword arguments.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct WorkModel {
    pub courant: f64,
    pub speed_m_s: f64,
    pub duration_s: Option<f64>,
}

impl Default for WorkModel {
    fn default() -> Self {
        Self {
            courant: 1.,
            speed_m_s: speed_of_light(),
            duration_s: None,
        }
    }
}

/// Cells, CFL steps per second and work of a tensor mesh.
///
/// The smallest cell on each axis sets the CFL step for the whole grid, so
/// refining the current minimum interval raises the step count everywhere.
pub fn mesh_work_with(axes: &[Vec<f64>; 3], model: WorkModel) -> MeshWork {
    let widths: Vec<Vec<f64>> = axes.iter().map(|a| diff(a)).collect();
    let cells: u64 = widths.iter().map(|w| w.len() as u64).product();
    let mut sum = 0.;
    for w in &widths {
        let smallest = array_min(w);
        sum += 1. / (smallest * smallest);
    }
    let rate = model.speed_m_s * sum.sqrt() / model.courant;
    MeshWork {
        cells,
        steps_per_second: rate,
        work: cells as f64 * rate,
        steps: model.duration_s.map(|d| (d * rate).ceil() as u64),
    }
}

/// [`mesh_work_with`] at the default model (Courant 1, vacuum speed).
pub fn mesh_work(axes: &[Vec<f64>; 3]) -> MeshWork {
    mesh_work_with(axes, WorkModel::default())
}

/// Python `mark` keyword arguments.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MarkOptions {
    pub theta: f64,
    pub work_budget: Option<f64>,
    pub cell_budget: Option<u64>,
    pub max_candidates: usize,
    pub grading: Grading,
}

impl Default for MarkOptions {
    fn default() -> Self {
        Self {
            theta: 0.5,
            work_budget: None,
            cell_budget: None,
            max_candidates: 256,
            grading: Grading::default(),
        }
    }
}

/// Result of [`mark`].
#[derive(Clone, Debug, PartialEq)]
pub struct Marking {
    /// `(axis, interval)` in marking order.
    pub marks: Vec<(usize, usize)>,
    pub specs: [AxisSpec; 3],
    pub axes: [Vec<f64>; 3],
    pub reports: [Option<GradedAxisReport>; 3],
    pub eta_marked: f64,
    pub eta_total: f64,
    pub work: f64,
    pub predicted_work: f64,
    pub trimmed: usize,
}

struct Candidate {
    eta: f64,
    cost: f64,
    axis: usize,
    interval: usize,
}

/// Cost-aware Dorfler marking over `(axis, interval)` candidates.
///
/// `indicators[a]` holds eta per interval of `axes[a]` (`None` skips the
/// axis). A candidate's cost is the measured work increase (cells x CFL steps)
/// of regenerating its axis with that interval halved, including grading. A
/// candidate that leaves the axis unchanged (frozen, clipped by a frozen
/// neighbour) is not markable. Candidates are taken by eta per unit cost until
/// their eta reaches `theta` of the markable total; the combined set is then
/// regenerated and trimmed from the cheapest-benefit end to fit any budget.
pub fn mark(
    indicators: &[Option<Vec<f64>>; 3],
    specs: &[AxisSpec; 3],
    axes: &[Vec<f64>; 3],
    options: MarkOptions,
    work: &dyn Fn(&[Vec<f64>; 3]) -> MeshWork,
) -> Result<Marking> {
    if !(0. < options.theta && options.theta <= 1.) {
        return Err(error("Dorfler fraction theta must be in (0, 1]"));
    }
    let base = work(axes).work;
    let mut ranked: Vec<Candidate> = Vec::new();
    for (a, eta) in indicators.iter().enumerate() {
        let Some(eta) = eta else { continue };
        if eta.len() + 1 != axes[a].len() || eta.iter().any(|e| !e.is_finite() || *e < 0.) {
            return Err(error(
                "one finite nonnegative indicator per interval required",
            ));
        }
        let mut order: Vec<usize> = (0..eta.len()).collect();
        order.sort_by(|&p, &q| {
            (-eta[p])
                .partial_cmp(&-eta[q])
                .unwrap_or(core::cmp::Ordering::Equal)
        });
        for &i in order.iter().take(options.max_candidates) {
            if eta[i] <= 0. {
                break;
            }
            let (nodes, _, _) = graded_axis(
                &refine_spec(&specs[a], &axes[a], &[i], 0.5)?,
                options.grading,
            )?;
            if nodes == axes[a] {
                continue;
            }
            let mut trial = axes.clone();
            trial[a] = nodes;
            let increase = work(&trial).work - base;
            let floor = 1e-12 * base;
            ranked.push(Candidate {
                eta: eta[i],
                cost: if floor > increase { floor } else { increase },
                axis: a,
                interval: i,
            });
        }
    }
    if ranked.is_empty() {
        return Ok(Marking {
            marks: Vec::new(),
            specs: specs.clone(),
            axes: axes.clone(),
            reports: [None, None, None],
            eta_marked: 0.,
            eta_total: 0.,
            work: base,
            predicted_work: base,
            trimmed: 0,
        });
    }
    ranked.sort_by(|p, q| {
        (-p.eta / p.cost)
            .partial_cmp(&(-q.eta / q.cost))
            .unwrap_or(core::cmp::Ordering::Equal)
    });
    let mut total = 0.;
    for c in &ranked {
        total += c.eta;
    }
    let mut chosen = 0;
    let mut mass = 0.;
    for c in &ranked {
        chosen += 1;
        mass += c.eta;
        if mass >= options.theta * total {
            break;
        }
    }
    type Built = ([AxisSpec; 3], [Vec<f64>; 3], [Option<GradedAxisReport>; 3]);
    let build = |selection: &[Candidate]| -> Result<Built> {
        let mut new_specs = specs.clone();
        let mut new_axes = axes.clone();
        let mut reports: [Option<GradedAxisReport>; 3] = [None, None, None];
        for a in 0..3 {
            let mut intervals: Vec<usize> = selection
                .iter()
                .filter(|c| c.axis == a)
                .map(|c| c.interval)
                .collect();
            intervals.sort_unstable();
            if !intervals.is_empty() {
                let (nodes, spec, report) = graded_axis(
                    &refine_spec(&specs[a], &axes[a], &intervals, 0.5)?,
                    options.grading,
                )?;
                new_specs[a] = spec;
                new_axes[a] = nodes;
                reports[a] = Some(report);
            }
        }
        Ok((new_specs, new_axes, reports))
    };
    let (mut new_specs, mut new_axes, mut reports) = build(&ranked[..chosen])?;
    let mut trimmed = 0;
    while chosen > 0 {
        let cost = work(&new_axes);
        if options.work_budget.is_none_or(|b| cost.work <= b)
            && options.cell_budget.is_none_or(|b| cost.cells <= b)
        {
            break;
        }
        chosen -= 1;
        trimmed += 1;
        (new_specs, new_axes, reports) = build(&ranked[..chosen])?;
    }
    let mut eta_marked = 0.;
    for c in &ranked[..chosen] {
        eta_marked += c.eta;
    }
    let predicted_work = work(&new_axes).work;
    Ok(Marking {
        marks: ranked[..chosen]
            .iter()
            .map(|c| (c.axis, c.interval))
            .collect(),
        specs: new_specs,
        axes: new_axes,
        reports,
        eta_marked,
        eta_total: total,
        work: base,
        predicted_work,
        trimmed,
    })
}
