//! One-dimensional graded axes: anchors, target-size fields, cone-limited
//! envelopes, equidistributed fill, ratio repair and nested companions
//! (Python `AxisSpec`, `axis_spec`, `with_targets`, `refine_spec`,
//! `graded_axis`, `companion_axis`, `neighbour_ratios`).
use super::numeric::{
    argmin_distance, array_max, array_min, contains, diff, interp, linspace, np_max, np_min, ptp,
    py_max, py_min, searchsorted_left, unique,
};
use super::{Result, error};

/// Neighbour-ratio limit of regenerated axes.
pub const RATIO_LIMIT: f64 = 1.3;
/// Envelope slope as a fraction of `ln(ratio)`: cells inside one anchor
/// interval grow by at most `ratio**0.6`, leaving room for rounding at anchors.
pub const GROWTH_FRACTION: f64 = 0.6;

/// Fill rule of one anchor interval.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum AxisRule {
    /// Equidistributed, ratio limited.
    Graded,
    /// One fixed cell, e.g. a CPML layer.
    Frozen,
    /// Equal cells.
    Uniform,
    /// Equal cells with an odd count (a port gap whose current plane must stay
    /// at mid-gap).
    UniformOdd,
}

impl AxisRule {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Graded => "graded",
            Self::Frozen => "frozen",
            Self::Uniform => "uniform",
            Self::UniformOdd => "uniform_odd",
        }
    }

    pub fn parse(name: &str) -> Option<Self> {
        Some(match name {
            "graded" => Self::Graded,
            "frozen" => Self::Frozen,
            "uniform" => Self::Uniform,
            "uniform_odd" => Self::UniformOdd,
            _ => return None,
        })
    }
}

/// Geometry anchors, a fill rule per anchor interval and target-size fields.
///
/// `breaks` with `sizes` (soft targets: initial cells and marks) and `caps`
/// (hard limits: ratio repairs) define piecewise-constant maximum cell sizes.
/// Next to a frozen cell the soft target is raised so that the neighbour stays
/// within the ratio of that cell; hard limits and the anchor interval lengths
/// are never raised, so geometry wins over a frozen layer and any resulting
/// violation is reported.
#[derive(Clone, Debug, PartialEq)]
pub struct AxisSpec {
    pub anchors: Vec<f64>,
    pub rules: Vec<AxisRule>,
    pub breaks: Vec<f64>,
    pub sizes: Vec<f64>,
    pub caps: Vec<f64>,
}

fn scale_tolerance(nodes: &[f64]) -> f64 {
    1e-9 * ptp(nodes)
}

impl AxisSpec {
    /// Validated constructor (Python `AxisSpec.__post_init__`); `caps = None`
    /// means no hard limit.
    pub fn new(
        anchors: Vec<f64>,
        rules: Vec<AxisRule>,
        breaks: Vec<f64>,
        sizes: Vec<f64>,
        caps: Option<Vec<f64>>,
    ) -> Result<Self> {
        let caps = caps.unwrap_or_else(|| vec![f64::INFINITY; sizes.len()]);
        let a = &anchors;
        if a.len() < 2
            || a.windows(2).any(|w| w[1] - w[0] <= 0.)
            || !a.iter().all(|x| x.is_finite())
            || rules.len() != a.len() - 1
        {
            return Err(error(
                "increasing finite anchors and one known rule per anchor interval required",
            ));
        }
        let b = &breaks;
        if b.is_empty()
            || sizes.len() != b.len() - 1
            || caps.len() != sizes.len()
            || b.windows(2).any(|w| w[1] - w[0] <= 0.)
            || !sizes.iter().all(|x| x.is_finite())
            || sizes.iter().any(|x| *x <= 0.)
            || caps.iter().any(|x| *x <= 0.)
            || b[0] != a[0]
            || b[b.len() - 1] != a[a.len() - 1]
        {
            return Err(error(
                "target sizes must be positive on increasing breaks spanning the anchors",
            ));
        }
        let tolerance = scale_tolerance(a);
        if a.iter().any(|&x| {
            let k = searchsorted_left(b, x).min(b.len() - 1);
            (b[k] - x).abs() > tolerance
        }) {
            return Err(error("every anchor must be a target break"));
        }
        Ok(Self {
            anchors,
            rules,
            breaks,
            sizes,
            caps,
        })
    }
}

fn increasing_axis(nodes: &[f64]) -> Result<()> {
    if nodes.len() < 2
        || !nodes.iter().all(|x| x.is_finite())
        || nodes.windows(2).any(|w| w[1] - w[0] <= 0.)
    {
        return Err(error("a finite strictly increasing axis is required"));
    }
    Ok(())
}

/// Snap each value to the nearest node; values farther than the axis
/// tolerance are rejected with `message(value)`.
fn snap(
    nodes: &[f64],
    values: impl IntoIterator<Item = f64>,
    message: impl Fn(f64) -> String,
) -> Result<Vec<f64>> {
    let tolerance = scale_tolerance(nodes);
    let mut snapped = Vec::new();
    for value in values {
        let k = argmin_distance(nodes, value);
        if (nodes[k] - value).abs() > tolerance {
            return Err(error(message(value)));
        }
        snapped.push(nodes[k]);
    }
    Ok(unique(snapped))
}

/// Spec reproducing an existing axis: its cells become the target sizes.
///
/// Anchors (domain ends are added) must be nodes of the axis. A frozen anchor
/// interval must already be a single cell. `rules = None` grades every
/// anchor interval.
pub fn axis_spec(nodes: &[f64], anchors: &[f64], rules: Option<&[AxisRule]>) -> Result<AxisSpec> {
    increasing_axis(nodes)?;
    let values = core::iter::once(nodes[0])
        .chain(anchors.iter().copied())
        .chain(core::iter::once(nodes[nodes.len() - 1]));
    let anchors = snap(nodes, values, |v| {
        format!("anchor {} is not a node of the axis", py_repr(v))
    })?;
    let rules: Vec<AxisRule> = match rules {
        None => vec![AxisRule::Graded; anchors.len() - 1],
        Some(r) => r.to_vec(),
    };
    if rules.len() != anchors.len() - 1 {
        return Err(error(format!(
            "{} anchor-interval rules required, got {}",
            anchors.len() - 1,
            rules.len()
        )));
    }
    let interior = &nodes[1..nodes.len() - 1];
    for (k, rule) in rules.iter().enumerate() {
        if *rule == AxisRule::Frozen
            && interior
                .iter()
                .any(|&x| searchsorted_left(&anchors, x) == k + 1 && !contains(&anchors, x))
        {
            return Err(error(format!(
                "frozen anchor interval {k} must be a single existing cell"
            )));
        }
    }
    AxisSpec::new(anchors, rules, nodes.to_vec(), diff(nodes), None)
}

/// Shortest-repr-like rendering of a float for error messages.
pub(crate) fn py_repr(v: f64) -> String {
    if v.is_finite() && v == v.trunc() && v.abs() < 1e16 {
        format!("{v:.1}")
    } else {
        format!("{v:?}")
    }
}

/// Lower the soft target (or, with `hard`, the hard cap) to `size` on each
/// `(lo, hi, size)` span.
pub fn with_targets(spec: &AxisSpec, spans: &[(f64, f64, f64)], hard: bool) -> Result<AxisSpec> {
    let mut breaks = spec.breaks.clone();
    let mut sizes = spec.sizes.clone();
    let mut caps = spec.caps.clone();
    let tolerance = scale_tolerance(&breaks);
    for &(lo, hi, size) in spans {
        let lo = py_max(lo, breaks[0]);
        let hi = py_min(hi, breaks[breaks.len() - 1]);
        if !(size.is_finite() && size > 0.) || hi <= lo + tolerance {
            return Err(error("positive finite target on a nonempty span required"));
        }
        for point in [lo, hi] {
            let k = searchsorted_left(&breaks, point);
            let near = [k.wrapping_sub(1), k]
                .iter()
                .any(|&j| j < breaks.len() && (breaks[j] - point).abs() <= tolerance);
            if near {
                continue;
            }
            breaks.insert(k, point);
            sizes.insert(k - 1, sizes[k - 1]);
            caps.insert(k - 1, caps[k - 1]);
        }
        let field = if hard { &mut caps } else { &mut sizes };
        for (j, value) in field.iter_mut().enumerate() {
            let middle = (breaks[j] + breaks[j + 1]) / 2.;
            if middle > lo && middle < hi {
                *value = np_min(*value, size);
            }
        }
    }
    AxisSpec::new(
        spec.anchors.clone(),
        spec.rules.clone(),
        breaks,
        sizes,
        Some(caps),
    )
}

/// Halve (by default, `factor = 0.5`) the current cell size on the given axis
/// intervals.
pub fn refine_spec(
    spec: &AxisSpec,
    nodes: &[f64],
    intervals: &[usize],
    factor: f64,
) -> Result<AxisSpec> {
    let spans: Vec<(f64, f64, f64)> = intervals
        .iter()
        .map(|&i| (nodes[i], nodes[i + 1], factor * (nodes[i + 1] - nodes[i])))
        .collect();
    with_targets(spec, &spans, false)
}

/// `min_j (v_j + m dist(x, segment j))` at the breaks, by two sweeps.
fn cone(b: &[f64], v: &[f64], m: f64) -> Vec<f64> {
    let n = b.len();
    let base: Vec<f64> = (0..n)
        .map(|i| {
            let left = if i == 0 { v[0] } else { v[i - 1] };
            let right = if i < v.len() { v[i] } else { v[v.len() - 1] };
            np_min(left, right)
        })
        .collect();
    let mut forward = vec![0.; n];
    let mut running = f64::NAN;
    for i in 0..n {
        let value = base[i] - m * b[i];
        running = if i == 0 {
            value
        } else {
            np_min(running, value)
        };
        forward[i] = running + m * b[i];
    }
    let mut out = vec![0.; n];
    for i in (0..n).rev() {
        let value = base[i] + m * b[i];
        running = if i == n - 1 {
            value
        } else {
            np_min(running, value)
        };
        out[i] = np_min(forward[i], running - m * b[i]);
    }
    out
}

/// Cone-limited soft and hard upper bounds and the frozen-cell lower bound.
struct Envelope {
    m: f64,
    owner: Vec<usize>,
    soft: Vec<f64>,
    soft_upper: Vec<f64>,
    hard: Vec<f64>,
    hard_upper: Vec<f64>,
    lower: Vec<f64>,
}

fn envelope(spec: &AxisSpec, ratio: f64, growth: f64) -> Envelope {
    let m = growth * ratio.ln();
    let b = &spec.breaks;
    let segments = b.len() - 1;
    let owner: Vec<usize> = (0..segments)
        .map(|j| searchsorted_left(&spec.anchors, (b[j] + b[j + 1]) / 2.) - 1)
        .collect();
    let frozen: Vec<bool> = owner
        .iter()
        .map(|&k| spec.rules[k] == AxisRule::Frozen)
        .collect();
    let length: Vec<f64> = owner
        .iter()
        .map(|&k| spec.anchors[k + 1] - spec.anchors[k])
        .collect();
    let hard: Vec<f64> = (0..segments)
        .map(|j| {
            if frozen[j] {
                length[j]
            } else {
                np_min(spec.caps[j], length[j])
            }
        })
        .collect();
    let soft: Vec<f64> = (0..segments)
        .map(|j| {
            if frozen[j] {
                length[j]
            } else {
                np_min(spec.sizes[j], hard[j])
            }
        })
        .collect();
    // Neighbours of a frozen cell start at its length (rounding then stays
    // above length/ratio) and may shrink with the same slope as the upper cone.
    let mut seed = vec![0.; b.len()];
    for k in (0..segments).filter(|&k| frozen[k]) {
        seed[k] = py_max(seed[k], length[k]);
        seed[k + 1] = py_max(seed[k + 1], length[k]);
    }
    let n = b.len();
    let mut forward = vec![0.; n];
    let mut running = f64::NAN;
    for i in 0..n {
        let value = seed[i] + m * b[i];
        running = if i == 0 {
            value
        } else {
            np_max(running, value)
        };
        forward[i] = running - m * b[i];
    }
    let mut lower = vec![0.; n];
    for i in (0..n).rev() {
        let value = seed[i] - m * b[i];
        running = if i == n - 1 {
            value
        } else {
            np_max(running, value)
        };
        lower[i] = np_max(np_max(forward[i], running + m * b[i]), 0.);
    }
    Envelope {
        m,
        soft_upper: cone(b, &soft, m),
        hard_upper: cone(b, &hard, m),
        owner,
        soft,
        hard,
        lower,
    }
}

/// Points at most about local size / 8 apart (geometric from both ends).
fn segment_samples(lo: f64, hi: f64, start: f64, end: f64, value: f64, m: f64) -> Vec<f64> {
    let length = hi - lo;
    let q = m / 8.;
    let dense = ((8. * length / value).ceil()).max(2.) + 1.;
    let mut pieces = linspace(lo, hi, dense.min(4096.) as usize);
    let step = q.ln_1p();
    for (s0, origin, sign) in [(start, lo, 1.), (end, hi, -1.)] {
        let first = py_max(s0, 1e-12 * length) / 8.;
        let count = ((q * length / first).ln_1p() / step).ceil() + 1.;
        let count = count.min(4096.) as usize;
        for i in 0..count {
            let offset = first * (i as f64 * step).exp_m1() / q;
            if offset < length {
                pieces.push(origin + sign * offset);
            }
        }
    }
    for x in &mut pieces {
        *x = np_min(np_max(*x, lo), hi);
    }
    unique(pieces)
}

fn fill(spec: &AxisSpec, ratio: f64, growth: f64) -> (Vec<f64>, usize) {
    let env = envelope(spec, ratio, growth);
    let m = env.m;
    let b = &spec.breaks;
    let anchors = &spec.anchors;
    let mut nodes = vec![anchors[0]];
    let mut raised = 0;
    let limited = |value: &[f64], ends: &[f64], x: f64, j: usize| {
        np_min(
            value[j],
            np_min(ends[j] + m * (x - b[j]), ends[j + 1] + m * (b[j + 1] - x)),
        )
    };
    for (k, rule) in spec.rules.iter().enumerate() {
        let (lo, hi) = (anchors[k], anchors[k + 1]);
        if *rule == AxisRule::Frozen {
            nodes.push(hi);
            continue;
        }
        let mut xs = Vec::new();
        let mut ss = Vec::new();
        for j in (0..env.owner.len()).filter(|&j| env.owner[j] == k) {
            let x = segment_samples(
                b[j],
                b[j + 1],
                env.soft_upper[j],
                env.soft_upper[j + 1],
                env.soft[j],
                m,
            );
            let mut any_raised = false;
            for &xi in &x {
                let top = limited(&env.soft, &env.soft_upper, xi, j);
                let floor = np_min(
                    np_max(
                        env.lower[j] - m * (xi - b[j]),
                        env.lower[j + 1] - m * (b[j + 1] - xi),
                    ),
                    limited(&env.hard, &env.hard_upper, xi, j),
                );
                any_raised |= floor > top * (1. + 1e-12);
                xs.push(xi);
                ss.push(np_max(top, floor));
            }
            raised += usize::from(any_raised);
        }
        let mut order: Vec<usize> = (0..xs.len()).collect();
        // np.argsort(kind='stable'): equal keys (including +-0) keep their order.
        order.sort_by(|&p, &q| {
            xs[p]
                .partial_cmp(&xs[q])
                .unwrap_or(core::cmp::Ordering::Equal)
        });
        let x: Vec<f64> = order.iter().map(|&i| xs[i]).collect();
        let s: Vec<f64> = order.iter().map(|&i| ss[i]).collect();
        if *rule == AxisRule::Graded {
            let mut density = Vec::with_capacity(x.len());
            density.push(0.);
            let mut total = 0.;
            for i in 0..x.len() - 1 {
                total += (x[i + 1] - x[i]) * (1. / s[i + 1] + 1. / s[i]) / 2.;
                density.push(total);
            }
            let last = density[density.len() - 1];
            let count = ((last - 1e-6).ceil() as i64).max(1) as usize;
            for i in 1..count {
                nodes.push(interp(last * i as f64 / count as f64, &density, &x));
            }
        } else {
            let mut count = (((hi - lo) / array_min(&s) - 1e-9).ceil() as i64).max(1) as usize;
            if *rule == AxisRule::UniformOdd && count.is_multiple_of(2) {
                count += 1;
            }
            for i in 1..count {
                nodes.push(lo + (hi - lo) * i as f64 / count as f64);
            }
        }
        nodes.push(hi);
    }
    (nodes, raised)
}

/// `max(cells[1:]/cells[:-1], cells[:-1]/cells[1:])` per interior node.
pub fn neighbour_ratios(nodes: &[f64]) -> Vec<f64> {
    let cells = diff(nodes);
    cells
        .windows(2)
        .map(|w| np_max(w[1] / w[0], w[0] / w[1]))
        .collect()
}

/// A ratio violation that would need a frozen cell to shrink.
#[derive(Clone, Debug, PartialEq)]
pub struct Unrepairable {
    pub position_m: f64,
    pub ratio: f64,
}

/// Python `graded_axis` report dictionary.
#[derive(Clone, Debug, PartialEq)]
pub struct GradedAxisReport {
    pub nodes: usize,
    pub cells: usize,
    pub repairs: usize,
    pub converged: bool,
    pub max_ratio: f64,
    pub max_free_ratio: f64,
    pub unrepairable: Vec<Unrepairable>,
    pub raised_target_segments: usize,
    pub min_cell_m: f64,
    pub max_cell_m: f64,
}

/// Graded-axis generation options (Python keyword defaults).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Grading {
    pub ratio: f64,
    pub growth: f64,
    pub max_repairs: usize,
}

impl Default for Grading {
    fn default() -> Self {
        Self {
            ratio: RATIO_LIMIT,
            growth: GROWTH_FRACTION,
            max_repairs: 200,
        }
    }
}

fn cell_owner(spec: &AxisSpec, nodes: &[f64]) -> Vec<usize> {
    let last = spec.rules.len() - 1;
    nodes
        .windows(2)
        .map(|w| {
            (searchsorted_left(&spec.anchors, (w[0] + w[1]) / 2.) as isize - 1)
                .clamp(0, last as isize) as usize
        })
        .collect()
}

/// Generate an axis containing every anchor, with cells below the targets.
///
/// A cell is at most its target where the target is constant over it; a cell
/// straddling a target step can exceed the smaller target by one cone step,
/// `ratio**growth`. Rounding at anchors can still break the ratio; such a
/// cell's hard cap is then lowered and the axis regenerated. Returns
/// `(nodes, final spec, report)`. A violation that needs a frozen cell to
/// shrink cannot be repaired and is reported, never hidden.
pub fn graded_axis(
    spec: &AxisSpec,
    grading: Grading,
) -> Result<(Vec<f64>, AxisSpec, GradedAxisReport)> {
    let Grading {
        ratio,
        growth,
        max_repairs,
    } = grading;
    if !(ratio.is_finite() && ratio > 1.) || !(0. < growth && growth <= 1.) {
        return Err(error("ratio > 1 and growth fraction in (0, 1] required"));
    }
    let mut spec = spec.clone();
    let mut repairs = 0;
    let mut previous: Option<Vec<f64>> = None;
    let limit = ratio * (1. + 1e-9);
    loop {
        let (nodes, raised) = fill(&spec, ratio, growth);
        let cells = diff(&nodes);
        let frozen: Vec<bool> = cell_owner(&spec, &nodes)
            .iter()
            .map(|&k| spec.rules[k] == AxisRule::Frozen)
            .collect();
        let ratios = neighbour_ratios(&nodes);
        let mut spans = Vec::new();
        let mut stuck = Vec::new();
        for j in (0..ratios.len()).filter(|&j| ratios[j] > limit) {
            let (big, small) = if cells[j] > cells[j + 1] {
                (j, j + 1)
            } else {
                (j + 1, j)
            };
            if frozen[big] {
                stuck.push(Unrepairable {
                    position_m: nodes[j + 1],
                    ratio: cells[big] / cells[small],
                });
            } else {
                spans.push((nodes[big], nodes[big + 1], 0.97 * ratio * cells[small]));
            }
        }
        let stalled = previous.as_ref().is_some_and(|p| *p == nodes);
        if spans.is_empty() || repairs == max_repairs || stalled {
            let free_max = (0..ratios.len())
                .filter(|&j| !(frozen[j + 1] || frozen[j]))
                .map(|j| ratios[j])
                .fold(1., np_max);
            let report = GradedAxisReport {
                nodes: nodes.len(),
                cells: cells.len(),
                repairs,
                converged: spans.is_empty(),
                max_ratio: ratios.iter().copied().fold(1., np_max),
                max_free_ratio: free_max,
                unrepairable: stuck,
                raised_target_segments: raised,
                min_cell_m: array_min(&cells),
                max_cell_m: array_max(&cells),
            };
            return Ok((nodes, spec, report));
        }
        previous = Some(nodes);
        spec = with_targets(&spec, &spans, true)?;
        repairs += 1;
    }
}

/// Nested refinement used by the estimator: bisect free cells, trisect
/// `uniform_odd` cells (odd counts and mid-gap planes survive), keep frozen
/// cells.
pub fn companion_axis(spec: &AxisSpec, nodes: &[f64]) -> Vec<f64> {
    let mut out = vec![nodes[0]];
    for (j, k) in cell_owner(spec, nodes).into_iter().enumerate() {
        let (lo, hi) = (nodes[j], nodes[j + 1]);
        let parts = match spec.rules[k] {
            AxisRule::Frozen => 1,
            AxisRule::UniformOdd => 3,
            _ => 2,
        };
        for i in 1..parts {
            out.push(lo + (hi - lo) * i as f64 / parts as f64);
        }
        out.push(hi);
    }
    out
}
