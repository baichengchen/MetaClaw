//! Linear systems, the bilinear dual-weighted residual and its slab
//! aggregation (Python `System`, `direct_solutions`, `transfer`,
//! `_lift_weights`, `aggregate_to_intervals`, `directional_indicator`).
use super::numeric::{
    C64, EPS, cabs, dot, max_abs, norm, np_complex_div, pairwise_sum, pairwise_sum_complex, ptp,
    py_complex_div, py_max, scale, searchsorted_right,
};
use super::prolongation::{MeshFacts, edge_positions, nested_prolongation};
use super::sparse::Csr;
use super::{Result, error};

/// `A x = rhs` on reduced states with goal `J = functional . x` and
/// `S = s_scale J + s_offset`.
///
/// `lift` maps reduced states to native edges (`ne x n`); `mesh` carries axes,
/// mass and PEC flags for the prolongation. With `denominator` the goal is the
/// ratio `J = (functional . x)/(denominator . x)`, e.g. `V/(V + 50 I)` of a
/// distributed port whose `V + 50 I` is not fixed by its source. The estimator
/// then works on the affine linearization at the coarse forward solution
/// ([`System::linearized`]), whose exact-adjoint identity is exact.
#[derive(Clone, Debug)]
pub struct System {
    pub matrix: Csr<C64>,
    pub rhs: Vec<C64>,
    pub functional: Vec<C64>,
    pub lift: Csr<f64>,
    pub mesh: MeshFacts,
    pub s_scale: C64,
    pub s_offset: C64,
    pub denominator: Option<Vec<C64>>,
    pub goal_offset: C64,
}

/// `(R0, D0)` of a ratio goal at a state.
pub type LinearizationPoint = (C64, C64);

impl System {
    /// System with a linear goal, `S = J`.
    pub fn new(
        matrix: Csr<C64>,
        rhs: Vec<C64>,
        functional: Vec<C64>,
        lift: Csr<f64>,
        mesh: MeshFacts,
    ) -> Self {
        Self {
            matrix,
            rhs,
            functional,
            lift,
            mesh,
            s_scale: C64::new(1., 0.),
            s_offset: C64::new(0., 0.),
            denominator: None,
            goal_offset: C64::new(0., 0.),
        }
    }

    /// Structural shape check of matrix, vectors, lift and mesh.
    pub fn validate(&self) -> Result<()> {
        self.matrix.validate()?;
        self.lift.validate()?;
        let n = self.matrix.rows;
        if self.matrix.cols != n
            || self.rhs.len() != n
            || self.functional.len() != n
            || self.denominator.as_ref().is_some_and(|d| d.len() != n)
            || self.lift.cols != n
            || self.lift.rows != self.mesh.ne()
            || self.mesh.pec.len() != self.mesh.ne()
        {
            return Err(error(
                "system matrix, vectors, lift and mesh disagree in shape",
            ));
        }
        Ok(())
    }

    pub fn axes(&self) -> &[Vec<f64>; 3] {
        &self.mesh.axes
    }

    pub fn goal(&self, state: &[C64]) -> Result<C64> {
        let mut value = dot(&self.functional, state);
        if let Some(denominator) = &self.denominator {
            value = py_complex_div(value, dot(denominator, state))
                .ok_or_else(|| error("complex division by zero in a ratio goal"))?;
        }
        Ok(value + self.goal_offset)
    }

    pub fn s(&self, goal: C64) -> C64 {
        self.s_scale * goal + self.s_offset
    }

    /// `(R0, D0)` of a ratio goal at `state`; `None` for a linear goal.
    pub fn linearization_point(&self, state: &[C64]) -> Result<Option<LinearizationPoint>> {
        let Some(denominator) = &self.denominator else {
            return Ok(None);
        };
        let scale = dot(denominator, state);
        let ratio = py_complex_div(dot(&self.functional, state), scale)
            .ok_or_else(|| error("complex division by zero in a ratio goal"))?;
        Ok(Some((ratio, scale)))
    }

    /// Affine goal `R0 + (n - R0 d) . x / D0`: the ratio's value and
    /// first-order change at `point`. `None` returns the system unchanged.
    pub fn linearized(&self, point: Option<LinearizationPoint>) -> Result<Self> {
        let Some((ratio, scale)) = point else {
            return Ok(self.clone());
        };
        let Some(denominator) = &self.denominator else {
            return Err(error("only a ratio goal can be linearized at a point"));
        };
        let functional = self
            .functional
            .iter()
            .zip(denominator)
            .map(|(n, d)| np_complex_div(n - ratio * d, scale))
            .collect();
        Ok(Self {
            functional,
            denominator: None,
            goal_offset: ratio,
            ..self.clone()
        })
    }
}

/// One factorization of a system matrix, reused for the forward and the
/// bilinear-transpose (never conjugated) adjoint solve.
pub trait Factorization {
    fn solve(&self, rhs: &[C64]) -> Result<Vec<C64>>;
    fn solve_transpose(&self, rhs: &[C64]) -> Result<Vec<C64>>;
}

/// Sparse direct factorizer used by [`direct_solutions`] (Python: scipy
/// `splu`). Wire the harmonic executor's production solver here.
pub trait Factorizer {
    type Factor: Factorization;
    fn factor(&self, matrix: &Csr<C64>) -> Result<Self::Factor>;
}

/// Forward and bilinear-transpose adjoint by one factorization. A ratio
/// goal's adjoint is that of its linearization at the forward solution.
pub fn direct_solutions<F: Factorizer>(
    system: &System,
    factorizer: &F,
) -> Result<(Vec<C64>, Vec<C64>)> {
    let factor = factorizer.factor(&system.matrix)?;
    let forward = factor.solve(&system.rhs)?;
    let goal = system.linearized(system.linearization_point(&forward)?)?;
    let adjoint = factor.solve_transpose(&goal.functional)?;
    Ok((forward, adjoint))
}

/// Reduced-state transfer `fine.lift^T P coarse.lift`.
pub fn transfer(
    coarse: &System,
    fine: &System,
    order: usize,
    breaks: Option<&[Option<Vec<f64>>; 3]>,
) -> Result<Csr<f64>> {
    let matrix = nested_prolongation(&coarse.mesh, &fine.mesh, order, breaks)?;
    fine.lift.transpose().matmul(&matrix)?.matmul(&coarse.lift)
}

/// Column-normalized squared lift: distributes a reduced value over the
/// native edges it lifts to.
pub fn lift_weights(lift: &Csr<f64>) -> Csr<f64> {
    let mut total = vec![0.; lift.cols];
    for (_, c, v) in lift.triplets() {
        total[c] += v * v;
    }
    let inverse: Vec<f64> = total
        .iter()
        .map(|&t| if t > 0. { 1. / t } else { 0. })
        .collect();
    let triplets: Vec<(usize, usize, f64)> = lift
        .triplets()
        .into_iter()
        .map(|(r, c, v)| (r, c, v * v * inverse[c]))
        .collect();
    Csr::from_triplets(lift.rows, lift.cols, &triplets, true)
        .expect("lift entries stay inside the shape")
}

fn interval_index(positions: &[f64], nodes: &[f64]) -> Result<(Vec<usize>, Vec<bool>)> {
    if nodes.len() < 2 {
        return Err(error("at least one interval required"));
    }
    let n = nodes.len() - 1;
    let tolerance = 64. * EPS * py_max(max_abs(nodes), ptp(nodes));
    let index: Vec<usize> = positions
        .iter()
        .map(|&p| (searchsorted_right(nodes, p) as isize - 1).clamp(0, n as isize - 1) as usize)
        .collect();
    let shared = positions
        .iter()
        .zip(&index)
        .map(|(&p, &i)| (p - nodes[i]).abs() <= tolerance && i > 0)
        .collect();
    Ok((index, shared))
}

fn bincount_split(index: &[usize], shared: &[bool], values: &[f64], n: usize) -> Vec<f64> {
    let mut first = vec![0.; n];
    for ((&i, &s), &v) in index.iter().zip(shared).zip(values) {
        first[i] += v * if s { 0.5 } else { 1. };
    }
    let mut second = vec![0.; n];
    for ((&i, &s), &v) in index.iter().zip(shared).zip(values) {
        if s {
            second[i - 1] += v * 0.5;
        }
    }
    first.iter().zip(&second).map(|(a, b)| a + b).collect()
}

/// Sum per-sample values into the intervals of `nodes`; samples on an
/// interior node are split equally between its two intervals.
pub fn aggregate_to_intervals(
    positions: &[f64],
    values: &[f64],
    nodes: &[f64],
) -> Result<Vec<f64>> {
    if positions.len() != values.len() {
        return Err(error("one value per position required"));
    }
    let (index, shared) = interval_index(positions, nodes)?;
    Ok(bincount_split(&index, &shared, values, nodes.len() - 1))
}

/// Complex variant of [`aggregate_to_intervals`] (real and imaginary parts
/// aggregated separately, as the original does).
pub fn aggregate_complex(positions: &[f64], values: &[C64], nodes: &[f64]) -> Result<Vec<C64>> {
    if positions.len() != values.len() {
        return Err(error("one value per position required"));
    }
    let (index, shared) = interval_index(positions, nodes)?;
    let n = nodes.len() - 1;
    let re: Vec<f64> = values.iter().map(|z| z.re).collect();
    let im: Vec<f64> = values.iter().map(|z| z.im).collect();
    let re = bincount_split(&index, &shared, &re, n);
    let im = bincount_split(&index, &shared, &im, n);
    Ok(re.iter().zip(&im).map(|(&a, &b)| C64::new(a, b)).collect())
}

/// Result of [`directional_indicator`].
#[derive(Clone, Debug)]
pub struct DirectionalIndicator {
    pub axis: usize,
    pub goal_change: C64,
    pub correction: C64,
    pub functional_change: C64,
    pub goal_prolonged: C64,
    pub slab_change: Vec<C64>,
    pub eta: Vec<f64>,
    pub eta_absolute: Vec<f64>,
    pub relative_residual: f64,
    pub correction_ratio: f64,
    pub prolonged_state: Vec<C64>,
    pub weight: Vec<C64>,
    pub residual: Vec<C64>,
}

/// Dual-weighted residual of one semi-refined companion, per current interval.
///
/// The total change `J_f(u_f) - J_c(u_c)` is estimated as the functional
/// change `J_f(P u) - J_c(u)` plus `(P z) . r_f` (bilinear, never conjugated).
/// Each local term is placed by its native edge position along `axis`; the
/// functional change is placed where the fine functional is supported. Slab
/// sums are complex; `eta` is their magnitude (cancellation inside a slab is
/// kept). A ratio goal is linearized on both meshes at the current solution,
/// so `adjoint` must be that linearization's ([`direct_solutions`] returns it).
pub fn directional_indicator(
    current: &System,
    companion: &System,
    state: &[C64],
    adjoint: &[C64],
    axis: usize,
    order: usize,
    breaks: Option<&[Option<Vec<f64>>; 3]>,
) -> Result<DirectionalIndicator> {
    if current.denominator.is_some() != companion.denominator.is_some() {
        return Err(error(
            "current and companion systems must carry the same kind of goal",
        ));
    }
    if axis > 2 {
        return Err(error("axis must be 0, 1 or 2"));
    }
    current.validate()?;
    companion.validate()?;
    let point = current.linearization_point(state)?;
    let current = current.linearized(point)?;
    let companion = companion.linearized(point)?;
    let t = transfer(&current, &companion, order, breaks)?;
    let prolonged = t.matvec_complex(state)?;
    let weight = t.matvec_complex(adjoint)?;
    let applied = companion.matrix.matvec(&prolonged)?;
    let residual: Vec<C64> = companion
        .rhs
        .iter()
        .zip(&applied)
        .map(|(b, a)| b - a)
        .collect();
    let local: Vec<C64> = weight.iter().zip(&residual).map(|(w, r)| w * r).collect();
    let goal_prolonged = companion.goal(&prolonged)?;
    let functional_change = goal_prolonged - current.goal(state)?;
    let w = lift_weights(&companion.lift);
    let position: Vec<f64> = edge_positions(companion.axes())
        .iter()
        .map(|p| p[axis])
        .collect();
    if position.len() != w.rows {
        return Err(error("companion lift rows must match its native edges"));
    }
    let nodes = &current.axes()[axis];
    let lifted_local = w.matvec_complex(&local)?;
    let mut slabs = aggregate_complex(&position, &lifted_local, nodes)?;
    let supported: Vec<C64> = companion
        .functional
        .iter()
        .zip(&prolonged)
        .map(|(f, x)| f * x)
        .collect();
    let support: Vec<f64> = w
        .matvec_complex(&supported)?
        .iter()
        .map(|z| cabs(*z))
        .collect();
    let total = pairwise_sum(&support);
    if total > 0. {
        let share: Vec<f64> = support.iter().map(|s| s / total).collect();
        let placed = aggregate_to_intervals(&position, &share, nodes)?;
        for (slab, p) in slabs.iter_mut().zip(&placed) {
            *slab += scale(*p, functional_change);
        }
    }
    let correction = pairwise_sum_complex(&local);
    let change = functional_change + correction;
    let absolute: Vec<f64> = lifted_local.iter().map(|z| cabs(*z)).collect();
    let rhs_norm = norm(&companion.rhs);
    Ok(DirectionalIndicator {
        axis,
        goal_change: change,
        correction,
        functional_change,
        goal_prolonged,
        eta: slabs.iter().map(|z| cabs(*z)).collect(),
        slab_change: slabs,
        eta_absolute: aggregate_to_intervals(&position, &absolute, nodes)?,
        relative_residual: norm(&residual) / rhs_norm,
        correction_ratio: if goal_prolonged != C64::new(0., 0.) {
            cabs(change) / cabs(goal_prolonged)
        } else {
            f64::INFINITY
        },
        prolonged_state: prolonged,
        weight,
        residual,
    })
}
