//! Bounded SF-02 nodal-gradient correction for the exact discrete Maxwell
//! system (`copper_frequency_auxiliary.py`).
//!
//! One auxiliary-space component, not the complete Hiptmair-Xu method or
//! hypre AMS. The complex indefinite equation, copper and CPML are unchanged.
//! Python's small coarse SuperLU factor is the banded LU here (dense for the
//! coarse system); it remains a diagnostic stand-in for future multigrid.

use super::{
    C64, Result,
    complex::{ZERO, norm},
    iterative::{DiscreteProblem, HarmonicArrays, relative},
    linear::{BandLu, Csr, GmresResult, gmres, probe},
    refuse,
};
use crate::Error;

/// Gradient contract metadata (Python `gradient_contract`).
#[derive(Clone, Debug, PartialEq)]
pub struct GradientContract {
    pub grid_nodes: usize,
    pub boundary_or_constraint_nodes_excluded: usize,
    pub candidate_nodal_columns: usize,
    pub cpml_noncommuting_columns_excluded: usize,
    pub retained_gradient_columns: usize,
    pub maximum_retained_relative_curl: f64,
    pub modal_lift_projection_relative_error: f64,
}

/// Column-normalized gradient in scaled coordinates and its unscaled form.
#[derive(Clone, Debug)]
pub struct NodalGradient {
    pub scaled: Csr,
    pub reduced: Csr,
    pub contract: GradientContract,
}

/// `nodal_gradient`: gradient in energy-normalized Yee coordinates with zero
/// boundary. Constrained/modal-port nodes are omitted and CPML-incompatible
/// columns are excluded from this preconditioner space only.
pub fn nodal_gradient(problem: &DiscreteProblem) -> Result<NodalGradient> {
    let geometry = problem.geometry.as_ref().ok_or(refuse(
        Error::Shape,
        "Nodal gradient requires the mesh geometry of DiscreteProblem::new",
    ))?;
    let layout = &geometry.layout;
    let shape: [usize; 3] = core::array::from_fn(|a| geometry.axes[a].len());
    let nodes = shape[0] * shape[1] * shape[2];
    let ravel = |p: [usize; 3]| (p[0] * shape[1] + p[1]) * shape[2] + p[2];
    let mut allowed: Vec<bool> = (0..nodes)
        .map(|n| {
            let p = [
                n / (shape[1] * shape[2]),
                (n / shape[2]) % shape[1],
                n % shape[2],
            ];
            (0..3).all(|a| p[a] > 0 && p[a] < shape[a] - 1)
        })
        .collect();
    let mut triplets = Vec::with_capacity(2 * problem.ne);
    for e in 0..problem.ne {
        let (c, q) = layout.decode(e, true);
        let mut lower = q;
        for (a, x) in lower.iter_mut().enumerate() {
            if a != c {
                *x += 1;
            }
        }
        let mut upper = lower;
        upper[c] += 1;
        let axis = &geometry.axes[c];
        let coefficient = 1. / (geometry.ie[e] * (axis[lower[c] + 1] - axis[lower[c]]));
        triplets.push((e, ravel(lower), C64::real(-coefficient)));
        triplets.push((e, ravel(upper), C64::real(coefficient)));
    }
    let gradient = Csr::from_triplets(problem.ne, nodes, triplets)?;
    let mut constrained: Vec<usize> = (0..problem.ne)
        .filter(|&i| problem.pec[i] != 0)
        .chain(problem.port_indices.iter().copied())
        .chain(problem.zero_indices.iter().copied())
        .collect();
    constrained.sort_unstable();
    constrained.dedup();
    for &row in &constrained {
        for (node, _) in gradient.row(row) {
            allowed[node] = false;
        }
    }
    let candidates: Vec<usize> = (0..nodes).filter(|&n| allowed[n]).collect();
    let gradient = gradient.select_cols(&candidates);
    let full_norm = gradient.column_norms();
    let curl = problem.curls.ch.matmul(&gradient);
    let curl_norm = curl.column_norms();
    let relative_curl: Vec<f64> = curl_norm
        .iter()
        .zip(&full_norm)
        .map(|(c, f)| c / (problem.clock.omega * f).max(f64::MIN_POSITIVE))
        .collect();
    let compatible: Vec<usize> = (0..candidates.len())
        .filter(|&j| relative_curl[j].is_finite() && relative_curl[j] <= 1e-10 && full_norm[j] > 0.)
        .collect();
    let gradient = gradient.select_cols(&compatible);
    if gradient.cols == 0 {
        return Err(refuse(
            Error::InvalidCoefficient,
            "No constraint/CPML-compatible nodal gradient columns",
        ));
    }
    let reduced = problem.lift.transpose().matmul(&gradient);
    let projected = problem.lift.matmul(&reduced);
    let projection_error = projected
        .add_scaled(C64::real(1.), &gradient, C64::real(-1.))
        .frobenius()
        / gradient.frobenius();
    if projection_error > 1e-12 {
        return Err(refuse(
            Error::InvalidCoefficient,
            "Auxiliary gradient does not satisfy the native modal constraints",
        ));
    }
    let inverse_scale: Vec<C64> = problem.scale.iter().map(|s| C64::real(1. / s)).collect();
    let scaled = reduced.scale_rows(&inverse_scale);
    let norms: Vec<C64> = scaled
        .column_norms()
        .into_iter()
        .map(|n| C64::real(1. / n))
        .collect();
    let scaled = scaled.scale_cols(&norms);
    let scale: Vec<C64> = problem.scale.iter().map(|&s| C64::real(s)).collect();
    let reduced = scaled.scale_rows(&scale);
    let maximum_retained_relative_curl = compatible
        .iter()
        .map(|&j| relative_curl[j])
        .fold(f64::NEG_INFINITY, f64::max);
    Ok(NodalGradient {
        contract: GradientContract {
            grid_nodes: nodes,
            boundary_or_constraint_nodes_excluded: allowed.iter().filter(|a| !**a).count(),
            candidate_nodal_columns: candidates.len(),
            cpml_noncommuting_columns_excluded: candidates.len() - compatible.len(),
            retained_gradient_columns: reduced.cols,
            maximum_retained_relative_curl,
            modal_lift_projection_relative_error: projection_error,
        },
        scaled,
        reduced,
    })
}

/// Auxiliary-gradient receipt (Python `metaclaw.harp-sf02-auxiliary-gradient/1`).
#[derive(Clone, Debug)]
pub struct AuxiliaryReceipt {
    pub dimension: usize,
    pub gmres_info: usize,
    pub inner_iterations: usize,
    pub outer_operator_applications: usize,
    pub smoother_operator_applications: usize,
    pub preconditioner_applications: usize,
    pub coarse_backsolves: usize,
    pub preconditioned_residual_history: Vec<f64>,
    pub original_relative_residual: f64,
    pub scaled_relative_residual: f64,
    pub algebraic_target_passed: bool,
    pub coarse_factorization_residual: f64,
    pub coarse_dimension: usize,
    pub gradient_contract: GradientContract,
}

/// The nodal two-level preconditioner (weighted Jacobi pre/post smoothing
/// around an exact coarse gradient correction) in scaled coordinates.
pub struct AuxiliaryPreconditioner<'a> {
    problem: &'a DiscreteProblem,
    scaled_gradient: Csr,
    scaled_transpose: Csr,
    factors: BandLu,
    diagonal: Vec<C64>,
    smoothing_weight: f64,
    pub coarse_dimension: usize,
    pub coarse_factorization_residual: f64,
    pub gradient_contract: GradientContract,
}

impl<'a> AuxiliaryPreconditioner<'a> {
    pub fn new(problem: &'a DiscreteProblem, smoothing_weight: f64) -> Result<Self> {
        let NodalGradient {
            scaled: scaled_gradient,
            reduced: gradient,
            contract,
        } = nodal_gradient(problem)?;
        let inverse_omega2 = 1. / (problem.clock.omega * problem.clock.omega);
        let mut ag = problem
            .projected_ce
            .matmul(&problem.projected_ch.matmul(&gradient))
            .map(|v| v.scale(inverse_omega2));
        ag = ag.add(&gradient.scale_rows(&problem.local));
        let transposed = gradient.transpose();
        let port_row: Vec<C64> = (0..gradient.cols)
            .map(|j| {
                let mut sum = ZERO;
                for (i, v) in transposed.row(j) {
                    sum += v.scale(problem.g[i]);
                }
                sum
            })
            .collect();
        let support: Vec<usize> = (0..problem.dimension)
            .filter(|&i| problem.g[i] != 0.)
            .collect();
        if !support.is_empty() {
            let outer = Csr::from_triplets(
                problem.dimension,
                gradient.cols,
                support.iter().flat_map(|&i| {
                    let column = problem.port_factor.scale(problem.g[i]);
                    port_row
                        .iter()
                        .enumerate()
                        .filter(|(_, v)| !v.is_zero())
                        .map(move |(j, v)| (i, j, column * *v))
                }),
            )?;
            ag = ag.add(&outer);
        }
        let coarse = gradient.conj_transpose().matmul(&ag);
        let factors = BandLu::factor(&coarse)?;
        let check = probe(coarse.rows);
        let back = coarse.matvec(&factors.solve(&check));
        let difference: Vec<C64> = back.iter().zip(&check).map(|(a, b)| *a - *b).collect();
        let coarse_residual = norm(&difference) / norm(&check);
        if coarse_residual > 1e-10 {
            return Err(refuse(
                Error::InvalidCoefficient,
                "Nodal correction factorization failed its residual check",
            ));
        }
        let diagonal = problem
            .diagonal
            .iter()
            .zip(&problem.scale)
            .map(|(d, s)| d.scale(s * s))
            .collect();
        Ok(Self {
            problem,
            scaled_transpose: scaled_gradient.conj_transpose(),
            scaled_gradient,
            factors,
            diagonal,
            smoothing_weight,
            coarse_dimension: coarse.rows,
            coarse_factorization_residual: coarse_residual,
            gradient_contract: contract,
        })
    }

    /// One preconditioner application; two scaled operator applications.
    pub fn apply(&self, residual: &[C64]) -> Vec<C64> {
        let w = self.smoothing_weight;
        let mut estimate: Vec<C64> = residual
            .iter()
            .zip(&self.diagonal)
            .map(|(r, d)| r.scale(w) / *d)
            .collect();
        let applied = self.problem.scaled_apply(&estimate);
        let remaining: Vec<C64> = residual
            .iter()
            .zip(&applied)
            .map(|(r, a)| *r - *a)
            .collect();
        let correction = self.scaled_gradient.matvec(
            &self
                .factors
                .solve(&self.scaled_transpose.matvec(&remaining)),
        );
        for (e, c) in estimate.iter_mut().zip(&correction) {
            *e += *c;
        }
        let applied = self.problem.scaled_apply(&estimate);
        for ((e, r), (a, d)) in estimate
            .iter_mut()
            .zip(residual)
            .zip(applied.iter().zip(&self.diagonal))
        {
            *e += (*r - *a).scale(w) / *d;
        }
        estimate
    }
}

/// Python `solve(problem, rtol, restart, max_cycles, smoothing_weight)`: one
/// fresh zero-guess GMRES solve with pre-smoothing, coarse gradient
/// correction and post-smoothing.
pub fn solve(
    problem: &DiscreteProblem,
    rtol: f64,
    restart: usize,
    max_cycles: usize,
    smoothing_weight: f64,
) -> Result<(AuxiliaryReceipt, HarmonicArrays)> {
    if ![rtol, smoothing_weight].iter().all(|x| x.is_finite())
        || !(0. < rtol && rtol < 1.)
        || !(0. < smoothing_weight && smoothing_weight <= 1.)
    {
        return Err(refuse(
            Error::InvalidCoefficient,
            "Invalid auxiliary iterative controls",
        ));
    }
    if !(1..=100).contains(&restart) || !(1..=100).contains(&max_cycles) {
        return Err(refuse(
            Error::InvalidCoefficient,
            "Invalid bounded Krylov controls",
        ));
    }
    let preconditioner = AuxiliaryPreconditioner::new(problem, smoothing_weight)?;
    let mut outer_count = 0;
    let mut preconditioner_count = 0;
    let b: Vec<C64> = problem
        .rhs
        .iter()
        .zip(&problem.scale)
        .map(|(v, s)| v.scale(*s))
        .collect();
    let GmresResult {
        solution,
        info,
        history,
    } = gmres(
        problem.dimension,
        |v| {
            outer_count += 1;
            problem.scaled_apply(v)
        },
        |residual| {
            preconditioner_count += 1;
            preconditioner.apply(residual)
        },
        &b,
        rtol,
        restart,
        max_cycles,
    );
    let reduced: Vec<C64> = solution
        .iter()
        .zip(&problem.scale)
        .map(|(v, s)| v.scale(*s))
        .collect();
    let residual: Vec<C64> = problem
        .apply(&reduced)
        .iter()
        .zip(&problem.rhs)
        .map(|(a, b)| *a - *b)
        .collect();
    let original = relative(&residual, &problem.rhs);
    let scaled_residual: Vec<C64> = residual
        .iter()
        .zip(&problem.scale)
        .map(|(v, s)| v.scale(*s))
        .collect();
    let scaled = relative(&scaled_residual, &b);
    Ok((
        AuxiliaryReceipt {
            dimension: problem.dimension,
            gmres_info: info,
            inner_iterations: history.len(),
            outer_operator_applications: outer_count,
            smoother_operator_applications: 2 * preconditioner_count,
            preconditioner_applications: preconditioner_count,
            coarse_backsolves: preconditioner_count,
            preconditioned_residual_history: history,
            original_relative_residual: original,
            scaled_relative_residual: scaled,
            algebraic_target_passed: info == 0 && original <= 1e-10 && scaled <= rtol,
            coarse_factorization_residual: preconditioner.coarse_factorization_residual,
            coarse_dimension: preconditioner.coarse_dimension,
            gradient_contract: preconditioner.gradient_contract.clone(),
        },
        problem.reconstruct(&reduced),
    ))
}
