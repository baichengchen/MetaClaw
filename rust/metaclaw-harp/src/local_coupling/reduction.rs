//! Local energy-coordinate congruence reduction and held-out qualification
//! (`reduction.py`). `M_r=V^T M V`, `J_r=V^T J V`, `R_r=V^T R V`, `B_r=V^T B`
//! follow HARP's descriptor convention. Finite declared coverage only; this is
//! never a global broadband or field certificate.
use super::dense::{Dense, LocalError, LocalResult, Lu, cholesky_lower, matrix_rank};
use super::dense::{solve_upper, symmetric_eigenvalues, thin_svd};
use super::descriptor::{LocalDescriptor, PreparedLocalStep};
use super::response::DiscreteResponse;
use super::scattering::admittance_to_scattering;

#[derive(Clone, Debug)]
pub struct ReducedDescriptor {
    descriptor: LocalDescriptor,
    basis: Dense,
    full_state_count: usize,
}
impl ReducedDescriptor {
    pub fn descriptor(&self) -> &LocalDescriptor {
        &self.descriptor
    }
    pub fn basis(&self) -> &Dense {
        &self.basis
    }
    pub fn full_state_count(&self) -> usize {
        self.full_state_count
    }
    pub fn recover(&self, state: &[f64]) -> Vec<f64> {
        self.basis.matvec(state)
    }
}

pub fn congruence_reduce(
    descriptor: &LocalDescriptor,
    basis: &Dense,
) -> LocalResult<ReducedDescriptor> {
    let n = descriptor.state_count();
    let r = basis.cols();
    if basis.rows() != n || r == 0 || r > n || !basis.is_finite() {
        return Err(LocalError::Value(
            "finite full-column-rank local basis required",
        ));
    }
    if matrix_rank(basis)? != r {
        return Err(LocalError::Value(
            "local basis is rank deficient; no regularization allowed",
        ));
    }
    let vt = basis.transpose();
    let project = |m: &Dense| vt.matmul(m).matmul(basis);
    let reduced = LocalDescriptor::new(
        project(descriptor.m()),
        project(descriptor.j()),
        project(descriptor.r()),
        vt.matmul(descriptor.b()),
        descriptor.d_p().clone(),
        descriptor.region_id(),
        &format!("{}/congruence-r{r}", descriptor.revision()),
        descriptor.provenance(),
    )?;
    Ok(ReducedDescriptor {
        descriptor: reduced,
        basis: basis.clone(),
        full_state_count: n,
    })
}

/// Bounded energy-weighted POD of `(state, snapshot)` columns. Returned
/// columns carry the SVD's sign convention; the spanned subspace is unique.
pub fn snapshot_basis(
    descriptor: &LocalDescriptor,
    snapshots: &Dense,
    rank: usize,
) -> LocalResult<Dense> {
    if snapshots.rows() != descriptor.state_count()
        || snapshots.cols() == 0
        || snapshots.cols() > 8192
        || !snapshots.is_finite()
    {
        return Err(LocalError::Value("bounded finite state snapshots required"));
    }
    if rank == 0 || rank > snapshots.rows().min(snapshots.cols()) {
        return Err(LocalError::Value("invalid requested response rank"));
    }
    let lower = cholesky_lower(descriptor.m())?;
    let upper = lower.transpose();
    let (u, singular) = thin_svd(&upper.matmul(snapshots))?;
    if singular[rank - 1] <= singular[0].max(1e-30) * 1e-13 {
        return Err(LocalError::Value(
            "requested basis rank exceeds independently excited snapshot range",
        ));
    }
    solve_upper(&upper, &u.leading_columns(rank))
}

/// States after each step, as `(state, sample)` columns.
pub fn sample_local_states(
    prepared: &PreparedLocalStep,
    inputs: &Dense,
    initial_state: Option<&[f64]>,
) -> LocalResult<Dense> {
    let d = prepared.descriptor();
    if inputs.cols() != d.input_count() || inputs.rows() > 8192 {
        return Err(LocalError::Value(
            "bounded finite training input matrix required",
        ));
    }
    let mut x = initial_state.map_or_else(|| vec![0.; d.state_count()], <[f64]>::to_vec);
    let mut out = Dense::zeros(d.state_count(), inputs.rows());
    for t in 0..inputs.rows() {
        x = prepared.advance(&x, inputs.row(t))?.0;
        for (i, v) in x.iter().enumerate() {
            out.set(i, t, *v);
        }
    }
    Ok(out)
}

/// `u = source - L y`, `y = C x + D u`: the actual same-interval passive loop.
/// Returns `(outputs, states)` as row-major `(sample, value)` matrices.
pub fn loaded_trajectory(
    response: &DiscreteResponse,
    source: &Dense,
    load: &Dense,
    initial: &[f64],
) -> LocalResult<(Dense, Dense)> {
    let p = response.input_count();
    let factor = Lu::factor(&Dense::identity(p).add(&load.matmul(response.d())))?;
    let mut state = initial.to_vec();
    let mut outputs = Dense::zeros(source.rows(), response.c().rows());
    let mut states = Dense::zeros(source.rows(), state.len());
    for t in 0..source.rows() {
        let cx = response.c().matvec(&state);
        let feedback = load.matvec(&cx);
        let rhs: Vec<f64> = source
            .row(t)
            .iter()
            .zip(&feedback)
            .map(|(s, f)| s - f)
            .collect();
        let u = factor.solve_vector(&rhs);
        let du = response.d().matvec(&u);
        for (k, v) in cx.iter().zip(&du).map(|(a, b)| a + b).enumerate() {
            outputs.set(t, k, v);
        }
        let ax = response.a().matvec(&state);
        let bu = response.b_d().matvec(&u);
        state = ax.iter().zip(&bu).map(|(a, b)| a + b).collect();
        for (k, v) in state.iter().enumerate() {
            states.set(t, k, *v);
        }
    }
    Ok((outputs, states))
}

#[derive(Clone, Debug, PartialEq)]
pub struct HeldoutOutcome {
    pub case_id: String,
    pub load_index: usize,
    pub output_relative_error: f64,
    pub reconstructed_state_relative_error: f64,
}

#[derive(Clone, Debug, PartialEq)]
pub struct ReductionQualification {
    pub qualified: bool,
    pub max_complex_s_absolute_error: f64,
    pub heldout: Vec<HeldoutOutcome>,
    pub max_output_relative_error: f64,
    pub max_reconstructed_state_relative_error: f64,
    pub full_dimension: usize,
    pub reduced_dimension: usize,
    pub basis_bytes: usize,
}

pub const COMPLEX_S_LIMIT: f64 = 0.005;
pub const OUTPUT_RELATIVE_LIMIT: f64 = 0.005;
pub const STATE_RELATIVE_LIMIT: f64 = 0.05;

#[allow(clippy::too_many_arguments)]
pub fn qualify_reduction(
    full: &LocalDescriptor,
    reduced: &ReducedDescriptor,
    dt: f64,
    heldout_inputs: &[(String, Dense)],
    angular_frequencies: &[f64],
    training_case_ids: &[&str],
    loads: Option<&[Dense]>,
    initial_state: Option<&[f64]>,
    reference_ohms: f64,
) -> LocalResult<ReductionQualification> {
    if heldout_inputs.is_empty()
        || heldout_inputs
            .iter()
            .any(|(id, _)| training_case_ids.contains(&id.as_str()))
    {
        return Err(LocalError::Value(
            "nonempty held-out excitations must be disjoint from basis calibration",
        ));
    }
    let fr = DiscreteResponse::from_step(&PreparedLocalStep::new(full.clone(), dt)?)?;
    let rr = DiscreteResponse::from_step(&PreparedLocalStep::new(reduced.descriptor.clone(), dt)?)?;
    if angular_frequencies.is_empty() {
        return Err(LocalError::Value(
            "predeclared response frequency coverage required",
        ));
    }
    let yf = fr.frequency_response(angular_frequencies)?;
    let yr = rr.frequency_response(angular_frequencies)?;
    let mut s_error = f64::NEG_INFINITY;
    for (a, b) in yf.iter().zip(&yr) {
        let sa = admittance_to_scattering(a, &[reference_ohms])?;
        let sb = admittance_to_scattering(b, &[reference_ohms])?;
        let worst = sa
            .data
            .iter()
            .zip(&sb.data)
            .fold(0f64, |w, (x, y)| w.max((x - y).norm()));
        s_error = s_error.max(worst);
    }
    let n = full.state_count();
    let x0 = initial_state.map_or_else(|| vec![0.; n], <[f64]>::to_vec);
    let basis = &reduced.basis;
    let projected = basis.tmatvec(&full.m().matvec(&x0));
    let reduced_initial = Lu::factor(reduced.descriptor.m())?.solve_vector(&projected);
    let recovered = basis.matvec(&reduced_initial);
    let deviation = recovered
        .iter()
        .zip(&x0)
        .map(|(a, b)| (a - b) * (a - b))
        .sum::<f64>()
        .sqrt();
    if deviation > 1e-10 * super::dense::norm2(&x0).max(1e-12) {
        return Err(LocalError::Value(
            "initial state lies outside qualified reduced subspace",
        ));
    }
    let p = full.input_count();
    let default = [Dense::zeros(p, p)];
    let loads = loads.unwrap_or(&default);
    let mut outcomes = Vec::new();
    for (load_index, load) in loads.iter().enumerate() {
        let symmetric = load.shape() == (p, p)
            && load.is_finite()
            && (0..p).all(|i| {
                (0..p).all(|j| {
                    (load.get(i, j) - load.get(j, i)).abs() <= 1e-12 + 1e-12 * load.get(j, i).abs()
                })
            });
        if !symmetric || symmetric_eigenvalues(load)?[0] < 0. {
            return Err(LocalError::Value(
                "held-out load must be finite symmetric passive feedback",
            ));
        }
        for (case_id, inputs) in heldout_inputs {
            if inputs.cols() != p
                || inputs.rows() == 0
                || inputs.rows() > 8192
                || !inputs.is_finite()
            {
                return Err(LocalError::Value("invalid bounded held-out input"));
            }
            let (full_output, full_states) = loaded_trajectory(&fr, inputs, load, &x0)?;
            let (reduced_output, reduced_states) =
                loaded_trajectory(&rr, inputs, load, &reduced_initial)?;
            let output_error =
                full_output.sub(&reduced_output).frobenius() / full_output.frobenius().max(1e-12);
            let reconstructed = reduced_states.matmul(&basis.transpose());
            let field_error =
                full_states.sub(&reconstructed).frobenius() / full_states.frobenius().max(1e-12);
            outcomes.push(HeldoutOutcome {
                case_id: case_id.clone(),
                load_index,
                output_relative_error: output_error,
                reconstructed_state_relative_error: field_error,
            });
        }
    }
    let time_error = outcomes
        .iter()
        .map(|o| o.output_relative_error)
        .fold(f64::NEG_INFINITY, f64::max);
    let field_error = outcomes
        .iter()
        .map(|o| o.reconstructed_state_relative_error)
        .fold(f64::NEG_INFINITY, f64::max);
    Ok(ReductionQualification {
        qualified: s_error <= COMPLEX_S_LIMIT
            && time_error <= OUTPUT_RELATIVE_LIMIT
            && field_error <= STATE_RELATIVE_LIMIT,
        max_complex_s_absolute_error: s_error,
        heldout: outcomes,
        max_output_relative_error: time_error,
        max_reconstructed_state_relative_error: field_error,
        full_dimension: n,
        reduced_dimension: reduced.descriptor.state_count(),
        basis_bytes: 8 * basis.data().len(),
    })
}
