//! Bounded passive descriptors in HARP energy-state coordinates and their
//! reusable midpoint factors (`local_descriptor.py`, `local_step.py`).
//!
//! `M xdot = (J-R) x + B u`, `y = B^T x + D_p u`. B columns already contain
//! physical orientation and metric normalization; nothing here invents ports.
//! One factor serves many independent fresh states; a changed descriptor or
//! dt needs a new factor. This is local structure, not global hybrid stability.
use super::dense::{Dense, LocalError, LocalResult, Lu, symmetric_eigenvalues};
use std::cell::Cell;

pub const MAX_LOCAL_STATES: usize = 2048;
pub const STRUCTURE_TOLERANCE: f64 = 1e-12;
pub const CONDITION_LIMIT: f64 = 1e12;
pub const DEFAULT_PROVENANCE: &str = "MetaClaw-owned assembly; SciPy general numerical library";

/// Recorded structure screen (`LocalDescriptor.validation`).
#[derive(Clone, Debug, PartialEq)]
pub struct DescriptorValidation {
    pub m_structure_relative: f64,
    pub j_structure_relative: f64,
    pub r_structure_relative: f64,
    pub r_minimum_eigenvalue: f64,
    pub sym_d_p_minimum_eigenvalue: f64,
    pub m_minimum_eigenvalue: f64,
    pub m_condition: f64,
    pub condition_limit: f64,
    pub state_count: usize,
    pub interface_count: usize,
}

#[derive(Clone, Debug, PartialEq)]
pub struct LocalDescriptor {
    m: Dense,
    j: Dense,
    r: Dense,
    b: Dense,
    d_p: Dense,
    region_id: String,
    revision: String,
    provenance: String,
    validation: DescriptorValidation,
}

impl LocalDescriptor {
    /// Defaults of the Python dataclass: `local`, `harp-local-v1`.
    pub fn with_defaults(m: Dense, j: Dense, r: Dense, b: Dense, d_p: Dense) -> LocalResult<Self> {
        Self::new(
            m,
            j,
            r,
            b,
            d_p,
            "local",
            "harp-local-v1",
            DEFAULT_PROVENANCE,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn new(
        m: Dense,
        j: Dense,
        r: Dense,
        b: Dense,
        d_p: Dense,
        region_id: &str,
        revision: &str,
        provenance: &str,
    ) -> LocalResult<Self> {
        let n = m.rows();
        if n == 0 || n > MAX_LOCAL_STATES {
            return Err(LocalError::Value(
                "bounded local descriptor requires 1..2048 states",
            ));
        }
        if region_id.is_empty() || revision.is_empty() {
            return Err(LocalError::Value(
                "region and operator revision are required",
            ));
        }
        for value in [&m, &j, &r, &b, &d_p] {
            if !value.is_finite() {
                return Err(LocalError::Value("descriptor matrices must be finite real"));
            }
        }
        let p = b.cols();
        if [&m, &j, &r].iter().any(|x| x.shape() != (n, n)) {
            return Err(LocalError::Value(
                "M, J and R must be square with identical state ordering",
            ));
        }
        if b.rows() != n || p < 1 || d_p.shape() != (p, p) {
            return Err(LocalError::Value(
                "B and D_p must use the same nonempty interface ordering",
            ));
        }
        let mut relative = [0.; 3];
        for (k, (value, sign)) in [(&m, -1.), (&j, 1.), (&r, -1.)].into_iter().enumerate() {
            let residual = value
                .zip_map(&value.transpose(), |a, b| a + sign * b)
                .frobenius();
            let scale = value.frobenius().max(f64::MIN_POSITIVE);
            relative[k] = residual / scale;
            if residual > STRUCTURE_TOLERANCE * scale {
                return Err(LocalError::Value(
                    "descriptor violates required symmetric/skew structure",
                ));
            }
        }
        let eigen_m = symmetric_eigenvalues(&m)?;
        if eigen_m[0] <= 0. {
            return Err(LocalError::Value(
                "M is not positive definite; constraints/DAE need explicit elimination",
            ));
        }
        let m_condition = eigen_m[n - 1] / eigen_m[0];
        if m_condition > CONDITION_LIMIT {
            return Err(LocalError::Value(
                "M condition exceeds frozen local descriptor admission",
            ));
        }
        let sym_d = d_p.add(&d_p.transpose()).scale(0.5);
        let mut minima = [0.; 2];
        for (k, value) in [&r, &sym_d].into_iter().enumerate() {
            let eigen = symmetric_eigenvalues(value)?;
            let scale = eigen
                .iter()
                .fold(0f64, |a, v| a.max(v.abs()))
                .max(f64::MIN_POSITIVE);
            if eigen[0] < -STRUCTURE_TOLERANCE * scale {
                return Err(LocalError::Value(
                    "descriptor dissipation is not positive semidefinite",
                ));
            }
            minima[k] = eigen[0];
        }
        let validation = DescriptorValidation {
            m_structure_relative: relative[0],
            j_structure_relative: relative[1],
            r_structure_relative: relative[2],
            r_minimum_eigenvalue: minima[0],
            sym_d_p_minimum_eigenvalue: minima[1],
            m_minimum_eigenvalue: eigen_m[0],
            m_condition,
            condition_limit: CONDITION_LIMIT,
            state_count: n,
            interface_count: p,
        };
        Ok(Self {
            m,
            j,
            r,
            b,
            d_p,
            region_id: region_id.into(),
            revision: revision.into(),
            provenance: provenance.into(),
            validation,
        })
    }
    pub fn m(&self) -> &Dense {
        &self.m
    }
    pub fn j(&self) -> &Dense {
        &self.j
    }
    pub fn r(&self) -> &Dense {
        &self.r
    }
    pub fn b(&self) -> &Dense {
        &self.b
    }
    pub fn d_p(&self) -> &Dense {
        &self.d_p
    }
    pub fn region_id(&self) -> &str {
        &self.region_id
    }
    pub fn revision(&self) -> &str {
        &self.revision
    }
    pub fn provenance(&self) -> &str {
        &self.provenance
    }
    pub fn validation(&self) -> &DescriptorValidation {
        &self.validation
    }
    pub fn state_count(&self) -> usize {
        self.m.rows()
    }
    pub fn input_count(&self) -> usize {
        self.b.cols()
    }
    /// FP64 storage of M, J, R, B and D_p.
    pub fn storage_bytes(&self) -> usize {
        8 * (self.m.data().len()
            + self.j.data().len()
            + self.r.data().len()
            + self.b.data().len()
            + self.d_p.data().len())
    }
    /// `0.5 x^T M x`.
    pub fn energy(&self, state: &[f64]) -> LocalResult<f64> {
        if state.len() != self.state_count() || state.iter().any(|x| !x.is_finite()) {
            return Err(LocalError::Value("invalid local state"));
        }
        let mx = self.m.tmatvec(state);
        Ok(0.5 * mx.iter().zip(state).map(|(a, b)| a * b).sum::<f64>())
    }
    /// Python `dataclasses.replace(descriptor, region_id=...)`.
    pub fn with_region(mut self, region_id: &str) -> LocalResult<Self> {
        if region_id.is_empty() {
            return Err(LocalError::Value(
                "region and operator revision are required",
            ));
        }
        self.region_id = region_id.into();
        Ok(self)
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct StepResult {
    pub state: Vec<f64>,
    pub output: Vec<f64>,
    pub energy_change: f64,
    pub supplied_energy: f64,
    pub dissipated_energy: f64,
    pub energy_residual: f64,
}

/// Bounded factor metadata (`PreparedLocalStep.metadata`, timing excluded).
#[derive(Clone, Debug, PartialEq)]
pub struct StepMetadata {
    pub region_id: String,
    pub revision: String,
    pub state_count: usize,
    pub interface_count: usize,
    pub dt: f64,
    pub factorization_count: usize,
    pub solve_count: usize,
    pub condition_estimate_1_norm: f64,
    pub factor_nonzeros: usize,
    /// FP64 LU plus 32-bit pivots, as SciPy reports.
    pub factor_storage_bytes: usize,
    pub operator_storage_bytes: usize,
    pub workspace_bound_bytes: usize,
}

/// One local operator and dt; many independent fresh source/candidate states.
#[derive(Clone, Debug)]
pub struct PreparedLocalStep {
    descriptor: LocalDescriptor,
    dt: f64,
    n_matrix: Dense,
    lu: Lu,
    condition: f64,
    solve_count: Cell<usize>,
    workspace_bound_bytes: usize,
}

impl PreparedLocalStep {
    pub fn new(descriptor: LocalDescriptor, dt: f64) -> LocalResult<Self> {
        Self::bounded(descriptor, dt, MAX_LOCAL_STATES, 64 * 1024 * 1024)
    }
    pub fn bounded(
        descriptor: LocalDescriptor,
        dt: f64,
        max_states: usize,
        max_factor_bytes: usize,
    ) -> LocalResult<Self> {
        if !dt.is_finite() || dt <= 0. {
            return Err(LocalError::Value("dt must be finite and positive"));
        }
        let n = descriptor.state_count();
        if n > max_states.min(MAX_LOCAL_STATES) {
            return Err(LocalError::Value(
                "local factor dimension exceeds bounded admission",
            ));
        }
        let workspace = (4 * n * n + 2 * n * descriptor.input_count()) * 8 + n * 4;
        if workspace > max_factor_bytes {
            return Err(LocalError::Value(
                "local factor/workspace memory exceeds admission; repartition",
            ));
        }
        let k = descriptor.j.sub(&descriptor.r);
        let half = k.scale(0.5 * dt);
        let f = descriptor.m.sub(&half);
        let n_matrix = descriptor.m.add(&half);
        let lu = Lu::factor(&f)
            .map_err(|_| LocalError::Value("midpoint factor condition exceeds frozen admission"))?;
        let rcond = lu.reciprocal_condition(f.norm1());
        if rcond <= 0. || !rcond.is_finite() || 1. / rcond > CONDITION_LIMIT {
            return Err(LocalError::Value(
                "midpoint factor condition exceeds frozen admission",
            ));
        }
        Ok(Self {
            descriptor,
            dt,
            n_matrix,
            lu,
            condition: 1. / rcond,
            solve_count: Cell::new(0),
            workspace_bound_bytes: workspace,
        })
    }
    pub fn descriptor(&self) -> &LocalDescriptor {
        &self.descriptor
    }
    pub fn dt(&self) -> f64 {
        self.dt
    }
    /// `N = M + dt/2 (J-R)`.
    pub fn n_matrix(&self) -> &Dense {
        &self.n_matrix
    }
    pub fn condition(&self) -> f64 {
        self.condition
    }
    pub fn factorization_count(&self) -> usize {
        1
    }
    pub fn solve_count(&self) -> usize {
        self.solve_count.get()
    }
    pub fn solve(&self, rhs: &Dense) -> LocalResult<Dense> {
        if rhs.rows() != self.descriptor.state_count() {
            return Err(LocalError::Value(
                "right hand side does not use local state ordering",
            ));
        }
        if !rhs.is_finite() {
            return Err(LocalError::Value("nonfinite local right hand side"));
        }
        let result = self.lu.solve(rhs);
        self.solve_count.set(self.solve_count.get() + 1);
        if !result.is_finite() {
            return Err(LocalError::Arithmetic("nonfinite local solution"));
        }
        Ok(result)
    }
    pub fn solve_vector(&self, rhs: &[f64]) -> LocalResult<Vec<f64>> {
        Ok(self
            .solve(&Dense::new(rhs.len(), 1, rhs.to_vec())?)?
            .into_data())
    }
    /// Hot path: next state and midpoint output, no diagnostic quadratics.
    pub fn advance(&self, state: &[f64], u_mid: &[f64]) -> LocalResult<(Vec<f64>, Vec<f64>)> {
        let d = &self.descriptor;
        if state.len() != d.state_count() || u_mid.len() != d.input_count() {
            return Err(LocalError::Value(
                "state/input dimensions disagree with local ordering",
            ));
        }
        let nx = self.n_matrix.matvec(state);
        let bu = d.b.matvec(u_mid);
        let rhs: Vec<f64> = nx.iter().zip(&bu).map(|(a, b)| a + self.dt * b).collect();
        let next = self.solve_vector(&rhs)?;
        let mid: Vec<f64> = state
            .iter()
            .zip(&next)
            .map(|(a, b)| 0.5 * (a + b))
            .collect();
        let y = d.b.tmatvec(&mid);
        let du = d.d_p.matvec(u_mid);
        Ok((next, y.iter().zip(&du).map(|(a, b)| a + b).collect()))
    }
    pub fn step(&self, state: &[f64], u_mid: &[f64]) -> LocalResult<StepResult> {
        let d = &self.descriptor;
        let (next, output) = self.advance(state, u_mid)?;
        let mid: Vec<f64> = state
            .iter()
            .zip(&next)
            .map(|(a, b)| 0.5 * (a + b))
            .collect();
        let change = d.energy(&next)? - d.energy(state)?;
        let supplied = self.dt * dot(u_mid, &output);
        let sym_d = d.d_p.add(&d.d_p.transpose()).scale(0.5);
        let dissipated =
            self.dt * (dot(&d.r.tmatvec(&mid), &mid) + dot(&sym_d.tmatvec(u_mid), u_mid));
        Ok(StepResult {
            state: next,
            output,
            energy_change: change,
            supplied_energy: supplied,
            dissipated_energy: dissipated,
            energy_residual: change - supplied + dissipated,
        })
    }
    pub fn metadata(&self) -> StepMetadata {
        let n = self.descriptor.state_count();
        StepMetadata {
            region_id: self.descriptor.region_id.clone(),
            revision: self.descriptor.revision.clone(),
            state_count: n,
            interface_count: self.descriptor.input_count(),
            dt: self.dt,
            factorization_count: 1,
            solve_count: self.solve_count(),
            condition_estimate_1_norm: self.condition,
            factor_nonzeros: self.lu.packed().iter().filter(|x| **x != 0.).count(),
            factor_storage_bytes: 8 * n * n + 4 * n,
            operator_storage_bytes: self.descriptor.storage_bytes() + 8 * n * n,
            workspace_bound_bytes: self.workspace_bound_bytes,
        }
    }
}

pub(crate) fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}
