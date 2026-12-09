//! Same-clock Tierens-form explicit/implicit coupling with bounded factors
//! (`interface.py`, `yee_native.NativeHybridExecution`).
//!
//! Local electric columns of the normalized curl are selected; one global
//! staggered state is kept and each selected E is replaced once by a local
//! Schur solve that includes same-step magnetic feedback. Preparation follows
//! the Python arithmetic: `S = C_I.astype(F) * F(dt)`, `A = S^T S` (sparse
//! `csc_matmat` order), `A *= 1/4`, `old = -A.astype(T) + (1 - dt*rate/2)`,
//! `A += 1 + F(dt)*rate/2`. The dense Cholesky uses an unblocked order
//! (LAPACK blocks differently; agreement is to roundoff); sparse factors come
//! from [`crate::local_coupling::sparse_factor`]. Closed PEC descriptor only for
//! larger-step planning; no CPML, stretched coordinates or async interfaces.
use super::csr::Csr;
use super::error::{GenericError, GenericResult};
use super::kernel::{self, Algebra, Explicit, Local, Pulse, Workspace};
use super::mesh::{Boundary, YeeMesh};
use super::native::{check_call, check_pulse, finish, loss_coefficients, native_preparation};
use super::observations::ObservationState;
use super::state::{YeeState, modified_energy};
use crate::local_coupling::dense::Dense;
use crate::local_coupling::descriptor::LocalDescriptor;
use crate::local_coupling::scalar::{Precisioned, Real, cholesky};
use crate::local_coupling::schur_cache::{BoundedSchurCache, DenseFactor, SchurCompatibility};
use crate::local_coupling::sparse_factor::{CsrArrays, SparseLocalFactor};
use serde_json::{Map, Value, json};
use std::sync::Arc;
use std::time::Instant;

pub const IMPLEMENTATION: &str = "tierens_modified_storage_compiled_local_e_schur/2";
pub const NATIVE_HYBRID_IMPLEMENTATION: &str = "harp_v1-owned-compiled-hybrid/2";
pub const PLAN_SCHEMA: &str = "harp.closed-pec-hybrid-step-plan/1";
pub const MAX_LOCAL_STATES: usize = 2048;
pub const MAX_FACTOR_BYTES: usize = 64 * 1024 * 1024;

fn bytes_of(precision: &str) -> GenericResult<usize> {
    match precision {
        "float32" => Ok(4),
        "float64" => Ok(8),
        _ => Err(GenericError::value(
            "Explicit FP32/FP64 field and factor precision required",
        )),
    }
}

/// Sorted unique copy, or `None` when empty, repeated or out of range.
fn proper(indices: &[usize], ne: usize) -> Option<Vec<usize>> {
    let mut sorted = indices.to_vec();
    sorted.sort_unstable();
    (!sorted.is_empty() && sorted.windows(2).all(|w| w[0] < w[1]) && sorted.iter().all(|&i| i < ne))
        .then_some(sorted)
}

fn mask(ne: usize, indices: &[usize]) -> Vec<bool> {
    let mut m = vec![false; ne];
    for &i in indices {
        m[i] = true;
    }
    m
}

/// Options of `plan_hybrid_step` / `HybridStepper.for_duration`.
#[derive(Clone, Debug)]
pub struct PlanOptions {
    pub target_cfl_ratio: f64,
    pub storage_safety: f64,
    pub max_local_states: usize,
    pub max_factor_bytes: usize,
    pub precision: &'static str,
    pub factor_precision: Option<&'static str>,
}
impl Default for PlanOptions {
    fn default() -> Self {
        Self {
            target_cfl_ratio: 1.5,
            storage_safety: 0.8,
            max_local_states: MAX_LOCAL_STATES,
            max_factor_bytes: MAX_FACTOR_BYTES,
            precision: "float64",
            factor_precision: None,
        }
    }
}

fn norm_in(curl: &Csr<f64>, precision: &str) -> f64 {
    if precision == "float32" {
        curl.cast::<f32>().norm_bound()
    } else {
        curl.norm_bound()
    }
}

/// `plan_hybrid_step`: single-rate native hybrid step from the explicit
/// complement bound (closed unstretched PEC only). A storage/stability
/// statement, never a temporal-accuracy or throughput qualification.
pub fn plan_hybrid_step(
    mesh: &YeeMesh,
    implicit_e_indices: &[usize],
    horizon_s: f64,
    options: &PlanOptions,
) -> GenericResult<Value> {
    if mesh.boundary != Boundary::Pec {
        return Err(GenericError::value(
            "Larger-step planning requires the closed, unstretched PEC descriptor",
        ));
    }
    let (target_ratio, safety) = (options.target_cfl_ratio, options.storage_safety);
    if ![horizon_s, target_ratio, safety]
        .iter()
        .all(|x| x.is_finite())
        || horizon_s <= 0.
        || target_ratio <= 0.
        || !(0. < safety && safety < 1.)
    {
        return Err(GenericError::value(
            "Positive finite duration/target and strict storage safety in (0,1) required",
        ));
    }
    let t_bytes = bytes_of(options.precision)?;
    let f_bytes = bytes_of(options.factor_precision.unwrap_or(options.precision))?;
    let ne = mesh.ne();
    let n = implicit_e_indices.len();
    let indices = proper(implicit_e_indices, ne)
        .filter(|_| n < ne)
        .ok_or_else(|| {
            GenericError::value("A proper nonempty local electric partition is required")
        })?;
    let dense_bytes = n * n * (3 * f_bytes + t_bytes);
    if n > MAX_LOCAL_STATES.min(options.max_local_states)
        || dense_bytes > options.max_factor_bytes.min(MAX_FACTOR_BYTES)
    {
        return Err(GenericError::memory(
            "Local Schur factor exceeds the declared region bound",
        ));
    }
    let finite_curl = if options.precision == "float32" {
        mesh.curl.data.iter().all(|&x| (x as f32).is_finite())
    } else {
        mesh.curl.data.iter().all(|x| x.is_finite())
    };
    if !finite_curl
        || mesh.loss_rate.iter().any(|x| !x.is_finite() || *x < 0.)
        || mesh
            .electric_mass
            .iter()
            .chain(&mesh.magnetic_mass)
            .any(|m| !m.is_finite() || *m <= 0.)
    {
        return Err(GenericError::value(
            "Finite curl, positive energy metrics and nonnegative loss required",
        ));
    }
    let full_bound = norm_in(&mesh.curl, options.precision);
    if !full_bound.is_finite() || full_bound <= 0. {
        return Err(GenericError::value(
            "Finite nonzero explicit Maxwell operator required",
        ));
    }
    let explicit = mesh.curl.without_columns(&mask(ne, &indices));
    let complement_bound = norm_in(&explicit, options.precision);
    if !complement_bound.is_finite() {
        return Err(GenericError::value(
            "Finite explicit-complement bound required",
        ));
    }
    let full_dt = 2. / full_bound;
    let admitted = if complement_bound != 0. {
        2. / complement_bound
    } else {
        f64::INFINITY
    };
    let target = (target_ratio * full_dt).min(safety * admitted);
    let steps = (horizon_s / target).ceil() as usize;
    let dt = horizon_s / steps as f64;
    let larger = dt > full_dt;
    Ok(json!({
        "schema": PLAN_SCHEMA, "dt_s": dt, "steps": steps,
        "simulated_duration_s": steps as f64 * dt, "full_explicit_dt_bound_s": full_dt,
        "explicit_complement_dt_bound_s": admitted, "explicit_complement_norm_bound": complement_bound,
        "dt_to_full_explicit_bound": dt / full_dt, "storage_bound_fraction": dt / admitted,
        "larger_step_admitted": larger, "local_electric_states": n,
        "full_electric_states": ne, "local_dense_preparation_bound_bytes": dense_bytes,
        "discretization": "single-rate modified-storage local implicit / explicit complement",
        "multirate": false, "accuracy_qualified": false, "performance_advantage_demonstrated": false,
        "refusal_reason": if larger { Value::Null } else { json!("The explicit complement retains stiffness or the requested duration/target cannot use a larger step") },
        "scope": "Closed PEC descriptor and existing compiled HybridStepper only; excludes the CPML antenna adapter"
    }))
}

/// Local algebra choice (`local_algebra`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LocalAlgebra {
    Auto,
    Dense,
    Sparse,
}

pub struct HybridOptions<'c> {
    pub max_local_states: usize,
    pub max_factor_bytes: usize,
    pub factor_cache: Option<&'c mut BoundedSchurCache>,
    pub region_id: String,
    pub factor_precision: Option<&'static str>,
    pub local_algebra: LocalAlgebra,
}
impl Default for HybridOptions<'_> {
    fn default() -> Self {
        Self {
            max_local_states: MAX_LOCAL_STATES,
            max_factor_bytes: MAX_FACTOR_BYTES,
            factor_cache: None,
            region_id: "local_0".into(),
            factor_precision: None,
            local_algebra: LocalAlgebra::Auto,
        }
    }
}

/// Sparse factor exported in kernel CSR form.
#[derive(Clone, Debug)]
pub struct SparseRows<T, F> {
    pub action: Csr<T>,
    pub lower: Csr<F>,
    pub upper: Csr<F>,
    pub diagonal: Vec<F>,
    pub row_order: Vec<usize>,
    pub column_order: Vec<usize>,
}
fn rows_of<V: Real>(a: &CsrArrays<V>, n: usize) -> Csr<V> {
    Csr {
        rows: n,
        cols: n,
        indptr: a.indptr.clone(),
        indices: a.indices.clone(),
        data: a.data.clone(),
    }
}
impl<T: Real, F: Real> SparseRows<T, F> {
    pub fn from_factor(f: &SparseLocalFactor<T, F>) -> Self {
        let n = f.rank();
        Self {
            action: rows_of(f.action(), n),
            lower: rows_of(f.lower(), n),
            upper: rows_of(f.upper(), n),
            diagonal: f.diagonal().to_vec(),
            row_order: f.row_order().to_vec(),
            column_order: f.column_order().to_vec(),
        }
    }
    pub fn algebra(&self) -> Algebra<'_, T, F> {
        Algebra::Sparse {
            action: &self.action,
            lower: &self.lower,
            upper: &self.upper,
            diagonal: &self.diagonal,
            row_order: &self.row_order,
            column_order: &self.column_order,
        }
    }
}

/// Local solve in its factor precision.
#[derive(Clone, Debug)]
pub enum LocalSolve<T> {
    DenseF32(Arc<DenseFactor>),
    DenseF64(Arc<DenseFactor>),
    SparseF32(Box<SparseRows<T, f32>>),
    SparseF64(Box<SparseRows<T, f64>>),
}

/// Kernel-ready local block owned by a hybrid or reduced stepper.
#[derive(Clone, Debug)]
pub struct LocalExecution<T> {
    pub indices: Vec<usize>,
    pub rank: usize,
    pub curl: Csr<T>,
    pub curl_t: Csr<T>,
    pub basis: Option<Vec<T>>,
    pub old_action: Vec<T>,
    pub solve: LocalSolve<T>,
    pub explicit: Csr<T>,
    pub explicit_t: Csr<T>,
    pub ca: Vec<T>,
    pub cb: Vec<T>,
    ws32: Workspace<T, f32>,
    ws64: Workspace<T, f64>,
}

impl<T: Real> LocalExecution<T> {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        indices: Vec<usize>,
        curl: Csr<T>,
        basis: Option<Vec<T>>,
        old_action: Vec<T>,
        solve: LocalSolve<T>,
        explicit: Csr<T>,
        ca: Vec<T>,
        cb: Vec<T>,
    ) -> Self {
        Self {
            rank: curl.cols,
            curl_t: curl.transpose(),
            explicit_t: explicit.transpose(),
            indices,
            curl,
            basis,
            old_action,
            solve,
            explicit,
            ca,
            cb,
            ws32: Workspace::default(),
            ws64: Workspace::default(),
        }
    }

    pub fn factor_precision(&self) -> &'static str {
        match self.solve {
            LocalSolve::DenseF32(_) | LocalSolve::SparseF32(_) => "float32",
            _ => "float64",
        }
    }

    pub fn workspace_bytes(&self) -> usize {
        self.ws32.bytes() + self.ws64.bytes()
    }

    /// One native hybrid chunk (`NativeHybridExecution._call`).
    #[allow(clippy::too_many_arguments)]
    pub fn advance_observed(
        &mut self,
        mesh: &YeeMesh,
        dt_s: f64,
        state: &mut YeeState<T>,
        patterns: &[T],
        pulse: Pulse<'_, T>,
        observer: Option<&mut ObservationState<T>>,
        local_pulse: Option<Pulse<'_, T>>,
    ) -> GenericResult<usize> {
        check_call(mesh, state, patterns, pulse)?;
        let steps = pulse.steps();
        let lanes = state.lanes;
        let mut bound = match observer {
            Some(o) => Some(o.bind(mesh.ne(), lanes, state.step, steps)?),
            None => None,
        };
        let local_pulse = local_pulse.unwrap_or(pulse);
        check_pulse(local_pulse, lanes)?;
        if local_pulse.steps() != steps {
            return Err(GenericError::value(
                "Implicit and explicit pulse chunks must have the same length",
            ));
        }
        let op = Explicit {
            h: &self.explicit,
            e: &self.explicit_t,
            ca: &self.ca,
            cb: &self.cb,
        };
        let start = state.step;
        macro_rules! run {
            ($ws:expr, $algebra:expr) => {{
                let local = Local {
                    indices: &self.indices,
                    rank: self.rank,
                    curl: &self.curl,
                    curl_t: &self.curl_t,
                    basis: self.basis.as_deref(),
                    algebra: $algebra,
                    pulse: local_pulse,
                };
                if matches!(local.algebra, Algebra::Sparse { .. })
                    && !kernel::sparse_admitted(&local, mesh.ne(), mesh.nh(), lanes)
                {
                    Err(kernel::Failure {
                        code: 4,
                        completed: 0,
                    })
                } else {
                    kernel::advance_hybrid(
                        op,
                        &local,
                        $ws,
                        &mut state.e,
                        &mut state.h,
                        lanes,
                        start,
                        dt_s,
                        patterns,
                        pulse,
                        bound.as_mut(),
                    )
                }
            }};
        }
        let outcome = match &self.solve {
            LocalSolve::DenseF32(f) => run!(
                &mut self.ws32,
                Algebra::Dense {
                    action: &self.old_action,
                    lower: f.view::<f32>().unwrap_or(&[]),
                }
            ),
            LocalSolve::DenseF64(f) => run!(
                &mut self.ws64,
                Algebra::Dense {
                    action: &self.old_action,
                    lower: f.view::<f64>().unwrap_or(&[]),
                }
            ),
            LocalSolve::SparseF32(s) => run!(&mut self.ws32, s.algebra()),
            LocalSolve::SparseF64(s) => run!(&mut self.ws64, s.algebra()),
        };
        finish(state, outcome, steps)?;
        Ok(state.step - start)
    }
}

/// `HybridStepper`: production compiled hybrid with a local Schur factor.
#[derive(Clone, Debug)]
pub struct HybridStepper<T> {
    pub mesh: Arc<YeeMesh>,
    pub dt_s: f64,
    pub indices: Vec<usize>,
    pub admitted_dt_s: f64,
    /// FP-`F` local Schur matrix (`factor_matrix`).
    pub factor_matrix: Precisioned,
    pub execution: LocalExecution<T>,
    pub factorization_count: usize,
    pub solve_count: usize,
    pub preparation: Map<String, Value>,
    diagnostic: Option<Arc<DenseFactor>>,
}

impl<T: Real> HybridStepper<T> {
    pub fn new(
        mesh: Arc<YeeMesh>,
        dt_s: f64,
        implicit_e_indices: &[usize],
        options: HybridOptions<'_>,
    ) -> GenericResult<Self> {
        let started = Instant::now();
        let factor_precision = options.factor_precision.unwrap_or(T::NAME);
        let f_bytes = bytes_of(factor_precision)?;
        let ne = mesh.ne();
        let indices = proper(implicit_e_indices, ne).ok_or_else(|| {
            GenericError::value(
                "a nonempty unique list of actual local electric indices is required",
            )
        })?;
        let n = indices.len();
        if n >= ne {
            return Err(GenericError::value(
                "production hybrid preparation cannot factor the complete domain",
            ));
        }
        let local_dense_bound = n * n * (3 * f_bytes + T::BYTES);
        if n > MAX_LOCAL_STATES.min(options.max_local_states)
            || local_dense_bound > options.max_factor_bytes.min(MAX_FACTOR_BYTES)
        {
            return Err(GenericError::memory(
                "local Schur factor exceeds its declared region bound",
            ));
        }
        let curl = mesh.curl.cast::<T>();
        let local_curl = curl.select_columns(&indices);
        let explicit = curl.without_columns(&mask(ne, &indices));
        let bound = explicit.norm_bound();
        let admitted_dt_s = if bound != 0. {
            2. / bound
        } else {
            f64::INFINITY
        };
        if !dt_s.is_finite() || dt_s <= 0. || dt_s >= admitted_dt_s {
            return Err(GenericError::value(
                "hybrid timestep violates the explicit-region coupled storage bound",
            ));
        }
        let (ca, cb) = loss_coefficients::<T>(&mesh.loss_rate, dt_s);
        let dt = T::from_f64(dt_s);
        let two = T::from_f64(2.);
        let use_sparse = options.local_algebra == LocalAlgebra::Sparse
            || (options.local_algebra == LocalAlgebra::Auto
                && n >= 128
                && options.factor_cache.is_none());
        if use_sparse && options.factor_cache.is_some() {
            return Err(GenericError::value(
                "Sparse local factors do not use the legacy dense-factor cache",
            ));
        }
        // Old-state action and Schur matrix in the factor precision F.
        macro_rules! schur {
            ($f:ty) => {{
                let fdt = <$f>::from_f64(dt_s);
                let scaled: Csr<$f> = local_curl.cast::<$f>().map(|v| v * fdt);
                let mut matrix = scaled.gram();
                let quarter = <$f>::from_f64(0.25);
                for v in matrix.iter_mut() {
                    *v = *v * quarter;
                }
                let mut old: Vec<T> = matrix.iter().map(|&v| -T::from_f64(v.to_f64())).collect();
                for (k, &i) in indices.iter().enumerate() {
                    let rate = T::from_f64(mesh.loss_rate[i]);
                    old[k * n + k] += T::ONE - dt * rate / two;
                    let frate = <$f>::from_f64(mesh.loss_rate[i]);
                    matrix[k * n + k] += <$f>::ONE + fdt * frate / <$f>::from_f64(2.);
                }
                (matrix, old)
            }};
        }
        let mut cache_receipt = None;
        let (
            factor_matrix,
            old_action,
            solve,
            factorization_count,
            factor_nnz,
            factor_bytes,
            sparse_action_bytes,
            evidence,
        ) = {
            macro_rules! finish_factor {
                ($f:ty, $dense:ident, $sparse:ident) => {{
                    let (matrix, old) = schur!($f);
                    if use_sparse {
                        let widened: Vec<f64> = matrix.iter().map(|v| v.to_f64()).collect();
                        let old64: Vec<f64> = old.iter().map(|v| v.to_f64()).collect();
                        let factor = SparseLocalFactor::<T, $f>::new(&widened, &old64, n)?;
                        let ev = factor.evidence().clone();
                        let rows = SparseRows::from_factor(&factor);
                        (
                            <$f as Real>::wrap(matrix),
                            old,
                            LocalSolve::$sparse(Box::new(rows)),
                            ev.factorizations,
                            ev.factor_nnz,
                            ev.factor_array_bytes,
                            ev.action_array_bytes,
                            Some(ev),
                        )
                    } else {
                        let (dense, count) = match options.factor_cache {
                            None => {
                                let lower = cholesky::<$f>(&matrix, n).ok_or_else(|| {
                                    GenericError::arithmetic(
                                        "local Schur matrix is not positive definite",
                                    )
                                })?;
                                (
                                    Arc::new(DenseFactor {
                                        n,
                                        lower: <$f as Real>::wrap(lower),
                                    }),
                                    1,
                                )
                            }
                            Some(cache) => {
                                let key = SchurCompatibility::new(
                                    &options.region_id,
                                    &indices,
                                    &mesh.axes_m,
                                    dt_s,
                                    factor_precision,
                                )?;
                                let (factor, receipt) = cache.prepare::<$f>(&key, &matrix, n)?;
                                let count = usize::from(receipt.action != "reuse");
                                cache_receipt = Some(receipt);
                                (factor, count)
                            }
                        };
                        let nnz = dense.nonzeros();
                        let nbytes = dense.nbytes();
                        (
                            <$f as Real>::wrap(matrix),
                            old,
                            LocalSolve::$dense(dense),
                            count,
                            nnz,
                            nbytes,
                            0,
                            None,
                        )
                    }
                }};
            }
            if factor_precision == "float32" {
                finish_factor!(f32, DenseF32, SparseF32)
            } else {
                finish_factor!(f64, DenseF64, SparseF64)
            }
        };
        let interface = local_curl.touched_rows().len();
        let mut preparation = Map::new();
        preparation.insert("implementation".into(), json!(NATIVE_HYBRID_IMPLEMENTATION));
        preparation.insert(
            "observation_implementation".into(),
            json!("compiled_absolute_mixed_clock_no_accumulator_broadcast"),
        );
        native_preparation::<T>(&mut preparation);
        let workspace_bytes = old_action.len() * T::BYTES + factor_matrix.nbytes();
        for (k, v) in [
            ("implementation", json!(IMPLEMENTATION)),
            ("factorization_count", json!(factorization_count)),
            ("local_factor_dimension", json!(n)),
            ("factor_blas_threads", json!(1)),
            ("factor_precision", json!(factor_precision)),
            ("mixed_factor_precision", json!(factor_precision != T::NAME)),
            ("factor_nnz", json!(factor_nnz)),
            ("factor_bytes", json!(factor_bytes)),
            ("sparse_action_bytes", json!(sparse_action_bytes)),
            ("local_workspace_bytes", json!(workspace_bytes)),
            (
                "local_dense_preparation_bound_bytes",
                json!(local_dense_bound),
            ),
            ("interface_magnetic_dimension", json!(interface)),
            ("admitted_dt_s", json!(admitted_dt_s)),
            ("prepare_seconds", json!(started.elapsed().as_secs_f64())),
            (
                "time_offsets_dt",
                json!({"explicit_e": 0.0, "implicit_e": -0.5, "h": -0.5}),
            ),
            (
                "actual_region_modes",
                json!([
                    {"region": "bulk", "representation": "explicit_bulk", "electric_count": ne - n},
                    {"region": options.region_id, "representation": "implicit_local", "electric_indices": indices}
                ]),
            ),
            ("nonconforming_refinement", json!(false)),
            ("factor_ownership", json!("local_electric_region_only")),
        ] {
            preparation.insert(k.into(), v);
        }
        if let Some(ev) = evidence {
            preparation.insert(
                "local_algebra".into(),
                json!({
                    "method": "complete_sparse_LU_minimum_degree_postorder",
                    "factorizations": ev.factorizations,
                    "production_factorizations": ev.production_factorizations,
                    "conditioning_factorizations": ev.conditioning_factorizations,
                    "field_precision": ev.field_precision, "factor_precision": ev.factor_precision,
                    "matrix_cast_max_relative_error": ev.matrix_cast_max_relative_error,
                    "action_cast_max_relative_error": ev.action_cast_max_relative_error,
                    "factor_relative_residual": ev.factor_relative_residual,
                    "condition_one_norm_estimate": ev.condition_one_norm_estimate,
                    "condition_two_norm_estimate": ev.condition_two_norm_estimate,
                    "action_nnz": ev.action_nnz, "factor_nnz": ev.factor_nnz,
                    "action_array_bytes": ev.action_array_bytes, "factor_array_bytes": ev.factor_array_bytes,
                    "retained_array_bytes": ev.retained_array_bytes, "dropping_tolerance": null
                }),
            );
            preparation.insert(
                "native_abi".into(),
                json!(if T::BYTES == 4 {
                    "harp_advance_sparse_f32"
                } else {
                    "harp_advance_sparse_f64"
                }),
            );
            preparation.insert("sparse_abi".into(), json!(kernel::SPARSE_IDENTITY));
        }
        if let Some(receipt) = cache_receipt {
            preparation.insert(
                "factor_cache".into(),
                json!({"action": receipt.action, "resident_bytes": receipt.resident_bytes,
                       "cache_revision": receipt.cache_revision, "reason": receipt.reason}),
            );
        }
        let execution = LocalExecution::new(
            indices.clone(),
            local_curl,
            None,
            old_action,
            solve,
            explicit,
            ca,
            cb,
        );
        Ok(Self {
            mesh,
            dt_s,
            indices,
            admitted_dt_s,
            factor_matrix,
            execution,
            factorization_count,
            solve_count: 0,
            preparation,
            diagnostic: None,
        })
    }

    /// `HybridStepper.for_duration`: the native stepper with an admitted exact
    /// horizon, optionally after implicit support selection. Returns
    /// `(stepper, steps)`.
    pub fn for_duration(
        mesh: Arc<YeeMesh>,
        horizon_s: f64,
        implicit_e_indices: &[usize],
        plan_options: &PlanOptions,
        optimize_support: Option<&[usize]>,
        options: HybridOptions<'_>,
    ) -> GenericResult<(Self, usize)> {
        let plan_options = PlanOptions {
            precision: T::NAME,
            factor_precision: options.factor_precision,
            max_local_states: options.max_local_states,
            max_factor_bytes: options.max_factor_bytes,
            ..plan_options.clone()
        };
        let mut plan = plan_hybrid_step(&mesh, implicit_e_indices, horizon_s, &plan_options)?;
        let mut indices = implicit_e_indices.to_vec();
        let mut support = None;
        if let Some(protected) = optimize_support {
            let dt = plan["dt_s"].as_f64().unwrap_or(f64::NAN);
            let (selected, receipt) = super::support::select_implicit_support(
                &mesh,
                &indices,
                dt,
                plan_options.storage_safety,
                protected,
            )?;
            indices = selected;
            plan = plan_hybrid_step(&mesh, &indices, horizon_s, &plan_options)?;
            let replanned = plan["dt_s"].as_f64().unwrap_or(f64::NAN);
            let target = receipt["target_dt_s"].as_f64().unwrap_or(f64::NAN);
            if (replanned - target).abs() > 1e-14 * target.abs() {
                return Err(GenericError::value(
                    "Support optimization unexpectedly changed the frozen timestep",
                ));
            }
            support = Some(receipt);
        }
        let dt = plan["dt_s"].as_f64().unwrap_or(f64::NAN);
        let steps = plan["steps"].as_u64().unwrap_or(0) as usize;
        let mut stepper = Self::new(mesh, dt, &indices, options)?;
        stepper.preparation.insert("time_step_plan".into(), plan);
        if let Some(s) = support {
            stepper
                .preparation
                .insert("implicit_support_selection".into(), s);
        }
        Ok((stepper, steps))
    }

    pub fn zero_state(&self, lanes: usize) -> GenericResult<YeeState<T>> {
        YeeState::zeros(&self.mesh, lanes)
    }

    /// Legacy diagnostic dense Cholesky (`HybridStepper.factor`). A sparse
    /// stepper materializes it once, charges the extra factorization and
    /// records it; production sparse propagation never uses it.
    pub fn diagnostic_factor(&mut self) -> GenericResult<Arc<DenseFactor>> {
        match &self.execution.solve {
            LocalSolve::DenseF32(f) | LocalSolve::DenseF64(f) => return Ok(Arc::clone(f)),
            _ => {}
        }
        if let Some(f) = &self.diagnostic {
            return Ok(Arc::clone(f));
        }
        let started = Instant::now();
        let n = self.indices.len();
        let factor = match &self.factor_matrix {
            Precisioned::F32(m) => DenseFactor {
                n,
                lower: Precisioned::F32(cholesky::<f32>(m, n).ok_or_else(|| {
                    GenericError::arithmetic("local Schur matrix is not positive definite")
                })?),
            },
            Precisioned::F64(m) => DenseFactor {
                n,
                lower: Precisioned::F64(cholesky::<f64>(m, n).ok_or_else(|| {
                    GenericError::arithmetic("local Schur matrix is not positive definite")
                })?),
            },
        };
        let factor = Arc::new(factor);
        self.factorization_count += 1;
        self.preparation
            .insert("diagnostic_cholesky_materializations".into(), json!(1));
        self.preparation.insert(
            "diagnostic_cholesky_seconds".into(),
            json!(started.elapsed().as_secs_f64()),
        );
        self.preparation
            .insert("diagnostic_cholesky_bytes".into(), json!(factor.nbytes()));
        self.preparation.insert(
            "factorization_count".into(),
            json!(self.factorization_count),
        );
        self.diagnostic = Some(Arc::clone(&factor));
        Ok(factor)
    }

    pub fn advance_observed(
        &mut self,
        state: &mut YeeState<T>,
        patterns: &[T],
        pulse: Pulse<'_, T>,
        observer: Option<&mut ObservationState<T>>,
        local_pulse: Option<Pulse<'_, T>>,
    ) -> GenericResult<()> {
        let start = state.step;
        let result = self.execution.advance_observed(
            &self.mesh,
            self.dt_s,
            state,
            patterns,
            pulse,
            observer,
            local_pulse,
        );
        self.solve_count += state.step - start;
        self.preparation.insert(
            "execution_workspace_bytes".into(),
            json!(self.execution.workspace_bytes()),
        );
        result.map(|_| ())
    }

    pub fn step(&mut self, state: &mut YeeState<T>, drive: Option<&[T]>) -> GenericResult<()> {
        let zeros;
        let drive = match drive {
            Some(d) => d,
            None => {
                zeros = vec![T::ZERO; state.e.len()];
                &zeros
            }
        };
        let one = [T::ONE];
        self.advance_observed(
            state,
            drive,
            Pulse {
                values: &one,
                stride: 1,
            },
            None,
            None,
        )
    }

    /// FP64 diagnostic energy with the explicit complement curl.
    pub fn energy(&self, state: &YeeState<T>) -> Vec<f64> {
        modified_energy(&self.execution.explicit, state, self.dt_s)
    }

    pub fn electric_time_offsets_s(&self) -> Vec<f64> {
        let mut offsets = vec![0.; self.mesh.ne()];
        for &i in &self.indices {
            offsets[i] = -0.5 * self.dt_s;
        }
        offsets
    }

    pub fn source_sample_times_s(&self, completed_step: usize) -> Vec<f64> {
        let mut times = vec![(completed_step as f64 + 0.5) * self.dt_s; self.mesh.ne()];
        for &i in &self.indices {
            times[i] = completed_step as f64 * self.dt_s;
        }
        times
    }

    pub fn old_action(&self) -> &[T] {
        &self.execution.old_action
    }
    pub fn local_curl(&self) -> &Csr<T> {
        &self.execution.curl
    }
    pub fn explicit_curl(&self) -> &Csr<T> {
        &self.execution.explicit
    }
}

/// `geometry_local_descriptor`: the actual local curl block as a passive
/// descriptor (selected E plus the H rows the curl touches; B-conjugate
/// sources). Not a certificate that a reduced embedding preserves the interface.
pub fn geometry_local_descriptor(
    mesh: &YeeMesh,
    implicit_e_indices: &[usize],
    source_patterns: Option<&Dense>,
) -> GenericResult<LocalDescriptor> {
    let ne = mesh.ne();
    if implicit_e_indices.is_empty() || proper(implicit_e_indices, ne).is_none() {
        return Err(GenericError::value(
            "unique nonempty local electric indices required",
        ));
    }
    let n_e = implicit_e_indices.len();
    let mut position = vec![usize::MAX; ne];
    for (k, &i) in implicit_e_indices.iter().enumerate() {
        position[i] = k;
    }
    let mut rows: Vec<usize> = Vec::new();
    for r in 0..mesh.nh() {
        let (cols, vals) = mesh.curl.row(r);
        if cols
            .iter()
            .zip(vals)
            .any(|(&c, &v)| position[c] != usize::MAX && v != 0.)
        {
            rows.push(r);
        }
    }
    let n = n_e + rows.len();
    if n > 2048 {
        return Err(GenericError::memory(
            "geometry-derived descriptor exceeds bounded local dimension",
        ));
    }
    let mut j = Dense::zeros(n, n);
    // `np.block([[0, c.T], [-c, 0]])`: the negated block keeps signed zeros.
    for a in 0..rows.len() {
        for k in 0..n_e {
            j.set(n_e + a, k, -0.);
        }
    }
    for (a, &r) in rows.iter().enumerate() {
        let (cols, vals) = mesh.curl.row(r);
        for (&c, &v) in cols.iter().zip(vals) {
            if position[c] != usize::MAX {
                let k = position[c];
                j.set(k, n_e + a, v);
                j.set(n_e + a, k, -v);
            }
        }
    }
    let mut r = Dense::zeros(n, n);
    for (k, &i) in implicit_e_indices.iter().enumerate() {
        r.set(k, k, mesh.loss_rate[i]);
    }
    let b = match source_patterns {
        Some(b) => b.clone(),
        None => Dense::eye(n, 1),
    };
    let p = b.cols();
    Ok(LocalDescriptor::new(
        Dense::identity(n),
        j,
        r,
        b,
        Dense::zeros(p, p),
        "yee_geometry_local",
        "harp-yee-local/1",
        crate::local_coupling::descriptor::DEFAULT_PROVENANCE,
    )?)
}

/// `weighted_interface_adjoint`: `-W_c^-1 T^T W_f` so that
/// `uc' Wc yc + uf' Wf yf = 0`. Algebraic contract only.
pub fn weighted_interface_adjoint(
    transfer: &Dense,
    coarse_metric: &[f64],
    fine_metric: &[f64],
) -> GenericResult<Dense> {
    let (rows, cols) = transfer.shape();
    if coarse_metric.len() != cols
        || fine_metric.len() != rows
        || !transfer.is_finite()
        || coarse_metric
            .iter()
            .chain(fine_metric)
            .any(|x| !x.is_finite() || *x <= 0.)
    {
        return Err(GenericError::value(
            "positive quadrature weights and compatible transfer required",
        ));
    }
    let mut out = Dense::zeros(cols, rows);
    for i in 0..cols {
        for jj in 0..rows {
            out.set(
                i,
                jj,
                -transfer.get(jj, i) * fine_metric[jj] / coarse_metric[i],
            );
        }
    }
    Ok(out)
}
