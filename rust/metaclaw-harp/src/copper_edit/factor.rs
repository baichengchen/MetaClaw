//! Explicit factor ownership for finite-copper response preparation.
//!
//! Python retains a SciPy SuperLU (COLAMD) factor or an optional oneMKL
//! PARDISO factor. Neither is ported. The Rust backends are pure Rust:
//!
//! * `rust_sparse_lu`: parallel symmetric-pattern multifrontal LU with dense
//!   front kernels and diagonal threshold admission. A required row exchange
//!   falls back to left-looking pivoted panel LU (CSparse `cs_lu`), also on
//!   the cancellable route (cancel read per column panel). `AUTO` selects AMD or
//!   graph nested dissection with an AMD finish. Exact minimum degree (`MD`),
//!   reverse Cuthill-McKee (`RCM`) and
//!   `NATURAL` column order. The symmetric orders keep the diagonal pivot when
//!   it is at least 0.001 of the column maximum (CSparse's `cs_lusol` rule for
//!   symmetric orders); `NATURAL` uses strict partial pivoting. Every caller
//!   verifies residuals of the original equation.
//!   Fill differs from SuperLU/COLAMD,
//!   so factor bytes and timings are not comparable with the Python ledger;
//!   solutions agree to the residual level.
//! * `rust_dense_lu`: dense partial-pivot LU for tiny operators and tests.
//!
//! HARP-053 C2, explicit option only ([`FactorOptions::static_pivoting`]):
//! the multifrontal attempt lifts a diagonal that fails the threshold instead
//! of refusing (no row exchange), corrects the `k` lifted pivots exactly by a
//! rank-`k` Woodbury identity and refines every solve against the original
//! operator, refusing any solve whose relative residual stays above
//! `accept_rtol`. With the option absent the code path is unchanged; with it
//! present and no pivot lifted, the factor and its solves are bitwise those of
//! the default route.
//!
//! Factor storage is measured from the exposed L/U and permutation arrays.
use super::dense::{DMat, DenseLu, Trans, lu_factor};
use super::sparse::{Csr, cdiv};
use super::{C64, EditError, ToggleRefusal};
use std::sync::atomic::{AtomicBool, Ordering as AtomicOrdering};

#[path = "dissection.rs"]
mod dissection;
#[path = "ordering.rs"]
mod ordering;
#[path = "panel.rs"]
mod panel;
#[path = "static_pivot.rs"]
mod static_pivot;
#[path = "supernodal.rs"]
mod supernodal;

pub use static_pivot::RefineReport;

pub const SPARSE_BACKEND: &str = "rust_sparse_lu";
pub const DENSE_BACKEND: &str = "rust_dense_lu";
pub const SCALED_BACKEND: &str = "rust_sparse_lu_cpml_symmetric";
pub const ORDERINGS: [&str; 6] = ["AUTO", "AMD", "ND", "MD", "RCM", "NATURAL"];
pub const DEFAULT_ORDERING: &str = "AUTO";
/// Threshold diagonal preference of the symmetric orders (CSparse `cs_lusol` uses 0.001 for them).
pub const SYMMETRIC_DIAGONAL_THRESHOLD: f64 = 0.001;

/// HARP-053 C2 static pivoting of the multifrontal route (explicit option).
///
/// A front diagonal `d` failing the symmetric diagonal threshold is replaced by
/// `d / |d| * max(lift * column maximum, floor_relative * max |A_ij|)` when it
/// is smaller than that (a failing diagonal at least that large is accepted
/// unchanged). More than `max_perturbations` replaced pivots, or a singular
/// correction, refuses the multifrontal attempt; the pivoted panel LU then runs
/// as on the default route and `fallback_reason` records why. Solves apply the
/// exact low-rank correction and iterative refinement towards `target_rtol`
/// (at most `max_refinement_steps` extra corrected solves) and refuse unless
/// `||b - op(A) x|| / ||b|| <= accept_rtol`. Operators below 256 rows and the
/// `MD`/`NATURAL` orderings never use the multifrontal route and are unchanged.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct StaticPivoting {
    pub lift: f64,
    pub floor_relative: f64,
    pub max_perturbations: usize,
    pub target_rtol: f64,
    pub accept_rtol: f64,
    pub max_refinement_steps: usize,
}

impl Default for StaticPivoting {
    /// Lift to the existing diagonal preference (0.001), floor sqrt(eps)
    /// max|A|, at most 128 lifted pivots, and refine only until the frozen
    /// bank tolerance 1e-10 (`SCENE_BANK_RESIDUAL_TOLERANCE`) holds: target
    /// and acceptance are equal, so no extra factor solve is spent on a column
    /// that already passes. The residual is computed exactly as the bank's
    /// independent column check computes it.
    fn default() -> Self {
        Self {
            lift: SYMMETRIC_DIAGONAL_THRESHOLD,
            floor_relative: f64::EPSILON.sqrt(),
            max_perturbations: 128,
            target_rtol: 1e-10,
            accept_rtol: 1e-10,
            max_refinement_steps: 6,
        }
    }
}

impl StaticPivoting {
    fn validate(&self) -> Result<(), EditError> {
        let unit = |v: f64| v.is_finite() && v > 0. && v <= 1.;
        if !unit(self.lift)
            || !(self.floor_relative.is_finite() && self.floor_relative >= 0.)
            || self.max_perturbations == 0
            || !(self.accept_rtol.is_finite() && self.accept_rtol > 0.)
            || !(self.target_rtol.is_finite()
                && self.target_rtol > 0.
                && self.target_rtol <= self.accept_rtol)
        {
            return Err(EditError::value(
                "static pivoting needs 0 < lift <= 1, floor_relative >= 0, max_perturbations >= 1 and 0 < target_rtol <= accept_rtol",
            ));
        }
        Ok(())
    }

    pub fn to_json(&self) -> serde_json::Value {
        serde_json::json!({
            "lift": self.lift, "floor_relative": self.floor_relative,
            "max_perturbations": self.max_perturbations, "target_rtol": self.target_rtol,
            "accept_rtol": self.accept_rtol, "max_refinement_steps": self.max_refinement_steps,
        })
    }
}

/// Explicit numeric options of [`SparseLu::factorize_with_options`]; the
/// default is the existing route.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct FactorOptions {
    pub static_pivoting: Option<StaticPivoting>,
}

/// Storage record of one factorization (`factor_storage_record`).
#[derive(Clone, Debug, PartialEq)]
pub struct FactorStorage {
    pub factor_bytes_measured: Option<usize>,
    pub factor_nnz_measured: Option<usize>,
    pub factor_fill_measured: Option<f64>,
    pub factor_bytes_estimated: Option<usize>,
    pub factor_storage_method: String,
}

impl FactorStorage {
    pub fn to_json(&self) -> serde_json::Value {
        serde_json::json!({
            "factor_bytes_measured": self.factor_bytes_measured,
            "factor_nnz_measured": self.factor_nnz_measured,
            "factor_fill_measured": self.factor_fill_measured,
            "factor_bytes_estimated": self.factor_bytes_estimated,
            "factor_storage_method": self.factor_storage_method,
        })
    }
}

/// A retained factor of one complex operator: solves of op(A) for N/T/H.
pub trait Factor {
    fn n(&self) -> usize;
    fn solve(&self, rhs: &[C64], trans: Trans) -> Result<Vec<C64>, EditError>;
    fn storage(&self, operator_nnz: usize) -> FactorStorage;
    /// Release resources explicitly; later solves are refused.
    fn close(&mut self);
    fn closed(&self) -> bool;
    /// Solve a row-major block of `k` columns.
    fn solve_block(&self, rhs: &[C64], k: usize, trans: Trans) -> Result<Vec<C64>, EditError> {
        let n = self.n();
        let mut out = vec![C64::new(0., 0.); n * k];
        let mut column = vec![C64::new(0., 0.); n];
        for j in 0..k {
            for i in 0..n {
                column[i] = rhs[i * k + j];
            }
            let x = self.solve(&column, trans)?;
            for i in 0..n {
                out[i * k + j] = x[i];
            }
        }
        Ok(out)
    }
}

/// Column-compressed matrix used inside the LU.
#[derive(Clone, Debug)]
struct Csc {
    n: usize,
    colptr: Vec<usize>,
    rowind: Vec<usize>,
    values: Vec<C64>,
}

impl Csc {
    fn from_csr(a: &Csr<C64>) -> Self {
        let t = a.transpose();
        Self {
            n: a.nrows,
            colptr: t.indptr,
            rowind: t.indices,
            values: t.data,
        }
    }
}

fn symmetric_adjacency(a: &Csr<C64>) -> Vec<Vec<usize>> {
    let n = a.nrows;
    let mut adjacency: Vec<Vec<usize>> = vec![Vec::new(); n];
    for i in 0..n {
        for &j in a.row(i).0 {
            if i != j {
                adjacency[i].push(j);
                adjacency[j].push(i);
            }
        }
    }
    for list in &mut adjacency {
        list.sort_unstable();
        list.dedup();
    }
    adjacency
}

/// Approximate minimum degree of the symmetrized pattern, with supervariables.
pub fn amd_order(a: &Csr<C64>) -> Vec<usize> {
    ordering::approximate_minimum_degree(&symmetric_adjacency(a))
}

/// Nested dissection of the symmetrized graph, with AMD terminal orders.
pub fn nested_dissection_order(a: &Csr<C64>) -> Vec<usize> {
    dissection::nested_dissection(&symmetric_adjacency(a))
}

/// Minimum-degree order of A + A^T on the quotient graph (element absorption, exact external degrees).
pub fn minimum_degree_order(a: &Csr<C64>) -> Vec<usize> {
    use std::cmp::Reverse;
    let n = a.nrows;
    let mut vars = symmetric_adjacency(a);
    let mut elems: Vec<Vec<usize>> = vec![Vec::new(); n];
    let mut members: Vec<Vec<usize>> = vec![Vec::new(); n];
    let mut eliminated = vec![false; n];
    let mut absorbed = vec![false; n];
    let mut degree: Vec<usize> = vars.iter().map(Vec::len).collect();
    let mut heap: std::collections::BinaryHeap<Reverse<(usize, usize)>> =
        (0..n).map(|i| Reverse((degree[i], i))).collect();
    let mut mark = vec![0usize; n];
    let mut stamp = 0usize;
    let mut order = Vec::with_capacity(n);
    while let Some(Reverse((d, p))) = heap.pop() {
        if eliminated[p] || d != degree[p] {
            continue;
        }
        stamp += 1;
        mark[p] = stamp;
        let mut le = Vec::new();
        for &v in &vars[p] {
            if !eliminated[v] && mark[v] != stamp {
                mark[v] = stamp;
                le.push(v);
            }
        }
        for e in std::mem::take(&mut elems[p]) {
            if absorbed[e] {
                continue;
            }
            for &v in &members[e] {
                if !eliminated[v] && mark[v] != stamp {
                    mark[v] = stamp;
                    le.push(v);
                }
            }
            absorbed[e] = true;
            members[e] = Vec::new();
        }
        eliminated[p] = true;
        order.push(p);
        vars[p] = Vec::new();
        for &i in &le {
            vars[i].retain(|&v| !eliminated[v] && mark[v] != stamp);
            elems[i].retain(|&e| !absorbed[e]);
            elems[i].push(p);
        }
        members[p] = le.clone();
        for &i in &le {
            stamp += 1;
            mark[i] = stamp;
            let mut count = 0;
            for &v in &vars[i] {
                if mark[v] != stamp {
                    mark[v] = stamp;
                    count += 1;
                }
            }
            for k in 0..elems[i].len() {
                let e = elems[i][k];
                members[e].retain(|&v| !eliminated[v]);
                for &v in &members[e] {
                    if mark[v] != stamp {
                        mark[v] = stamp;
                        count += 1;
                    }
                }
            }
            degree[i] = count;
            heap.push(Reverse((count, i)));
        }
    }
    order
}

/// Reverse Cuthill-McKee order of the symmetrized pattern A + A^T.
pub fn rcm_order(a: &Csr<C64>) -> Vec<usize> {
    let n = a.nrows;
    let adjacency = symmetric_adjacency(a);
    let degree: Vec<usize> = adjacency.iter().map(Vec::len).collect();
    let mut visited = vec![false; n];
    let mut order = Vec::with_capacity(n);
    loop {
        // Next component: an unvisited node of minimum degree, refined by one BFS pseudo-peripheral sweep.
        let Some(start) = (0..n)
            .filter(|&i| !visited[i])
            .min_by_key(|&i| (degree[i], i))
        else {
            break;
        };
        let mut root = start;
        for _ in 0..2 {
            let mut level = vec![usize::MAX; n];
            let mut queue = std::collections::VecDeque::from([root]);
            level[root] = 0;
            let mut last = root;
            while let Some(v) = queue.pop_front() {
                last = v;
                for &w in &adjacency[v] {
                    if !visited[w] && level[w] == usize::MAX {
                        level[w] = level[v] + 1;
                        queue.push_back(w);
                    }
                }
            }
            let depth = level[last];
            root = (0..n)
                .filter(|&i| level[i] == depth)
                .min_by_key(|&i| (degree[i], i))
                .unwrap_or(last);
        }
        let first = order.len();
        visited[root] = true;
        order.push(root);
        let mut head = first;
        while head < order.len() {
            let v = order[head];
            head += 1;
            let mut next: Vec<usize> = adjacency[v]
                .iter()
                .copied()
                .filter(|&w| !visited[w])
                .collect();
            next.sort_by_key(|&w| (degree[w], w));
            for w in next {
                visited[w] = true;
                order.push(w);
            }
        }
    }
    order.reverse();
    order
}

/// Pure-Rust sparse LU: P A Q = L U (CSparse `cs_lu`).
#[derive(Clone, Debug)]
pub struct SparseLu {
    n: usize,
    lp: Vec<usize>,
    li: Vec<usize>,
    lx: Vec<C64>,
    up: Vec<usize>,
    ui: Vec<usize>,
    ux: Vec<C64>,
    pinv: Vec<usize>,
    q: Vec<usize>,
    pub ordering: String,
    /// Wall time spent computing the column permutation, including its pattern.
    pub ordering_s: f64,
    /// Wall time spent constructing the numeric L/U factors after ordering.
    pub numeric_s: f64,
    /// Elimination-tree and supernode analysis, excluding the permutation.
    pub symbolic_s: f64,
    /// Maximum numeric worker budget (including independent subtree workers).
    pub threads: usize,
    /// Allocation high-water estimate; this is not sampled resident memory.
    pub peak_bytes_estimated: Option<usize>,
    pub numeric_backend: String,
    /// Refusal message of the multifrontal attempt when the pivoted panel LU
    /// was taken instead (`numeric_backend == "pivoted_panel_lu"` after it).
    pub fallback_reason: Option<String>,
    /// Wall time of that refused multifrontal attempt (included in `numeric_s`).
    pub fallback_after_s: f64,
    /// Static pivoting requested for this factor (HARP-053 C2), if any.
    pub static_pivoting: Option<StaticPivoting>,
    /// Lifted multifrontal pivots (0 without static pivoting or when none failed).
    pub static_perturbations: usize,
    /// Wall time of the correction set-up (`k` solves and the k x k LU), in `numeric_s`.
    pub static_setup_s: f64,
    superlu: Option<supernodal::SuperLu>,
    correction: Option<static_pivot::Correction>,
    closed: bool,
}

/// Progress of [`SparseLu::factorize_observed`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FactorEvent {
    /// The multifrontal attempt refused (for example a front needing a row
    /// exchange) and the pivoted panel LU starts.
    PivotedFallback,
    /// Pivoted panel LU: `done` of `total` columns factorized.
    PanelColumns { done: usize, total: usize },
}

impl SparseLu {
    pub fn factorize(a: &Csr<C64>, ordering: &str) -> Result<Self, EditError> {
        let available = std::thread::available_parallelism().map_or(1, |n| n.get());
        let threads = match std::env::var("HARP_SPARSE_LU_THREADS") {
            Ok(value) => value
                .parse::<usize>()
                .ok()
                .filter(|&n| n > 0)
                .ok_or_else(|| {
                    EditError::value("HARP_SPARSE_LU_THREADS must be a positive integer")
                })?,
            Err(_) => available.min(16),
        };
        Self::factorize_with_threads(a, ordering, threads)
    }

    /// Explicit worker budget for reproducible numeric factorization.
    pub fn factorize_with_threads(
        a: &Csr<C64>,
        ordering: &str,
        threads: usize,
    ) -> Result<Self, EditError> {
        Self::factorize_inner(a, ordering, threads, None, None, &FactorOptions::default())
    }

    /// Explicit worker budget, optional cancel flag and numeric options
    /// ([`FactorOptions`]). Default options are bitwise
    /// [`Self::factorize_with_threads`] / [`Self::factorize_cancellable`].
    pub fn factorize_with_options(
        a: &Csr<C64>,
        ordering: &str,
        threads: usize,
        cancel: Option<&AtomicBool>,
        options: &FactorOptions,
    ) -> Result<Self, EditError> {
        Self::factorize_inner(a, ordering, threads, cancel, None, options)
    }

    /// [`Self::factorize_with_threads`] for a service that may be cancelled.
    ///
    /// `cancel` is read before the numeric phase, before every multifrontal
    /// front (subtree workers and ancestor fronts), before the pivoted panel
    /// fallback, before every one of its column panels (32 or 128 columns)
    /// and after its last; once set, the factorization returns kind
    /// `Arithmetic` with the `Cancelled` refusal. As on the non-cancellable
    /// route, a multifrontal refusal (a front needing a row exchange) takes
    /// the pivoted panel LU. The flag is only read, so a factorization that
    /// completes takes the code path of [`Self::factorize_with_threads`] and
    /// is bitwise that factorization (same ordering, same fronts or panels).
    /// The scalar path (operators below 256 rows, or `MD`) is not interrupted.
    pub fn factorize_cancellable(
        a: &Csr<C64>,
        ordering: &str,
        threads: usize,
        cancel: &AtomicBool,
    ) -> Result<Self, EditError> {
        Self::factorize_inner(
            a,
            ordering,
            threads,
            Some(cancel),
            None,
            &FactorOptions::default(),
        )
    }

    /// [`Self::factorize_cancellable`] with progress events: the start of the
    /// pivoted fallback and its column progress (after every panel).
    pub fn factorize_observed(
        a: &Csr<C64>,
        ordering: &str,
        threads: usize,
        cancel: &AtomicBool,
        observer: &mut dyn FnMut(FactorEvent),
    ) -> Result<Self, EditError> {
        Self::factorize_inner(
            a,
            ordering,
            threads,
            Some(cancel),
            Some(observer),
            &FactorOptions::default(),
        )
    }

    fn factorize_inner(
        a: &Csr<C64>,
        ordering: &str,
        threads: usize,
        cancel: Option<&AtomicBool>,
        mut observer: Option<&mut dyn FnMut(FactorEvent)>,
        options: &FactorOptions,
    ) -> Result<Self, EditError> {
        if threads == 0 {
            return Err(EditError::value("sparse LU needs at least one thread"));
        }
        if let Some(settings) = &options.static_pivoting {
            settings.validate()?;
        }
        let threads = threads.min(32);
        if a.nrows != a.ncols || a.nrows == 0 {
            return Err(EditError::value(
                "sparse LU needs a square nonempty operator",
            ));
        }
        if !a.all_finite() {
            return Err(EditError::value(
                "sparse LU operator has non-finite entries",
            ));
        }
        let began = std::time::Instant::now();
        let ordering = match ordering {
            "AUTO" if a.nrows >= 4_096 => "ND",
            "AUTO" => "AMD",
            other => other,
        };
        let (q, threshold) = match ordering {
            "NATURAL" => ((0..a.nrows).collect(), 1.),
            "RCM" => (rcm_order(a), SYMMETRIC_DIAGONAL_THRESHOLD),
            "MD" => (minimum_degree_order(a), SYMMETRIC_DIAGONAL_THRESHOLD),
            "AMD" => (amd_order(a), SYMMETRIC_DIAGONAL_THRESHOLD),
            "ND" => (nested_dissection_order(a), SYMMETRIC_DIAGONAL_THRESHOLD),
            other => {
                return Err(EditError::value(format!(
                    "unknown Rust sparse LU ordering {other:?}; use AUTO, AMD, ND, MD, RCM or NATURAL"
                )));
            }
        };
        let ordering_s = began.elapsed().as_secs_f64();
        if cancel.is_some_and(|c| c.load(AtomicOrdering::SeqCst)) {
            return Err(supernodal::cancelled());
        }
        let began = std::time::Instant::now();
        let mut fallback_reason = None;
        let mut fallback_after_s = 0.;
        if a.nrows >= 256 && ordering != "MD" && ordering != "NATURAL" {
            let lift = options.static_pivoting.map(|s| supernodal::StaticLift {
                relative: s.lift,
                floor: s.floor_relative * a.data.iter().map(|z| z.norm()).fold(0., f64::max),
                max_lifted: s.max_perturbations,
            });
            let attempt = match lift {
                None => supernodal::factorize(a, &q, threshold, threads, cancel).map(|f| (f, None)),
                Some(lift) => {
                    supernodal::factorize_lifted(a, &q, threshold, threads, cancel, Some(lift))
                        .and_then(|f| Self::static_correction(a, &q, f, options, threads))
                }
            };
            match attempt {
                Ok(f) if options.static_pivoting.is_some() => {
                    let (f, correction) = f;
                    let perturbations = correction.as_ref().map_or(0, |c| c.variables.len());
                    let setup_s = correction.as_ref().map_or(0., |c| c.setup_s);
                    return Ok(Self {
                        n: a.nrows,
                        lp: Vec::new(),
                        li: Vec::new(),
                        lx: Vec::new(),
                        up: Vec::new(),
                        ui: Vec::new(),
                        ux: Vec::new(),
                        pinv: Vec::new(),
                        q,
                        ordering: ordering.into(),
                        ordering_s,
                        symbolic_s: f.symbolic_s,
                        numeric_s: f.numeric_s + setup_s,
                        threads: f.threads,
                        peak_bytes_estimated: Some(f.peak_bytes_estimated),
                        numeric_backend: if perturbations == 0 {
                            "parallel_multifrontal_lu".into()
                        } else {
                            "parallel_multifrontal_lu_static_pivot".into()
                        },
                        fallback_reason: None,
                        fallback_after_s: 0.,
                        static_pivoting: options.static_pivoting,
                        static_perturbations: perturbations,
                        static_setup_s: setup_s,
                        superlu: Some(f),
                        correction,
                        closed: false,
                    });
                }
                Ok((f, _)) => {
                    return Ok(Self {
                        n: a.nrows,
                        lp: Vec::new(),
                        li: Vec::new(),
                        lx: Vec::new(),
                        up: Vec::new(),
                        ui: Vec::new(),
                        ux: Vec::new(),
                        pinv: Vec::new(),
                        q,
                        ordering: ordering.into(),
                        ordering_s,
                        symbolic_s: f.symbolic_s,
                        numeric_s: f.numeric_s,
                        threads: f.threads,
                        peak_bytes_estimated: Some(f.peak_bytes_estimated),
                        numeric_backend: "parallel_multifrontal_lu".into(),
                        fallback_reason: None,
                        fallback_after_s: 0.,
                        static_pivoting: None,
                        static_perturbations: 0,
                        static_setup_s: 0.,
                        superlu: Some(f),
                        correction: None,
                        closed: false,
                    });
                }
                Err(error) => {
                    if cancel.is_some() && error.refusal == Some(ToggleRefusal::Cancelled) {
                        return Err(error);
                    }
                    fallback_after_s = began.elapsed().as_secs_f64();
                    if std::env::var_os("HARP_SPARSE_LU_TRACE").is_some() {
                        eprintln!(
                            "[multifrontal] pivoted fallback after {fallback_after_s:.6}s: {}",
                            error.message
                        );
                    }
                    fallback_reason = Some(error.message);
                    if let Some(observer) = observer.as_mut() {
                        observer(FactorEvent::PivotedFallback);
                    }
                    if cancel.is_some_and(|c| c.load(AtomicOrdering::SeqCst)) {
                        return Err(supernodal::cancelled());
                    }
                }
            }
        }
        let csc = Csc::from_csr(a);
        let n = csc.n;
        if std::env::var_os("HARP_SPARSE_LU_TRACE").is_some() {
            eprintln!("[sparse LU] n={n} ordering={ordering} ordering_s={ordering_s:.6}");
        }
        // MD retains the reference scalar path, making legacy ordering and
        // numeric performance reproducible as well as remaining selectable.
        if n >= 256 && ordering != "MD" {
            let mut columns = |done: usize, total: usize| {
                if let Some(observer) = observer.as_mut() {
                    observer(FactorEvent::PanelColumns { done, total });
                }
            };
            let f = panel::factorize_with_threads(
                n,
                &csc.colptr,
                &csc.rowind,
                &csc.values,
                &q,
                threshold,
                threads,
                cancel,
                Some(&mut columns),
            )?;
            return Ok(Self {
                n,
                lp: f.lp,
                li: f.li,
                lx: f.lx,
                up: f.up,
                ui: f.ui,
                ux: f.ux,
                pinv: f.pinv,
                q,
                ordering: ordering.into(),
                ordering_s,
                numeric_s: began.elapsed().as_secs_f64(),
                symbolic_s: 0.,
                threads,
                peak_bytes_estimated: None,
                numeric_backend: "pivoted_panel_lu".into(),
                fallback_reason,
                fallback_after_s,
                static_pivoting: options.static_pivoting,
                static_perturbations: 0,
                static_setup_s: 0.,
                superlu: None,
                correction: None,
                closed: false,
            });
        }
        let none = usize::MAX;
        let mut pinv = vec![none; n];
        let mut x = vec![C64::new(0., 0.); n];
        let mut xi = vec![0usize; n];
        let mut mark = vec![usize::MAX; n];
        let mut stack: Vec<(usize, usize)> = Vec::new();
        let (mut lp, mut li, mut lx) = (vec![0usize; n + 1], Vec::new(), Vec::new());
        let (mut up, mut ui, mut ux) = (vec![0usize; n + 1], Vec::new(), Vec::new());
        for k in 0..n {
            lp[k] = li.len();
            up[k] = ui.len();
            let col = q[k];
            // Reach of A(:, col) in the graph of L (original row labels, pinv maps to L columns).
            let mut top = n;
            for p in csc.colptr[col]..csc.colptr[col + 1] {
                let start = csc.rowind[p];
                if mark[start] == k {
                    continue;
                }
                mark[start] = k;
                stack.clear();
                stack.push((start, 0));
                while let Some(&mut (j, ref mut child)) = stack.last_mut() {
                    let jnew = pinv[j];
                    let mut pushed = false;
                    if jnew != none {
                        let begin = lp[jnew] + 1;
                        let end = lp[jnew + 1];
                        while begin + *child < end {
                            let i = li[begin + *child];
                            *child += 1;
                            if mark[i] != k {
                                mark[i] = k;
                                stack.push((i, 0));
                                pushed = true;
                                break;
                            }
                        }
                    }
                    if !pushed {
                        stack.pop();
                        top -= 1;
                        xi[top] = j;
                    }
                }
            }
            for &i in &xi[top..n] {
                x[i] = C64::new(0., 0.);
            }
            for p in csc.colptr[col]..csc.colptr[col + 1] {
                x[csc.rowind[p]] = csc.values[p];
            }
            for &j in &xi[top..n] {
                let jj = pinv[j];
                if jj == none {
                    continue;
                }
                let xj = x[j];
                for p in lp[jj] + 1..lp[jj + 1] {
                    let i = li[p];
                    x[i] -= lx[p] * xj;
                }
            }
            let mut ipiv = none;
            let mut best = -1.;
            for &i in &xi[top..n] {
                if pinv[i] == none {
                    let t = x[i].norm();
                    if t > best {
                        best = t;
                        ipiv = i;
                    }
                } else {
                    ui.push(pinv[i]);
                    ux.push(x[i]);
                }
            }
            if ipiv == none || best <= 0. {
                return Err(EditError::arithmetic(format!(
                    "sparse LU: structurally or numerically singular operator at column {k}"
                )));
            }
            if pinv[col] == none && x[col].norm() >= threshold * best {
                ipiv = col;
            }
            let pivot = x[ipiv];
            ui.push(k);
            ux.push(pivot);
            pinv[ipiv] = k;
            li.push(ipiv);
            lx.push(C64::new(1., 0.));
            for &i in &xi[top..n] {
                if pinv[i] == none {
                    li.push(i);
                    lx.push(cdiv(x[i], pivot));
                }
                x[i] = C64::new(0., 0.);
            }
        }
        lp[n] = li.len();
        up[n] = ui.len();
        for v in &mut li {
            *v = pinv[*v];
        }
        Ok(Self {
            n,
            lp,
            li,
            lx,
            up,
            ui,
            ux,
            pinv,
            q,
            ordering: ordering.to_string(),
            ordering_s,
            numeric_s: began.elapsed().as_secs_f64(),
            symbolic_s: 0.,
            threads: 1,
            peak_bytes_estimated: None,
            numeric_backend: "scalar_gilbert_peierls_lu".into(),
            fallback_reason,
            fallback_after_s,
            static_pivoting: options.static_pivoting,
            static_perturbations: 0,
            static_setup_s: 0.,
            superlu: None,
            correction: None,
            closed: false,
        })
    }

    /// Woodbury correction of the lifted pivots (none when nothing was lifted).
    #[allow(clippy::type_complexity)]
    fn static_correction(
        a: &Csr<C64>,
        q: &[usize],
        f: supernodal::SuperLu,
        options: &FactorOptions,
        threads: usize,
    ) -> Result<(supernodal::SuperLu, Option<static_pivot::Correction>), EditError> {
        let Some(settings) = options.static_pivoting else {
            return Ok((f, None));
        };
        if f.lifted.is_empty() {
            return Ok((f, None));
        }
        let lifted: Vec<(usize, C64)> = f.lifted.iter().map(|&(p, d)| (q[p], d)).collect();
        let raw = |rhs: &[C64], trans: Trans| f.solve(rhs, q, trans);
        let correction = static_pivot::Correction::build(a, lifted, &raw, threads, settings)?;
        Ok((f, Some(correction)))
    }

    /// Lifted pivots as (original variable, pivot change), ascending permuted order.
    pub fn static_pivots(&self) -> Vec<(usize, C64)> {
        self.correction.as_ref().map_or_else(Vec::new, |c| {
            c.variables
                .iter()
                .copied()
                .zip(c.deltas.iter().copied())
                .collect()
        })
    }

    /// C3 normal solve of an `n × width` row-major block in original coordinates.
    /// Multifrontal factors share their triangular panels across columns.
    /// A lifted factor still corrects, refines and checks each column against
    /// the original operator. Other sparse factor backends solve each RHS directly.
    pub fn solve_block_normal(&self, rhs: &[C64], width: usize) -> Result<Vec<C64>, EditError> {
        if self.closed {
            return Err(EditError::value("factor is closed"));
        }
        if self.n.checked_mul(width) != Some(rhs.len()) {
            return Err(EditError::value(
                "right-hand side block dimension differs from the factor",
            ));
        }
        if width == 0 {
            return Ok(Vec::new());
        }
        let Some(factor) = &self.superlu else {
            return self.solve_block(rhs, width, Trans::N);
        };
        let mut block = factor.solve_block_normal(rhs, &self.q, width);
        if let Some(correction) = &self.correction {
            let raw = |b: &[C64], t: Trans| factor.solve(b, &self.q, t);
            let mut b = vec![C64::new(0., 0.); self.n];
            for lane in 0..width {
                for (bi, row) in b.iter_mut().zip(rhs.chunks_exact(width)) {
                    *bi = row[lane];
                }
                let initial = || block.chunks_exact(width).map(|row| row[lane]).collect();
                let (x, _) = correction.solve_from_raw(&b, Trans::N, &raw, initial)?;
                for (row, xi) in block.chunks_exact_mut(width).zip(x) {
                    row[lane] = xi;
                }
            }
        }
        Ok(block)
    }

    /// [`Factor::solve`] with the refinement record of a statically pivoted
    /// factor (`None` when no pivot was lifted: the direct solve, unchanged).
    pub fn solve_with_report(
        &self,
        rhs: &[C64],
        trans: Trans,
    ) -> Result<(Vec<C64>, Option<RefineReport>), EditError> {
        if self.closed {
            return Err(EditError::value("factor is closed"));
        }
        if rhs.len() != self.n {
            return Err(EditError::value(
                "right-hand side dimension differs from the factor",
            ));
        }
        if let (Some(factor), Some(correction)) = (&self.superlu, &self.correction) {
            let raw = |b: &[C64], t: Trans| factor.solve(b, &self.q, t);
            let (x, report) = correction.solve(rhs, trans, &raw)?;
            return Ok((x, Some(report)));
        }
        Ok((self.solve(rhs, trans)?, None))
    }

    pub fn factor_nnz(&self) -> usize {
        self.superlu
            .as_ref()
            .map_or_else(|| self.lx.len() + self.ux.len(), |f| f.nnz())
    }
}

impl Factor for SparseLu {
    fn n(&self) -> usize {
        self.n
    }

    fn solve(&self, rhs: &[C64], trans: Trans) -> Result<Vec<C64>, EditError> {
        if self.closed {
            return Err(EditError::value("factor is closed"));
        }
        if rhs.len() != self.n {
            return Err(EditError::value(
                "right-hand side dimension differs from the factor",
            ));
        }
        if let Some(factor) = &self.superlu {
            if let Some(correction) = &self.correction {
                let raw = |b: &[C64], t: Trans| factor.solve(b, &self.q, t);
                return correction.solve(rhs, trans, &raw).map(|(x, _)| x);
            }
            return Ok(factor.solve(rhs, &self.q, trans));
        }
        let n = self.n;
        let mut y = vec![C64::new(0., 0.); n];
        match trans {
            Trans::N => {
                for i in 0..n {
                    y[self.pinv[i]] = rhs[i];
                }
                for j in 0..n {
                    let yj = y[j];
                    for p in self.lp[j] + 1..self.lp[j + 1] {
                        y[self.li[p]] -= self.lx[p] * yj;
                    }
                }
                for j in (0..n).rev() {
                    let d = self.up[j + 1] - 1;
                    y[j] = cdiv(y[j], self.ux[d]);
                    let yj = y[j];
                    for p in self.up[j]..d {
                        y[self.ui[p]] -= self.ux[p] * yj;
                    }
                }
                let mut x = vec![C64::new(0., 0.); n];
                for k in 0..n {
                    x[self.q[k]] = y[k];
                }
                Ok(x)
            }
            Trans::T | Trans::H => {
                let op = |z: C64| if trans == Trans::H { z.conj() } else { z };
                for k in 0..n {
                    y[k] = rhs[self.q[k]];
                }
                for j in 0..n {
                    let d = self.up[j + 1] - 1;
                    let mut s = y[j];
                    for p in self.up[j]..d {
                        s -= op(self.ux[p]) * y[self.ui[p]];
                    }
                    y[j] = cdiv(s, op(self.ux[d]));
                }
                for j in (0..n).rev() {
                    let mut s = y[j];
                    for p in self.lp[j] + 1..self.lp[j + 1] {
                        s -= op(self.lx[p]) * y[self.li[p]];
                    }
                    y[j] = s;
                }
                let mut x = vec![C64::new(0., 0.); n];
                for i in 0..n {
                    x[i] = y[self.pinv[i]];
                }
                Ok(x)
            }
        }
    }

    fn storage(&self, operator_nnz: usize) -> FactorStorage {
        let nnz = self.factor_nnz();
        let bytes = self.superlu.as_ref().map_or_else(
            || nnz * (16 + 8) + 2 * (self.n + 1) * 8 + 2 * self.n * 8,
            |f| {
                f.bytes()
                    + self.q.len() * 8
                    + self
                        .correction
                        .as_ref()
                        .map_or(0, static_pivot::Correction::bytes)
            },
        );
        FactorStorage {
            factor_bytes_measured: Some(bytes),
            factor_nnz_measured: Some(nnz),
            factor_fill_measured: Some(nnz as f64 / operator_nnz.max(1) as f64),
            factor_bytes_estimated: None,
            factor_storage_method: format!(
                "exposed Rust {} L/U and permutation arrays ({} ordering)",
                self.numeric_backend, self.ordering
            ),
        }
    }

    fn close(&mut self) {
        self.closed = true;
        self.lp = Vec::new();
        self.li = Vec::new();
        self.lx = Vec::new();
        self.up = Vec::new();
        self.ui = Vec::new();
        self.ux = Vec::new();
        self.superlu = None;
        self.correction = None;
    }

    fn closed(&self) -> bool {
        self.closed
    }
}

/// Dense factor of a small operator (tests and tiny grids only).
#[derive(Clone, Debug)]
pub struct DenseFactor {
    lu: Option<DenseLu>,
    n: usize,
}

impl DenseFactor {
    pub fn factorize(a: &Csr<C64>) -> Result<Self, EditError> {
        if a.nrows != a.ncols || a.nrows == 0 {
            return Err(EditError::value(
                "dense LU needs a square nonempty operator",
            ));
        }
        let lu = lu_factor(&DMat::from_rows(a.nrows, a.ncols, a.to_dense()));
        if lu.singular {
            return Err(EditError::arithmetic("dense LU: exactly singular operator"));
        }
        Ok(Self {
            n: a.nrows,
            lu: Some(lu),
        })
    }
}

impl Factor for DenseFactor {
    fn n(&self) -> usize {
        self.n
    }
    fn solve(&self, rhs: &[C64], trans: Trans) -> Result<Vec<C64>, EditError> {
        let lu = self
            .lu
            .as_ref()
            .ok_or_else(|| EditError::value("factor is closed"))?;
        if rhs.len() != self.n {
            return Err(EditError::value(
                "right-hand side dimension differs from the factor",
            ));
        }
        Ok(lu.solve(rhs, trans))
    }
    fn storage(&self, operator_nnz: usize) -> FactorStorage {
        let nnz = self.n * self.n;
        FactorStorage {
            factor_bytes_measured: Some(nnz * 16 + self.n * 8),
            factor_nnz_measured: Some(nnz),
            factor_fill_measured: Some(nnz as f64 / operator_nnz.max(1) as f64),
            factor_bytes_estimated: None,
            factor_storage_method: "exposed dense Rust LU and pivot arrays".into(),
        }
    }
    fn close(&mut self) {
        self.lu = None;
    }
    fn closed(&self) -> bool {
        self.lu.is_none()
    }
}

/// Factor selection mirroring `create_factor`; the CPML-scaled backend needs the explicit equation scale.
pub fn create_factor(
    operator: &Csr<C64>,
    factorization: &str,
    ordering: &str,
    equation_scale: Option<&[C64]>,
) -> Result<Box<dyn Factor>, EditError> {
    match factorization {
        SPARSE_BACKEND => {
            if equation_scale.is_some() {
                return Err(EditError::value(
                    "the general Rust sparse LU uses the original operator; no equation scaling is accepted",
                ));
            }
            Ok(Box::new(SparseLu::factorize(operator, ordering)?))
        }
        DENSE_BACKEND => {
            if equation_scale.is_some() {
                return Err(EditError::value(
                    "the dense LU uses the original operator; no equation scaling is accepted",
                ));
            }
            Ok(Box::new(DenseFactor::factorize(operator)?))
        }
        SCALED_BACKEND => {
            let scale = equation_scale.ok_or_else(|| {
                EditError::value(
                    "Symmetric CPML factor requires the explicit native equation scale",
                )
            })?;
            Ok(Box::new(super::symmetry::EquationScaledFactor::new(
                operator, scale, ordering,
            )?))
        }
        "scipy_superlu_csc" | "mkl_pardiso_lp64" | "mkl_pardiso_cpml_symmetric_lp64" => {
            Err(EditError::value(format!(
                "factor backend {factorization:?} is a Python/oneMKL backend and is not ported; use {SPARSE_BACKEND}, {DENSE_BACKEND} or {SCALED_BACKEND}"
            )))
        }
        _ => Err(EditError::value(
            "Unknown explicitly selected factor backend",
        )),
    }
}

pub fn close_factor(factor: &mut dyn Factor) {
    factor.close();
}

pub fn factor_storage_record(factor: &dyn Factor, operator_nnz: usize) -> FactorStorage {
    factor.storage(operator_nnz)
}

#[cfg(test)]
mod static_pivot_tests {
    //! HARP-053 C2: static pivoting rescues a refused multifrontal attempt and
    //! leaves the default route bitwise unchanged.
    use super::*;
    use crate::copper_edit::sparse::norm2;

    /// 2D grid Helmholtz-like complex operator (`sigma` > 0 makes it
    /// indefinite). `pairs` appends 2x2 zero-diagonal blocks `[[0, c], [c', 0]]`
    /// (scale `pair`) tied to the grid by 1e-4: their first pivot is exactly
    /// zero under every symmetric order, so the multifrontal attempt refuses.
    fn grid(nx: usize, ny: usize, sigma: f64, eta: f64, pairs: usize, pair: f64) -> Csr<C64> {
        let n0 = nx * ny;
        let n = n0 + 2 * pairs;
        let (mut r, mut c, mut v) = (Vec::new(), Vec::new(), Vec::new());
        let mut push = |i: usize, j: usize, z: C64| {
            r.push(i);
            c.push(j);
            v.push(z);
        };
        for y in 0..ny {
            for x in 0..nx {
                let i = y * nx + x;
                push(
                    i,
                    i,
                    C64::new(4. - sigma + 0.01 * ((i * 7) % 5) as f64, eta),
                );
                if x + 1 < nx {
                    push(i, i + 1, C64::new(-1., 0.1));
                    push(i + 1, i, C64::new(-1., -0.05));
                }
                if y + 1 < ny {
                    push(i, i + nx, C64::new(-1., 0.02));
                    push(i + nx, i, C64::new(-1., -0.03));
                }
            }
        }
        for p in 0..pairs {
            let a = n0 + 2 * p;
            let b = a + 1;
            let j = (p * 97 + 13) % n0;
            push(a, b, C64::new(pair, 0.25 * pair));
            push(b, a, C64::new(pair, -0.5 * pair));
            push(a, j, C64::new(1e-4, 0.));
            push(j, a, C64::new(2e-4, 0.));
        }
        Csr::from_triplets(n, n, &r, &c, &v)
    }

    fn rhs(n: usize, seed: u64) -> Vec<C64> {
        let mut s = seed;
        let mut next = || {
            s = s
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((s >> 11) as f64) / ((1u64 << 53) as f64) - 0.5
        };
        (0..n).map(|_| C64::new(next(), next())).collect()
    }

    fn product(a: &Csr<C64>, x: &[C64], trans: Trans) -> Vec<C64> {
        match trans {
            Trans::N => a.matvec_c(x),
            Trans::T => a.transpose().matvec_c(x),
            Trans::H => a.transpose().conj().matvec_c(x),
        }
    }

    /// The bank's residual function (`toggle::prepare`'s `checked_solve`).
    fn relative(a: &Csr<C64>, x: &[C64], b: &[C64], trans: Trans) -> f64 {
        let ax = product(a, x, trans);
        let r: Vec<C64> = ax.iter().zip(b).map(|(p, q)| p - q).collect();
        norm2(&r) / norm2(b).max(f64::MIN_POSITIVE)
    }

    fn bits(x: &[C64]) -> Vec<(u64, u64)> {
        x.iter().map(|z| (z.re.to_bits(), z.im.to_bits())).collect()
    }

    fn with_static(s: StaticPivoting) -> FactorOptions {
        FactorOptions {
            static_pivoting: Some(s),
        }
    }

    // Column 0 is a dense complex drive. The other columns are unit excitations
    // in original (unpermuted) coordinates, with one all-zero RHS between them.
    fn assert_c3_columns(a: &Csr<C64>, factor: &SparseLu, widths: &[usize]) {
        const LIMIT: f64 = 1e-11;
        let n = a.nrows;
        let drive = rhs(n, 53);
        let mut worst_diff = 0_f64;
        let mut worst_residual = 0_f64;
        for &width in widths {
            let mut block = vec![C64::new(0., 0.); n * width];
            for (row, &b) in block.chunks_exact_mut(width).zip(&drive) {
                row[0] = b;
            }
            for j in 2..width {
                let variable = (j * 197 + 13) % n;
                block[variable * width + j] = C64::new(1., 0.);
            }
            let solved = factor.solve_block_normal(&block, width).unwrap();
            assert_eq!(solved.len(), block.len());
            for j in 0..width {
                let b: Vec<_> = block.chunks_exact(width).map(|row| row[j]).collect();
                let x: Vec<_> = solved.chunks_exact(width).map(|row| row[j]).collect();
                let c2 = factor.solve(&b, Trans::N).unwrap();
                for (xi, yi) in x.iter().zip(c2) {
                    let diff = (xi - yi).norm();
                    assert!(
                        diff <= LIMIT,
                        "width {width}, lane {j}, difference {diff:e}"
                    );
                    worst_diff = worst_diff.max(diff);
                }
                let residual = relative(a, &x, &b, Trans::N);
                assert!(
                    residual <= LIMIT,
                    "width {width}, lane {j}, residual {residual:e}"
                );
                worst_residual = worst_residual.max(residual);
            }
        }
        eprintln!(
            "[c3] {} n={n} lifted={} widths={widths:?} max_abs_complex_diff={worst_diff:e} max_relative_residual={worst_residual:e}",
            factor.numeric_backend, factor.static_perturbations
        );
    }

    #[test]
    fn c3_multifrontal_columns_match_c2_including_partial_blocks() {
        let a = grid(48, 40, -2., 0.1, 0, 1.);
        let factor = SparseLu::factorize_with_options(
            &a,
            "ND",
            2,
            None,
            &with_static(StaticPivoting::default()),
        )
        .unwrap();
        assert_eq!(factor.numeric_backend, "parallel_multifrontal_lu");
        assert_c3_columns(&a, &factor, &[1, 3, 4, 8, 9, 16, 17]);
    }

    #[test]
    fn c3_lifted_columns_match_c2_on_original_operator() {
        let a = grid(24, 24, 2.3, 1e-3, 8, 1.);
        let settings = StaticPivoting {
            target_rtol: 1e-13,
            accept_rtol: 1e-11,
            ..StaticPivoting::default()
        };
        let factor =
            SparseLu::factorize_with_options(&a, "AMD", 2, None, &with_static(settings)).unwrap();
        assert!(factor.static_perturbations > 0);
        assert_c3_columns(&a, &factor, &[7, 8]);
    }

    #[test]
    fn c3_pivoted_fallback_dimensions_and_closed_factor() {
        let a = grid(24, 24, 2.3, 1e-3, 8, 1.);
        let settings = StaticPivoting {
            max_perturbations: 1,
            ..StaticPivoting::default()
        };
        let mut factor =
            SparseLu::factorize_with_options(&a, "AMD", 2, None, &with_static(settings)).unwrap();
        assert_eq!(factor.numeric_backend, "pivoted_panel_lu");
        assert_c3_columns(&a, &factor, &[3, 8]);
        assert!(factor.solve_block_normal(&[], 0).unwrap().is_empty());
        assert!(factor.solve_block_normal(&[C64::new(0., 0.)], 0).is_err());
        assert!(factor.solve_block_normal(&[], 1).is_err());
        assert!(factor.solve_block_normal(&[], usize::MAX).is_err());
        factor.close();
        assert!(factor.solve_block_normal(&[], 0).is_err());
    }

    /// 1-norm condition number from n exact column solves of `f`.
    fn condition_1(a: &Csr<C64>, f: &SparseLu) -> f64 {
        let n = a.nrows;
        let mut column_sums = vec![0f64; n];
        for i in 0..n {
            let (cols, vals) = a.row(i);
            for (&j, z) in cols.iter().zip(vals) {
                column_sums[j] += z.norm();
            }
        }
        let a1 = column_sums.iter().copied().fold(0., f64::max);
        let mut inv1: f64 = 0.;
        let mut e = vec![C64::new(0., 0.); n];
        for j in 0..n {
            e[j] = C64::new(1., 0.);
            let x = f.solve(&e, Trans::N).unwrap();
            e[j] = C64::new(0., 0.);
            inv1 = inv1.max(x.iter().map(|z| z.norm()).sum());
        }
        a1 * inv1
    }

    #[test]
    fn ill_conditioned_refused_multifrontal_succeeds_with_static_pivoting() {
        let cases = [
            (
                "indefinite_zero_pairs_amd",
                grid(24, 24, 2.3, 1e-3, 8, 1.),
                "AMD",
                4,
            ),
            (
                "indefinite_zero_pairs_nd",
                grid(40, 40, 2.3, 1e-3, 12, 1.),
                "ND",
                4,
            ),
            ("weak_pairs_amd", grid(24, 24, 2.3, 1e-3, 8, 1e-8), "AMD", 3),
            (
                "weak_pairs_nd_t1",
                grid(40, 40, 2.3, 1e-3, 12, 1e-8),
                "ND",
                1,
            ),
        ];
        for (label, a, ordering, threads) in cases {
            let default = SparseLu::factorize_with_threads(&a, ordering, threads).unwrap();
            assert_eq!(default.numeric_backend, "pivoted_panel_lu", "{label}");
            assert!(
                default
                    .fallback_reason
                    .as_deref()
                    .is_some_and(|r| r.contains("requires a row pivot")),
                "{label}: {:?}",
                default.fallback_reason
            );
            let condition = condition_1(&a, &default);
            if label.starts_with("weak") {
                assert!(condition >= 1e8, "{label}: cond_1 {condition:e}");
            }
            let f = SparseLu::factorize_with_options(
                &a,
                ordering,
                threads,
                None,
                &with_static(StaticPivoting::default()),
            )
            .unwrap();
            assert_eq!(
                f.numeric_backend, "parallel_multifrontal_lu_static_pivot",
                "{label}"
            );
            assert_eq!(f.fallback_reason, None, "{label}");
            assert!(
                (1..=128).contains(&f.static_perturbations),
                "{label}: {}",
                f.static_perturbations
            );
            assert_eq!(f.static_pivots().len(), f.static_perturbations);
            // The lift is a real perturbation: the uncorrected factor misses 1e-10.
            let b = rhs(a.nrows, 11);
            let raw = f.superlu.as_ref().unwrap().solve(&b, &f.q, Trans::N);
            let raw_residual = relative(&a, &raw, &b, Trans::N);
            assert!(
                raw_residual > 1e-6,
                "{label}: raw residual {raw_residual:e}"
            );
            let mut worst: f64 = 0.;
            for (seed, trans) in [(1, Trans::N), (2, Trans::T), (3, Trans::H), (4, Trans::N)] {
                let b = rhs(a.nrows, seed);
                let (x, report) = f.solve_with_report(&b, trans).unwrap();
                let report = report.unwrap();
                let residual = relative(&a, &x, &b, trans);
                assert!(residual <= 1e-10, "{label} {trans:?}: {residual:e}");
                assert!(report.final_rtol <= 1e-10);
                eprintln!(
                    "[c2] {label} {trans:?}: initial_rtol={:.3e} steps={} final_rtol={:.3e} checked={residual:.3e}",
                    report.initial_rtol, report.refinement_steps, report.final_rtol
                );
                assert_eq!(
                    f.solve(&b, trans).unwrap(),
                    x,
                    "{label}: solve == report solve"
                );
                // Agreement with the pivoted panel LU of the same operator.
                let y = default.solve(&b, trans).unwrap();
                let d: Vec<C64> = x.iter().zip(&y).map(|(p, q)| p - q).collect();
                worst = worst.max(norm2(&d) / norm2(&y));
            }
            eprintln!(
                "[c2] {label}: n={} cond_1={condition:.3e} lifted={} raw_rtol={raw_residual:.3e} agreement_vs_panel={worst:.3e}",
                a.nrows, f.static_perturbations
            );
            // Bound for a perturbation of size accept_rtol on a cond_1-conditioned operator.
            assert!(
                worst <= 1e-10 * condition.max(1.) * 10.,
                "{label}: {worst:e}"
            );
            // Unit right-hand sides on the lifted variables themselves (bank columns).
            for (variable, _) in f.static_pivots() {
                let mut e = vec![C64::new(0., 0.); a.nrows];
                e[variable] = C64::new(1., 0.);
                for trans in [Trans::N, Trans::T] {
                    let x = f.solve(&e, trans).unwrap();
                    assert!(relative(&a, &x, &e, trans) <= 1e-10, "{label} e_{variable}");
                }
            }
            let block = f.solve_block(&rhs(a.nrows * 3, 9), 3, Trans::N).unwrap();
            let b = rhs(a.nrows * 3, 9);
            for j in 0..3 {
                let bj: Vec<C64> = (0..a.nrows).map(|i| b[i * 3 + j]).collect();
                let xj: Vec<C64> = (0..a.nrows).map(|i| block[i * 3 + j]).collect();
                assert!(relative(&a, &xj, &bj, Trans::N) <= 1e-10);
            }
            assert!(f.storage(a.nnz()).factor_bytes_measured.unwrap() > 0);
        }
    }

    #[test]
    fn static_pivoting_without_lifts_is_bitwise_the_default_factor() {
        for (a, ordering, threads) in [
            (grid(30, 30, -2., 0.1, 0, 1.), "AMD", 4),
            (grid(70, 70, -2., 0.1, 0, 1.), "ND", 4),
            (grid(40, 40, 2.3, 1e-3, 0, 1.), "AUTO", 2),
        ] {
            let default = SparseLu::factorize_with_threads(&a, ordering, threads).unwrap();
            let f = SparseLu::factorize_with_options(
                &a,
                ordering,
                threads,
                None,
                &with_static(StaticPivoting::default()),
            )
            .unwrap();
            assert_eq!(default.numeric_backend, "parallel_multifrontal_lu");
            assert_eq!(f.numeric_backend, default.numeric_backend);
            assert_eq!(f.static_perturbations, 0);
            assert_eq!(f.factor_nnz(), default.factor_nnz());
            for (seed, trans) in [(1, Trans::N), (2, Trans::T), (3, Trans::H)] {
                let b = rhs(a.nrows, seed);
                assert_eq!(
                    bits(&f.solve(&b, trans).unwrap()),
                    bits(&default.solve(&b, trans).unwrap())
                );
                assert_eq!(f.solve_with_report(&b, trans).unwrap().1, None);
            }
        }
    }

    #[test]
    fn default_options_are_bitwise_every_existing_route() {
        let cancel = AtomicBool::new(false);
        for (a, ordering, threads) in [
            (grid(30, 30, -2., 0.1, 0, 1.), "AMD", 4),
            (grid(24, 24, 2.3, 1e-3, 8, 1.), "AMD", 4),
            (grid(40, 40, 2.3, 1e-3, 12, 1.), "ND", 2),
            (grid(8, 8, 2.3, 1e-3, 2, 1.), "AMD", 4),
            (grid(20, 20, -2., 0.1, 0, 1.), "MD", 4),
        ] {
            let reference = SparseLu::factorize_with_threads(&a, ordering, threads).unwrap();
            let cancellable =
                SparseLu::factorize_cancellable(&a, ordering, threads, &cancel).unwrap();
            let plain = SparseLu::factorize_with_options(
                &a,
                ordering,
                threads,
                None,
                &FactorOptions::default(),
            )
            .unwrap();
            let with_cancel = SparseLu::factorize_with_options(
                &a,
                ordering,
                threads,
                Some(&cancel),
                &FactorOptions::default(),
            )
            .unwrap();
            for f in [&cancellable, &plain, &with_cancel] {
                assert_eq!(f.numeric_backend, reference.numeric_backend);
                assert_eq!(f.fallback_reason, reference.fallback_reason);
                assert_eq!(f.static_pivoting, None);
                assert_eq!(f.static_perturbations, 0);
                for (seed, trans) in [(1, Trans::N), (2, Trans::T), (3, Trans::H)] {
                    let b = rhs(a.nrows, seed);
                    assert_eq!(
                        bits(&f.solve(&b, trans).unwrap()),
                        bits(&reference.solve(&b, trans).unwrap())
                    );
                }
            }
        }
    }

    #[test]
    fn static_pivoting_over_the_cap_takes_the_pivoted_fallback() {
        let a = grid(24, 24, 2.3, 1e-3, 8, 1.);
        let settings = StaticPivoting {
            max_perturbations: 1,
            ..StaticPivoting::default()
        };
        let f =
            SparseLu::factorize_with_options(&a, "AMD", 4, None, &with_static(settings)).unwrap();
        let reference = SparseLu::factorize_with_threads(&a, "AMD", 4).unwrap();
        assert_eq!(f.numeric_backend, "pivoted_panel_lu");
        assert!(
            f.fallback_reason
                .as_deref()
                .is_some_and(|r| r.contains("max_perturbations = 1")),
            "{:?}",
            f.fallback_reason
        );
        assert_eq!(f.static_perturbations, 0);
        let b = rhs(a.nrows, 5);
        assert_eq!(
            bits(&f.solve(&b, Trans::N).unwrap()),
            bits(&reference.solve(&b, Trans::N).unwrap())
        );
    }

    #[test]
    fn static_pivoting_refuses_invalid_settings_and_closed_factors() {
        let a = grid(24, 24, 2.3, 1e-3, 8, 1.);
        for settings in [
            StaticPivoting {
                lift: 0.,
                ..StaticPivoting::default()
            },
            StaticPivoting {
                lift: 1.5,
                ..StaticPivoting::default()
            },
            StaticPivoting {
                max_perturbations: 0,
                ..StaticPivoting::default()
            },
            StaticPivoting {
                target_rtol: 1e-9,
                ..StaticPivoting::default()
            },
            StaticPivoting {
                target_rtol: 0.,
                ..StaticPivoting::default()
            },
            StaticPivoting {
                accept_rtol: f64::NAN,
                ..StaticPivoting::default()
            },
        ] {
            assert!(
                SparseLu::factorize_with_options(&a, "AMD", 2, None, &with_static(settings))
                    .is_err()
            );
        }
        let mut f = SparseLu::factorize_with_options(
            &a,
            "AMD",
            2,
            None,
            &with_static(StaticPivoting::default()),
        )
        .unwrap();
        assert!(f.static_perturbations > 0);
        f.close();
        assert!(f.solve(&rhs(a.nrows, 1), Trans::N).is_err());
        assert!(f.solve_with_report(&rhs(a.nrows, 1), Trans::N).is_err());
    }

    #[test]
    fn tighter_refinement_target_takes_refinement_steps() {
        let a = grid(24, 24, 2.3, 1e-3, 8, 1e-8);
        let settings = StaticPivoting {
            target_rtol: 1e-13,
            ..StaticPivoting::default()
        };
        let f =
            SparseLu::factorize_with_options(&a, "AMD", 2, None, &with_static(settings)).unwrap();
        let b = rhs(a.nrows, 3);
        let (x, report) = f.solve_with_report(&b, Trans::N).unwrap();
        let report = report.unwrap();
        assert!(report.refinement_steps >= 1, "{report:?}");
        assert!(report.final_rtol < report.initial_rtol, "{report:?}");
        assert!(relative(&a, &x, &b, Trans::N) <= 1e-10);
        eprintln!("[c2] target 1e-13: {report:?}");
    }

    #[test]
    fn unreachable_accept_tolerance_refuses_instead_of_returning() {
        let a = grid(24, 24, 2.3, 1e-3, 8, 1e-5);
        let settings = StaticPivoting {
            target_rtol: 1e-30,
            accept_rtol: 1e-30,
            max_refinement_steps: 2,
            ..StaticPivoting::default()
        };
        let f =
            SparseLu::factorize_with_options(&a, "AMD", 2, None, &with_static(settings)).unwrap();
        assert!(f.static_perturbations > 0);
        let error = f.solve(&rhs(a.nrows, 1), Trans::N).unwrap_err();
        assert!(error.message.contains("exceeds"), "{}", error.message);
        // Even one failed column refuses the entire block. A preceding zero
        // column passes exactly and must not mask the second column's failure.
        let b = rhs(a.nrows, 1);
        let block: Vec<_> = b
            .into_iter()
            .flat_map(|bi| [C64::new(0., 0.), bi])
            .collect();
        assert!(
            f.solve_block_normal(&block, 2)
                .unwrap_err()
                .message
                .contains("exceeds")
        );
    }
}
