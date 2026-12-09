//! HARP-053 C2: exact correction of statically lifted multifrontal pivots.
//!
//! The multifrontal factor with `k` lifted pivots is the exact LU (to
//! rounding) of `Â = A + U D U^T`, where `U` holds the unit vectors of the
//! lifted original variables (the ordering is a symmetric permutation, so a
//! lifted permuted diagonal is a lifted original diagonal) and `D` their pivot
//! changes. The Sherman-Morrison-Woodbury identity
//! `A^-1 = Â^-1 + W C^-1 U^T Â^-1`, `W = Â^-1 U`, `C = D^-1 - U^T W`
//! (k x k, dense LU) gives `A^-1` from one factor solve plus `O(nk)` work.
//! For `A^T` and `A^H` the same identity uses `W_T = Â^-T U` (computed on
//! first use), `C^T` and `C^H`. Iterative refinement against the original
//! operator then removes rounding, and every returned solution has been
//! checked: a relative residual above `accept_rtol` is a refusal, never a
//! returned solution.
use super::super::dense::{DMat, DenseLu, Trans, lu_factor};
use super::super::sparse::{Csr, cdiv, norm2};
use super::{C64, EditError, StaticPivoting};
use std::sync::OnceLock;
use std::sync::atomic::{AtomicUsize, Ordering};

/// Outcome of one refined solve.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RefineReport {
    /// Corrected solve applications after the first (each costs one factor solve and one product).
    pub refinement_steps: usize,
    /// Relative residual of the first corrected solve, `||b - op(A) x|| / ||b||`.
    pub initial_rtol: f64,
    /// Relative residual of the returned solution (`<= accept_rtol`).
    pub final_rtol: f64,
}

#[derive(Clone, Debug)]
pub(super) struct Correction {
    n: usize,
    /// Original variable of each lifted pivot, in ascending permuted order.
    pub(super) variables: Vec<usize>,
    /// Pivot change `Â_ii - A_ii` of each lifted variable.
    pub(super) deltas: Vec<C64>,
    /// Column-major n x k: `Â^-1 e_{variables[j]}`.
    w: Vec<C64>,
    /// Column-major n x k: `Â^-T e_{variables[j]}` (first T/H solve).
    wt: OnceLock<Vec<C64>>,
    capacitance: DenseLu,
    a: Csr<C64>,
    at: OnceLock<Csr<C64>>,
    pub(super) settings: StaticPivoting,
    threads: usize,
    /// Wall time of the `W` solves and the capacitance factorization.
    pub(super) setup_s: f64,
}

type RawSolve<'a> = &'a (dyn Fn(&[C64], Trans) -> Vec<C64> + Sync);

fn unit_columns(
    n: usize,
    variables: &[usize],
    trans: Trans,
    raw: RawSolve<'_>,
    threads: usize,
) -> Vec<C64> {
    let k = variables.len();
    let mut out = vec![C64::new(0., 0.); n * k];
    let next = AtomicUsize::new(0);
    let workers = threads.clamp(1, k.max(1));
    let columns: Vec<OnceLock<Vec<C64>>> = (0..k).map(|_| OnceLock::new()).collect();
    std::thread::scope(|scope| {
        for _ in 0..workers {
            scope.spawn(|| {
                let mut e = vec![C64::new(0., 0.); n];
                loop {
                    let j = next.fetch_add(1, Ordering::Relaxed);
                    if j >= k {
                        break;
                    }
                    e[variables[j]] = C64::new(1., 0.);
                    let x = raw(&e, trans);
                    e[variables[j]] = C64::new(0., 0.);
                    let _ = columns[j].set(x);
                }
            });
        }
    });
    for (j, column) in columns.into_iter().enumerate() {
        out[j * n..(j + 1) * n].copy_from_slice(&column.into_inner().expect("solved column"));
    }
    out
}

impl Correction {
    /// `lifted` holds (original variable, pivot change); `raw` solves with Â.
    pub(super) fn build(
        a: &Csr<C64>,
        lifted: Vec<(usize, C64)>,
        raw: RawSolve<'_>,
        threads: usize,
        settings: StaticPivoting,
    ) -> Result<Self, EditError> {
        let began = std::time::Instant::now();
        let n = a.nrows;
        let k = lifted.len();
        if k == 0 {
            return Err(EditError::value(
                "static pivot correction needs a lifted pivot",
            ));
        }
        let (variables, deltas): (Vec<usize>, Vec<C64>) = lifted.into_iter().unzip();
        if deltas
            .iter()
            .any(|d| d.norm() == 0. || !d.norm().is_finite())
        {
            return Err(EditError::arithmetic(
                "static pivot change is zero or non-finite",
            ));
        }
        let w = unit_columns(n, &variables, Trans::N, raw, threads);
        // C = D^-1 - U^T W (row-major k x k).
        let mut c = vec![C64::new(0., 0.); k * k];
        for i in 0..k {
            for j in 0..k {
                c[i * k + j] = -w[j * n + variables[i]];
            }
            c[i * k + i] += cdiv(C64::new(1., 0.), deltas[i]);
        }
        if c.iter().any(|z| !(z.re.is_finite() && z.im.is_finite())) {
            return Err(EditError::arithmetic(
                "static pivot capacitance matrix is non-finite",
            ));
        }
        let capacitance = lu_factor(&DMat::from_rows(k, k, c));
        if capacitance.singular {
            return Err(EditError::arithmetic(
                "static pivot capacitance matrix is singular",
            ));
        }
        Ok(Self {
            n,
            variables,
            deltas,
            w,
            wt: OnceLock::new(),
            capacitance,
            a: a.clone(),
            at: OnceLock::new(),
            settings,
            threads,
            setup_s: began.elapsed().as_secs_f64(),
        })
    }

    pub(super) fn bytes(&self) -> usize {
        (self.w.len() + self.wt.get().map_or(0, Vec::len)) * 16
            + self.a.nnz() * 24
            + self.at.get().map_or(0, |t| t.nnz() * 24)
            + self.variables.len() * (8 + 16)
            + self.variables.len().pow(2) * 16
    }

    /// Apply the Woodbury correction to a solve with the lifted factor.
    fn correct(&self, mut x: Vec<C64>, trans: Trans, raw: RawSolve<'_>) -> Vec<C64> {
        let n = self.n;
        let t: Vec<C64> = self.variables.iter().map(|&v| x[v]).collect();
        let z = self.capacitance.solve(&t, trans);
        let w = match trans {
            Trans::N => &self.w,
            Trans::T | Trans::H => self
                .wt
                .get_or_init(|| unit_columns(n, &self.variables, Trans::T, raw, self.threads)),
        };
        for (j, &zj) in z.iter().enumerate() {
            let column = &w[j * n..(j + 1) * n];
            if trans == Trans::H {
                for (xi, wi) in x.iter_mut().zip(column) {
                    *xi += wi.conj() * zj;
                }
            } else {
                for (xi, wi) in x.iter_mut().zip(column) {
                    *xi += wi * zj;
                }
            }
        }
        x
    }

    fn product(&self, x: &[C64], trans: Trans) -> Vec<C64> {
        match trans {
            Trans::N => self.a.matvec_c(x),
            Trans::T => self.at.get_or_init(|| self.a.transpose()).matvec_c(x),
            Trans::H => {
                let conj: Vec<C64> = x.iter().map(|z| z.conj()).collect();
                self.at
                    .get_or_init(|| self.a.transpose())
                    .matvec_c(&conj)
                    .into_iter()
                    .map(|z| z.conj())
                    .collect()
            }
        }
    }

    fn relative(&self, x: &[C64], rhs: &[C64], trans: Trans, bnorm: f64) -> (Vec<C64>, f64) {
        let ax = self.product(x, trans);
        let r: Vec<C64> = rhs.iter().zip(&ax).map(|(b, y)| b - y).collect();
        let rel = norm2(&r) / bnorm;
        (r, rel)
    }

    /// Corrected and refined solve of `op(A) x = rhs`; refuses above `accept_rtol`.
    pub(super) fn solve(
        &self,
        rhs: &[C64],
        trans: Trans,
        raw: RawSolve<'_>,
    ) -> Result<(Vec<C64>, RefineReport), EditError> {
        self.solve_from_raw(rhs, trans, raw, || raw(rhs, trans))
    }

    /// A C3 column supplies its initial triangular solve from a shared block.
    /// Later refinement steps are needed per column and use the same scalar
    /// factor, stopping rule and original-equation check as C2.
    pub(super) fn solve_from_raw(
        &self,
        rhs: &[C64],
        trans: Trans,
        raw: RawSolve<'_>,
        initial: impl FnOnce() -> Vec<C64>,
    ) -> Result<(Vec<C64>, RefineReport), EditError> {
        let bnorm = norm2(rhs);
        if bnorm == 0. {
            return Ok((
                vec![C64::new(0., 0.); self.n],
                RefineReport {
                    refinement_steps: 0,
                    initial_rtol: 0.,
                    final_rtol: 0.,
                },
            ));
        }
        let mut x = self.correct(initial(), trans, raw);
        let (mut r, mut rel) = self.relative(&x, rhs, trans, bnorm);
        let initial_rtol = rel;
        let mut steps = 0;
        while rel > self.settings.target_rtol && steps < self.settings.max_refinement_steps {
            let d = self.correct(raw(&r, trans), trans, raw);
            let candidate: Vec<C64> = x.iter().zip(&d).map(|(a, b)| a + b).collect();
            let (r_next, rel_next) = self.relative(&candidate, rhs, trans, bnorm);
            steps += 1;
            if !(rel_next < rel) {
                break;
            }
            let stalled = rel_next > 0.5 * rel;
            x = candidate;
            r = r_next;
            rel = rel_next;
            if stalled {
                break;
            }
        }
        if !(rel <= self.settings.accept_rtol) {
            return Err(EditError::arithmetic(format!(
                "static-pivot refined solve residual {rel:e} exceeds {:e} after {steps} refinement steps",
                self.settings.accept_rtol
            )));
        }
        Ok((
            x,
            RefineReport {
                refinement_steps: steps,
                initial_rtol,
                final_rtol: rel,
            },
        ))
    }
}
