//! Pure-Rust sparse LU and residual-verified solves.

use super::{LinearSolver, SolverFactory};
use crate::sparse::Csr;
use crate::{C64, FemError, Result};
use metaclaw_harp::copper_edit::dense::Trans;
use metaclaw_harp::copper_edit::factor::{Factor, SparseLu};
use metaclaw_harp::copper_edit::sparse::Csr as HarpCsr;

const NAME: &str = "rust_sparse_lu";

/// Factory for metaclaw-harp's pure-Rust sparse LU.
#[derive(Clone, Debug, PartialEq)]
pub struct HarpLuFactory {
    /// Ordering strategy: AUTO, AMD, ND, MD, RCM, or NATURAL.
    pub ordering: String,
    /// Worker budget for sparse LU factorization.
    pub threads: usize,
}

impl Default for HarpLuFactory {
    fn default() -> Self {
        Self {
            ordering: "AUTO".into(),
            threads: 4,
        }
    }
}

/// Retained sparse LU factor for ordinary complex solves.
pub struct HarpLu {
    factor: SparseLu,
    n: usize,
    factor_bytes: usize,
}

impl SolverFactory<C64> for HarpLuFactory {
    fn factor(&self, a: &Csr<C64>) -> Result<Box<dyn LinearSolver<C64>>> {
        validate_square_csr(a)?;
        let factor =
            SparseLu::factorize_with_threads(&csr_to_harp(a), &self.ordering, self.threads)
                .map_err(|error| FemError::Numerical(error.to_string()))?;
        let storage = factor.storage(a.data.len());
        let factor_bytes = storage
            .factor_bytes_measured
            .or(storage.factor_bytes_estimated)
            .ok_or_else(|| FemError::Numerical("sparse LU factor storage unavailable".into()))?;
        Ok(Box::new(HarpLu {
            factor,
            n: a.nrows,
            factor_bytes,
        }))
    }

    fn name(&self) -> &str {
        NAME
    }
}

impl LinearSolver<C64> for HarpLu {
    fn n(&self) -> usize {
        self.n
    }

    fn solve(&self, b: &[C64], x: &mut [C64]) -> Result<()> {
        if b.len() != self.n || x.len() != self.n {
            return Err(FemError::Invalid(
                "sparse LU solve dimension mismatch".into(),
            ));
        }
        check_finite(b, "sparse LU right-hand side")?;
        let solution = self
            .factor
            .solve(b, Trans::N)
            .map_err(|error| FemError::Numerical(error.to_string()))?;
        check_finite(&solution, "sparse LU solution")?;
        x.copy_from_slice(&solution);
        Ok(())
    }

    fn factor_bytes(&self) -> usize {
        self.factor_bytes
    }

    fn name(&self) -> &str {
        NAME
    }
}

/// Residual and refinement count for a successful verified solve.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct VerifiedSolve {
    /// Euclidean norm of the final residual relative to the right-hand side.
    pub relative_residual: f64,
    /// Number of correction solves after the initial solve.
    pub refinements: u32,
}

/// Solve and refine with the original matrix until the relative residual is at
/// most `rtol`. Return a numerical error if the refinement budget is exhausted.
pub fn solve_verified(
    a: &Csr<C64>,
    b: &[C64],
    solver: &dyn LinearSolver<C64>,
    max_refinements: u32,
    rtol: f64,
) -> Result<(Vec<C64>, VerifiedSolve)> {
    validate_square_csr(a)?;
    if b.len() != a.nrows || solver.n() != a.nrows {
        return Err(FemError::Invalid(
            "verified solve dimension mismatch".into(),
        ));
    }
    if !rtol.is_finite() {
        return Err(FemError::Numerical(
            "nonfinite verified solve tolerance".into(),
        ));
    }
    if rtol < 0.0 {
        return Err(FemError::Invalid(
            "negative verified solve tolerance".into(),
        ));
    }
    check_finite(b, "verified solve right-hand side")?;

    let mut x = vec![C64::ZERO; b.len()];
    let scale = b.iter().fold(0.0_f64, |scale, value| {
        scale.max(value.re.abs()).max(value.im.abs())
    });
    if scale == 0.0 {
        return Ok((
            x,
            VerifiedSolve {
                relative_residual: 0.0,
                refinements: 0,
            },
        ));
    }
    let b_norm = scaled_norm(b, scale);
    solver.solve(b, &mut x)?;

    let mut residual = vec![C64::ZERO; b.len()];
    let mut correction = vec![C64::ZERO; b.len()];
    let mut refinements = 0;
    loop {
        check_finite(&x, "verified solve solution")?;
        csr_matvec(a, &x, &mut residual);
        for (ri, bi) in residual.iter_mut().zip(b) {
            *ri = bi - *ri;
        }
        check_finite(&residual, "verified solve residual")?;
        let relative_residual = scaled_norm(&residual, scale) / b_norm;
        if relative_residual <= rtol {
            return Ok((
                x,
                VerifiedSolve {
                    relative_residual,
                    refinements,
                },
            ));
        }
        if refinements == max_refinements {
            return Err(FemError::Numerical(format!(
                "verified solve relative residual {relative_residual:e} exceeds tolerance {rtol:e}"
            )));
        }
        solver.solve(&residual, &mut correction)?;
        for (xi, delta) in x.iter_mut().zip(&correction) {
            *xi += delta;
        }
        refinements += 1;
    }
}

/// Copy a FEM CSR matrix to metaclaw-harp's CSR with usize column indices.
pub fn csr_to_harp(a: &Csr<C64>) -> HarpCsr<C64> {
    HarpCsr {
        nrows: a.nrows,
        ncols: a.ncols,
        indptr: a.indptr.clone(),
        indices: a.indices.iter().map(|&column| column as usize).collect(),
        data: a.data.clone(),
    }
}

fn validate_square_csr(a: &Csr<C64>) -> Result<()> {
    if a.nrows != a.ncols {
        return Err(FemError::Invalid("expected a square CSR matrix".into()));
    }
    if a.nrows.checked_add(1) != Some(a.indptr.len())
        || a.indptr.first() != Some(&0)
        || a.indptr.last() != Some(&a.indices.len())
        || a.indptr.windows(2).any(|pair| pair[0] > pair[1])
        || a.indices.len() != a.data.len()
    {
        return Err(FemError::Invalid(
            "malformed CSR row pointers or data length".into(),
        ));
    }
    for pair in a.indptr.windows(2) {
        let columns = &a.indices[pair[0]..pair[1]];
        if columns
            .last()
            .is_some_and(|&column| column as usize >= a.ncols)
            || columns.windows(2).any(|pair| pair[0] >= pair[1])
        {
            return Err(FemError::Invalid(
                "CSR column indices must be in bounds and strictly increasing within rows".into(),
            ));
        }
    }
    check_finite(&a.data, "CSR matrix")
}

fn check_finite(values: &[C64], name: &str) -> Result<()> {
    if values
        .iter()
        .any(|value| !value.re.is_finite() || !value.im.is_finite())
    {
        return Err(FemError::Numerical(format!("nonfinite {name}")));
    }
    Ok(())
}

fn scaled_norm(values: &[C64], scale: f64) -> f64 {
    values.iter().fold(0.0_f64, |norm, value| {
        norm.hypot(value.re / scale).hypot(value.im / scale)
    })
}

fn csr_matvec(a: &Csr<C64>, x: &[C64], y: &mut [C64]) {
    for (yi, pair) in y.iter_mut().zip(a.indptr.windows(2)) {
        *yi = (pair[0]..pair[1])
            .map(|p| a.data[p] * x[a.indices[p] as usize])
            .sum();
    }
}
