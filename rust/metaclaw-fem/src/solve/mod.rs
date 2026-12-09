//! Solver contracts. Implementations: `dense` (nalgebra, small systems and
//! tests), `direct` (pure-Rust sparse LU from metaclaw-harp, feature
//! `harp-lu`), `krylov`, `precond`, `eigen`.
use crate::sparse::Csr;
use crate::{Result, Scalar};

pub mod condense;
pub mod dense;
#[cfg(feature = "harp-lu")]
pub mod direct;
pub mod eigen;
pub mod krylov;
pub mod precond;

/// y = A x. Implementations must not depend on the thread count for their result.
pub trait LinearOperator<T: Scalar>: Sync {
    fn nrows(&self) -> usize;
    fn ncols(&self) -> usize;
    fn apply(&self, x: &[T], y: &mut [T]) -> Result<()>;
}

/// z = M^{-1} r for a (possibly changing) preconditioner M.
pub trait Preconditioner<T: Scalar>: Send {
    fn n(&self) -> usize;
    fn apply(&mut self, r: &[T], z: &mut [T]) -> Result<()>;
}

/// A factorised square operator: x = A^{-1} b.
pub trait LinearSolver<T: Scalar>: Send + Sync {
    fn n(&self) -> usize;
    fn solve(&self, b: &[T], x: &mut [T]) -> Result<()>;
    /// Measured bytes of the stored factor (not an estimate of peak memory).
    fn factor_bytes(&self) -> usize;
    fn name(&self) -> &str;
}

/// Produces factorisations of sparse matrices.
pub trait SolverFactory<T: Scalar>: Sync {
    fn factor(&self, a: &Csr<T>) -> Result<Box<dyn LinearSolver<T>>>;
    fn name(&self) -> &str;
}
