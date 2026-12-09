//! Compressed sparse row storage. Operations live in `ops`, symbolic patterns
//! and element colouring in `pattern`.
use crate::Scalar;

pub mod ops;
pub mod pattern;

/// CSR matrix: row i occupies `indptr[i]..indptr[i + 1]` of `indices`/`data`.
/// Canonical form (produced by every constructor in `ops`): column indices
/// strictly increasing within each row, no duplicates. Explicit zeros may be
/// stored (assembly patterns keep them).
#[derive(Clone, Debug, PartialEq)]
pub struct Csr<T: Scalar> {
    pub nrows: usize,
    pub ncols: usize,
    pub indptr: Vec<usize>,
    pub indices: Vec<u32>,
    pub data: Vec<T>,
}
