//! Identity, Jacobi and block Jacobi preconditioners.

use super::dense::DenseLu;
use super::{LinearSolver, Preconditioner};
use crate::sparse::Csr;
use crate::sparse::ops::VEC_CHUNK;
use crate::{C64, FemError, Result, Scalar, par};

/// Preconditioner that copies its input.
pub struct IdentityPreconditioner {
    /// Number of degrees of freedom.
    pub n: usize,
}

fn check_dimensions(n: usize, r: &[C64], z: &[C64]) -> Result<()> {
    if r.len() != n || z.len() != n {
        return Err(FemError::Invalid(
            "preconditioner dimension mismatch".into(),
        ));
    }
    Ok(())
}

fn check_matrix(a: &Csr<C64>) -> Result<()> {
    if a.nrows != a.ncols {
        return Err(FemError::Invalid("Jacobi requires a square matrix".into()));
    }
    a.validate()?;
    if !a.all_finite() {
        return Err(FemError::Numerical("nonfinite Jacobi matrix".into()));
    }
    Ok(())
}

fn inverse_diagonal(a: &Csr<C64>, row: usize) -> Result<C64> {
    let diagonal = a.get(row, row);
    let scale = diagonal.re.abs().max(diagonal.im.abs());
    if scale == 0.0 {
        return Err(FemError::Numerical(format!(
            "zero Jacobi diagonal at row {row}"
        )));
    }
    let normalized = diagonal / scale;
    let inverse = (normalized.conj() / normalized.norm_sqr()) / scale;
    if !inverse.is_finite() {
        return Err(FemError::Numerical(format!(
            "nonfinite inverse Jacobi diagonal at row {row}"
        )));
    }
    Ok(inverse)
}

impl Preconditioner<C64> for IdentityPreconditioner {
    fn n(&self) -> usize {
        self.n
    }

    fn apply(&mut self, r: &[C64], z: &mut [C64]) -> Result<()> {
        check_dimensions(self.n, r, z)?;
        z.copy_from_slice(r);
        Ok(())
    }
}

/// Point Jacobi with stored inverse diagonal.
pub struct Jacobi {
    inverse: Vec<C64>,
}

impl Jacobi {
    /// Build the inverse diagonal of a square matrix.
    pub fn new(a: &Csr<C64>) -> Result<Self> {
        check_matrix(a)?;
        let inverse = (0..a.nrows)
            .map(|row| inverse_diagonal(a, row))
            .collect::<Result<_>>()?;
        Ok(Self { inverse })
    }
}

impl Preconditioner<C64> for Jacobi {
    fn n(&self) -> usize {
        self.inverse.len()
    }

    fn apply(&mut self, r: &[C64], z: &mut [C64]) -> Result<()> {
        check_dimensions(self.n(), r, z)?;
        par::for_each_mut(z, VEC_CHUNK, |start, chunk| {
            for ((dest, &rhs), &inverse) in chunk
                .iter_mut()
                .zip(&r[start..])
                .zip(&self.inverse[start..])
            {
                *dest = inverse * rhs;
            }
        });
        Ok(())
    }
}

struct Block {
    ids: Vec<u32>,
    factor: DenseLu,
}

enum Row {
    Diagonal(C64),
    Block { index: usize, local: usize },
}

/// Dense LU on disjoint blocks, with point Jacobi on uncovered rows.
pub struct BlockJacobi {
    rows: Vec<Row>,
    blocks: Vec<Block>,
}

impl BlockJacobi {
    /// Factor the given principal blocks. Each block must be sorted and disjoint.
    pub fn new(a: &Csr<C64>, blocks: &[Vec<u32>]) -> Result<Self> {
        check_matrix(a)?;
        let mut membership = Vec::with_capacity(a.nrows);
        membership.resize_with(a.nrows, || None);
        for (index, ids) in blocks.iter().enumerate() {
            if ids.windows(2).any(|pair| pair[0] >= pair[1])
                || ids.last().is_some_and(|&id| id as usize >= a.nrows)
            {
                return Err(FemError::Invalid(format!(
                    "invalid IDs in Jacobi block {index}"
                )));
            }
            for (local, &id) in ids.iter().enumerate() {
                if membership[id as usize]
                    .replace(Row::Block { index, local })
                    .is_some()
                {
                    return Err(FemError::Invalid(format!(
                        "overlapping Jacobi block at row {id}"
                    )));
                }
            }
        }
        let rows = membership
            .into_iter()
            .enumerate()
            .map(|(row, member)| match member {
                Some(member) => Ok(member),
                None => Ok(Row::Diagonal(inverse_diagonal(a, row)?)),
            })
            .collect::<Result<_>>()?;
        let blocks = blocks
            .iter()
            .map(|ids| {
                let len = ids
                    .len()
                    .checked_mul(ids.len())
                    .ok_or_else(|| FemError::Refused("Jacobi block size overflows usize".into()))?;
                let mut dense = Vec::new();
                dense
                    .try_reserve_exact(len)
                    .map_err(|_| FemError::Refused("cannot allocate dense Jacobi block".into()))?;
                for &i in ids {
                    for &j in ids {
                        dense.push(a.get(i as usize, j as usize));
                    }
                }
                Ok(Block {
                    ids: ids.clone(),
                    factor: DenseLu::new(ids.len(), &dense)?,
                })
            })
            .collect::<Result<_>>()?;
        Ok(Self { rows, blocks })
    }
}

impl Preconditioner<C64> for BlockJacobi {
    fn n(&self) -> usize {
        self.rows.len()
    }

    fn apply(&mut self, r: &[C64], z: &mut [C64]) -> Result<()> {
        check_dimensions(self.n(), r, z)?;
        let solutions = par::map_chunks(self.blocks.len(), 1, |range| {
            let block = &self.blocks[range.start];
            let rhs: Vec<_> = block.ids.iter().map(|&id| r[id as usize]).collect();
            let mut solution = vec![C64::zero(); rhs.len()];
            if !rhs.is_empty() {
                block.factor.solve(&rhs, &mut solution)?;
            }
            Ok(solution)
        })
        .into_iter()
        .collect::<Result<Vec<_>>>()?;
        par::for_each_mut(z, VEC_CHUNK, |start, chunk| {
            for (i, dest) in (start..).zip(chunk) {
                *dest = match self.rows[i] {
                    Row::Diagonal(inverse) => inverse * r[i],
                    Row::Block { index, local } => solutions[index][local],
                };
            }
        });
        Ok(())
    }
}
