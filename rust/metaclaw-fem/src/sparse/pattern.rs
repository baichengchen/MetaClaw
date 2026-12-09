//! Symbolic element assembly and deterministic greedy colouring.

use super::Csr;
use super::ops::{ROW_CHUNK, check_index_capacity, check_ptr};
use crate::{FemError, Result, Scalar, par};
use std::collections::HashMap;

/// Canonical square CSR sparsity pattern.
#[derive(Clone, Debug, PartialEq)]
pub struct Pattern {
    /// Number of rows and columns.
    pub nrows: usize,
    /// CSR row offsets.
    pub indptr: Vec<usize>,
    /// Sorted column indices within each row.
    pub indices: Vec<u32>,
}

impl Pattern {
    /// Locate an entry in the column index array.
    pub fn position(&self, row: u32, col: u32) -> Option<usize> {
        let row = row as usize;
        if row >= self.nrows || col as usize >= self.nrows {
            return None;
        }
        let start = *self.indptr.get(row)?;
        let end = *self.indptr.get(row + 1)?;
        let offset = self.indices.get(start..end)?.binary_search(&col).ok()?;
        Some(start + offset)
    }

    /// Allocate a CSR matrix with explicit zeros at all pattern entries.
    pub fn to_csr_zeros<T: Scalar>(&self) -> Csr<T> {
        Csr {
            nrows: self.nrows,
            ncols: self.nrows,
            indptr: self.indptr.clone(),
            indices: self.indices.clone(),
            data: vec![T::zero(); self.nnz()],
        }
    }

    /// Number of entries in the pattern.
    pub fn nnz(&self) -> usize {
        self.indices.len()
    }
}

fn validate_elements(ndof: usize, ptr: &[usize], dofs: &[u32]) -> Result<()> {
    check_ptr(ptr, dofs.len())?;
    check_index_capacity(ndof)?;
    if dofs.iter().any(|&dof| dof as usize >= ndof) {
        return Err(FemError::Invalid("element DOF out of range".into()));
    }
    let mut seen = vec![0; ndof];
    for (element, offsets) in ptr.windows(2).enumerate() {
        let stamp = element + 1;
        for &dof in &dofs[offsets[0]..offsets[1]] {
            let last = &mut seen[dof as usize];
            if *last == stamp {
                return Err(FemError::Invalid(format!(
                    "element {element} repeats DOF {dof}"
                )));
            }
            *last = stamp;
        }
    }
    Ok(())
}

/// Build the union of dense element blocks through a counting-sort incidence.
pub fn element_pattern(ndof: usize, elem_ptr: &[usize], elem_dofs: &[u32]) -> Result<Pattern> {
    validate_elements(ndof, elem_ptr, elem_dofs)?;
    let mut incidence_ptr = vec![0; ndof + 1];
    for &dof in elem_dofs {
        incidence_ptr[dof as usize + 1] += 1;
    }
    for i in 0..ndof {
        incidence_ptr[i + 1] += incidence_ptr[i];
    }
    let mut incidence = vec![0; elem_dofs.len()];
    let mut next = incidence_ptr[..ndof].to_vec();
    for (element, offsets) in elem_ptr.windows(2).enumerate() {
        for &dof in &elem_dofs[offsets[0]..offsets[1]] {
            let dest = &mut next[dof as usize];
            incidence[*dest] = element;
            *dest += 1;
        }
    }
    let chunks = par::map_chunks(ndof, ROW_CHUNK, |rows| {
        let mut entries = Vec::new();
        let mut ends = Vec::with_capacity(rows.len());
        let mut columns = Vec::new();
        for row in rows {
            for &element in &incidence[incidence_ptr[row]..incidence_ptr[row + 1]] {
                columns.extend_from_slice(&elem_dofs[elem_ptr[element]..elem_ptr[element + 1]]);
            }
            columns.sort_unstable();
            columns.dedup();
            entries.extend_from_slice(&columns);
            columns.clear();
            ends.push(entries.len());
        }
        (ends, entries)
    });
    let mut indptr = Vec::with_capacity(ndof + 1);
    indptr.push(0);
    let mut indices = Vec::new();
    for (ends, entries) in chunks {
        let offset = indices.len();
        indptr.extend(ends.into_iter().map(|end| offset + end));
        indices.extend(entries);
    }
    Ok(Pattern {
        nrows: ndof,
        indptr,
        indices,
    })
}

/// Greedily assign each element the smallest colour available on its DOFs.
pub fn color_elements(ndof: usize, elem_ptr: &[usize], elem_dofs: &[u32]) -> Result<Vec<Vec<u32>>> {
    validate_elements(ndof, elem_ptr, elem_dofs)?;
    check_index_capacity(elem_ptr.len() - 1)?;
    let mut masks = vec![0_u64; ndof];
    let mut overflow: HashMap<u32, Vec<usize>> = HashMap::new();
    let mut forbidden = Vec::new();
    let mut colors: Vec<Vec<u32>> = Vec::new();
    for (element, offsets) in elem_ptr.windows(2).enumerate() {
        let dofs = &elem_dofs[offsets[0]..offsets[1]];
        let mask = dofs.iter().fold(0, |used, &dof| used | masks[dof as usize]);
        let color = if mask == u64::MAX {
            let stamp = element + 1;
            forbidden.resize(colors.len() - 64, 0);
            for dof in dofs {
                if let Some(used) = overflow.get(dof) {
                    for &color in used {
                        forbidden[color - 64] = stamp;
                    }
                }
            }
            64 + forbidden
                .iter()
                .position(|&seen| seen != stamp)
                .unwrap_or(forbidden.len())
        } else {
            mask.trailing_ones() as usize
        };
        if color == colors.len() {
            colors.push(Vec::new());
        }
        colors[color].push(element as u32);
        for &dof in dofs {
            if color < 64 {
                masks[dof as usize] |= 1 << color;
            } else {
                overflow.entry(dof).or_default().push(color);
            }
        }
    }
    Ok(colors)
}
