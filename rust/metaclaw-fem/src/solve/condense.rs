//! Static condensation of element-interior degrees of freedom.

use crate::sparse::pattern::color_elements;
use crate::{C64, FemError, Result, fem::DofMap, par, sparse::Csr};
use nalgebra::{DMatrix, DVector, Dyn, linalg::LU};
use std::mem::{size_of, size_of_val};

const CHUNK: usize = 64;
const MAX_BLOCK: usize = 512;

struct CellBlock {
    tet: usize,
    interior: Vec<u32>,
    boundary: Vec<u32>,
    lu: LU<C64, Dyn, Dyn>,
    interior_boundary: DMatrix<C64>,
    boundary_interior: DMatrix<C64>,
}

impl CellBlock {
    fn rhs(&self, b: &[C64]) -> DVector<C64> {
        DVector::from_iterator(
            self.interior.len(),
            self.interior.iter().map(|&i| b[i as usize]),
        )
    }

    fn solve(&self, rhs: &mut DVector<C64>) -> Result<()> {
        if !self.lu.solve_mut(rhs) || !all_finite(rhs.as_slice()) {
            return Err(FemError::Numerical(format!(
                "cell solve failed at tet {}",
                self.tet
            )));
        }
        Ok(())
    }

    fn schur_update(&self) -> Result<DMatrix<C64>> {
        let mut u = self.interior_boundary.clone();
        if !self.lu.solve_mut(&mut u) || !all_finite(u.as_slice()) {
            return Err(singular_block(self.tet));
        }
        Ok(&self.boundary_interior * u)
    }
}

/// Reduced system and the retained local factors for reconstructing cell unknowns.
pub struct Condensed {
    /// Global DOF of each kept (condensed-system) unknown, ascending.
    pub kept: Vec<u32>,
    /// Schur complement on kept numbering, with the pattern of the kept submatrix.
    pub schur: Csr<C64>,
    ndof: usize,
    nkept: usize,
    blocks: Vec<CellBlock>,
}

impl Condensed {
    /// Bytes in the retained element index vectors, dense blocks and LU storage.
    pub fn retained_bytes(&self) -> usize {
        self.blocks
            .iter()
            .map(|block| {
                let factors = block.lu.lu_internal();
                size_of_val(block.interior.as_slice())
                + size_of_val(block.boundary.as_slice())
                + size_of_val(factors.as_slice())
                // nalgebra allocates one pivot-pair slot for each factor row.
                + factors.nrows() * size_of::<(usize, usize)>()
                + size_of_val(block.interior_boundary.as_slice())
                + size_of_val(block.boundary_interior.as_slice())
            })
            .sum()
    }

    fn validate_rhs(&self, b: &[C64]) -> Result<()> {
        check_vector(b, self.ndof, "original right-hand side")?;
        if self.kept.len() != self.nkept
            || self.kept.last().is_some_and(|&d| d as usize >= self.ndof)
            || self.kept.windows(2).any(|pair| pair[0] >= pair[1])
            || self.blocks.iter().any(|block| {
                block
                    .interior
                    .iter()
                    .any(|d| self.kept.binary_search(d).is_ok())
            })
        {
            return Err(FemError::Invalid("invalid kept DOF numbering".into()));
        }
        Ok(())
    }
}

fn all_finite(values: &[C64]) -> bool {
    values.iter().all(|&value| value.is_finite())
}

fn check_vector(values: &[C64], len: usize, name: &str) -> Result<()> {
    if values.len() != len {
        return Err(FemError::Invalid(format!("{name} length mismatch")));
    }
    if !all_finite(values) {
        return Err(FemError::Invalid(format!("nonfinite {name}")));
    }
    Ok(())
}

fn singular_block(tet: usize) -> FemError {
    FemError::Numerical(format!("singular cell block at tet {tet}"))
}

fn cell_owner(map: &DofMap, dof: usize) -> Option<usize> {
    let (kind, entity) = map.dof_entity[dof];
    (kind == 2).then_some(entity as usize)
}

fn element_dofs(map: &DofMap) -> Result<Vec<Vec<u32>>> {
    if map.dof_entity.len() != map.ndof
        || map.elem_ptr.first() != Some(&0)
        || map.elem_ptr.last() != Some(&map.elem_dofs.len())
        || map.elem_ptr.windows(2).any(|pair| pair[0] > pair[1])
        || (!map.free.is_empty() && map.free.len() != map.ndof)
    {
        return Err(FemError::Invalid(
            "inconsistent condensation DOF map".into(),
        ));
    }

    let mut elements = Vec::with_capacity(map.elem_ptr.len() - 1);
    let mut found_cells = 0;
    for (tet, pair) in map.elem_ptr.windows(2).enumerate() {
        let mut dofs = map.elem_dofs[pair[0]..pair[1]].to_vec();
        dofs.sort_unstable();
        if dofs.last().is_some_and(|&d| d as usize >= map.ndof)
            || dofs.windows(2).any(|pair| pair[0] == pair[1])
        {
            return Err(FemError::Invalid(format!("invalid DOFs at tet {tet}")));
        }
        let mut interior = 0;
        for &dof in &dofs {
            if let Some(owner) = cell_owner(map, dof as usize) {
                if owner != tet || map.free.get(dof as usize) == Some(&false) {
                    return Err(FemError::Invalid(format!(
                        "invalid cell DOF {dof} at tet {tet}"
                    )));
                }
                interior += 1;
            }
        }
        if interior != 0 && interior.max(dofs.len() - interior) > MAX_BLOCK {
            return Err(FemError::Refused(format!(
                "element block at tet {tet} exceeds {MAX_BLOCK}"
            )));
        }
        found_cells += interior;
        elements.push(dofs);
    }
    if found_cells
        != map
            .dof_entity
            .iter()
            .filter(|&&(kind, _)| kind == 2)
            .count()
    {
        return Err(FemError::Invalid(
            "cell DOF missing from its element".into(),
        ));
    }
    Ok(elements)
}

fn restrict_and_check(
    a: &Csr<C64>,
    map: &DofMap,
    elements: &[Vec<u32>],
    kept_indices: &[Option<u32>],
    nkept: usize,
) -> Result<Csr<C64>> {
    let mut schur = Csr::zeros(nkept, nkept);
    for (row, pair) in a.indptr.windows(2).enumerate() {
        let row_owner = cell_owner(map, row);
        for p in pair[0]..pair[1] {
            let col = a.indices[p];
            let col_owner = cell_owner(map, col as usize);
            let value = a.data[p];
            if !value.is_finite() {
                if let Some(tet) = row_owner.filter(|&tet| col_owner == Some(tet)) {
                    return Err(singular_block(tet));
                }
                return Err(FemError::Invalid(
                    "nonfinite condensation matrix entry".into(),
                ));
            }
            if value != C64::ZERO
                && (row_owner.is_some_and(|tet| elements[tet].binary_search(&col).is_err())
                    || col_owner
                        .is_some_and(|tet| elements[tet].binary_search(&(row as u32)).is_err()))
            {
                return Err(FemError::Invalid(
                    "cell DOF couples outside its element".into(),
                ));
            }
            if let (Some(_), Some(j)) = (kept_indices[row], kept_indices[col as usize]) {
                schur.indices.push(j);
                schur.data.push(value);
            }
        }
        if let Some(i) = kept_indices[row] {
            schur.indptr[i as usize + 1] = schur.data.len();
        }
    }
    Ok(schur)
}

fn factor_element(
    a: &Csr<C64>,
    tet: usize,
    dofs: &[u32],
    kept_indices: &[Option<u32>],
) -> Result<Option<CellBlock>> {
    let (interior, boundary): (Vec<_>, Vec<_>) = dofs
        .iter()
        .copied()
        .partition(|&d| kept_indices[d as usize].is_none());
    if interior.is_empty() {
        return Ok(None);
    }
    let ni = interior.len();
    let nk = boundary.len();
    let lu = DMatrix::from_fn(ni, ni, |i, j| {
        a.get(interior[i] as usize, interior[j] as usize)
    })
    .lu();
    if !lu.is_invertible() || !all_finite(lu.lu_internal().as_slice()) {
        return Err(singular_block(tet));
    }
    let interior_boundary = DMatrix::from_fn(ni, nk, |i, j| {
        a.get(interior[i] as usize, boundary[j] as usize)
    });
    let boundary_interior = DMatrix::from_fn(nk, ni, |i, j| {
        a.get(boundary[i] as usize, interior[j] as usize)
    });
    Ok(Some(CellBlock {
        tet,
        interior,
        boundary: boundary
            .into_iter()
            .filter_map(|d| kept_indices[d as usize])
            .collect(),
        lu,
        interior_boundary,
        boundary_interior,
    }))
}

fn subtract_updates(schur: &mut Csr<C64>, blocks: &[CellBlock]) -> Result<()> {
    if blocks.is_empty() {
        return Ok(());
    }
    let mut ptr = vec![0];
    let mut dofs = Vec::new();
    for block in blocks {
        dofs.extend_from_slice(&block.boundary);
        ptr.push(dofs.len());
    }
    for color in color_elements(schur.nrows, &ptr, &dofs)? {
        let chunks = par::map_chunks(color.len(), CHUNK, |range| {
            color[range]
                .iter()
                .map(|&e| blocks[e as usize].schur_update())
                .collect::<Result<Vec<_>>>()
        });
        let mut elements = color.iter();
        for chunk in chunks {
            for (update, &e) in chunk?.into_iter().zip(elements.by_ref()) {
                apply_update(schur, &blocks[e as usize], &update)?;
            }
        }
    }
    Ok(())
}

fn apply_update(schur: &mut Csr<C64>, block: &CellBlock, update: &DMatrix<C64>) -> Result<()> {
    for (i, &row) in block.boundary.iter().enumerate() {
        let row = row as usize;
        let start = schur.indptr[row];
        let columns = &schur.indices[start..schur.indptr[row + 1]];
        for (j, &col) in block.boundary.iter().enumerate() {
            let delta = update[(i, j)];
            if delta == C64::ZERO {
                continue;
            }
            let offset = columns.binary_search(&col).map_err(|_| {
                FemError::Invalid(format!(
                    "Schur update at tet {} requires fill outside A_KK",
                    block.tet
                ))
            })?;
            let entry = &mut schur.data[start + offset];
            *entry -= delta;
            if !entry.is_finite() {
                return Err(FemError::Numerical(format!(
                    "nonfinite Schur entry at tet {}",
                    block.tet
                )));
            }
        }
    }
    Ok(())
}

/// Eliminate cell DOFs from the square CSR matrix using the element DOF map.
/// The kept submatrix must contain the pattern needed for the Schur updates.
pub fn condense(a: &Csr<C64>, map: &DofMap, threads: usize) -> Result<Condensed> {
    par::with_threads(threads, || {
        if a.nrows != a.ncols
            || a.nrows != map.ndof
            || u32::try_from(map.ndof.saturating_sub(1)).is_err()
        {
            return Err(FemError::Invalid(
                "condensation matrix and DOF dimension mismatch".into(),
            ));
        }
        a.validate()?;
        let elements = element_dofs(map)?;
        let mut kept = Vec::new();
        let kept_indices: Vec<_> = (0..map.ndof)
            .map(|d| {
                if cell_owner(map, d).is_some() {
                    return None;
                }
                let k = kept.len() as u32;
                kept.push(d as u32);
                Some(k)
            })
            .collect();
        let nkept = kept.len();
        let mut schur = restrict_and_check(a, map, &elements, &kept_indices, nkept)?;
        let chunks = par::map_chunks(elements.len(), CHUNK, |range| {
            range
                .filter_map(|e| factor_element(a, e, &elements[e], &kept_indices).transpose())
                .collect::<Result<Vec<_>>>()
        });
        let mut blocks = Vec::new();
        for chunk in chunks {
            blocks.extend(chunk?);
        }
        subtract_updates(&mut schur, &blocks)?;
        Ok(Condensed {
            kept,
            schur,
            ndof: map.ndof,
            nkept,
            blocks,
        })
    })?
}

/// Reduce an original RHS to the retained Schur system's numbering.
pub fn condense_rhs(c: &Condensed, b: &[C64], threads: usize) -> Result<Vec<C64>> {
    par::with_threads(threads, || {
        c.validate_rhs(b)?;
        let mut reduced: Vec<_> = c.kept.iter().map(|&d| b[d as usize]).collect();
        let chunks = par::map_chunks(c.blocks.len(), CHUNK, |range| {
            c.blocks[range]
                .iter()
                .map(|block| {
                    let mut rhs = block.rhs(b);
                    block.solve(&mut rhs)?;
                    Ok(&block.boundary_interior * rhs)
                })
                .collect::<Result<Vec<_>>>()
        });
        let mut blocks = c.blocks.iter();
        for chunk in chunks {
            for (update, block) in chunk?.into_iter().zip(blocks.by_ref()) {
                for (&k, delta) in block.boundary.iter().zip(update.iter()) {
                    reduced[k as usize] -= delta;
                }
            }
        }
        if !all_finite(&reduced) {
            return Err(FemError::Numerical(
                "nonfinite condensed right-hand side".into(),
            ));
        }
        Ok(reduced)
    })?
}

/// Reconstruct an original-system solution from its RHS and the kept solution.
pub fn reconstruct(c: &Condensed, b: &[C64], x_kept: &[C64], threads: usize) -> Result<Vec<C64>> {
    par::with_threads(threads, || {
        c.validate_rhs(b)?;
        check_vector(x_kept, c.nkept, "kept solution")?;
        let mut x = vec![C64::ZERO; c.ndof];
        for (&d, &value) in c.kept.iter().zip(x_kept) {
            x[d as usize] = value;
        }
        let chunks = par::map_chunks(c.blocks.len(), CHUNK, |range| {
            c.blocks[range]
                .iter()
                .map(|block| {
                    let local_x = DVector::from_iterator(
                        block.boundary.len(),
                        block.boundary.iter().map(|&k| x_kept[k as usize]),
                    );
                    let mut rhs = block.rhs(b) - &block.interior_boundary * local_x;
                    block.solve(&mut rhs)?;
                    Ok(rhs)
                })
                .collect::<Result<Vec<_>>>()
        });
        let mut blocks = c.blocks.iter();
        for chunk in chunks {
            for (local_x, block) in chunk?.into_iter().zip(blocks.by_ref()) {
                for (&d, &value) in block.interior.iter().zip(local_x.iter()) {
                    x[d as usize] = value;
                }
            }
        }
        Ok(x)
    })?
}

/// Compute the relative residual ||A x - b|| / ||b|| using the original equation.
/// A zero original RHS is refused because the relative residual is undefined.
pub fn original_residual(a: &Csr<C64>, x: &[C64], b: &[C64]) -> Result<f64> {
    if a.nrows != a.ncols {
        return Err(FemError::Invalid(
            "original equation matrix must be square".into(),
        ));
    }
    check_vector(x, a.ncols, "original solution")?;
    check_vector(b, a.nrows, "original right-hand side")?;
    if !a.all_finite() {
        return Err(FemError::Invalid("nonfinite original matrix entry".into()));
    }
    let max_component = |values: &[C64]| {
        values
            .iter()
            .fold(0.0_f64, |s, z| s.max(z.re.abs()).max(z.im.abs()))
    };
    let b_scale = max_component(b);
    if b_scale == 0.0 {
        return Err(FemError::Refused("zero original right-hand side".into()));
    }
    let mut residual = vec![C64::ZERO; b.len()];
    a.matvec(x, &mut residual)?;
    for (ri, bi) in residual.iter_mut().zip(b) {
        *ri -= bi;
    }
    let scale = b_scale.max(max_component(&residual));
    let scaled_norm = |values: &[C64]| {
        values.iter().fold(0.0_f64, |norm, z| {
            norm.hypot(z.re / scale).hypot(z.im / scale)
        })
    };
    let relative = scaled_norm(&residual) / scaled_norm(b);
    if !all_finite(&residual) || !relative.is_finite() {
        return Err(FemError::Numerical(
            "nonfinite original relative residual".into(),
        ));
    }
    Ok(relative)
}
