//! Bounded experimental representative tiles, not a production trajectory.
//! Cached coefficients and signed read maps; unchanged native cell arithmetic.
use crate::{
    Error,
    physical::sampler64::PhysicalSampler64,
    symmetry_point_stencil::{PointStencil, PreparedPoint},
    symmetry_storage64::{SymmetryPlan64, SymmetryStorage64},
    tiled_grid::Field,
};
struct Cell {
    coefficient: PreparedPoint,
    index: u64,
    neighbors: [Option<(u64, f64)>; 4],
    histories: [Option<u64>; 2],
}
pub(crate) struct PreparedTiles {
    cells: [Vec<Cell>; 2],
    tile_size: usize,
    halo: Vec<[f64; 4]>,
}
impl PreparedTiles {
    pub(crate) fn planned(plan: &SymmetryPlan64<'_>, tile_size: usize) -> Result<u64, Error> {
        if tile_size == 0 || tile_size > 4096 {
            return Err(Error::Shape);
        }
        plan.count(Field::Electric)
            .checked_add(plan.count(Field::Magnetic))
            .and_then(|n| n.checked_mul(core::mem::size_of::<Cell>() as u64))
            .and_then(|n| n.checked_add(tile_size as u64 * 32))
            .ok_or(Error::Overflow)
    }
    pub(crate) fn new(
        plan: &SymmetryPlan64<'_>,
        sampler: &PhysicalSampler64<'_>,
        dt: f64,
        tile_size: usize,
        budget: u64,
    ) -> Result<Self, Error> {
        if tile_size == 0
            || tile_size > 4096
            || Self::planned(plan, tile_size)? > budget.min(64 << 20)
        {
            return Err(Error::Shape);
        }
        let mut cells: [Vec<Cell>; 2] = [Vec::new(), Vec::new()];
        let mut scratch = PointStencil::new()?;
        for f in [Field::Electric, Field::Magnetic] {
            let list = &mut cells[usize::from(f == Field::Magnetic)];
            list.try_reserve_exact(usize::try_from(plan.count(f)).map_err(|_| Error::Overflow)?)
                .map_err(|_| Error::Shape)?;
            if (list.capacity() as u64)
                .checked_mul(core::mem::size_of::<Cell>() as u64)
                .ok_or(Error::Overflow)?
                > budget
            {
                return Err(Error::Shape);
            }
            for index in 0..plan.count(f) {
                let (c, q) = plan.decode(f, index)?;
                let global = plan.grid().index(f, c, q).ok_or(Error::InvalidIndex)?;
                let mut neighbors = [None; 4];
                for (j, r) in plan
                    .grid()
                    .curl_sources(f, global)
                    .ok_or(Error::InvalidIndex)?
                    .into_iter()
                    .enumerate()
                {
                    if let Some(r) = r
                        && let Some(mapped) =
                            plan.representative(f.opposite(), r.component, r.point)?
                    {
                        neighbors[j] = Some((mapped.index, mapped.sign));
                    }
                }
                let mut histories = [None; 2];
                for (t, h) in histories.iter_mut().enumerate() {
                    let axis = if f == Field::Magnetic {
                        (c + 1 + t) % 3
                    } else {
                        3 - (0..3).filter(|&a| a != c).nth(t).unwrap() - c
                    };
                    if let Some((i, sign)) = plan.history_index(f, c, axis, q)? {
                        if sign != 1. {
                            return Err(Error::Shape);
                        }
                        *h = Some(i);
                    }
                }
                list.push(Cell {
                    coefficient: scratch.prepare(sampler, plan.input().profiles, dt, f, c, q)?,
                    index,
                    neighbors,
                    histories,
                });
            }
        }
        let mut halo = Vec::new();
        halo.try_reserve_exact(tile_size)
            .map_err(|_| Error::Shape)?;
        halo.resize(tile_size, [0.; 4]);
        let out = Self {
            cells,
            tile_size,
            halo,
        };
        if out.heap_bytes()? > budget.min(64 << 20) {
            return Err(Error::Shape);
        }
        Ok(out)
    }
    pub(crate) fn heap_bytes(&self) -> Result<u64, Error> {
        self.cells
            .iter()
            .try_fold(self.halo.capacity() as u64 * 32, |n, c| {
                n.checked_add(
                    (c.capacity() as u64)
                        .checked_mul(core::mem::size_of::<Cell>() as u64)
                        .ok_or(Error::Overflow)?,
                )
                .ok_or(Error::Overflow)
            })
    }
    pub(crate) fn half_step(
        &mut self,
        f: Field,
        dt: f64,
        state: &mut SymmetryStorage64<'_, '_>,
        scratch: &mut PointStencil,
        mut after_write: impl FnMut() -> Result<(), Error>,
    ) -> Result<(), Error> {
        // Only the opposite field is read. No write in this half-step can modify a
        // neighbor input; tile order therefore cannot introduce a temporal halo lag.
        for tile in self.cells[usize::from(f == Field::Magnetic)].chunks(self.tile_size) {
            // Materialize the signed reflected halo before any tile write.
            for (row, cell) in tile.iter().enumerate() {
                self.halo[row] = [0.; 4];
                for (j, r) in cell.neighbors.iter().enumerate() {
                    if let Some((i, s)) = r {
                        self.halo[row][j] = s * state.indexed_field(f.opposite(), *i)?;
                    }
                }
            }
            for (row, cell) in tile.iter().enumerate() {
                let input = self.halo[row];
                let mut history = [0.; 2];
                for (t, i) in cell.histories.iter().enumerate() {
                    if let Some(i) = i {
                        history[t] = state.indexed_history(f, *i)?;
                    }
                }
                let out = scratch.apply_prepared(
                    &cell.coefficient,
                    f,
                    dt,
                    input,
                    state.indexed_field(f, cell.index)?,
                    history,
                )?;
                for (t, i) in cell.histories.iter().enumerate() {
                    if let Some(i) = i {
                        state.set_indexed_history(f, *i, out.history[t])?;
                    } else if out.history[t] != 0. {
                        return Err(Error::InvalidCoefficient);
                    }
                }
                state.set_indexed_field(f, cell.index, out.value)?;
                after_write()?;
            }
        }
        Ok(())
    }
}
