//! Explicit exact per-tile coefficient regeneration; no template fallback switch.
//! Fixed staging capacity, no full-volume coefficient or neighbor maps.
use crate::{
    Error,
    physical::sampler64::PhysicalSampler64,
    symmetry_point_stencil::{PointStencil, PreparedPoint},
    symmetry_storage64::{SymmetryPlan64, SymmetryStorage64},
    tiled_grid::Field,
};
struct Stage {
    coefficient: PreparedPoint,
    input: [f64; 4],
    history: [Option<u64>; 2],
}
pub(crate) struct StreamedTiles {
    stage: Vec<Stage>,
    tile_size: usize,
}
impl StreamedTiles {
    pub(crate) fn planned(tile_size: usize) -> Result<u64, Error> {
        if tile_size == 0 || tile_size > 4096 {
            return Err(Error::Shape);
        }
        (tile_size as u64)
            .checked_mul(core::mem::size_of::<Stage>() as u64)
            .ok_or(Error::Overflow)
    }
    pub(crate) fn new(tile_size: usize, budget: u64) -> Result<Self, Error> {
        if Self::planned(tile_size)? > budget.min(1 << 20) {
            return Err(Error::Shape);
        }
        let mut stage = Vec::new();
        stage
            .try_reserve_exact(tile_size)
            .map_err(|_| Error::Shape)?;
        let out = Self { stage, tile_size };
        if out.heap_bytes()? > budget.min(1 << 20) {
            return Err(Error::Shape);
        }
        Ok(out)
    }
    pub(crate) fn heap_bytes(&self) -> Result<u64, Error> {
        (self.stage.capacity() as u64)
            .checked_mul(core::mem::size_of::<Stage>() as u64)
            .ok_or(Error::Overflow)
    }
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn half_step(
        &mut self,
        plan: &SymmetryPlan64<'_>,
        sampler: &PhysicalSampler64<'_>,
        f: Field,
        dt: f64,
        state: &mut SymmetryStorage64<'_, '_>,
        scratch: &mut PointStencil,
        mut after: impl FnMut() -> Result<(), Error>,
    ) -> Result<(), Error> {
        let total = usize::try_from(plan.count(f)).map_err(|_| Error::Overflow)?;
        for start in (0..total).step_by(self.tile_size) {
            self.stage.clear();
            let count = self.tile_size.min(total - start);
            // Complete immutable opposite-field halo and coefficients before any write.
            for row in 0..count {
                let (c, q) = plan.decode(f, (start + row) as u64)?;
                let global = plan.grid().index(f, c, q).ok_or(Error::InvalidIndex)?;
                let mut input = [0.; 4];
                let mut history = [None; 2];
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
                        input[j] = mapped.sign * state.indexed_field(f.opposite(), mapped.index)?;
                    }
                }
                for (t, h) in history.iter_mut().enumerate() {
                    let a = if f == Field::Magnetic {
                        (c + 1 + t) % 3
                    } else {
                        3 - (0..3).filter(|&a| a != c).nth(t).unwrap() - c
                    };
                    if let Some((i, sign)) = plan.history_index(f, c, a, q)? {
                        if sign != 1. {
                            return Err(Error::InvalidCoefficient);
                        }
                        *h = Some(i);
                    }
                }
                let coefficient = scratch.prepare(sampler, plan.input().profiles, dt, f, c, q)?;
                if self.stage.len() >= self.stage.capacity() {
                    return Err(Error::Shape);
                }
                self.stage.push(Stage {
                    coefficient,
                    input,
                    history,
                });
            }
            for (row, s) in self.stage.iter().enumerate() {
                let index = (start + row) as u64;
                let mut h = [0.; 2];
                for (t, i) in s.history.iter().enumerate() {
                    if let Some(i) = i {
                        h[t] = state.indexed_history(f, *i)?;
                    }
                }
                let out = scratch.apply_prepared(
                    &s.coefficient,
                    f,
                    dt,
                    s.input,
                    state.indexed_field(f, index)?,
                    h,
                )?;
                for (t, i) in s.history.iter().enumerate() {
                    if let Some(i) = i {
                        state.set_indexed_history(f, *i, out.history[t])?;
                    } else if out.history[t] != 0. {
                        return Err(Error::InvalidCoefficient);
                    }
                }
                state.set_indexed_field(f, index, out.value)?;
                after()?;
            }
        }
        Ok(())
    }
}
