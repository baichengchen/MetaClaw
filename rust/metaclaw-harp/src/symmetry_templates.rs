//! Exact bit-key coefficient templates with bounded regenerated signed halos.
//! Experimental only; no production certificate or large-array admission.
use crate::{
    Error,
    physical::sampler64::PhysicalSampler64,
    symmetry_point_stencil::{PointStencil, PreparedPoint},
    symmetry_storage64::{SymmetryPlan64, SymmetryStorage64},
    tiled_grid::Field,
};
#[derive(Clone, Copy)]
struct Stage {
    input: [f64; 4],
    history: [Option<u64>; 2],
}
#[derive(Clone, Copy, Debug)]
pub struct TemplateReport {
    pub unique_templates: usize,
    pub coefficient_capacity: usize,
    pub index_bytes: u64,
    pub staging_bytes: u64,
    pub retained_bytes: u64,
    pub preparation_peak_bytes: u64,
}
pub(crate) struct TemplateTiles {
    coefficients: Vec<PreparedPoint>,
    ids: [Vec<u32>; 2],
    stage: Vec<Stage>,
    report: TemplateReport,
}
fn add(a: u64, b: u64) -> Result<u64, Error> {
    a.checked_add(b).ok_or(Error::Overflow)
}
impl TemplateTiles {
    pub(crate) fn planned(
        plan: &SymmetryPlan64<'_>,
        tile: usize,
        limit: usize,
    ) -> Result<u64, Error> {
        if tile == 0 || tile > 4096 || limit == 0 || limit > 4096 {
            return Err(Error::Shape);
        }
        let count = add(plan.count(Field::Electric), plan.count(Field::Magnetic))?;
        let indices = count.checked_mul(4).ok_or(Error::Overflow)?;
        add(
            add(indices, tile as u64 * core::mem::size_of::<Stage>() as u64)?,
            limit as u64
                * (core::mem::size_of::<PreparedPoint>() + core::mem::size_of::<([u64; 23], u32)>())
                    as u64,
        )
    }
    pub(crate) fn new(
        plan: &SymmetryPlan64<'_>,
        sampler: &PhysicalSampler64<'_>,
        dt: f64,
        tile: usize,
        limit: usize,
        budget: u64,
    ) -> Result<Self, Error> {
        let planned = Self::planned(plan, tile, limit)?;
        if planned > budget.min(64 << 20) {
            return Err(Error::Shape);
        }
        let mut coefficients = Vec::new();
        coefficients
            .try_reserve_exact(limit)
            .map_err(|_| Error::Shape)?;
        let mut keys: Vec<([u64; 23], u32)> = Vec::new();
        keys.try_reserve_exact(limit).map_err(|_| Error::Shape)?;
        let mut ids: [Vec<u32>; 2] = [Vec::new(), Vec::new()];
        for f in [Field::Electric, Field::Magnetic] {
            ids[usize::from(f == Field::Magnetic)]
                .try_reserve_exact(usize::try_from(plan.count(f)).map_err(|_| Error::Overflow)?)
                .map_err(|_| Error::Shape)?;
        }
        let mut stage = Vec::new();
        stage.try_reserve_exact(tile).map_err(|_| Error::Shape)?;
        stage.resize(
            tile,
            Stage {
                input: [0.; 4],
                history: [None; 2],
            },
        );
        let index_bytes = ids.iter().map(|a| a.capacity() as u64 * 4).sum::<u64>();
        let staging_bytes = stage.capacity() as u64 * core::mem::size_of::<Stage>() as u64;
        let retained = add(
            add(index_bytes, staging_bytes)?,
            coefficients.capacity() as u64 * core::mem::size_of::<PreparedPoint>() as u64,
        )?;
        let peak = add(
            retained,
            keys.capacity() as u64 * core::mem::size_of::<([u64; 23], u32)>() as u64,
        )?;
        if peak > budget.min(64 << 20) {
            return Err(Error::Shape);
        }
        let mut scratch = PointStencil::new()?;
        for f in [Field::Electric, Field::Magnetic] {
            for i in 0..plan.count(f) {
                let (c, q) = plan.decode(f, i)?;
                let value = scratch.prepare(sampler, plan.input().profiles, dt, f, c, q)?;
                let key = value.bit_key();
                let id = match keys.binary_search_by(|v| v.0.cmp(&key)) {
                    Ok(j) => keys[j].1,
                    Err(j) => {
                        // No approximate collision merge or unbounded fallback on degeneracy.
                        if coefficients.len() >= limit {
                            #[cfg(test)]
                            eprintln!(
                                "exact template limit exhausted: limit={limit}, next unique={}, field={f:?}, representative={i}",
                                coefficients.len() + 1
                            );
                            return Err(Error::Shape);
                        }
                        let id = coefficients.len() as u32;
                        coefficients.push(value);
                        keys.insert(j, (key, id));
                        id
                    }
                };
                ids[usize::from(f == Field::Magnetic)].push(id);
            }
        }
        let report = TemplateReport {
            unique_templates: coefficients.len(),
            coefficient_capacity: coefficients.capacity(),
            index_bytes,
            staging_bytes,
            retained_bytes: retained,
            preparation_peak_bytes: peak,
        };
        Ok(Self {
            coefficients,
            ids,
            stage,
            report,
        })
    }
    pub(crate) fn report(&self) -> TemplateReport {
        self.report
    }
    pub(crate) fn half_step(
        &mut self,
        plan: &SymmetryPlan64<'_>,
        f: Field,
        dt: f64,
        state: &mut SymmetryStorage64<'_, '_>,
        scratch: &mut PointStencil,
        mut after: impl FnMut() -> Result<(), Error>,
    ) -> Result<(), Error> {
        let ids = &self.ids[usize::from(f == Field::Magnetic)];
        for start in (0..ids.len()).step_by(self.stage.len()) {
            let count = self.stage.len().min(ids.len() - start);
            for row in 0..count {
                let (c, q) = plan.decode(f, (start + row) as u64)?;
                let global = plan.grid().index(f, c, q).ok_or(Error::InvalidIndex)?;
                let mut stage = Stage {
                    input: [0.; 4],
                    history: [None; 2],
                };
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
                        stage.input[j] =
                            mapped.sign * state.indexed_field(f.opposite(), mapped.index)?;
                    }
                }
                for (t, h) in stage.history.iter_mut().enumerate() {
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
                self.stage[row] = stage;
            }
            for row in 0..count {
                let s = self.stage[row];
                let index = (start + row) as u64;
                let mut h = [0.; 2];
                for (t, i) in s.history.iter().enumerate() {
                    if let Some(i) = i {
                        h[t] = state.indexed_history(f, *i)?;
                    }
                }
                let coefficient = self
                    .coefficients
                    .get(ids[start + row] as usize)
                    .ok_or(Error::InvalidIndex)?;
                let out = scratch.apply_prepared(
                    coefficient,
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
