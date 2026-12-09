//! Bounded resident FP64 transport with u64 global addresses.
//! This is storage/phase infrastructure, not a physical solver or out-of-core
//! backend. No scene gates change. Physics, CPML and observations remain caller
//! responsibilities. No narrowing of field values occurs.
use crate::{
    Error,
    tiled_grid::{Bounds64, Field, GlobalYee64, Sample64, TilePlan64},
};

/// Segmented FP64 field/history/metric array. `64` describes both explicit
/// value precision and global addressing here; every segment has bounded size.
pub struct FieldStorage64 {
    len: u64,
    segment: u64,
    chunks: Vec<Vec<f64>>,
    bytes: u64,
}
impl FieldStorage64 {
    pub fn required_bytes(len: u64, segment: u64) -> Result<u64, Error> {
        if segment == 0 {
            return Err(Error::Shape);
        }
        let chunks = len.div_ceil(segment);
        len.checked_mul(8)
            .and_then(|n| {
                chunks
                    .checked_mul(core::mem::size_of::<Vec<f64>>() as u64)
                    .and_then(|m| n.checked_add(m))
            })
            .ok_or(Error::Overflow)
    }
    pub fn zeroed(len: u64, segment: u64, budget: u64) -> Result<Self, Error> {
        if Self::required_bytes(len, segment)? > budget {
            return Err(Error::Shape);
        }
        let n = usize::try_from(len.div_ceil(segment)).map_err(|_| Error::Overflow)?;
        let mut chunks = Vec::new();
        chunks.try_reserve_exact(n).map_err(|_| Error::Shape)?;
        let mut bytes = (chunks.capacity() as u64)
            .checked_mul(core::mem::size_of::<Vec<f64>>() as u64)
            .ok_or(Error::Overflow)?;
        let mut remaining = len;
        while remaining != 0 {
            let size = remaining.min(segment);
            let mut chunk = Vec::new();
            chunk
                .try_reserve_exact(usize::try_from(size).map_err(|_| Error::Overflow)?)
                .map_err(|_| Error::Shape)?;
            bytes = bytes
                .checked_add(
                    (chunk.capacity() as u64)
                        .checked_mul(8)
                        .ok_or(Error::Overflow)?,
                )
                .ok_or(Error::Overflow)?;
            if bytes > budget {
                return Err(Error::Shape);
            }
            chunk.resize(size as usize, 0.0);
            chunks.push(chunk);
            remaining -= size;
        }
        Ok(Self {
            len,
            segment,
            chunks,
            bytes,
        })
    }
    pub const fn segment_size(&self) -> u64 {
        self.segment
    }
    pub const fn len(&self) -> u64 {
        self.len
    }
    pub const fn is_empty(&self) -> bool {
        self.len == 0
    }
    pub const fn allocated_bytes(&self) -> u64 {
        self.bytes
    }
    pub fn get(&self, index: u64) -> Result<f64, Error> {
        if index >= self.len {
            return Err(Error::InvalidIndex);
        }
        self.chunks
            .get(usize::try_from(index / self.segment).map_err(|_| Error::Overflow)?)
            .and_then(|s| s.get((index % self.segment) as usize))
            .copied()
            .ok_or(Error::InvalidIndex)
    }
    /// Exact logical row copy, split only at storage segment seams.
    pub(crate) fn copy_to_slice(&self, start: u64, output: &mut [f64]) -> Result<(), Error> {
        let end = start
            .checked_add(output.len() as u64)
            .ok_or(Error::Overflow)?;
        if end > self.len {
            return Err(Error::InvalidIndex);
        }
        let mut index = start;
        let mut done = 0;
        while done < output.len() {
            let chunk = &self.chunks[(index / self.segment) as usize];
            let offset = (index % self.segment) as usize;
            let n = (chunk.len() - offset).min(output.len() - done);
            output[done..done + n].copy_from_slice(&chunk[offset..offset + n]);
            done += n;
            index += n as u64;
        }
        Ok(())
    }
    /// Entire range and finite source validated before any mutation.
    pub(crate) fn copy_from_slice(&mut self, start: u64, input: &[f64]) -> Result<(), Error> {
        let end = start
            .checked_add(input.len() as u64)
            .ok_or(Error::Overflow)?;
        if end > self.len {
            return Err(Error::InvalidIndex);
        }
        if input.iter().any(|x| !x.is_finite()) {
            return Err(Error::NonFinite);
        }
        let mut index = start;
        let mut done = 0;
        while done < input.len() {
            let chunk = &mut self.chunks[(index / self.segment) as usize];
            let offset = (index % self.segment) as usize;
            let n = (chunk.len() - offset).min(input.len() - done);
            chunk[offset..offset + n].copy_from_slice(&input[done..done + n]);
            done += n;
            index += n as u64;
        }
        Ok(())
    }
    pub fn set(&mut self, index: u64, value: f64) -> Result<(), Error> {
        if !value.is_finite() {
            return Err(Error::NonFinite);
        }
        if index >= self.len {
            return Err(Error::InvalidIndex);
        }
        *self
            .chunks
            .get_mut(usize::try_from(index / self.segment).map_err(|_| Error::Overflow)?)
            .and_then(|s| s.get_mut((index % self.segment) as usize))
            .ok_or(Error::InvalidIndex)? = value;
        Ok(())
    }
}
/// Exclusive global-address view. Rust borrows enforce disjoint worker writes.
pub struct FieldSliceMut64<'a> {
    start: u64,
    end: u64,
    pieces: Vec<(u64, &'a mut [f64])>,
}
impl FieldSliceMut64<'_> {
    pub fn get(&self, index: u64) -> Result<f64, Error> {
        if index < self.start || index >= self.end {
            return Err(Error::InvalidIndex);
        }
        for (start, values) in &self.pieces {
            if index >= *start && index - *start < values.len() as u64 {
                return Ok(values[(index - *start) as usize]);
            }
        }
        Err(Error::InvalidIndex)
    }
    pub fn set(&mut self, index: u64, value: f64) -> Result<(), Error> {
        if !value.is_finite() {
            return Err(Error::NonFinite);
        }
        if index < self.start || index >= self.end {
            return Err(Error::InvalidIndex);
        }
        for (start, values) in &mut self.pieces {
            if index >= *start && index - *start < values.len() as u64 {
                values[(index - *start) as usize] = value;
                return Ok(());
            }
        }
        Err(Error::InvalidIndex)
    }
}
impl FieldStorage64 {
    /// Reserve all view metadata before borrowing or modifying field values.
    /// Sorted non-overlapping half-open ranges may leave unowned gaps.
    pub fn split_mut<'a>(
        &'a mut self,
        ranges: &[[u64; 2]],
        budget: u64,
    ) -> Result<Vec<FieldSliceMut64<'a>>, Error> {
        let mut previous = 0;
        let mut bytes = (ranges.len() as u64)
            .checked_mul(core::mem::size_of::<FieldSliceMut64>() as u64)
            .ok_or(Error::Overflow)?;
        for &[start, end] in ranges {
            if start < previous || start >= end || end > self.len {
                return Err(Error::InvalidIndex);
            }
            previous = end;
            let pieces = (end - 1) / self.segment - start / self.segment + 1;
            bytes = bytes
                .checked_add(
                    pieces
                        .checked_mul(core::mem::size_of::<(u64, &mut [f64])>() as u64)
                        .ok_or(Error::Overflow)?,
                )
                .ok_or(Error::Overflow)?;
        }
        if bytes > budget {
            return Err(Error::Shape);
        }
        let mut views = Vec::new();
        views
            .try_reserve_exact(ranges.len())
            .map_err(|_| Error::Shape)?;
        let mut actual = views.capacity() as u64 * core::mem::size_of::<FieldSliceMut64>() as u64;
        for &[start, end] in ranges {
            let count = usize::try_from((end - 1) / self.segment - start / self.segment + 1)
                .map_err(|_| Error::Overflow)?;
            let mut pieces = Vec::new();
            pieces.try_reserve_exact(count).map_err(|_| Error::Shape)?;
            actual = actual
                .checked_add(
                    pieces.capacity() as u64 * core::mem::size_of::<(u64, &mut [f64])>() as u64,
                )
                .ok_or(Error::Overflow)?;
            if actual > budget {
                return Err(Error::Shape);
            }
            views.push(FieldSliceMut64 { start, end, pieces });
        }
        for (ci, chunk) in self.chunks.iter_mut().enumerate() {
            let mut cursor = ci as u64 * self.segment;
            let stop = cursor + chunk.len() as u64;
            let mut tail = chunk.as_mut_slice();
            for view in &mut views {
                let lo = view.start.max(cursor);
                let hi = view.end.min(stop);
                if lo >= hi {
                    continue;
                }
                let (_, rest) = tail.split_at_mut((lo - cursor) as usize);
                let (owned, rest) = rest.split_at_mut((hi - lo) as usize);
                view.pieces.push((lo, owned));
                tail = rest;
                cursor = hi;
            }
        }
        Ok(views)
    }
}
#[cfg(test)]
mod ownership_tests {
    use super::*;
    #[test]
    fn disjoint_segment_seams_and_parallel_writes() {
        let mut storage = FieldStorage64::zeroed(31, 7, 4096).unwrap();
        let views = storage
            .split_mut(&[[1, 9], [11, 22], [22, 31]], 4096)
            .unwrap();
        std::thread::scope(|scope| {
            for mut view in views {
                scope.spawn(move || {
                    for i in view.start..view.end {
                        view.set(i, i as f64 + 0.5).unwrap();
                    }
                    assert!(view.set(view.end, 1.0).is_err());
                });
            }
        });
        for i in 0..31 {
            assert_eq!(
                storage.get(i).unwrap(),
                if i == 0 || i == 9 || i == 10 {
                    0.0
                } else {
                    i as f64 + 0.5
                }
            );
        }
        assert!(storage.split_mut(&[[0, 10], [9, 11]], 4096).is_err());
        assert!(storage.split_mut(&[[0, 31]], 0).is_err());
        assert_eq!(storage.get(30).unwrap(), 30.5);
    }
}
struct Block {
    bounds: Bounds64,
    values: Vec<f64>,
    metrics: Vec<f64>,
}
/// Immutable copied opposite-field halo. Missing *global* samples are zero;
/// a missing sample inside the global grid is an error, never a seam boundary.
pub struct Halo64 {
    grid: GlobalYee64,
    field: Field,
    blocks: [Block; 3],
}
impl Halo64 {
    fn address(&self, sample: Sample64) -> Result<(usize, usize), Error> {
        if self.grid.index(self.field, sample.component, sample.point) != Some(sample.index) {
            return Err(Error::InvalidIndex);
        }
        let b = self
            .blocks
            .get(sample.component)
            .ok_or(Error::InvalidIndex)?;
        if !b.bounds.contains(sample.point) {
            return Err(Error::InvalidIndex);
        }
        let q: [u64; 3] = core::array::from_fn(|a| sample.point[a] - b.bounds.start[a]);
        let d: [u64; 3] = core::array::from_fn(|a| b.bounds.end[a] - b.bounds.start[a]);
        Ok((
            sample.component,
            usize::try_from((q[0] * d[1] + q[1]) * d[2] + q[2]).map_err(|_| Error::Overflow)?,
        ))
    }
    pub fn get(&self, sample: Option<Sample64>) -> Result<f64, Error> {
        let Some(sample) = sample else {
            return Ok(0.);
        };
        let (c, i) = self.address(sample)?;
        self.blocks[c]
            .values
            .get(i)
            .copied()
            .ok_or(Error::InvalidIndex)
    }
    /// Exact copied field and tile-local material metric, with one address check.
    pub fn get_with_metric(&self, sample: Option<Sample64>) -> Result<[f64; 2], Error> {
        let Some(sample) = sample else {
            return Ok([0.; 2]);
        };
        let (c, i) = self.address(sample)?;
        Ok([
            *self.blocks[c].values.get(i).ok_or(Error::InvalidIndex)?,
            *self.blocks[c].metrics.get(i).ok_or(Error::InvalidIndex)?,
        ])
    }
}
fn each(b: Bounds64, mut action: impl FnMut([u64; 3]) -> Result<(), Error>) -> Result<(), Error> {
    for x in b.start[0]..b.end[0] {
        for y in b.start[1]..b.end[1] {
            for z in b.start[2]..b.end[2] {
                action([x, y, z])?;
            }
        }
    }
    Ok(())
}
/// Resident storage with exact half-step fencing. H reads old E for all tiles,
/// then E reads newly completed H for all tiles. No parallel/GPU/file backend.
/// A callback error poisons this instance: partial output must not be resumed.
/// The callback must implement the caller's physics; this is not a solver.
pub struct FieldTransport64 {
    identity: u64,
    generation: u64,
    plan: TilePlan64,
    electric: FieldStorage64,
    magnetic: FieldStorage64,
    halo: Halo64,
    next: Field,
    completed: u64,
    poisoned: bool,
    halo_bytes: u64,
    metric_cache: bool,
}
impl FieldTransport64 {
    pub fn zeroed(
        plan: TilePlan64,
        segment: u64,
        field_budget: u64,
        halo_budget: u64,
    ) -> Result<Self, Error> {
        Self::prepare(plan, segment, field_budget, halo_budget, false)
    }
    /// Reserve an additional scalar metric per halo node. No global metric arrays.
    pub fn zeroed_with_metric_cache(
        plan: TilePlan64,
        segment: u64,
        field_budget: u64,
        halo_budget: u64,
    ) -> Result<Self, Error> {
        Self::prepare(plan, segment, field_budget, halo_budget, true)
    }
    fn prepare(
        plan: TilePlan64,
        segment: u64,
        field_budget: u64,
        halo_budget: u64,
        metric_cache: bool,
    ) -> Result<Self, Error> {
        let g = plan.grid();
        let ebytes = FieldStorage64::required_bytes(g.count(Field::Electric), segment)?;
        let hbytes = FieldStorage64::required_bytes(g.count(Field::Magnetic), segment)?;
        if ebytes.checked_add(hbytes).ok_or(Error::Overflow)? > field_budget {
            return Err(Error::Shape);
        }
        // Halo capacity is bounded analytically, without scanning billions of tiles.
        let first = plan.tile(0).ok_or(Error::InvalidGrid)?;
        let mut capacities = [0u64; 3];
        for field in [Field::Electric, Field::Magnetic] {
            for (c, cap) in capacities.iter_mut().enumerate() {
                let dims = g.dims(field, c).ok_or(Error::InvalidIndex)?;
                let n = (0..3).try_fold(1u64, |n, a| {
                    n.checked_mul(
                        dims[a].min((first.cells.end[a] - first.cells.start[a]).saturating_add(2)),
                    )
                    .ok_or(Error::Overflow)
                })?;
                *cap = (*cap).max(n);
            }
        }
        let requested = capacities
            .iter()
            .try_fold(0u64, |n, &c| n.checked_add(c).ok_or(Error::Overflow))?
            .checked_mul(if metric_cache { 16 } else { 8 })
            .ok_or(Error::Overflow)?;
        if requested > halo_budget {
            return Err(Error::Shape);
        }
        let mut blocks = core::array::from_fn(|_| Block {
            bounds: Bounds64 {
                start: [0; 3],
                end: [0; 3],
            },
            values: Vec::new(),
            metrics: Vec::new(),
        });
        let mut halo_bytes = 0u64;
        for (b, &capacity) in blocks.iter_mut().zip(&capacities) {
            b.values
                .try_reserve_exact(usize::try_from(capacity).map_err(|_| Error::Overflow)?)
                .map_err(|_| Error::Shape)?;
            if metric_cache {
                b.metrics
                    .try_reserve_exact(usize::try_from(capacity).map_err(|_| Error::Overflow)?)
                    .map_err(|_| Error::Shape)?;
            }
            halo_bytes = halo_bytes
                .checked_add(
                    ((b.values.capacity() + b.metrics.capacity()) as u64)
                        .checked_mul(8)
                        .ok_or(Error::Overflow)?,
                )
                .ok_or(Error::Overflow)?;
        }
        if halo_bytes > halo_budget {
            return Err(Error::Shape);
        }
        let electric =
            FieldStorage64::zeroed(g.count(Field::Electric), segment, field_budget - hbytes)?;
        let magnetic = FieldStorage64::zeroed(
            g.count(Field::Magnetic),
            segment,
            field_budget - electric.allocated_bytes(),
        )?;
        Ok(Self {
            identity: new_identity64()?,
            generation: 0,
            plan,
            electric,
            magnetic,
            halo: Halo64 {
                grid: g,
                field: Field::Electric,
                blocks,
            },
            next: Field::Magnetic,
            completed: 0,
            poisoned: false,
            halo_bytes,
            metric_cache,
        })
    }
    pub(crate) fn provenance_token(&self) -> (u64, u64) {
        (self.identity, self.generation)
    }
    fn mark_mutation(&mut self) -> Result<(), Error> {
        self.generation = self.generation.checked_add(1).ok_or(Error::Overflow)?;
        Ok(())
    }
    pub fn field(&self, field: Field) -> &FieldStorage64 {
        match field {
            Field::Electric => &self.electric,
            Field::Magnetic => &self.magnetic,
        }
    }
    pub fn initialize(&mut self, field: Field, index: u64, value: f64) -> Result<(), Error> {
        if self.completed != 0 || self.next != Field::Magnetic || self.poisoned {
            return Err(Error::InvalidClock);
        }
        self.mark_mutation()?;
        match field {
            Field::Electric => self.electric.set(index, value),
            Field::Magnetic => self.magnetic.set(index, value),
        }
    }
    /// Apply sparse source corrections only after the matching global halfstep.
    /// Validate every correction and resulting value before changing any field.
    /// Entries must be strictly increasing, preventing ambiguous duplicates.
    pub fn add_after_half_step(
        &mut self,
        field: Field,
        entries: &[(u64, f64)],
    ) -> Result<(), Error> {
        if self.poisoned || self.next != field.opposite() {
            return Err(Error::InvalidClock);
        }
        self.mark_mutation()?;
        let output = match field {
            Field::Electric => &mut self.electric,
            Field::Magnetic => &mut self.magnetic,
        };
        for (j, &(index, delta)) in entries.iter().enumerate() {
            if j != 0 && entries[j - 1].0 >= index {
                return Err(Error::DuplicateIndex);
            }
            if !delta.is_finite() || !(output.get(index)? + delta).is_finite() {
                return Err(Error::NonFinite);
            }
        }
        for &(index, delta) in entries {
            output.set(index, output.get(index)? + delta)?;
        }
        Ok(())
    }
    pub const fn completed_steps(&self) -> u64 {
        self.completed
    }
    pub fn at_full_step(&self) -> bool {
        !self.poisoned && self.next == Field::Magnetic
    }
    pub fn invalidate(&mut self) {
        self.poisoned = true;
    }
    pub const fn is_poisoned(&self) -> bool {
        self.poisoned
    }
    pub const fn halo_bytes(&self) -> u64 {
        self.halo_bytes
    }
    pub fn half_step(
        &mut self,
        field: Field,
        update: impl FnMut(u64, usize, [u64; 3], f64, &Halo64) -> Result<f64, Error>,
    ) -> Result<(), Error> {
        self.run(
            field,
            None::<fn(Field, usize, [u64; 3]) -> Result<f64, Error>>,
            update,
        )
    }
    pub fn half_step_with_metrics(
        &mut self,
        field: Field,
        metric: impl FnMut(Field, usize, [u64; 3]) -> Result<f64, Error>,
        update: impl FnMut(u64, usize, [u64; 3], f64, &Halo64) -> Result<f64, Error>,
    ) -> Result<(), Error> {
        if !self.metric_cache {
            return Err(Error::InvalidCoefficient);
        }
        self.run(field, Some(metric), update)
    }
    fn run(
        &mut self,
        field: Field,
        mut metric: Option<impl FnMut(Field, usize, [u64; 3]) -> Result<f64, Error>>,
        mut update: impl FnMut(u64, usize, [u64; 3], f64, &Halo64) -> Result<f64, Error>,
    ) -> Result<(), Error> {
        if self.poisoned || field != self.next || self.completed == u64::MAX {
            return Err(Error::InvalidClock);
        }
        self.mark_mutation()?;
        self.poisoned = true;
        let grid = self.plan.grid();
        let (input, output) = match field {
            Field::Electric => (&self.magnetic, &mut self.electric),
            Field::Magnetic => (&self.electric, &mut self.magnetic),
        };
        self.halo.field = field.opposite();
        for tile in 0..self.plan.count() {
            for c in 0..3 {
                let b = &mut self.halo.blocks[c];
                b.bounds = self
                    .plan
                    .read_halo(tile, field.opposite(), c)
                    .ok_or(Error::InvalidIndex)?;
                if b.bounds.count()? > b.values.capacity() as u64 {
                    return Err(Error::Shape);
                }
                b.values.clear();
                b.metrics.clear();
                if metric.is_some() && b.bounds.count()? > b.metrics.capacity() as u64 {
                    return Err(Error::Shape);
                }
                each(b.bounds, |q| {
                    if let Some(sample) = metric.as_mut() {
                        let value = sample(field.opposite(), c, q)?;
                        if !value.is_finite() {
                            return Err(Error::NonFinite);
                        }
                        b.metrics.push(value);
                    }

                    b.values.push(
                        input.get(
                            grid.index(field.opposite(), c, q)
                                .ok_or(Error::InvalidIndex)?,
                        )?,
                    );
                    Ok(())
                })?;
            }
            for c in 0..3 {
                each(
                    self.plan.owned(tile, field, c).ok_or(Error::InvalidIndex)?,
                    |q| {
                        let index = grid.index(field, c, q).ok_or(Error::InvalidIndex)?;
                        let value = update(index, c, q, output.get(index)?, &self.halo)?;
                        output.set(index, value)
                    },
                )?;
            }
        }
        if field == Field::Electric {
            self.completed += 1;
        }
        self.next = field.opposite();
        self.poisoned = false;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn metric_cache_is_budgeted_and_samples_each_halo_node_once() {
        let g = GlobalYee64::new([7, 5, 9]).unwrap();
        let plan = TilePlan64::new(g, [3, 4, 2]).unwrap();
        let plain = FieldTransport64::zeroed(plan, 17, 1_000_000, 1_000_000).unwrap();
        let allowance = plain.halo_bytes();
        assert!(
            FieldTransport64::zeroed_with_metric_cache(plan, 17, 1_000_000, allowance).is_err()
        );
        let mut cached =
            FieldTransport64::zeroed_with_metric_cache(plan, 17, 1_000_000, 2 * allowance).unwrap();
        for i in 0..g.count(Field::Electric) {
            cached
                .initialize(Field::Electric, i, 0.25 + i as f64)
                .unwrap();
        }
        let mut calls = 0u64;
        cached
            .half_step_with_metrics(
                Field::Magnetic,
                |field, c, q| {
                    calls += 1;
                    Ok(0.5 + g.index(field, c, q).unwrap() as f64)
                },
                |i, _, _, old, halo| {
                    for sample in g
                        .curl_sources(Field::Magnetic, i)
                        .unwrap()
                        .into_iter()
                        .flatten()
                    {
                        let pair = halo.get_with_metric(Some(sample))?;
                        assert_eq!(
                            pair,
                            [0.25 + sample.index as f64, 0.5 + sample.index as f64]
                        );
                    }
                    Ok(old)
                },
            )
            .unwrap();
        let mut expected = 0;
        for tile in 0..plan.count() {
            for c in 0..3 {
                expected += plan
                    .read_halo(tile, Field::Electric, c)
                    .unwrap()
                    .count()
                    .unwrap();
            }
        }
        assert_eq!(calls, expected);
        assert!(
            cached
                .half_step_with_metrics(
                    Field::Electric,
                    |_, _, _| Ok(f64::NAN),
                    |_, _, _, v, _| Ok(v)
                )
                .is_err()
        );
        assert!(cached.is_poisoned());
    }
    #[test]
    fn storage_segment_edges_budget_and_precision() {
        let mut a = FieldStorage64::zeroed(19, 7, 1000).unwrap();
        let precise = 1.0 + 2f64.powi(-40);
        for i in 0..19 {
            a.set(i, precise + i as f64).unwrap();
        }
        for i in 0..19 {
            assert_eq!(a.get(i).unwrap().to_bits(), (precise + i as f64).to_bits());
        }
        assert!(a.set(19, 0.).is_err());
        assert!(a.set(0, f64::NAN).is_err());
        assert!(FieldStorage64::zeroed(u32::MAX as u64 + 10, 1024, 1024).is_err());
        assert!(FieldStorage64::required_bytes(u64::MAX, 1).is_err());
        assert!(FieldStorage64::zeroed(3, 0, 1000).is_err());
    }
    #[test]
    fn transport_curl_parity_fences_and_failure_poisoning() {
        let g = GlobalYee64::new([5, 7, 6]).unwrap();
        for extent in [[1; 3], [3, 4, 2], [30; 3]] {
            let plan = TilePlan64::new(g, extent).unwrap();
            let mut t = FieldTransport64::zeroed(plan, 17, 1_000_000, 1_000_000).unwrap();
            let mut e: Vec<f64> = (0..g.count(Field::Electric))
                .map(|i| (i as f64 * 0.01).sin())
                .collect();
            let mut h: Vec<f64> = (0..g.count(Field::Magnetic))
                .map(|i| (i as f64 * 0.02).cos())
                .collect();
            for f in [Field::Electric, Field::Magnetic] {
                let a = if f == Field::Electric { &e } else { &h };
                for (i, &v) in a.iter().enumerate() {
                    t.initialize(f, i as u64, v).unwrap();
                }
            }
            assert!(t.half_step(Field::Electric, |_, _, _, v, _| Ok(v)).is_err());
            for _ in 0..4 {
                for field in [Field::Magnetic, Field::Electric] {
                    let (input, output) = if field == Field::Magnetic {
                        (&e, &mut h)
                    } else {
                        (&h, &mut e)
                    };
                    // A deterministic four-neighbor stencil tests transport only.
                    // This is deliberately not advertised as Maxwell physics.
                    for (i, v) in output.iter_mut().enumerate() {
                        let reads = g.curl_sources(field, i as u64).unwrap();
                        let r = reads.map(|s| s.map(|s| input[s.index as usize]).unwrap_or(0.));
                        *v += 0.01 * ((r[0] - r[1]) - (r[2] - r[3]));
                    }
                    t.half_step(field, |i, _, _, old, halo| {
                        let reads = g.curl_sources(field, i).unwrap();
                        let mut r = [0.; 4];
                        for j in 0..4 {
                            r[j] = halo.get(reads[j])?;
                        }
                        Ok(old + 0.01 * ((r[0] - r[1]) - (r[2] - r[3])))
                    })
                    .unwrap();
                    for (i, &v) in output.iter().enumerate() {
                        assert_eq!(t.field(field).get(i as u64).unwrap().to_bits(), v.to_bits());
                    }
                }
            }
            assert_eq!(t.completed_steps(), 4);
            assert!(t.initialize(Field::Electric, 0, 0.).is_err());
            assert!(
                t.half_step(Field::Magnetic, |_, _, _, _, _| Err(Error::NonFinite))
                    .is_err()
            );
            assert!(t.is_poisoned());
            assert!(t.half_step(Field::Magnetic, |_, _, _, v, _| Ok(v)).is_err());
        }
    }
    #[test]
    fn transport_matches_native_fp64_yee_and_dense_cpml() {
        use crate::{
            Layout,
            float64::{Coefficients, update_e_cell, update_h_cell},
        };
        let l = Layout::new([5, 7, 6]).unwrap();
        let g = GlobalYee64::new([5, 7, 6]).unwrap();
        let ne = l.count(true);
        let nh = l.count(false);
        let widths: Vec<f64> = (0..18).map(|i| 0.8 + (i % 4) as f64 * 0.1).collect();
        let ie: Vec<f64> = (0..ne).map(|i| 0.9 + (i % 5) as f64 * 0.01).collect();
        let sh: Vec<f64> = (0..nh).map(|i| 0.7 + (i % 7) as f64 * 0.01).collect();
        let ca = vec![0.99; ne];
        let cb = vec![0.02; ne];
        let pec: Vec<u8> = (0..ne).map(|i| u8::from(i % 31 == 0)).collect();
        let profiles: Vec<f64> = (0..l.profile_rows())
            .flat_map(|i| [0.95, -0.01, 0.7 + (i % 3) as f64 * 0.01])
            .collect();
        let coefficients = Coefficients {
            widths: &widths,
            ie: &ie,
            sh: &sh,
            ca: &ca,
            cb: &cb,
            pec: &pec,
            profiles: &profiles,
        };
        coefficients.validate(&l).unwrap();
        for extent in [[1; 3], [3, 4, 2], [30; 3]] {
            let mut t = FieldTransport64::zeroed(
                TilePlan64::new(g, extent).unwrap(),
                17,
                1_000_000,
                1_000_000,
            )
            .unwrap();
            let mut e: Vec<f64> = (0..ne).map(|i| (i as f64 * 0.01).sin()).collect();
            let mut h: Vec<f64> = (0..nh).map(|i| (i as f64 * 0.02).cos()).collect();
            for f in [Field::Electric, Field::Magnetic] {
                let a = if f == Field::Electric { &e } else { &h };
                for (i, &v) in a.iter().enumerate() {
                    t.initialize(f, i as u64, v).unwrap();
                }
            }
            let mut he = vec![0.; 2 * ne];
            let mut hh = vec![0.; 2 * nh];
            let mut te = FieldStorage64::zeroed((2 * ne) as u64, 19, 1_000_000).unwrap();
            let mut th = FieldStorage64::zeroed((2 * nh) as u64, 19, 1_000_000).unwrap();
            for _ in 0..8 {
                for i in 0..nh {
                    let r =
                        update_h_cell(i, &l, 0.02, &coefficients, &e, h[i], [hh[i], hh[nh + i]]);
                    h[i] = r.value;
                    hh[i] = r.history[0];
                    hh[nh + i] = r.history[1];
                }
                t.half_step(Field::Magnetic, |index, c, q, old, halo| {
                    let i = index as usize;
                    let reads = g.curl_sources(Field::Magnetic, index).unwrap();
                    let mut sum = 0.;
                    for term in 0..2 {
                        let b = (c + 1 + term) % 3;
                        let v0 = match reads[2 * term] {
                            Some(s) => ie[s.index as usize] * halo.get(Some(s))?,
                            None => 0.,
                        };
                        let v1 = match reads[2 * term + 1] {
                            Some(s) => ie[s.index as usize] * halo.get(Some(s))?,
                            None => 0.,
                        };
                        let mut d =
                            (v1 - v0) * sh[i] / widths[l.v[28 + b] as usize + q[b] as usize];
                        d *= if term == 0 { 1. } else { -1. };
                        let row = l.profile_row(b, q[b] as usize, false);
                        let p = &profiles[3 * row..3 * row + 3];
                        let hi = term as u64 * nh as u64 + index;
                        let next = p[2] * th.get(hi)? + p[1] * d;
                        th.set(hi, next)?;
                        sum += p[0] * d + next;
                    }
                    Ok(old - 0.02 * sum)
                })
                .unwrap();
                for i in 0..ne {
                    let r = update_e_cell(i, &l, &coefficients, &h, e[i], [he[i], he[ne + i]]);
                    e[i] = r.value;
                    he[i] = r.history[0];
                    he[ne + i] = r.history[1];
                }
                t.half_step(Field::Electric, |index, c, q, old, halo| {
                    let i = index as usize;
                    let reads = g.curl_sources(Field::Electric, index).unwrap();
                    let mut sum = 0.;
                    let mut term = 0;
                    for a in 0..3 {
                        if a == c {
                            continue;
                        }
                        let b = 3 - a - c;
                        let sign = if c == (a + 2) % 3 { 1. } else { -1. };
                        let width = l.v[28 + b] as usize + q[b] as usize;
                        let v0 = match reads[2 * term] {
                            Some(s) => sh[s.index as usize] * halo.get(Some(s))? / widths[width],
                            None => 0.,
                        };
                        let v1 = match reads[2 * term + 1] {
                            Some(s) => {
                                sh[s.index as usize] * halo.get(Some(s))? / widths[width - 1]
                            }
                            None => 0.,
                        };
                        let d = ie[i] * sign * (v1 - v0);
                        let row = l.profile_row(b, q[b] as usize, true);
                        let p = &profiles[3 * row..3 * row + 3];
                        let hi = term as u64 * ne as u64 + index;
                        let next = p[2] * te.get(hi)? + p[1] * d;
                        te.set(hi, next)?;
                        sum += p[0] * d + next;
                        term += 1;
                    }
                    Ok(if pec[i] != 0 {
                        0.
                    } else {
                        ca[i] * old + cb[i] * sum
                    })
                })
                .unwrap();
                for (f, a) in [(Field::Electric, &e), (Field::Magnetic, &h)] {
                    for (i, v) in a.iter().enumerate() {
                        assert_eq!(t.field(f).get(i as u64).unwrap().to_bits(), v.to_bits());
                    }
                }
                for (storage, reference) in [(&te, &he), (&th, &hh)] {
                    for (i, v) in reference.iter().enumerate() {
                        assert_eq!(storage.get(i as u64).unwrap().to_bits(), v.to_bits());
                    }
                }
            }
            assert!(he.iter().any(|&v| v != 0.));
            assert!(hh.iter().any(|&v| v != 0.));
        }
    }
}
impl FieldTransport64 {
    pub fn worker_strips(&self, workers: usize) -> Result<Vec<[u64; 2]>, Error> {
        let g = self.plan.grid();
        let dx = self.plan.tile(0).ok_or(Error::InvalidGrid)?.cells.end[0];
        let nx = g.cells()[0].div_ceil(dx);
        if workers == 0 || workers as u64 > nx || workers > 64 {
            return Err(Error::Shape);
        }
        Ok((0..workers)
            .map(|w| {
                [
                    (w as u64 * nx / workers as u64) * dx,
                    if w + 1 == workers {
                        g.cells()[0] + 1
                    } else {
                        ((w + 1) as u64 * nx / workers as u64) * dx
                    },
                ]
            })
            .collect())
    }
    /// Join every worker before advancing the global Yee clock. Caller callbacks
    /// own disjoint auxiliary histories. No source/observer runs inside a worker.
    pub fn half_step_parallel<M, U>(
        &mut self,
        field: Field,
        metric: M,
        updates: Vec<U>,
        budget: u64,
    ) -> Result<(), Error>
    where
        M: Fn(Field, usize, [u64; 3]) -> Result<f64, Error> + Sync,
        U: FnMut(u64, usize, [u64; 3], f64, &Halo64) -> Result<f64, Error> + Send,
    {
        if self.poisoned || field != self.next || self.completed == u64::MAX {
            return Err(Error::InvalidClock);
        }
        if !self.metric_cache {
            return Err(Error::InvalidCoefficient);
        }
        let workers = updates.len();
        let strips = self.worker_strips(workers)?;
        let grid = self.plan.grid();
        let plan = self.plan;
        let dx = plan.tile(0).ok_or(Error::InvalidGrid)?.cells.end[0];
        let nx = grid.cells()[0].div_ceil(dx);
        let yz = plan.count() / nx;
        let (input, output) = match field {
            Field::Electric => (&self.magnetic, &mut self.electric),
            Field::Magnetic => (&self.electric, &mut self.magnetic),
        };
        let metadata = output
            .len
            .div_ceil(output.segment)
            .checked_add(3 * workers as u64)
            .and_then(|n| n.checked_mul(128))
            .and_then(|n| n.checked_add(workers as u64 * 8192))
            .ok_or(Error::Overflow)?;
        let requested = (self.halo_bytes + 1024 * 1024)
            .checked_mul(workers as u64)
            .and_then(|n| n.checked_add(metadata))
            .ok_or(Error::Overflow)?;
        if requested > budget {
            return Err(Error::Shape);
        }
        let mut halos = Vec::new();
        halos.try_reserve_exact(workers).map_err(|_| Error::Shape)?;
        let mut charged = metadata + workers as u64 * 1024 * 1024;
        for _ in 0..workers {
            let mut blocks = core::array::from_fn(|_| Block {
                bounds: Bounds64 {
                    start: [0; 3],
                    end: [0; 3],
                },
                values: Vec::new(),
                metrics: Vec::new(),
            });
            for (b, original) in blocks.iter_mut().zip(&self.halo.blocks) {
                b.values
                    .try_reserve_exact(original.values.capacity())
                    .map_err(|_| Error::Shape)?;
                b.metrics
                    .try_reserve_exact(original.metrics.capacity())
                    .map_err(|_| Error::Shape)?;
                charged = charged
                    .checked_add((b.values.capacity() + b.metrics.capacity()) as u64 * 8)
                    .ok_or(Error::Overflow)?;
                if charged > budget {
                    return Err(Error::Shape);
                }
            }
            halos.push(Halo64 {
                grid,
                field: field.opposite(),
                blocks,
            });
        }
        let mut ranges = Vec::new();
        let mut owners = Vec::new();
        for c in 0..3 {
            let b = grid.bounds(field, c).ok_or(Error::InvalidIndex)?;
            let dims = grid.dims(field, c).ok_or(Error::InvalidIndex)?;
            let plane = dims[1] * dims[2];
            let offset = grid.offset(field, c).ok_or(Error::InvalidIndex)?;
            for (w, s) in strips.iter().enumerate() {
                let lo = s[0].clamp(b.start[0], b.end[0]) - b.start[0];
                let hi = s[1].clamp(b.start[0], b.end[0]) - b.start[0];
                if lo < hi {
                    ranges.push([offset + lo * plane, offset + hi * plane]);
                    owners.push(w);
                }
            }
        }
        let mut views: Vec<Vec<FieldSliceMut64<'_>>> =
            (0..workers).map(|_| Vec::with_capacity(3)).collect();
        for (view, w) in output
            .split_mut(&ranges, metadata / 2)?
            .into_iter()
            .zip(owners)
        {
            views[w].push(view)
        }
        // Start gate prevents mutation until every OS thread was successfully created.
        let gate = std::sync::Arc::new((std::sync::Mutex::new(0u8), std::sync::Condvar::new()));
        let mut launched = false;
        let result = std::thread::scope(|scope| {
            let mut handles = Vec::with_capacity(workers);
            let mut spawn_failed = false;
            for (w, ((mut halo, mut slices), mut update)) in
                halos.into_iter().zip(views).zip(updates).enumerate()
            {
                let gate = gate.clone();
                let metric = &metric;
                let begin = w as u64 * nx / workers as u64 * yz;
                let end = (w + 1) as u64 * nx / workers as u64 * yz;
                let handle = std::thread::Builder::new()
                    .stack_size(1024 * 1024)
                    .spawn_scoped(scope, move || -> Result<(), Error> {
                        let (lock, cv) = &*gate;
                        let mut state = lock.lock().map_err(|_| Error::Shape)?;
                        while *state == 0 {
                            state = cv.wait(state).map_err(|_| Error::Shape)?;
                        }
                        if *state == 2 {
                            return Ok(());
                        }
                        drop(state);
                        for tile in begin..end {
                            for c in 0..3 {
                                let b = &mut halo.blocks[c];
                                b.bounds = plan
                                    .read_halo(tile, field.opposite(), c)
                                    .ok_or(Error::InvalidIndex)?;
                                if b.bounds.count()? > b.values.capacity() as u64
                                    || b.bounds.count()? > b.metrics.capacity() as u64
                                {
                                    return Err(Error::Shape);
                                }
                                b.values.clear();
                                b.metrics.clear();
                                each(b.bounds, |q| {
                                    let m = metric(field.opposite(), c, q)?;
                                    if !m.is_finite() {
                                        return Err(Error::NonFinite);
                                    }
                                    b.metrics.push(m);
                                    b.values.push(
                                        input.get(
                                            grid.index(field.opposite(), c, q)
                                                .ok_or(Error::InvalidIndex)?,
                                        )?,
                                    );
                                    Ok(())
                                })?;
                            }
                            for c in 0..3 {
                                each(
                                    plan.owned(tile, field, c).ok_or(Error::InvalidIndex)?,
                                    |q| {
                                        let i =
                                            grid.index(field, c, q).ok_or(Error::InvalidIndex)?;
                                        let view = slices
                                            .iter_mut()
                                            .find(|v| i >= v.start && i < v.end)
                                            .ok_or(Error::InvalidIndex)?;
                                        let value = update(i, c, q, view.get(i)?, &halo)?;
                                        view.set(i, value)
                                    },
                                )?;
                            }
                        }
                        Ok(())
                    });
                match handle {
                    Ok(h) => handles.push(h),
                    Err(_) => {
                        spawn_failed = true;
                        break;
                    }
                }
            }
            let (lock, cv) = &*gate;
            *lock.lock().map_err(|_| Error::Shape)? = if spawn_failed { 2 } else { 1 };
            cv.notify_all();
            launched = !spawn_failed;
            let mut error = if spawn_failed {
                Some(Error::Shape)
            } else {
                None
            };
            for handle in handles {
                match handle.join() {
                    Ok(Ok(())) => {}
                    Ok(Err(e)) => error = Some(e),
                    Err(_) => error = Some(Error::Shape),
                }
            }
            error.map_or(Ok(()), Err)
        });
        if let Err(e) = result {
            if launched {
                self.poisoned = true
            }
            return Err(e);
        }
        self.mark_mutation()?;
        if field == Field::Electric {
            self.completed += 1
        }
        self.next = field.opposite();
        Ok(())
    }
}
#[cfg(test)]
mod parallel_failure_tests {
    use super::*;
    fn metric(_: Field, _: usize, _: [u64; 3]) -> Result<f64, Error> {
        Ok(1.)
    }
    fn fail(_: u64, _: usize, _: [u64; 3], _: f64, _: &Halo64) -> Result<f64, Error> {
        Err(Error::NonFinite)
    }
    #[test]
    fn budget_refusal_preserves_clock_and_kernel_failure_poisons() {
        let grid = GlobalYee64::new([8, 6, 5]).unwrap();
        let plan = TilePlan64::new(grid, [2, 3, 3]).unwrap();
        let mut run =
            FieldTransport64::zeroed_with_metric_cache(plan, 17, 1_000_000, 1_000_000).unwrap();
        let callback = fail as fn(u64, usize, [u64; 3], f64, &Halo64) -> Result<f64, Error>;
        assert!(
            run.half_step_parallel(Field::Magnetic, metric, vec![callback; 2], 0)
                .is_err()
        );
        assert!(run.at_full_step());
        assert!(!run.is_poisoned());
        assert!(
            run.half_step_parallel(Field::Magnetic, metric, vec![callback; 2], 16 * 1024 * 1024)
                .is_err()
        );
        assert!(run.is_poisoned());
        assert_eq!(run.completed_steps(), 0);
        assert!(
            run.half_step(Field::Magnetic, |_, _, _, v, _| Ok(v))
                .is_err()
        );
    }
}

pub(crate) fn new_identity64() -> Result<u64, Error> {
    static NEXT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);
    NEXT.try_update(
        std::sync::atomic::Ordering::Relaxed,
        std::sync::atomic::Ordering::Relaxed,
        |v| v.checked_add(1),
    )
    .map_err(|_| Error::Overflow)
}
impl FieldTransport64 {
    pub(crate) fn begin_streamed(&mut self, field: Field) -> Result<(), Error> {
        if self.poisoned || field != self.next || self.completed == u64::MAX {
            return Err(Error::InvalidClock);
        }
        self.mark_mutation()?;
        self.poisoned = true;
        Ok(())
    }
    pub(crate) fn write_streamed(
        &mut self,
        field: Field,
        index: u64,
        value: f64,
    ) -> Result<(), Error> {
        if !self.poisoned || field != self.next {
            return Err(Error::InvalidClock);
        }
        match field {
            Field::Electric => self.electric.set(index, value),
            Field::Magnetic => self.magnetic.set(index, value),
        }
    }
    pub(crate) fn finish_streamed(&mut self, field: Field) -> Result<(), Error> {
        if !self.poisoned || field != self.next {
            return Err(Error::InvalidClock);
        }
        self.mark_mutation()?;
        if field == Field::Electric {
            self.completed += 1;
        }
        self.next = field.opposite();
        self.poisoned = false;
        Ok(())
    }
}

/// Private checked move admission; it carries no source certification authority.
#[cfg(feature = "canonical-cuda")]
pub(crate) struct TemporalFieldCommit64 {
    token: (u64, u64),
    start: u64,
    end: u64,
    generation: u64,
}
#[cfg(feature = "canonical-cuda")]
impl FieldTransport64 {
    pub(crate) fn admit_temporal_commit(&self) -> Result<TemporalFieldCommit64, Error> {
        self.admit_resident_commit(2)
    }
    pub(crate) fn admit_resident_commit(&self, span: u8) -> Result<TemporalFieldCommit64, Error> {
        if !(2..=8).contains(&span) {
            return Err(Error::InvalidClock);
        }
        if !self.at_full_step() {
            return Err(Error::InvalidClock);
        }
        Ok(TemporalFieldCommit64 {
            token: self.provenance_token(),
            start: self.completed,
            end: self
                .completed
                .checked_add(span as u64)
                .ok_or(Error::Overflow)?,
            generation: self.generation.checked_add(1).ok_or(Error::Overflow)?,
        })
    }
    pub(crate) fn commit_temporal_fields(
        &mut self,
        permit: TemporalFieldCommit64,
        e: FieldStorage64,
        h: FieldStorage64,
    ) -> Result<(), Error> {
        if !self.at_full_step()
            || self.provenance_token() != permit.token
            || self.completed != permit.start
            || e.len() != self.electric.len()
            || h.len() != self.magnetic.len()
            || e.segment_size() != self.electric.segment_size()
            || h.segment_size() != self.magnetic.segment_size()
        {
            return Err(Error::InvalidClock);
        }
        self.electric = e;
        self.magnetic = h;
        self.completed = permit.end;
        self.generation = permit.generation;
        self.next = Field::Magnetic;
        // Every ordinary half-step rebuilds halo values/metrics before reading.
        // Empty bounds additionally prevent any stale logical halo read.
        for block in &mut self.halo.blocks {
            block.bounds.end = block.bounds.start;
        }
        Ok(())
    }
}
#[cfg(all(test, feature = "canonical-cuda"))]
mod temporal_commit_tests {
    use super::*;
    #[test]
    fn stale_move_refused_and_success_preserves_identity_and_advances_exactly_two() {
        let grid = GlobalYee64::new([4; 3]).unwrap();
        let plan = TilePlan64::new(grid, [2; 3]).unwrap();
        let mut t = FieldTransport64::zeroed(plan, 7, 100000, 100000).unwrap();
        let identity = t.provenance_token().0;
        let old = t.admit_temporal_commit().unwrap();
        t.initialize(Field::Electric, 0, 0.25).unwrap();
        let stores = || {
            (
                FieldStorage64::zeroed(grid.count(Field::Electric), 7, 100000).unwrap(),
                FieldStorage64::zeroed(grid.count(Field::Magnetic), 7, 100000).unwrap(),
            )
        };
        let (e, h) = stores();
        assert!(t.commit_temporal_fields(old, e, h).is_err());
        assert_eq!(t.completed_steps(), 0);
        assert_eq!(t.field(Field::Electric).get(0).unwrap(), 0.25);
        let permit = t.admit_temporal_commit().unwrap();
        let token = t.provenance_token();
        let (e, h) = stores();
        t.commit_temporal_fields(permit, e, h).unwrap();
        assert_eq!(t.completed_steps(), 2);
        assert_eq!(t.provenance_token().0, identity);
        assert_ne!(t.provenance_token(), token);
        assert!(t.at_full_step());
        t.half_step(Field::Magnetic, |_, _, _, old, _| Ok(old))
            .unwrap();
        t.half_step(Field::Electric, |_, _, _, old, _| Ok(old))
            .unwrap();
        assert_eq!(t.completed_steps(), 3);
        t.generation = u64::MAX;
        assert!(t.admit_temporal_commit().is_err());
        assert!(!t.is_poisoned());
    }
}

#[cfg(test)]
mod bulk_row_tests {
    use super::*;
    #[test]
    fn segment_seams_and_preflight_refusals() {
        for segment in [1, 3, 7, 16, 101] {
            let mut s = FieldStorage64::zeroed(113, segment, 10000).unwrap();
            let values: Vec<f64> = (0..113)
                .map(|i| if i == 0 { -0.0 } else { i as f64 / 7. })
                .collect();
            s.copy_from_slice(0, &values).unwrap();
            for start in 0..=113 {
                for len in 0..=113 - start {
                    let mut out = vec![9.; len];
                    s.copy_to_slice(start as u64, &mut out).unwrap();
                    assert!(
                        out.iter()
                            .zip(&values[start..start + len])
                            .all(|(a, b)| a.to_bits() == b.to_bits())
                    );
                }
            }
            let before: Vec<_> = (0..113).map(|i| s.get(i).unwrap().to_bits()).collect();
            assert!(s.copy_from_slice(1, &[7., f64::NAN]).is_err());
            assert!(s.copy_from_slice(112, &[7., 8.]).is_err());
            assert!(s.copy_from_slice(u64::MAX, &[7.]).is_err());
            assert!(s.copy_from_slice(114, &[]).is_err());
            let mut out = [42.; 2];
            assert!(s.copy_to_slice(112, &mut out).is_err());
            assert_eq!(out, [42.; 2]);
            assert_eq!(
                before,
                (0..113)
                    .map(|i| s.get(i).unwrap().to_bits())
                    .collect::<Vec<_>>()
            );
        }
    }
    #[test]
    fn partial_write_ranges_preserve_surrounding_sentinels() {
        for segment in [1, 3, 7, 16, 101] {
            for start in [0usize, 1, 2, 6, 15, 100, 112, 113] {
                for len in [0usize, 1, 2, 7, 16] {
                    if start + len > 113 {
                        continue;
                    }
                    let mut s = FieldStorage64::zeroed(113, segment, 10000).unwrap();
                    s.copy_from_slice(0, &[42.; 113]).unwrap();
                    let values: Vec<f64> = (0..len)
                        .map(|i| if i == 0 { -0.0 } else { -(i as f64) })
                        .collect();
                    s.copy_from_slice(start as u64, &values).unwrap();
                    for i in 0..113 {
                        let expected = if (start..start + len).contains(&i) {
                            values[i - start]
                        } else {
                            42.
                        };
                        assert_eq!(s.get(i as u64).unwrap().to_bits(), expected.to_bits());
                    }
                }
            }
        }
    }
    #[test]
    fn bounded_copy_cost_control() {
        let mut s = FieldStorage64::zeroed(100_000, 101, 2_000_000).unwrap();
        for i in 0..s.len() {
            s.set(i, i as f64).unwrap();
        }
        let mut out = vec![0.; 1024];
        let t = std::time::Instant::now();
        for row in 0..5000 {
            let start = (row * 17) % 98000;
            for (j, v) in out.iter_mut().enumerate() {
                *v = s.get(start + j as u64).unwrap();
            }
            std::hint::black_box(&out);
        }
        let scalar = t.elapsed().as_secs_f64();
        let t = std::time::Instant::now();
        for row in 0..5000 {
            s.copy_to_slice((row * 17) % 98000, &mut out).unwrap();
            std::hint::black_box(&out);
        }
        println!(
            "ROW_COPY_CONTROL scalar_seconds={scalar} bulk_seconds={} values=5120000 segment=101 output_bytes=8192",
            t.elapsed().as_secs_f64()
        );
    }
}

// Separate fixed512 permit: never constructible from a raw endpoint or temporal permit.
#[cfg(feature="resident-persistent")]
pub(crate) struct PersistentFieldCommit64 { token:(u64,u64), start:u64, end:u64, generation:u64 }
#[cfg(feature="resident-persistent")]
impl FieldTransport64 {
 pub(crate) fn admit_persistent_commit(&self)->Result<PersistentFieldCommit64,Error>{
  if !self.at_full_step(){return Err(Error::InvalidClock)}
  Ok(PersistentFieldCommit64{token:self.provenance_token(),start:self.completed,end:self.completed.checked_add(512).ok_or(Error::Overflow)?,generation:self.generation.checked_add(1).ok_or(Error::Overflow)?})
 }
 pub(crate) fn commit_persistent_fields(&mut self,permit:PersistentFieldCommit64,e:FieldStorage64,h:FieldStorage64)->Result<(),Error>{
  if !self.at_full_step()||self.provenance_token()!=permit.token||self.completed!=permit.start||e.len()!=self.electric.len()||h.len()!=self.magnetic.len()||e.segment_size()!=self.electric.segment_size()||h.segment_size()!=self.magnetic.segment_size(){return Err(Error::InvalidClock)}
  self.electric=e;self.magnetic=h;self.completed=permit.end;self.generation=permit.generation;self.next=Field::Magnetic;
  for block in &mut self.halo.blocks{block.bounds.end=block.bounds.start;}Ok(())
 }
}

#[cfg(all(test,feature="resident-persistent"))]
mod persistent_commit_tests {
 use super::*;
 #[test]fn fixed512_foreign_stale_permits_refuse_without_mutation(){
  let grid=GlobalYee64::new([4;3]).unwrap();let plan=TilePlan64::new(grid,[2;3]).unwrap();
  let make=||FieldTransport64::zeroed(plan,7,100000,100000).unwrap();
  let stores=||(FieldStorage64::zeroed(grid.count(Field::Electric),7,100000).unwrap(),FieldStorage64::zeroed(grid.count(Field::Magnetic),7,100000).unwrap());
  let mut a=make();let mut b=make();let p=a.admit_persistent_commit().unwrap();let(e,h)=stores();assert!(b.commit_persistent_fields(p,e,h).is_err());assert_eq!(b.completed_steps(),0);
  let p=a.admit_persistent_commit().unwrap();a.initialize(Field::Electric,0,1.).unwrap();let(e,h)=stores();assert!(a.commit_persistent_fields(p,e,h).is_err());assert_eq!(a.completed_steps(),0);
  assert!(a.admit_resident_commit(9).is_err());let id=a.provenance_token().0;let p=a.admit_persistent_commit().unwrap();let(e,h)=stores();a.commit_persistent_fields(p,e,h).unwrap();assert_eq!(a.completed_steps(),512);assert_eq!(a.provenance_token().0,id);assert!(a.at_full_step());
 }
}
