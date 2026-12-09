//! Deterministic primary-cell slabs using the existing global Yee addresses.
//!
//! These plans describe ownership and transport, not device availability or
//! physical qualification. A halo contains copied global samples, never a new
//! internal PEC/CPML boundary. CPML histories stay with their field sample.
use crate::{
    Error,
    tiled_grid::{Bounds64, Field, GlobalYee64},
};

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Slab {
    pub slot: usize,
    pub device: usize,
    pub cells: Bounds64,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct HaloExchange {
    pub from: usize,
    pub to: usize,
    pub component: usize,
    pub bounds: Bounds64,
}
impl HaloExchange {
    pub fn bytes(&self, bytes_per_sample: u64) -> Result<u64, Error> {
        self.bounds
            .count()?
            .checked_mul(bytes_per_sample)
            .ok_or(Error::Overflow)
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SlabPlan {
    grid: GlobalYee64,
    axis: usize,
    slabs: Vec<Slab>,
}

pub const CUT_REFUSAL: &str = "No slab cut within max_cut_shift_cells of the balanced position avoids splitting the port or a field observer; move it or raise max_cut_shift_cells.";
pub const WIDTH_REFUSAL: &str =
    "A slab would be narrower than 4 cells along the decomposition axis; use fewer devices.";

pub fn longest_axis(cells: [u64; 3]) -> usize {
    (1..3).fold(0, |best, a| if cells[a] > cells[best] { a } else { best })
}

pub fn choose_cuts(
    cells: [u64; 3],
    axis: usize,
    n: usize,
    avoid: &[(u64, u64)],
    max_shift: u64,
    guard: u64,
) -> Result<Vec<u64>, &'static str> {
    let length = *cells.get(axis).ok_or(WIDTH_REFUSAL)?;
    let n = n as u64;
    if n == 0 || length / n < 4 {
        return Err(WIDTH_REFUSAL);
    }
    let mut cuts = Vec::new();
    let mut prev = 0;
    for j in 1..n {
        let balanced = j * (length / n) + j.min(length % n);
        let max = length - 4 * (n - j);
        let cut = (0..=max_shift)
            .flat_map(|d| [balanced.checked_add(d), balanced.checked_sub(d)])
            .flatten()
            .find(|&c| {
                c >= prev + 4
                    && c <= max
                    && !avoid.iter().any(|&(lo, hi)| {
                        lo.saturating_sub(guard) < c && c <= hi.saturating_add(guard)
                    })
            })
            .ok_or(CUT_REFUSAL)?;
        cuts.push(cut);
        prev = cut;
    }
    Ok(cuts)
}
fn intersection(a: Bounds64, b: Bounds64) -> Bounds64 {
    let start = core::array::from_fn(|i| a.start[i].max(b.start[i]));
    let end = core::array::from_fn(|i| a.end[i].min(b.end[i]).max(start[i]));
    Bounds64 { start, end }
}
impl SlabPlan {
    /// Equal primary-cell counts, with the first remainder slots one cell
    /// larger. Ties for longest axis choose x, then y, then z. Duplicate device
    /// ordinals intentionally admit the two-context transport diagnostic.
    pub fn new(cells: [u64; 3], devices: &[usize]) -> Result<Self, Error> {
        let grid = GlobalYee64::new(cells)?;
        let axis = longest_axis(cells);
        if devices.is_empty() || devices.len() as u64 > cells[axis] {
            return Err(Error::InvalidGrid);
        }
        let n = devices.len() as u64;
        let width = cells[axis] / n;
        let remainder = cells[axis] % n;
        let mut slabs = Vec::new();
        slabs
            .try_reserve_exact(devices.len())
            .map_err(|_| Error::Shape)?;
        let mut offset = 0;
        for (slot, &device) in devices.iter().enumerate() {
            let mut start = [0; 3];
            let mut end = cells;
            start[axis] = offset;
            offset += width + u64::from((slot as u64) < remainder);
            end[axis] = offset;
            slabs.push(Slab {
                slot,
                device,
                cells: Bounds64 { start, end },
            });
        }
        Ok(Self { grid, axis, slabs })
    }
    pub fn with_cuts(
        cells: [u64; 3],
        axis: usize,
        devices: &[usize],
        cuts: &[u64],
    ) -> Result<Self, &'static str> {
        let length = *cells.get(axis).ok_or(WIDTH_REFUSAL)?;
        if devices.is_empty() || cuts.len() != devices.len() - 1 {
            return Err(WIDTH_REFUSAL);
        }
        let grid = GlobalYee64::new(cells).map_err(|_| WIDTH_REFUSAL)?;
        let mut start = 0;
        let mut slabs = Vec::with_capacity(devices.len());
        for (slot, (&device, end)) in devices
            .iter()
            .zip(cuts.iter().copied().chain([length]))
            .enumerate()
        {
            if end.checked_sub(start).is_none_or(|width| width < 4) || end > length {
                return Err(WIDTH_REFUSAL);
            }
            let mut bounds = Bounds64 {
                start: [0; 3],
                end: cells,
            };
            bounds.start[axis] = start;
            bounds.end[axis] = end;
            slabs.push(Slab {
                slot,
                device,
                cells: bounds,
            });
            start = end;
        }
        Ok(Self { grid, axis, slabs })
    }
    pub fn cuts(&self) -> impl Iterator<Item = u64> + '_ {
        self.slabs[..self.slabs.len() - 1]
            .iter()
            .map(|s| s.cells.end[self.axis])
    }
    pub const fn grid(&self) -> GlobalYee64 {
        self.grid
    }
    pub const fn axis(&self) -> usize {
        self.axis
    }
    pub fn slabs(&self) -> &[Slab] {
        &self.slabs
    }
    /// Same clamped boundary-node ownership as TilePlan64::owner.
    pub fn owner(&self, field: Field, index: u64) -> Option<usize> {
        let (_, p) = self.grid.decode(field, index)?;
        let x = p[self.axis].min(self.grid.cells()[self.axis] - 1);
        Some(self.slabs.partition_point(|s| s.cells.end[self.axis] <= x))
    }
    pub fn owned(&self, slot: usize, field: Field, component: usize) -> Result<Bounds64, Error> {
        self.expanded(slot, field, component, 0, 0)
    }
    /// Logical halo around primary cells, clipped to the true global exterior.
    /// A final boundary-normal H node is included, as in TilePlan64::owned.
    pub fn halo(
        &self,
        slot: usize,
        field: Field,
        component: usize,
        width: u64,
    ) -> Result<Bounds64, Error> {
        self.expanded(slot, field, component, width, width)
    }
    fn expanded(
        &self,
        slot: usize,
        field: Field,
        component: usize,
        lower: u64,
        upper: u64,
    ) -> Result<Bounds64, Error> {
        let slab = self.slabs.get(slot).ok_or(Error::InvalidIndex)?;
        let global = self
            .grid
            .bounds(field, component)
            .ok_or(Error::InvalidIndex)?;
        let mut b = slab.cells;
        b.start[self.axis] = b.start[self.axis].saturating_sub(lower);
        b.end[self.axis] = b.end[self.axis].saturating_add(upper);
        // Boundary-normal H includes coordinate N. Extend any physical final
        // face even when the decomposition axis is another dimension.
        if field == Field::Magnetic && slab.cells.end[component] == self.grid.cells()[component] {
            b.end[component] = b.end[component].max(self.grid.cells()[component] + 1);
        }
        Ok(intersection(b, global))
    }
    /// Copy the updated field to neighbor halos after its half step. Only
    /// face-adjacent slabs communicate, and no arithmetic reduction occurs.
    pub fn exchanges(&self, field: Field) -> Result<Vec<HaloExchange>, Error> {
        let mut copies = Vec::new();
        copies
            .try_reserve_exact(self.slabs.len().saturating_sub(1) * 6)
            .map_err(|_| Error::Shape)?;
        for left in 0..self.slabs.len().saturating_sub(1) {
            for (from, to) in [(left, left + 1), (left + 1, left)] {
                for component in 0..3 {
                    let b = intersection(
                        self.owned(from, field, component)?,
                        self.halo(to, field, component, 1)?,
                    );
                    if b.count()? > 0 {
                        copies.push(HaloExchange {
                            from,
                            to,
                            component,
                            bounds: b,
                        });
                    }
                }
            }
        }
        Ok(copies)
    }
    pub fn exchange_bytes_per_step(&self, bytes_per_sample: u64) -> Result<u64, Error> {
        [Field::Electric, Field::Magnetic]
            .into_iter()
            .try_fold(0u64, |total, f| {
                self.required_exchanges(f)?
                    .iter()
                    .try_fold(total, |n, transfer| {
                        n.checked_add(transfer.bytes(bytes_per_sample)?)
                            .ok_or(Error::Overflow)
                    })
            })
    }
    pub fn required_exchanges(&self, field: Field) -> Result<Vec<HaloExchange>, Error> {
        let mut links = self.exchanges(field)?;
        links.retain(|e| {
            e.component != self.axis
                && if field == Field::Electric {
                    e.from > e.to
                } else {
                    e.from < e.to
                }
        });
        Ok(links)
    }
    /// The state has three scalars per field sample: value and two CPML
    /// histories. Material/coefficient arrays and driver overhead are separate.
    pub fn state_bytes(&self, slot: usize, bytes_per_sample: u64, halo: u64) -> Result<u64, Error> {
        let samples = [Field::Electric, Field::Magnetic]
            .into_iter()
            .try_fold(0u64, |sum, f| {
                (0..3).try_fold(sum, |n, c| {
                    n.checked_add(self.halo(slot, f, c, halo)?.count()?)
                        .ok_or(Error::Overflow)
                })
            })?;
        samples
            .checked_mul(3)
            .and_then(|v| v.checked_mul(bytes_per_sample))
            .ok_or(Error::Overflow)
    }
    pub fn temporal(&self, steps: u64) -> Result<TemporalBlockPlan, Error> {
        if steps == 0 {
            return Err(Error::InvalidClock);
        }
        steps.checked_mul(2).ok_or(Error::Overflow)?;
        Ok(TemporalBlockPlan {
            slabs: self.clone(),
            steps,
        })
    }
}

/// H then E leapfrog block, with k-cell initial halos for k complete steps.
/// The retained core is identical to synchronized half steps provided every
/// local update uses global coefficients and source histories. Nonlocal port
/// reductions require an explicit block-compatible implementation or refusal.
/// A canonical local Layout additionally needs one guard cell beyond this
/// mathematical halo because it omits tangential E on its artificial boundary;
/// use k+1 primary-cell padding when staging that ABI.
#[derive(Clone, Debug)]
pub struct TemporalBlockPlan {
    slabs: SlabPlan,
    steps: u64,
}
impl TemporalBlockPlan {
    pub const fn steps(&self) -> u64 {
        self.steps
    }
    pub fn slabs(&self) -> &SlabPlan {
        &self.slabs
    }
    pub fn initial(&self, slot: usize, field: Field, component: usize) -> Result<Bounds64, Error> {
        self.slabs.halo(slot, field, component, self.steps)
    }
    /// Zero-based step, H before E (the scene route convention). H retains
    /// one extra lower plane for that step's E backward difference; E then
    /// discards it. Shrinking both fields equally corrupts the terminal seam.
    pub fn active(
        &self,
        slot: usize,
        step: u64,
        field: Field,
        component: usize,
    ) -> Result<Bounds64, Error> {
        if step >= self.steps {
            return Err(Error::InvalidIndex);
        }
        let remaining = self.steps - step - 1;
        self.slabs.expanded(
            slot,
            field,
            component,
            remaining + u64::from(field == Field::Magnetic),
            remaining,
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn cut_shift_avoids_port() {
        assert_eq!(
            choose_cuts([404, 250, 200], 0, 2, &[(200, 203)], 16, 0),
            Ok(vec![204])
        );
        assert_eq!(
            choose_cuts([404, 250, 200], 0, 2, &[(200, 203)], 1, 0),
            Err(CUT_REFUSAL)
        );
        // 97 is the first allowed offset under the strict lower bound
        // (97 < c <= 104) and the +d, -d search order.
        assert_eq!(
            choose_cuts([200, 50, 40], 0, 2, &[(100, 101)], 16, 3),
            Ok(vec![97])
        );
    }
    #[test]
    fn required_exchange_counts() {
        let p = SlabPlan::with_cuts([10, 5, 4], 0, &[0, 1], &[5]).unwrap();
        for (f, from, to, expected) in [(Field::Electric, 1, 0, 31), (Field::Magnetic, 0, 1, 49)] {
            let links = p.required_exchanges(f).unwrap();
            assert_eq!(links.len(), 2);
            assert!(links.iter().all(|l| l.from == from && l.to == to));
            assert_eq!(
                links.iter().map(|l| l.bounds.count().unwrap()).sum::<u64>(),
                expected
            );
        }
        assert_eq!(p.exchange_bytes_per_step(4), Ok(320));
    }
    #[test]
    fn balanced_longest_axis_and_boundary_ownership() {
        for cells in [[11, 7, 5], [5, 11, 7], [5, 7, 11], [7, 7, 7]] {
            let p = SlabPlan::new(cells, &[3, 1, 8]).unwrap();
            let lengths: Vec<_> = p
                .slabs()
                .iter()
                .map(|s| s.cells.end[p.axis()] - s.cells.start[p.axis()])
                .collect();
            assert!(lengths.iter().max().unwrap() - lengths.iter().min().unwrap() <= 1);
            for f in [Field::Electric, Field::Magnetic] {
                let mut count = 0;
                for s in 0..3 {
                    for c in 0..3 {
                        count += p.owned(s, f, c).unwrap().count().unwrap();
                    }
                }
                assert_eq!(count, p.grid().count(f));
                for i in 0..count {
                    let (c, point) = p.grid().decode(f, i).unwrap();
                    assert!(
                        p.owned(p.owner(f, i).unwrap(), f, c)
                            .unwrap()
                            .contains(point)
                    );
                }
            }
        }
    }
    #[test]
    fn every_curl_dependency_is_owned_or_received() {
        for cells in [[7, 5, 3], [3, 7, 5], [3, 5, 7]] {
            let p = SlabPlan::new(cells, &[0, 1, 2, 3]).unwrap();
            for f in [Field::Electric, Field::Magnetic] {
                let copies = p.required_exchanges(f.opposite()).unwrap();
                for i in 0..p.grid().count(f) {
                    let owner = p.owner(f, i).unwrap();
                    for src in p.grid().curl_sources(f, i).unwrap().into_iter().flatten() {
                        assert!(
                            p.halo(owner, f.opposite(), src.component, 1)
                                .unwrap()
                                .contains(src.point)
                        );
                        if p.owner(f.opposite(), src.index) != Some(owner) {
                            assert!(copies.iter().any(|x| x.to == owner
                                && x.component == src.component
                                && x.bounds.contains(src.point)));
                        }
                    }
                }
            }
        }
    }
    #[test]
    fn k_cell_block_covers_every_half_step_dependency() {
        for cells in [[9, 6, 4], [4, 9, 6], [4, 6, 9]] {
            let p = SlabPlan::new(cells, &[0, 1, 2]).unwrap();
            for k in [1, 2, 4, 12] {
                let t = p.temporal(k).unwrap();
                for slot in 0..3 {
                    for step in 0..k {
                        for f in [Field::Electric, Field::Magnetic] {
                            for i in 0..p.grid().count(f) {
                                let (component, point) = p.grid().decode(f, i).unwrap();
                                if !t.active(slot, step, f, component).unwrap().contains(point) {
                                    continue;
                                }
                                let prior = if step == 0 {
                                    t.initial(slot, f, component)
                                } else {
                                    t.active(slot, step - 1, f, component)
                                }
                                .unwrap();
                                assert!(prior.contains(point));
                                for src in
                                    p.grid().curl_sources(f, i).unwrap().into_iter().flatten()
                                {
                                    let available = if f == Field::Electric {
                                        t.active(slot, step, Field::Magnetic, src.component)
                                    } else if step == 0 {
                                        t.initial(slot, Field::Electric, src.component)
                                    } else {
                                        t.active(slot, step - 1, Field::Electric, src.component)
                                    }
                                    .unwrap();
                                    assert!(
                                        available.contains(src.point),
                                        "{cells:?} k={k} step={step} f={f:?} src={src:?}"
                                    );
                                }
                            }
                        }
                    }
                }
            }
        }
    }
    #[test]
    fn checked_refusals_and_transport_accounting() {
        assert_eq!(SlabPlan::new([3; 3], &[]).unwrap_err(), Error::InvalidGrid);
        assert_eq!(
            SlabPlan::new([3; 3], &[0, 1, 2, 3]).unwrap_err(),
            Error::InvalidGrid
        );
        let one = SlabPlan::new([4; 3], &[0]).unwrap();
        assert_eq!(one.exchange_bytes_per_step(8).unwrap(), 0);
        assert_eq!(one.temporal(0).unwrap_err(), Error::InvalidClock);
        let two = SlabPlan::new([4; 3], &[0, 0]).unwrap();
        assert!(two.exchange_bytes_per_step(8).unwrap() > 0);
        assert_eq!(
            two.exchange_bytes_per_step(8).unwrap(),
            2 * two.exchange_bytes_per_step(4).unwrap()
        );
        assert_eq!(two.state_bytes(0, u64::MAX, 1), Err(Error::Overflow));
    }
}
