//! Compact axis-exterior CPML history with global64 dense logical addressing.
//! Histories start at zero. Zero-drive recurrences remain zero and are omitted;
//! nonzero initialization of an omitted history is refused. No tile PML.
use crate::{
    Error,
    field_storage64::{FieldSliceMut64, FieldStorage64},
    tiled_grid::{Field, GlobalYee64},
    yee_transport64::AxisCpml64,
};
struct Term {
    axis: usize,
    start: [u64; 3],
    dims: [u64; 3],
    ranks: Vec<u64>,
    offset: u64,
}
pub struct CpmlHistory64 {
    grid: GlobalYee64,
    field: Field,
    terms: [Term; 6],
    values: FieldStorage64,
    bytes: u64,
}
fn axis(field: Field, c: usize, term: usize) -> usize {
    if field == Field::Magnetic {
        (c + 1 + term) % 3
    } else {
        let a = (0..3).filter(|&a| a != c).nth(term).unwrap();
        3 - a - c
    }
}
impl CpmlHistory64 {
    #[cfg(feature = "canonical-cuda")]
    pub(crate) fn same_mapping(&self, other: &Self) -> bool {
        self.grid == other.grid
            && self.field == other.field
            && self.values.len() == other.values.len()
            && self.values.segment_size() == other.values.segment_size()
            && self.terms.iter().zip(&other.terms).all(|(a, b)| {
                a.axis == b.axis
                    && a.start == b.start
                    && a.dims == b.dims
                    && a.ranks == b.ranks
                    && a.offset == b.offset
            })
    }

    fn profile(p: &AxisCpml64, f: Field, a: usize, q: u64) -> [f64; 3] {
        if f == Field::Electric {
            p.electric[a][q as usize]
        } else {
            p.magnetic[a][q as usize]
        }
    }
    fn active(p: [f64; 3]) -> bool {
        p[1] != 0.
    }
    pub fn required_bytes(
        grid: GlobalYee64,
        field: Field,
        profiles: &AxisCpml64,
        segment: u64,
    ) -> Result<u64, Error> {
        profiles.validate(grid.cells())?;
        let mut entries = 0u64;
        let mut metadata = 0u64;
        for c in 0..3 {
            for term in 0..2 {
                let b = grid.bounds(field, c).ok_or(Error::InvalidIndex)?;
                let a = axis(field, c, term);
                let active = (b.start[a]..b.end[a])
                    .filter(|&q| Self::active(Self::profile(profiles, field, a, q)))
                    .count() as u64;
                let count = (0..3).try_fold(active, |n, k| {
                    if k == a {
                        Ok(n)
                    } else {
                        n.checked_mul(b.end[k] - b.start[k]).ok_or(Error::Overflow)
                    }
                })?;
                entries = entries.checked_add(count).ok_or(Error::Overflow)?;
                metadata = metadata
                    .checked_add(
                        (b.end[a] - b.start[a])
                            .checked_mul(8)
                            .ok_or(Error::Overflow)?,
                    )
                    .ok_or(Error::Overflow)?;
            }
        }
        metadata
            .checked_add(FieldStorage64::required_bytes(entries, segment)?)
            .ok_or(Error::Overflow)
    }
    pub fn new(
        grid: GlobalYee64,
        field: Field,
        profiles: &AxisCpml64,
        segment: u64,
        budget: u64,
    ) -> Result<Self, Error> {
        if Self::required_bytes(grid, field, profiles, segment)? > budget {
            return Err(Error::Shape);
        }
        let mut terms = core::array::from_fn(|_| Term {
            axis: 0,
            start: [0; 3],
            dims: [0; 3],
            ranks: Vec::new(),
            offset: 0,
        });
        let mut entries = 0u64;
        let mut metadata = 0u64;
        for c in 0..3 {
            for term in 0..2 {
                let b = grid.bounds(field, c).ok_or(Error::InvalidIndex)?;
                let a = axis(field, c, term);
                let t = &mut terms[c * 2 + term];
                t.axis = a;
                t.start = b.start;
                t.dims = core::array::from_fn(|k| b.end[k] - b.start[k]);
                t.offset = entries;
                t.ranks
                    .try_reserve_exact(usize::try_from(t.dims[a]).map_err(|_| Error::Overflow)?)
                    .map_err(|_| Error::Shape)?;
                metadata = metadata
                    .checked_add(
                        (t.ranks.capacity() as u64)
                            .checked_mul(8)
                            .ok_or(Error::Overflow)?,
                    )
                    .ok_or(Error::Overflow)?;
                if metadata > budget {
                    return Err(Error::Shape);
                }
                let mut active = 0;
                for q in b.start[a]..b.end[a] {
                    if Self::active(Self::profile(profiles, field, a, q)) {
                        t.ranks.push(active);
                        active += 1;
                    } else {
                        t.ranks.push(u64::MAX);
                    }
                }
                t.dims[a] = active;
                let count = t
                    .dims
                    .iter()
                    .try_fold(1u64, |n, &d| n.checked_mul(d).ok_or(Error::Overflow))?;
                entries = entries.checked_add(count).ok_or(Error::Overflow)?;
            }
        }
        let values = FieldStorage64::zeroed(entries, segment, budget - metadata)?;
        let bytes = metadata
            .checked_add(values.allocated_bytes())
            .ok_or(Error::Overflow)?;
        Ok(Self {
            grid,
            field,
            terms,
            values,
            bytes,
        })
    }
    fn compact_index(&self, index: u64) -> Result<Option<u64>, Error> {
        let count = self.grid.count(self.field);
        let term = index / count;
        if term >= 2 {
            return Err(Error::InvalidIndex);
        }
        let (c, q) = self
            .grid
            .decode(self.field, index % count)
            .ok_or(Error::InvalidIndex)?;
        let t = &self.terms[c * 2 + term as usize];
        let mut v: [u64; 3] = core::array::from_fn(|a| q[a] - t.start[a]);
        let rank = t.ranks[v[t.axis] as usize];
        if rank == u64::MAX {
            return Ok(None);
        }
        v[t.axis] = rank;
        Ok(Some(
            t.offset + (v[0] * t.dims[1] + v[1]) * t.dims[2] + v[2],
        ))
    }
    /// Exact logical z row. No new map or allocation; omitted recurrences read +0.
    /// Empty rows permit z == physical end, but x/y must identify a physical row.
    pub(crate) fn copy_z_row(
        &self,
        c: usize,
        term: usize,
        q: [u64; 3],
        out: &mut [f64],
    ) -> Result<(), Error> {
        if term >= 2 {
            return Err(Error::InvalidIndex);
        }
        let b = self.grid.bounds(self.field, c).ok_or(Error::InvalidIndex)?;
        let end = q[2].checked_add(out.len() as u64).ok_or(Error::Overflow)?;
        if q[0] < b.start[0]
            || q[0] >= b.end[0]
            || q[1] < b.start[1]
            || q[1] >= b.end[1]
            || q[2] < b.start[2]
            || end > b.end[2]
        {
            return Err(Error::InvalidIndex);
        }
        let t = &self.terms[c * 2 + term];
        let mut v: [u64; 3] = core::array::from_fn(|a| q[a] - t.start[a]);
        if t.axis != 2 {
            let rank = t.ranks[v[t.axis] as usize];
            if rank == u64::MAX {
                out.fill(0.);
                return Ok(());
            }
            v[t.axis] = rank;
            let base = t.offset + (v[0] * t.dims[1] + v[1]) * t.dims[2] + v[2];
            return self.values.copy_to_slice(base, out);
        }
        let base = t.offset + (v[0] * t.dims[1] + v[1]) * t.dims[2];
        // Validate the complete compact row before touching any destination run.
        if base.checked_add(t.dims[2]).ok_or(Error::Overflow)? > self.values.len() {
            return Err(Error::InvalidIndex);
        }
        let mut begin = 0;
        while begin < out.len() {
            let rank = t.ranks[v[2] as usize + begin];
            let mut finish = begin + 1;
            while finish < out.len() {
                let next = t.ranks[v[2] as usize + finish];
                if (rank == u64::MAX && next == u64::MAX)
                    || (rank != u64::MAX && next == rank + (finish - begin) as u64)
                {
                    finish += 1;
                } else {
                    break;
                }
            }
            if rank == u64::MAX {
                out[begin..finish].fill(0.);
            } else {
                self.values
                    .copy_to_slice(base + rank, &mut out[begin..finish])?;
            }
            begin = finish;
        }
        Ok(())
    }
    pub fn get(&self, index: u64) -> Result<f64, Error> {
        match self.compact_index(index)? {
            Some(i) => self.values.get(i),
            None => Ok(0.),
        }
    }
    pub fn set(&mut self, index: u64, value: f64) -> Result<(), Error> {
        match self.compact_index(index)? {
            Some(i) => self.values.set(i, value),
            None => {
                if value == 0. {
                    Ok(())
                } else {
                    Err(Error::NonzeroOmittedHistory)
                }
            }
        }
    }
    /// Contiguous compact-history ranges for a half-open physical X-node strip.
    /// Empty ranges are intentional when that strip has no active exterior CPML.
    /// These are storage ownership ranges, never additional tile boundaries.
    pub fn x_strip_ranges(&self, start: u64, end: u64) -> Result<[[u64; 2]; 6], Error> {
        if start >= end || end > self.grid.cells()[0] + 1 {
            return Err(Error::InvalidIndex);
        }
        let mut result = [[0; 2]; 6];
        for (i, t) in self.terms.iter().enumerate() {
            let b = self
                .grid
                .bounds(self.field, i / 2)
                .ok_or(Error::InvalidIndex)?;
            let lo = start.clamp(b.start[0], b.end[0]) - b.start[0];
            let hi = end.clamp(b.start[0], b.end[0]) - b.start[0];
            let rank = |q: u64| -> u64 {
                if t.axis == 0 {
                    t.ranks[..q as usize]
                        .iter()
                        .filter(|&&r| r != u64::MAX)
                        .count() as u64
                } else {
                    q
                }
            };
            let plane = t.dims[1].checked_mul(t.dims[2]).ok_or(Error::Overflow)?;
            result[i] = [t.offset + rank(lo) * plane, t.offset + rank(hi) * plane];
        }
        Ok(result)
    }
    pub const fn allocated_bytes(&self) -> u64 {
        self.bytes
    }
    pub fn stored_values(&self) -> u64 {
        self.values.len()
    }
}

/// Exclusive history view for one physical X strip.
pub struct CpmlWorker64<'a> {
    grid: GlobalYee64,
    field: Field,
    terms: &'a [Term; 6],
    slices: Vec<FieldSliceMut64<'a>>,
}
impl CpmlWorker64<'_> {
    fn compact(&self, index: u64) -> Result<Option<u64>, Error> {
        let count = self.grid.count(self.field);
        let term = index / count;
        if term >= 2 {
            return Err(Error::InvalidIndex);
        }
        let (c, q) = self
            .grid
            .decode(self.field, index % count)
            .ok_or(Error::InvalidIndex)?;
        let t = &self.terms[c * 2 + term as usize];
        let mut v = core::array::from_fn::<_, 3, _>(|a| q[a] - t.start[a]);
        let rank = t.ranks[v[t.axis] as usize];
        if rank == u64::MAX {
            return Ok(None);
        }
        v[t.axis] = rank;
        Ok(Some(
            t.offset + (v[0] * t.dims[1] + v[1]) * t.dims[2] + v[2],
        ))
    }
    pub fn get(&self, index: u64) -> Result<f64, Error> {
        match self.compact(index)? {
            None => Ok(0.),
            Some(i) => self
                .slices
                .iter()
                .find_map(|s| s.get(i).ok())
                .ok_or(Error::InvalidIndex),
        }
    }
    pub fn set(&mut self, index: u64, value: f64) -> Result<(), Error> {
        match self.compact(index)? {
            None => {
                if value == 0. {
                    Ok(())
                } else {
                    Err(Error::NonzeroOmittedHistory)
                }
            }
            Some(i) => {
                for s in &mut self.slices {
                    if s.get(i).is_ok() {
                        return s.set(i, value);
                    }
                }
                Err(Error::InvalidIndex)
            }
        }
    }
}
impl CpmlHistory64 {
    pub fn split_x_workers(
        &mut self,
        strips: &[[u64; 2]],
        budget: u64,
    ) -> Result<Vec<CpmlWorker64<'_>>, Error> {
        if strips.is_empty() || strips.len() > 64 {
            return Err(Error::Shape);
        }
        // Conservative metadata envelope; no field/history payload is copied.
        let n = strips.len() as u64;
        let fragments = self
            .values
            .len()
            .div_ceil(self.values.segment_size())
            .checked_add(6 * n)
            .ok_or(Error::Overflow)?;
        let bound = fragments
            .checked_mul(128)
            .and_then(|v| v.checked_add(n * 4096))
            .ok_or(Error::Overflow)?;
        if bound > budget {
            return Err(Error::Shape);
        }
        let plans: Vec<_> = strips
            .iter()
            .map(|s| self.x_strip_ranges(s[0], s[1]))
            .collect::<Result<_, _>>()?;
        let mut ranges = Vec::new();
        let mut owners = Vec::new();
        for term in 0..6 {
            for (owner, plan) in plans.iter().enumerate() {
                let r = plan[term];
                if r[0] < r[1] {
                    ranges.push(r);
                    owners.push(owner);
                }
            }
        }
        let mut workers: Vec<_> = strips
            .iter()
            .map(|_| CpmlWorker64 {
                grid: self.grid,
                field: self.field,
                terms: &self.terms,
                slices: Vec::with_capacity(6),
            })
            .collect();
        let views = self.values.split_mut(&ranges, budget / 2)?;
        for (view, owner) in views.into_iter().zip(owners) {
            workers[owner].slices.push(view)
        }
        Ok(workers)
    }
}
#[cfg(all(test, feature = "canonical-cuda"))]
mod mapping_identity_tests {
    use super::*;
    #[test]
    fn equal_storage_lengths_do_not_substitute_for_identical_cpml_mapping() {
        use crate::physical::{CpmlSettings, boundary64::exterior_cpml};
        let axes: [Vec<f64>; 3] =
            core::array::from_fn(|_| (0..=6).map(|i| i as f64 * 0.001).collect());
        let p = exterior_cpml(
            &axes,
            1e-13,
            [[2, 2]; 3],
            CpmlSettings {
                reflection: 1e-8,
                kappa: 3.,
                alpha_rate: 0.,
                grading_order: 3.,
            },
        )
        .unwrap();
        let grid = GlobalYee64::new([6; 3]).unwrap();
        let a = CpmlHistory64::new(grid, Field::Electric, &p, 7, 100000).unwrap();
        let mut b = CpmlHistory64::new(grid, Field::Electric, &p, 7, 100000).unwrap();
        assert!(a.same_mapping(&b));
        let mut changed = false;
        for term in &mut b.terms {
            if let Some(i) = term.ranks.windows(2).position(|w| w[0] != w[1]) {
                term.ranks.swap(i, i + 1);
                changed = true;
                break;
            }
        }
        assert!(changed);
        assert_eq!(a.values.len(), b.values.len());
        assert_eq!(a.allocated_bytes(), b.allocated_bytes());
        assert!(!a.same_mapping(&b));
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn z_rows_match_scalar_with_holes_segments_and_refusals() {
        let g = GlobalYee64::new([5, 6, 7]).unwrap();
        let profiles = AxisCpml64 {
            electric: core::array::from_fn(|a| {
                (0..=g.cells()[a])
                    .map(|q| [1., if q % 3 == 0 { -0.2 } else { 0. }, 0.9])
                    .collect()
            }),
            magnetic: core::array::from_fn(|a| {
                (0..g.cells()[a])
                    .map(|q| [1., if q % 2 == 0 { -0.2 } else { 0. }, 0.9])
                    .collect()
            }),
        };
        for f in [Field::Electric, Field::Magnetic] {
            for segment in [1, 7, 101] {
                let mut h = CpmlHistory64::new(g, f, &profiles, segment, 1000000).unwrap();
                for i in 0..2 * g.count(f) {
                    if h.compact_index(i).unwrap().is_some() {
                        h.set(i, if i % 7 == 0 { -0. } else { i as f64 + 0.5 })
                            .unwrap();
                    }
                }
                for c in 0..3 {
                    let b = g.bounds(f, c).unwrap();
                    for term in 0..2 {
                        for x in b.start[0]..b.end[0] {
                            for y in b.start[1]..b.end[1] {
                                for z in b.start[2]..=b.end[2] {
                                    for end in z..=b.end[2] {
                                        let mut out = vec![123.; (end - z) as usize];
                                        h.copy_z_row(c, term, [x, y, z], &mut out).unwrap();
                                        for (j, v) in out.iter().enumerate() {
                                            let gi = g.index(f, c, [x, y, z + j as u64]).unwrap();
                                            assert_eq!(
                                                v.to_bits(),
                                                h.get(term as u64 * g.count(f) + gi)
                                                    .unwrap()
                                                    .to_bits()
                                            );
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
                let mut sent = [123.; 3];
                assert!(h.copy_z_row(3, 0, [0; 3], &mut sent).is_err());
                assert_eq!(sent, [123.; 3]);
                assert!(h.copy_z_row(0, 2, [0; 3], &mut sent).is_err());
                assert_eq!(sent, [123.; 3]);
                assert!(h.copy_z_row(0, 0, [1, 1, u64::MAX], &mut sent).is_err());
                assert_eq!(sent, [123.; 3]);
            }
        }
    }
    #[test]
    fn zero_drive_history_elision_and_admission() {
        let g = GlobalYee64::new([5, 6, 7]).unwrap();
        let p = AxisCpml64 {
            electric: core::array::from_fn(|a| vec![[1., 0., 1.]; g.cells()[a] as usize + 1]),
            magnetic: core::array::from_fn(|a| vec![[1., 0., 1.]; g.cells()[a] as usize]),
        };
        for f in [Field::Electric, Field::Magnetic] {
            let budget = CpmlHistory64::required_bytes(g, f, &p, 17).unwrap();
            assert!(CpmlHistory64::new(g, f, &p, 17, budget - 1).is_err());
            let mut h = CpmlHistory64::new(g, f, &p, 17, budget).unwrap();
            assert_eq!(h.stored_values(), 0);
            for c in 0..3 {
                let b = g.bounds(f, c).unwrap();
                for term in 0..2 {
                    let mut row = vec![7.; (b.end[2] - b.start[2]) as usize];
                    h.copy_z_row(c, term, b.start, &mut row).unwrap();
                    assert!(row.iter().all(|v| v.to_bits() == 0));
                }
            }
            assert!(h.copy_z_row(3, 0, [0; 3], &mut []).is_err());
            assert!(h.copy_z_row(0, 0, [u64::MAX; 3], &mut []).is_err());
            assert_eq!(h.get(0), Ok(0.));
            assert_eq!(h.set(0, 1.), Err(Error::NonzeroOmittedHistory));
            assert_eq!(h.set(0, f64::NAN), Err(Error::NonzeroOmittedHistory));
            assert_eq!(h.set(0, 0.), Ok(()));
            assert_eq!(h.get(2 * g.count(f)), Err(Error::InvalidIndex));
        }
    }
    #[test]
    fn x_strip_ranges_partition_all_active_histories() {
        let g = GlobalYee64::new([7, 6, 5]).unwrap();
        let p = AxisCpml64 {
            electric: core::array::from_fn(|a| {
                (0..=g.cells()[a])
                    .map(|q| {
                        if q < 2 || q > g.cells()[a] - 2 {
                            [1., -0.2, 0.9]
                        } else {
                            [1., 0., 1.]
                        }
                    })
                    .collect()
            }),
            magnetic: core::array::from_fn(|a| {
                (0..g.cells()[a])
                    .map(|q| {
                        if q < 2 || q >= g.cells()[a] - 2 {
                            [1., -0.2, 0.9]
                        } else {
                            [1., 0., 1.]
                        }
                    })
                    .collect()
            }),
        };
        for f in [Field::Electric, Field::Magnetic] {
            let history = CpmlHistory64::new(g, f, &p, 17, 1 << 20).unwrap();
            let strips = [[0, 2], [2, 5], [5, 8]];
            let ranges = strips.map(|s| history.x_strip_ranges(s[0], s[1]).unwrap());
            let mut owners = vec![0u8; history.stored_values() as usize];
            for strip in ranges {
                for [lo, hi] in strip {
                    for i in lo..hi {
                        owners[i as usize] += 1;
                    }
                }
            }
            assert!(owners.iter().all(|&n| n == 1));
            for i in 0..2 * g.count(f) {
                if let Some(compact) = history.compact_index(i).unwrap() {
                    let (_, q) = g.decode(f, i % g.count(f)).unwrap();
                    let owner = strips
                        .iter()
                        .position(|s| q[0] >= s[0] && q[0] < s[1])
                        .unwrap();
                    assert!(
                        ranges[owner]
                            .iter()
                            .any(|r| compact >= r[0] && compact < r[1])
                    );
                }
            }
            assert!(history.x_strip_ranges(2, 2).is_err());
            assert!(history.x_strip_ranges(0, 9).is_err());
        }
    }
}
