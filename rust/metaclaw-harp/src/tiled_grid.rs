//! Checked global Yee addressing and exact tile ownership/halo support.
//!
//! This module allocates no field arrays and does not raise any scene resource
//! gate. Global addresses are u64; the legacy native Layout ABI is unchanged.
//! Halos are copies of global neighbors, never artificial absorbing boundaries.
//! Large address support is not evidence of admitted large-grid propagation.
use crate::Error;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Field {
    Electric,
    Magnetic,
}
impl Field {
    const fn slot(self) -> usize {
        match self {
            Self::Electric => 0,
            Self::Magnetic => 1,
        }
    }
    pub const fn opposite(self) -> Self {
        match self {
            Self::Electric => Self::Magnetic,
            Self::Magnetic => Self::Electric,
        }
    }
}

/// Half-open bounds in logical Yee lattice coordinates, not packed indices.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct Bounds64 {
    pub start: [u64; 3],
    pub end: [u64; 3],
}
impl Bounds64 {
    pub fn contains(&self, point: [u64; 3]) -> bool {
        (0..3).all(|a| point[a] >= self.start[a] && point[a] < self.end[a])
    }
    pub fn count(&self) -> Result<u64, Error> {
        (0..3).try_fold(1u64, |n, a| {
            n.checked_mul(
                self.end[a]
                    .checked_sub(self.start[a])
                    .ok_or(Error::InvalidGrid)?,
            )
            .ok_or(Error::Overflow)
        })
    }
    fn intersection(self, other: Self) -> Self {
        let start = core::array::from_fn(|a| self.start[a].max(other.start[a]));
        let end = core::array::from_fn(|a| self.end[a].min(other.end[a]).max(start[a]));
        Self { start, end }
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct GlobalYee64 {
    cells: [u64; 3],
    dims: [[[u64; 3]; 3]; 2],
    offsets: [[u64; 3]; 2],
    counts: [u64; 2],
}
impl GlobalYee64 {
    pub fn new(cells: [u64; 3]) -> Result<Self, Error> {
        if cells.iter().any(|&n| n < 2) {
            return Err(Error::InvalidGrid);
        }
        let mut out = Self {
            cells,
            dims: [[[0; 3]; 3]; 2],
            offsets: [[0; 3]; 2],
            counts: [0; 2],
        };
        for f in [Field::Electric, Field::Magnetic] {
            for c in 0..3 {
                let mut count = 1u64;
                for (a, &n) in cells.iter().enumerate() {
                    let d = match f {
                        Field::Electric => n - u64::from(a != c),
                        Field::Magnetic => {
                            n.checked_add(u64::from(a == c)).ok_or(Error::Overflow)?
                        }
                    };
                    out.dims[f.slot()][c][a] = d;
                    count = count.checked_mul(d).ok_or(Error::Overflow)?;
                }
                out.offsets[f.slot()][c] = out.counts[f.slot()];
                out.counts[f.slot()] = out.counts[f.slot()]
                    .checked_add(count)
                    .ok_or(Error::Overflow)?;
            }
        }
        Ok(out)
    }
    pub const fn cells(&self) -> [u64; 3] {
        self.cells
    }
    pub const fn count(&self, field: Field) -> u64 {
        self.counts[field.slot()]
    }
    pub fn dims(&self, field: Field, component: usize) -> Option<[u64; 3]> {
        self.dims[field.slot()].get(component).copied()
    }
    pub fn offset(&self, field: Field, component: usize) -> Option<u64> {
        self.offsets[field.slot()].get(component).copied()
    }
    pub fn bounds(&self, field: Field, component: usize) -> Option<Bounds64> {
        let dims = self.dims(field, component)?;
        let start = core::array::from_fn(|a| u64::from(field == Field::Electric && a != component));
        Some(Bounds64 {
            start,
            end: core::array::from_fn(|a| start[a] + dims[a]),
        })
    }
    /// Global physical node coordinate. E transverse boundary nodes are absent,
    /// exactly as in legacy Layout; only true exterior zeros return None.
    pub fn index(&self, field: Field, component: usize, point: [u64; 3]) -> Option<u64> {
        let bounds = self.bounds(field, component)?;
        if !bounds.contains(point) {
            return None;
        }
        let d = self.dims(field, component)?;
        let q = core::array::from_fn::<_, 3, _>(|a| point[a] - bounds.start[a]);
        Some(self.offsets[field.slot()][component] + (q[0] * d[1] + q[1]) * d[2] + q[2])
    }
    pub fn decode(&self, field: Field, index: u64) -> Option<(usize, [u64; 3])> {
        if index >= self.count(field) {
            return None;
        }
        let c = if index >= self.offsets[field.slot()][2] {
            2
        } else if index >= self.offsets[field.slot()][1] {
            1
        } else {
            0
        };
        let d = self.dims[field.slot()][c];
        let q = index - self.offsets[field.slot()][c];
        let start = self.bounds(field, c)?.start;
        Some((
            c,
            [
                q / d[2] / d[1] + start[0],
                (q / d[2]) % d[1] + start[1],
                q % d[2] + start[2],
            ],
        ))
    }
    /// Four opposite-field reads in the same term order as update_e/h_cell.
    /// A missing read denotes a true global exterior boundary, never a tile seam.
    pub fn curl_sources(&self, field: Field, index: u64) -> Option<[Option<Sample64>; 4]> {
        let (c, g) = self.decode(field, index)?;
        let mut out = [None; 4];
        let mut term = 0;
        match field {
            Field::Magnetic => {
                for term in 0..2 {
                    let b = (c + 1 + term) % 3;
                    let source_c = (c + 2 - term) % 3;
                    let mut next = g;
                    next[b] = next[b].checked_add(1)?;
                    out[2 * term] = self.sample(Field::Electric, source_c, g);
                    out[2 * term + 1] = self.sample(Field::Electric, source_c, next);
                }
            }
            Field::Electric => {
                for source_c in 0..3 {
                    if source_c == c {
                        continue;
                    }
                    let b = 3 - source_c - c;
                    let mut prior = g;
                    prior[b] = prior[b].checked_sub(1)?;
                    out[2 * term] = self.sample(Field::Magnetic, source_c, g);
                    out[2 * term + 1] = self.sample(Field::Magnetic, source_c, prior);
                    term += 1;
                }
            }
        }
        Some(out)
    }
    fn sample(&self, field: Field, component: usize, point: [u64; 3]) -> Option<Sample64> {
        Some(Sample64 {
            index: self.index(field, component, point)?,
            component,
            point,
        })
    }
}
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct Sample64 {
    pub index: u64,
    pub component: usize,
    pub point: [u64; 3],
}

/// Allocation-free primary-cell tiling; field ownership respects Yee staggering.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct TilePlan64 {
    grid: GlobalYee64,
    extent: [u64; 3],
    tiles: [u64; 3],
    count: u64,
}
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct Tile64 {
    pub id: u64,
    pub coordinate: [u64; 3],
    pub cells: Bounds64,
}
impl TilePlan64 {
    pub fn new(grid: GlobalYee64, extent: [u64; 3]) -> Result<Self, Error> {
        if extent.contains(&0) {
            return Err(Error::InvalidGrid);
        }
        let tiles = core::array::from_fn(|a| grid.cells[a].div_ceil(extent[a]));
        let count = tiles
            .iter()
            .try_fold(1u64, |n, &d| n.checked_mul(d).ok_or(Error::Overflow))?;
        Ok(Self {
            grid,
            extent,
            tiles,
            count,
        })
    }
    pub const fn count(&self) -> u64 {
        self.count
    }
    pub const fn grid(&self) -> GlobalYee64 {
        self.grid
    }
    pub fn tile(&self, id: u64) -> Option<Tile64> {
        if id >= self.count {
            return None;
        }
        let coordinate = [
            id / self.tiles[2] / self.tiles[1],
            (id / self.tiles[2]) % self.tiles[1],
            id % self.tiles[2],
        ];
        let start = core::array::from_fn(|a| coordinate[a] * self.extent[a]);
        let end =
            core::array::from_fn(|a| start[a] + self.extent[a].min(self.grid.cells[a] - start[a]));
        Some(Tile64 {
            id,
            coordinate,
            cells: Bounds64 { start, end },
        })
    }
    /// A boundary-normal H sample at node N belongs to the final primary cell.
    /// All other samples belong to the tile containing their logical coordinate.
    pub fn owner(&self, field: Field, index: u64) -> Option<u64> {
        let (_, point) = self.grid.decode(field, index)?;
        let q: [u64; 3] =
            core::array::from_fn(|a| point[a].min(self.grid.cells[a] - 1) / self.extent[a]);
        Some((q[0] * self.tiles[1] + q[1]) * self.tiles[2] + q[2])
    }
    pub fn owned(&self, tile_id: u64, field: Field, component: usize) -> Option<Bounds64> {
        let tile = self.tile(tile_id)?;
        let mut bounds = tile.cells;
        if field == Field::Magnetic
            && component < 3
            && bounds.end[component] == self.grid.cells[component]
        {
            bounds.end[component] = bounds.end[component].checked_add(1)?;
        }
        Some(bounds.intersection(self.grid.bounds(field, component)?))
    }
    /// One logical-lattice halo around the primary tile, clipped only at the
    /// physical exterior. This intentionally includes some unused corners.
    pub fn read_halo(&self, tile_id: u64, field: Field, component: usize) -> Option<Bounds64> {
        let tile = self.tile(tile_id)?;
        let bounds = Bounds64 {
            start: core::array::from_fn(|a| tile.cells.start[a].saturating_sub(1)),
            end: core::array::from_fn(|a| tile.cells.end[a].saturating_add(1)),
        };
        Some(bounds.intersection(self.grid.bounds(field, component)?))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Layout;
    #[test]
    fn legacy_address_parity_all_staggered_nodes() {
        for cells in [[2, 2, 2], [3, 4, 5], [11, 7, 13]] {
            let old = Layout::new(cells).unwrap();
            let grid = GlobalYee64::new(cells.map(|n| n as u64)).unwrap();
            for field in [Field::Electric, Field::Magnetic] {
                let electric = field == Field::Electric;
                assert_eq!(grid.count(field), old.count(electric) as u64);
                for i in 0..old.count(electric) {
                    let (c, mut g) = old.decode(i, electric);
                    if electric {
                        for (a, v) in g.iter_mut().enumerate() {
                            if a != c {
                                *v += 1;
                            }
                        }
                    }
                    let point = g.map(|n| n as u64);
                    assert_eq!(grid.decode(field, i as u64), Some((c, point)));
                    assert_eq!(grid.index(field, c, point), Some(i as u64));
                }
                assert!(grid.decode(field, grid.count(field)).is_none());
            }
            for c in 0..3 {
                for x in 0..=cells[0] {
                    for y in 0..=cells[1] {
                        for z in 0..=cells[2] {
                            let g = [x as i32, y as i32, z as i32];
                            let p = [x as u64, y as u64, z as u64];
                            assert_eq!(
                                grid.index(Field::Electric, c, p),
                                old.electric_index(c, g).map(|i| i as u64)
                            );
                            assert_eq!(
                                grid.index(Field::Magnetic, c, p),
                                old.magnetic_index(c, g).map(|i| i as u64)
                            );
                        }
                    }
                }
            }
        }
    }
    #[test]
    fn large_index_round_trip_without_allocation() {
        let grid = GlobalYee64::new([16_384, 16_384, 1024]).unwrap();
        assert!(grid.count(Field::Electric) > u32::MAX as u64);
        assert!(Layout::new([16_384, 16_384, 1024]).is_err());
        for field in [Field::Electric, Field::Magnetic] {
            for i in [0, (1u64 << 32) + 19, grid.count(field) - 1] {
                let (c, p) = grid.decode(field, i).unwrap();
                assert_eq!(grid.index(field, c, p), Some(i));
            }
        }
        let plan = TilePlan64::new(grid, [64, 64, 32]).unwrap();
        let last = plan.tile(plan.count() - 1).unwrap();
        assert_eq!(last.cells.end, grid.cells());
        assert_eq!(
            plan.owner(Field::Magnetic, grid.count(Field::Magnetic) - 1),
            Some(last.id)
        );
    }
    #[test]
    fn checked_overflow_invalid_components_and_empty_grids() {
        assert_eq!(GlobalYee64::new([1, 2, 2]), Err(Error::InvalidGrid));
        assert_eq!(GlobalYee64::new([u64::MAX, 2, 2]), Err(Error::Overflow));
        assert_eq!(GlobalYee64::new([1u64 << 40; 3]), Err(Error::Overflow));
        let grid = GlobalYee64::new([4; 3]).unwrap();
        assert_eq!(grid.index(Field::Electric, 3, [1; 3]), None);
        assert_eq!(TilePlan64::new(grid, [0, 2, 2]), Err(Error::InvalidGrid));
        let plan = TilePlan64::new(grid, [u64::MAX; 3]).unwrap();
        assert_eq!(plan.count(), 1);
        assert_eq!(plan.tile(0).unwrap().cells.end, [4; 3]);
    }
    #[test]
    fn unique_ownership_and_every_curl_read_in_exact_global_halo() {
        for extent in [[1, 1, 1], [3, 2, 4], [40, 40, 40]] {
            let grid = GlobalYee64::new([7, 5, 9]).unwrap();
            let plan = TilePlan64::new(grid, extent).unwrap();
            for field in [Field::Electric, Field::Magnetic] {
                let mut owned = 0u64;
                for tile in 0..plan.count() {
                    for c in 0..3 {
                        owned += plan.owned(tile, field, c).unwrap().count().unwrap();
                    }
                }
                assert_eq!(owned, grid.count(field));
                for i in 0..grid.count(field) {
                    let (c, p) = grid.decode(field, i).unwrap();
                    let owner = plan.owner(field, i).unwrap();
                    assert!(plan.owned(owner, field, c).unwrap().contains(p));
                    for read in grid.curl_sources(field, i).unwrap().into_iter().flatten() {
                        assert_eq!(
                            grid.index(field.opposite(), read.component, read.point),
                            Some(read.index)
                        );
                        assert!(
                            plan.read_halo(owner, field.opposite(), read.component)
                                .unwrap()
                                .contains(read.point)
                        );
                    }
                }
            }
        }
    }
}
