//! Allocation-free plan for retaining native staggered tangential surface traces.
//! This module sizes/enumerates capture; it does not yet accumulate or write DFTs.
//! Face-local edge duplicates are intentional. H uses both normal-adjacent planes,
//! allowing the current linear collocation operator to be repeated offline.
use crate::{
    Error,
    field_storage64::FieldStorage64,
    tiled_grid::{Bounds64, Field, GlobalYee64},
};
#[derive(Clone, Copy, Debug)]
pub struct CaptureBlock64 {
    pub field: Field,
    pub component: usize,
    pub bounds: Bounds64,
    pub offset: u64,
}
pub struct SurfaceCapturePlan64 {
    grid: GlobalYee64,
    blocks: [CaptureBlock64; 24],
    traces: u64,
}
#[derive(Clone, Copy, Debug)]
pub struct CaptureStorage64 {
    pub traces: u64,
    pub live_fit_bytes: u64,
    pub complex_payload_bytes: u64,
    pub previous_window_bytes: u64,
    pub two_window_peak_bytes: u64,
}
impl SurfaceCapturePlan64 {
    pub fn new(grid: GlobalYee64, limits: [[u64; 2]; 3]) -> Result<Self, Error> {
        if (0..3).any(|a| {
            limits[a][0] < 1 || limits[a][0] >= limits[a][1] || limits[a][1] >= grid.cells()[a]
        }) {
            return Err(Error::InvalidGrid);
        }
        let empty = CaptureBlock64 {
            field: Field::Electric,
            component: 0,
            bounds: Bounds64 {
                start: [0; 3],
                end: [0; 3],
            },
            offset: 0,
        };
        let mut blocks = [empty; 24];
        let mut next = 0;
        let mut traces = 0u64;
        for normal in 0..3 {
            for side in 0..2 {
                for field in [Field::Electric, Field::Magnetic] {
                    for c in 0..3 {
                        if c == normal {
                            continue;
                        }
                        let face = limits[normal][side];
                        let mut start = limits.map(|x| x[0]);
                        let mut end = limits.map(|x| x[1]);
                        for (a, value) in end.iter_mut().enumerate() {
                            if a != normal
                                && ((field == Field::Electric && a != c)
                                    || (field == Field::Magnetic && a == c))
                            {
                                *value += 1;
                            }
                        }
                        if field == Field::Electric {
                            start[normal] = face;
                            end[normal] = face + 1;
                        } else {
                            start[normal] = face - 1;
                            end[normal] = face + 1;
                        }
                        let bounds = Bounds64 { start, end };
                        let global = grid.bounds(field, c).ok_or(Error::InvalidIndex)?;
                        if (0..3).any(|a| start[a] < global.start[a] || end[a] > global.end[a]) {
                            return Err(Error::InvalidGrid);
                        }
                        blocks[next] = CaptureBlock64 {
                            field,
                            component: c,
                            bounds,
                            offset: traces,
                        };
                        traces = traces.checked_add(bounds.count()?).ok_or(Error::Overflow)?;
                        next += 1;
                    }
                }
            }
        }
        Ok(Self {
            grid,
            blocks,
            traces,
        })
    }
    pub fn blocks(&self) -> &[CaptureBlock64; 24] {
        &self.blocks
    }
    pub fn traces(&self) -> u64 {
        self.traces
    }
    pub fn global_index(&self, block: usize, local: u64) -> Result<u64, Error> {
        let b = self.blocks.get(block).ok_or(Error::InvalidIndex)?;
        if local >= b.bounds.count()? {
            return Err(Error::InvalidIndex);
        }
        let d: [u64; 3] = core::array::from_fn(|a| b.bounds.end[a] - b.bounds.start[a]);
        let q = [
            local / d[2] / d[1] + b.bounds.start[0],
            (local / d[2]) % d[1] + b.bounds.start[1],
            local % d[2] + b.bounds.start[2],
        ];
        self.grid
            .index(b.field, b.component, q)
            .ok_or(Error::InvalidIndex)
    }
    pub fn storage(&self, segment: u64) -> Result<CaptureStorage64, Error> {
        let three = self.traces.checked_mul(3).ok_or(Error::Overflow)?;
        let two = self.traces.checked_mul(2).ok_or(Error::Overflow)?;
        let metadata = core::mem::size_of::<Self>() as u64 + 2 * 9 * 8 + 128;
        let live_fit_bytes = FieldStorage64::required_bytes(three, segment)?
            .checked_add(metadata)
            .ok_or(Error::Overflow)?;
        let complex_payload_bytes = two.checked_mul(8).ok_or(Error::Overflow)?;
        let previous_window_bytes = FieldStorage64::required_bytes(two, segment)?;
        let two_window_peak_bytes = live_fit_bytes
            .checked_add(previous_window_bytes)
            .ok_or(Error::Overflow)?;
        Ok(CaptureStorage64 {
            traces: self.traces,
            live_fit_bytes,
            complex_payload_bytes,
            previous_window_bytes,
            two_window_peak_bytes,
        })
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn all_native_trace_addresses_and_exact_storage_counts() {
        let g = GlobalYee64::new([8, 9, 10]).unwrap();
        let p = SurfaceCapturePlan64::new(g, [[2, 6], [2, 7], [2, 8]]).unwrap();
        assert_eq!(p.traces(), 12 * (4 * 5 + 5 * 6 + 6 * 4 + 4 + 5 + 6));
        let mut count = 0;
        for (i, b) in p.blocks().iter().enumerate() {
            assert_eq!(b.offset, count);
            for j in 0..b.bounds.count().unwrap() {
                let address = p.global_index(i, j).unwrap();
                let (c, q) = g.decode(b.field, address).unwrap();
                assert_eq!(c, b.component);
                assert!(b.bounds.contains(q));
            }
            count += b.bounds.count().unwrap();
            assert!(p.global_index(i, b.bounds.count().unwrap()).is_err());
        }
        assert_eq!(count, p.traces());
        let s = p.storage(31).unwrap();
        assert_eq!(s.complex_payload_bytes, count * 16);
        assert!(s.live_fit_bytes > count * 24);
        assert!(s.two_window_peak_bytes > count * 40);
        assert!(SurfaceCapturePlan64::new(g, [[0, 6], [2, 7], [2, 8]]).is_err());
    }
    #[test]
    fn illustrative_full_surface_plan_without_allocating_fields() {
        let p = SurfaceCapturePlan64::new(
            GlobalYee64::new([8577, 8577, 145]).unwrap(),
            [[16, 8561], [16, 8561], [16, 129]],
        )
        .unwrap();
        assert_eq!(p.traces(), 899_584_776);
        assert_eq!(
            p.storage(1 << 20).unwrap().complex_payload_bytes,
            14_393_356_416
        );
    }
}
