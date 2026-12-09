//! Cache-tiled wavefronts. The Yee dependencies lie in the same or an earlier
//! band of x + substep. A band must contain an entire rank-one terminal.
use std::ffi::OsStr;

const DEPTH: usize = 16;
const WIDTH: usize = 24;
pub(super) const BATCH: usize = 64;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Schedule {
    Flat,
    Temporal,
}

impl Schedule {
    pub fn select(
        working_set_bytes: usize,
        l2_cache_bytes: usize,
        depth_override: Option<&OsStr>,
    ) -> Result<Self, &'static str> {
        match depth_override {
            Some(value) if value == "1" => Ok(Self::Flat),
            Some(value) if value == "16" => Ok(Self::Temporal),
            Some(_) => Err("METACLAW_HARP_TILED_DEPTH must be 1 or 16"),
            // Reserve one quarter of L2. Rounding the reserve up keeps the
            // 75% boundary exact even for odd sizes, without multiplication.
            None if working_set_bytes <= l2_cache_bytes - l2_cache_bytes.div_ceil(4) => {
                Ok(Self::Flat)
            }
            None => Ok(Self::Temporal),
        }
    }

    pub fn depth(self) -> usize {
        match self {
            Self::Flat => 1,
            Self::Temporal => DEPTH,
        }
    }

    pub fn width(self, nx: usize) -> usize {
        match self {
            Self::Flat => nx,
            Self::Temporal => WIDTH,
        }
    }

    pub fn bounds(self, nx: usize, spans: &[[usize; 2]; 2]) -> Vec<usize> {
        match self {
            Self::Flat => vec![0, nx],
            Self::Temporal => temporal_bounds(nx, spans),
        }
    }

    pub fn graph_steps(self, remaining: usize) -> usize {
        if remaining >= BATCH {
            BATCH
        } else if remaining >= self.depth() {
            self.depth()
        } else {
            1
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub(super) struct Slab {
    pub first: usize,
    pub count: usize,
    pub port_mask: u32,
}

fn temporal_bounds(nx: usize, spans: &[[usize; 2]; 2]) -> Vec<usize> {
    let end = nx + DEPTH - 1;
    let mut cuts = vec![0];
    // Resolve overlapping forbidden ranges in spatial order even when the
    // scene numbers its downstream terminal first.
    let mut ordered = *spans;
    ordered.sort_unstable();
    for x in (WIDTH..end).step_by(WIDTH) {
        let mut cut = x;
        for [lo, hi] in ordered {
            if lo < cut && cut < hi + DEPTH {
                cut = hi + DEPTH;
            }
        }
        if cut < end && cut > *cuts.last().unwrap() {
            cuts.push(cut);
        }
    }
    cuts.push(end);
    cuts
}

pub(super) fn sweep(
    nx: usize,
    spans: &[[usize; 2]; 2],
    cuts: &[usize],
    depth: usize,
) -> impl Iterator<Item = (usize, Slab)> {
    cuts.windows(2).flat_map(move |band| {
        (0..depth).filter_map(move |j| {
            let first = band[0].saturating_sub(j);
            let end = band[1].saturating_sub(j).min(nx);
            let count = end.checked_sub(first).filter(|&n| n > 0)?;
            let mut port_mask = 0;
            for (p, &[lo, hi]) in spans.iter().enumerate() {
                if (first..end).contains(&lo) {
                    debug_assert!(hi < end);
                    port_mask |= 1 << p;
                }
            }
            Some((
                j,
                Slab {
                    first,
                    count,
                    port_mask,
                },
            ))
        })
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fil005_schedule_uses_active_device_l2() {
        let yee_bytes = 30_627_480;
        let spans = [[28, 30], [100, 106]];
        let flat = Schedule::select(yee_bytes, 96 << 20, None).unwrap();
        assert_eq!((flat.depth(), flat.width(131)), (1, 131));
        assert_eq!(flat.bounds(131, &spans), [0, 131]);
        let tiled = Schedule::select(yee_bytes, 6 << 20, None).unwrap();
        assert_eq!((tiled.depth(), tiled.width(131)), (16, 24));
        assert!(tiled.bounds(131, &spans).len() > 2);
    }

    #[test]
    fn automatic_cutoff_includes_exactly_three_quarters_of_l2() {
        let l2 = 96 << 20;
        assert_eq!(Schedule::select(72 << 20, l2, None), Ok(Schedule::Flat));
        assert_eq!(
            Schedule::select((72 << 20) + 1, l2, None),
            Ok(Schedule::Temporal)
        );
        assert_eq!(Schedule::select(4, 5, None), Ok(Schedule::Temporal));
        assert_eq!(Schedule::select(1, 0, None), Ok(Schedule::Temporal));
        assert_eq!(
            Schedule::select(usize::MAX, usize::MAX, None),
            Ok(Schedule::Temporal)
        );
    }

    #[test]
    fn explicit_depth_overrides_both_cache_decisions() {
        assert_eq!(
            Schedule::select(30_627_480, 6 << 20, Some(OsStr::new("1"))),
            Ok(Schedule::Flat)
        );
        assert_eq!(
            Schedule::select(30_627_480, 96 << 20, Some(OsStr::new("16"))),
            Ok(Schedule::Temporal)
        );
        assert!(Schedule::select(30_627_480, 96 << 20, Some(OsStr::new("8"))).is_err());
    }

    #[test]
    fn tiles_preserve_yee_dependencies_and_entire_port_supports() {
        for (nx, spans) in [
            (131, [[28, 30], [100, 106]]),
            (51, [[29, 42], [18, 27]]),
            (7, [[3, 3], [1, 6]]),
            (25, [[24, 24], [0, 0]]),
        ] {
            let mut h = vec![0; nx];
            let mut e = vec![0; nx];
            let mut ports = [0; 2];
            for (step, s) in sweep(nx, &spans, &Schedule::Temporal.bounds(nx, &spans), DEPTH) {
                let band = s.first..s.first + s.count;
                for x in band.clone() {
                    assert_eq!(e[x], step);
                    if x + 1 < nx {
                        assert_eq!(e[x + 1], step);
                    }
                    assert_eq!(h[x], step);
                    h[x] += 1;
                }
                for x in band.clone() {
                    assert_eq!(h[x], step + 1);
                    if x > 0 {
                        assert_eq!(h[x - 1], step + 1);
                    }
                    e[x] += 1;
                }
                for (p, &[lo, hi]) in spans.iter().enumerate() {
                    let inside = (lo..=hi).filter(|x| band.contains(x)).count();
                    if s.port_mask & (1 << p) != 0 {
                        assert_eq!(inside, hi - lo + 1);
                        assert_eq!(ports[p], step);
                        ports[p] += 1;
                    } else {
                        assert_eq!(inside, 0);
                    }
                }
            }
            assert_eq!(ports, [DEPTH; 2]);
            assert!(h.iter().chain(&e).all(|&n| n == DEPTH));
        }
    }

    #[test]
    fn partial_graph_batches_advance_each_requested_step_exactly_once() {
        for requested in [1, 15, 16, 17, 63, 64, 65, 4099, 1_054_899] {
            let mut remaining = requested;
            let mut launches = [0; 3];
            while remaining > 0 {
                let n = Schedule::Temporal.graph_steps(remaining);
                remaining = remaining.checked_sub(n).unwrap();
                launches[if n == BATCH {
                    0
                } else if n == DEPTH {
                    1
                } else {
                    2
                }] += 1;
            }
            assert_eq!(
                launches,
                [
                    requested / BATCH,
                    requested % BATCH / DEPTH,
                    requested % DEPTH
                ]
            );
        }
        for remaining in 1..=BATCH + 1 {
            let n = Schedule::Flat.graph_steps(remaining);
            assert_eq!(n, if remaining >= BATCH { BATCH } else { 1 });
        }
    }
}
