//! Concatenate optional scene observations without changing the native kernels.
//!
//! The resident observer consumes one CSR scalar row and one E/H clock flag per
//! output. Radiation tangential components and surface-current jumps therefore
//! share its existing device-side DFT with ordinary field probes. Rows and
//! coefficients are copied verbatim, including signed current-jump weights.
//! The caller supplies the complete forward frequency count: current CUDA
//! executors accumulate every row at that roster, then outputs select requested
//! frequencies. A subset is not an independent device frequency roster.

use crate::physical::PhysicalObserver;
use std::ops::Range;

/// Prepared read-only observations and row ranges in the caller's part order.
pub struct JoinedObservers {
    pub observer: PhysicalObserver,
    pub ranges: Vec<Range<usize>>,
    /// FP64 complex accumulators plus one u64 sample counter per scalar row.
    pub accumulator_bytes: usize,
}

/// Validate and concatenate CSR observations before allocating the joined data.
///
/// No interpolation, sorting, summing, or phase adjustment happens here. The
/// existing observer applies E at `(n+1)dt` and H at `(n+1/2)dt`. An empty part
/// is permitted and retains an empty range; a nonempty observation requires at
/// least one forward frequency. `max_accumulator_bytes` is an explicit bound on
/// device accumulator/counter storage, not a cap on the immutable CSR metadata.
pub fn join_observers(
    parts: &[&PhysicalObserver],
    electric_count: usize,
    magnetic_count: usize,
    frequency_count: usize,
    max_accumulator_bytes: usize,
) -> Result<JoinedObservers, String> {
    let invalid = || "Scene observation rows have invalid CSR supports.".to_owned();
    let overflow = || "Scene observation storage size overflows the address space.".to_owned();
    let mut rows = 0usize;
    let mut terms = 0usize;
    for part in parts {
        let count = part.magnetic.len();
        if part.offsets.len() != count.checked_add(1).ok_or_else(overflow)?
            || part.offsets.first() != Some(&0)
            || part.offsets.last() != Some(&part.indices.len())
            || part.indices.len() != part.coefficients.len()
            || part.offsets.windows(2).any(|w| w[0] > w[1])
            || part.coefficients.iter().any(|v| !v.is_finite())
        {
            return Err(invalid());
        }
        for row in 0..count {
            let range = part.offsets[row]..part.offsets[row + 1];
            if range.is_empty()
                || part.indices[range].iter().any(|&index| {
                    index
                        >= if part.magnetic[row] {
                            magnetic_count
                        } else {
                            electric_count
                        }
                })
            {
                return Err(invalid());
            }
        }
        rows = rows.checked_add(count).ok_or_else(overflow)?;
        terms = terms.checked_add(part.indices.len()).ok_or_else(overflow)?;
    }
    if rows > 0 && frequency_count == 0 {
        return Err("Scene observations require a nonempty forward frequency roster.".to_owned());
    }
    let accumulator_bytes = rows
        .checked_mul(frequency_count)
        .and_then(|n| n.checked_mul(16))
        .and_then(|n| {
            rows.checked_mul(8)
                .and_then(|counters| n.checked_add(counters))
        })
        .ok_or_else(overflow)?;
    if accumulator_bytes > max_accumulator_bytes {
        return Err("Scene observation accumulators exceed the requested byte cap.".to_owned());
    }
    // Vec extents also obey isize::MAX; reject them before reserve can panic.
    let offsets = rows.checked_add(1).ok_or_else(overflow)?;
    if offsets > isize::MAX as usize / std::mem::size_of::<usize>()
        || terms > isize::MAX as usize / std::mem::size_of::<usize>()
        || terms > isize::MAX as usize / std::mem::size_of::<f64>()
    {
        return Err(overflow());
    }
    let mut observer = PhysicalObserver {
        offsets: Vec::with_capacity(offsets),
        indices: Vec::with_capacity(terms),
        coefficients: Vec::with_capacity(terms),
        magnetic: Vec::with_capacity(rows),
    };
    observer.offsets.push(0);
    let mut ranges = Vec::with_capacity(parts.len());
    for part in parts {
        let start = observer.magnetic.len();
        let base = observer.indices.len();
        observer.indices.extend_from_slice(&part.indices);
        observer.coefficients.extend_from_slice(&part.coefficients);
        observer.magnetic.extend_from_slice(&part.magnetic);
        observer
            .offsets
            .extend(part.offsets.iter().skip(1).map(|offset| base + offset));
        ranges.push(start..observer.magnetic.len());
    }
    Ok(JoinedObservers {
        observer,
        ranges,
        accumulator_bytes,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::observe::{Complex64, accumulate, interpolate, phase};

    fn rows() -> PhysicalObserver {
        PhysicalObserver {
            offsets: vec![0, 2, 3],
            indices: vec![1, 3, 2],
            coefficients: vec![0.5, -0.25, 2.],
            magnetic: vec![false, true],
        }
    }

    #[test]
    fn joined_rows_preserve_legacy_bits_and_signed_jump_weights() {
        let legacy = rows();
        let extra = PhysicalObserver {
            offsets: vec![0, 2],
            indices: vec![1, 2],
            coefficients: vec![1., -1.],
            magnetic: vec![true],
        };
        let joined = join_observers(&[&legacy, &extra], 4, 3, 2, 120).unwrap();
        assert_eq!(joined.ranges, vec![0..2, 2..3]);
        assert_eq!(joined.accumulator_bytes, 120);
        assert_eq!(joined.observer.offsets, vec![0, 2, 3, 5]);
        assert_eq!(joined.observer.indices, vec![1, 3, 2, 1, 2]);
        assert_eq!(joined.observer.magnetic, vec![false, true, true]);
        for (&a, &b) in joined
            .observer
            .coefficients
            .iter()
            .zip(&legacy.coefficients)
        {
            assert_eq!(a.to_bits(), b.to_bits());
        }
        let e = [0., 2., 3., 4.];
        let h = [0., 4., 1.];
        for n in 0..legacy.magnetic.len() {
            let r = legacy.offsets[n]..legacy.offsets[n + 1];
            let j = joined.observer.offsets[n]..joined.observer.offsets[n + 1];
            let field: &[f32] = if legacy.magnetic[n] { &h } else { &e };
            let before = interpolate(field, &legacy.indices[r.clone()], &legacy.coefficients[r]);
            let after = interpolate(
                field,
                &joined.observer.indices[j.clone()],
                &joined.observer.coefficients[j],
            );
            let p = phase(1.2e9, 7, 2e-12, legacy.magnetic[n]);
            let mut a = Complex64::default();
            let mut b = Complex64::default();
            accumulate(&mut a, before, p);
            accumulate(&mut b, after, p);
            assert_eq!(a.re.to_bits(), b.re.to_bits());
            assert_eq!(a.im.to_bits(), b.im.to_bits());
        }
        assert_eq!(interpolate(&h, &[1, 2], &[1., -1.]), 3.);
    }

    #[test]
    fn bounds_and_accumulator_cap_are_checked_before_joining() {
        let valid = rows();
        assert!(
            join_observers(&[&valid], 4, 3, 2, 79)
                .err()
                .unwrap()
                .contains("byte cap")
        );
        assert!(join_observers(&[&valid], 3, 3, 2, 80).is_err());
        assert!(join_observers(&[&valid], 4, 2, 2, 80).is_err());
        assert!(join_observers(&[&valid], 4, 3, 0, 80).is_err());
        assert!(join_observers(&[&valid], 4, 3, usize::MAX, usize::MAX).is_err());
        let mut malformed = rows();
        malformed.offsets[1] = 4;
        assert!(join_observers(&[&malformed], 4, 3, 2, 80).is_err());
        malformed = rows();
        malformed.coefficients[0] = f64::NAN;
        assert!(join_observers(&[&malformed], 4, 3, 2, 80).is_err());
    }

    #[test]
    fn empty_parts_retain_ranges_without_storage() {
        let empty = PhysicalObserver {
            offsets: vec![0],
            indices: vec![],
            coefficients: vec![],
            magnetic: vec![],
        };
        let joined = join_observers(&[&empty], 0, 0, 0, 0).unwrap();
        assert_eq!(joined.ranges, vec![0..0]);
        assert_eq!(joined.observer.offsets, vec![0]);
        assert_eq!(joined.accumulator_bytes, 0);
    }
}
