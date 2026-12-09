//! Exact unsigned division for host-admitted Yee storage coordinates.
//!
//! A descriptor carries the divisor and its reciprocal, so coordinate decode
//! uses an integer high product and one correction instead of device division.
//! This changes only integer indexing; it does not touch field arithmetic.

/// Positive divisor and `floor(2^32 / divisor)` (zero for divisor one).
/// The two words form a padding-free kernel parameter image.
#[repr(C)]
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct Divider {
    divisor: u32,
    reciprocal: u32,
}

impl Divider {
    /// Prepare an exact divider on the host. Zero is not a valid extent.
    pub const fn new(divisor: u32) -> Option<Self> {
        if divisor == 0 {
            return None;
        }
        Some(Self {
            divisor,
            reciprocal: if divisor == 1 {
                0
            } else {
                ((1u64 << 32) / divisor as u64) as u32
            },
        })
    }

    /// Exact quotient and remainder for every `u32` numerator.
    ///
    /// For `d > 1`, replacing `2^32/d` with its floor underestimates the
    /// quotient by at most one: `n < 2^32`, so the product's error is less
    /// than one quotient unit. The residual therefore needs one correction.
    #[inline(always)]
    pub fn quotient_remainder(self, numerator: u32) -> (u32, u32) {
        if self.divisor == 1 {
            return (numerator, 0);
        }
        let quotient = ((u64::from(numerator) * u64::from(self.reciprocal)) >> 32) as u32;
        let remainder = numerator - quotient * self.divisor;
        if remainder >= self.divisor {
            (quotient + 1, remainder - self.divisor)
        } else {
            (quotient, remainder)
        }
    }

    /// Exact quotient; useful when the caller does not need the remainder.
    #[inline(always)]
    pub fn quotient(self, numerator: u32) -> u32 {
        self.quotient_remainder(numerator).0
    }
}

use crate::Layout;

/// By-value Yee stage parameters. `rank`/`descriptors` address compact CPML
/// histories (packed entrypoints only; null/zero for the dense entrypoints,
/// whose histories are term-major: slots `t` and `n + t`). All arrays belong
/// to one context and have the exact extents of `layout`.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct YeeParams {
    pub layout: Layout,
    pub dt: f32,
    pub widths: *const f32,
    pub sh: *const f32,
    pub ie: *const f32,
    pub ca: *const f32,
    pub cb: *const f32,
    pub profiles: *const f32,
    pub pec: *const u8,
    pub e: *mut f32,
    pub h: *mut f32,
    pub e_history: *mut f32,
    pub h_history: *mut f32,
    pub rank: *const i32,
    pub descriptors: [i32; 24],
    /// Exact coordinate dividers: E components then H, (d1, d2) per component.
    pub coordinate_divisors: [Divider; 12],
}

impl YeeParams {
    /// Integer-only coordinate decoding, precomputed after Layout admission.
    pub fn coordinate_divisors(l: &Layout) -> Option<[Divider; 12]> {
        let mut out = [Divider::new(1)?; 12];
        for (kind, base) in [4, 16].into_iter().enumerate() {
            for c in 0..3 {
                for axis in 0..2 {
                    let d = u32::try_from(l.v[base + 3 * c + 1 + axis]).ok()?;
                    out[6 * kind + 2 * c + axis] = Divider::new(d)?;
                }
            }
        }
        Some(out)
    }

    /// Storage coordinates of cell `t` of component `C`, exactly
    /// `stencil::{e,h}_coordinates` for every admitted cell (`t >= offset`).
    #[inline(always)]
    pub fn coordinates<const C: usize, const E: bool>(&self, t: usize) -> [i32; 3] {
        let kind = if E { 0 } else { 1 };
        let offset = self.layout.v[if E { 13 + C } else { 25 + C }] as u32;
        let local = t as u32 - offset;
        let (yz, z) = self.coordinate_divisors[6 * kind + 2 * C + 1].quotient_remainder(local);
        let (x, y) = self.coordinate_divisors[6 * kind + 2 * C].quotient_remainder(yz);
        [x as i32, y as i32, z as i32]
    }
}

#[cfg(test)]
mod tests {
    use super::Divider;

    fn check(divisor: u32, numerator: u32) {
        let divider = Divider::new(divisor).unwrap();
        assert_eq!(
            divider.quotient_remainder(numerator),
            (numerator / divisor, numerator % divisor),
            "n={numerator}, d={divisor}"
        );
        assert_eq!(divider.quotient(numerator), numerator / divisor);
    }

    #[test]
    fn parameter_image_and_zero_admission() {
        assert_eq!(core::mem::size_of::<Divider>(), 8);
        assert_eq!(core::mem::align_of::<Divider>(), 4);
        assert!(Divider::new(0).is_none());
    }

    #[test]
    fn extremes_and_quotient_transition_boundaries() {
        let divisors = [
            1,
            2,
            3,
            4,
            5,
            7,
            8,
            15,
            16,
            17,
            29,
            30,
            31,
            32,
            33,
            60,
            61,
            62,
            255,
            256,
            257,
            32767,
            32768,
            32769,
            65535,
            65536,
            65537,
            (1 << 30) - 1,
            1 << 30,
            (1 << 30) + 1,
            (1 << 31) - 1,
            1 << 31,
            (1 << 31) + 1,
            u32::MAX - 1,
            u32::MAX,
        ];
        for divisor in divisors {
            for numerator in [0, 1, 2, u32::MAX / 2, u32::MAX - 1, u32::MAX] {
                check(divisor, numerator);
            }
            // Both sides of a multiple exercise exact quotient transitions
            // and the cases where the reciprocal estimate needs correction.
            for multiplier in [1u64, 2, 3, 7, 31, 255, 65535, u64::from(u32::MAX / divisor)] {
                let boundary = u64::from(divisor) * multiplier;
                for delta in [-1i64, 0, 1] {
                    let numerator = boundary as i64 + delta;
                    if (0..=i64::from(u32::MAX)).contains(&numerator) {
                        check(divisor, numerator as u32);
                    }
                }
            }
        }
    }

    #[test]
    fn all_small_extents_and_large_numerators() {
        for divisor in 1..=1024 {
            for numerator in 0..=4096 {
                check(divisor, numerator);
            }
            // Deterministic spread across the complete u32 range.
            let mut numerator = divisor.wrapping_mul(0x9e37_79b9);
            for _ in 0..256 {
                numerator ^= numerator << 13;
                numerator ^= numerator >> 17;
                numerator ^= numerator << 5;
                check(divisor, numerator);
            }
        }
    }

    #[test]
    fn two_axis_decode_matches_extreme_admitted_layouts() {
        // Each field's total storage extent is admitted below i32::MAX / 2.
        // Sample first/last cells and transitions in each zero-based axis.
        for [d0, d1, d2] in [
            [1u32, 1, 1],
            [7, 6, 5],
            [3, 61, 31],
            [273, 61, 30],
            [1, 32767, 32767],
            [32767, 1, 32767],
            [32767, 32767, 1],
        ] {
            let n = d0 * d1 * d2;
            assert!(n <= i32::MAX as u32 / 2);
            let dz = Divider::new(d2).unwrap();
            let dy = Divider::new(d1).unwrap();
            let decode = |t| {
                let (yz, z) = dz.quotient_remainder(t);
                let (x, y) = dy.quotient_remainder(yz);
                assert_eq!([x, y, z], [t / d2 / d1, t / d2 % d1, t % d2]);
            };
            for t in [0, n / 2, n - 1, d2 - 1, (d1 * d2 - 1).min(n - 1)] {
                decode(t);
            }
            if d2 < n {
                decode(d2);
            }
            if d1 * d2 < n {
                decode(d1 * d2);
            }
        }
    }
}
