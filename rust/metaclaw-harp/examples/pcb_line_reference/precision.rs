//! Finite double-double arithmetic for the opt-in real DC reference only.
use super::{Result, require};
use std::ops::{Add, Div, Mul, Neg, Sub};
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Dd {
    pub hi: f64,
    pub lo: f64,
}
impl From<f64> for Dd {
    fn from(hi: f64) -> Self {
        Self { hi, lo: 0. }
    }
}
fn sum(a: f64, b: f64) -> (f64, f64) {
    let s = a + b;
    let v = s - a;
    (s, (a - (s - v)) + (b - v))
}
impl Dd {
    pub fn checked(self) -> Result<Self> {
        let normalized = sum(self.hi, self.lo);
        require(
            self.hi.is_finite()
                && self.lo.is_finite()
                && !self.hi.is_subnormal()
                && !self.lo.is_subnormal(),
            "nonfinite/underflow double-double",
        )?;
        require(normalized == (self.hi, self.lo), "unnormalized hi-lo field")?;
        Ok(self)
    }
    pub fn value(self) -> f64 {
        self.hi + self.lo
    }
    pub fn abs(self) -> f64 {
        self.value().abs()
    }
    pub fn raw(self) -> [f64; 2] {
        [self.hi, self.lo]
    }
}
#[cfg(test)]
pub fn decode_raw(bytes: &[u8], count: usize) -> Result<Vec<Dd>> {
    require(
        count > 0 && count.checked_mul(16) == Some(bytes.len()),
        "complete realhi-lo binary roster required",
    )?;
    bytes
        .chunks_exact(16)
        .map(|b| {
            Dd {
                hi: f64::from_le_bytes(b[..8].try_into().unwrap()),
                lo: f64::from_le_bytes(b[8..].try_into().unwrap()),
            }
            .checked()
        })
        .collect()
}
impl Add for Dd {
    type Output = Self;
    fn add(self, b: Self) -> Self {
        let (s, e) = sum(self.hi, b.hi);
        let (t, f) = sum(self.lo, b.lo);
        let (u, v) = sum(s, e + t);
        let (hi, lo) = sum(u, v + f);
        Self { hi, lo }
    }
}
impl Neg for Dd {
    type Output = Self;
    fn neg(self) -> Self {
        Self {
            hi: -self.hi,
            lo: -self.lo,
        }
    }
}
impl Sub for Dd {
    type Output = Self;
    fn sub(self, b: Self) -> Self {
        self + (-b)
    }
}
impl Mul for Dd {
    type Output = Self;
    fn mul(self, b: Self) -> Self {
        // Canonicalize operands, not the result. Both orders now execute the
        // identical rounded FMA/cross-term sequence for the same exact product.
        let (a, b) = if self
            .hi
            .total_cmp(&b.hi)
            .then_with(|| self.lo.total_cmp(&b.lo))
            .is_gt()
        {
            (b, self)
        } else {
            (self, b)
        };
        let p = a.hi * b.hi;
        if p.is_subnormal() || (p == 0. && a.hi != 0. && b.hi != 0.) {
            return Self::from(f64::NAN);
        }
        let e = a.hi.mul_add(b.hi, -p) + a.hi * b.lo + a.lo * b.hi;
        let (hi, lo) = sum(p, e + a.lo * b.lo);
        Self { hi, lo }
    }
}
impl Div for Dd {
    type Output = Self;
    fn div(self, b: Self) -> Self {
        let q = self.hi / b.hi;
        let r = self - b * Self::from(q);
        let q2 = r.hi / b.hi;
        let r2 = r - b * Self::from(q2);
        Self::from(q) + Self::from(q2) + Self::from(r2.hi / b.hi)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn frozen_old_lowbit_pair_is_not_commutative_but_canonical_products_are() {
        // Frozen /2 arithmetic, retained only as a regression counterexample.
        fn old(a: Dd, b: Dd) -> Dd {
            let p = a.hi * b.hi;
            let e = a.hi.mul_add(b.hi, -p) + a.hi * b.lo + a.lo * b.hi;
            let (hi, lo) = sum(p, e + a.lo * b.lo);
            Dd { hi, lo }
        }
        let a = Dd {
            hi: 1.3509432904214902,
            lo: -9.078198862911358e-17,
        }
        .checked()
        .unwrap();
        let b = Dd {
            hi: 1.8894310116572677,
            lo: 8.838480679140157e-17,
        }
        .checked()
        .unwrap();
        assert_eq!(old(a, b).raw(), [2.552514147912674, 8.458225936147403e-17]);
        assert_eq!(old(b, a).raw(), [2.552514147912674, 8.458225936147405e-17]);
        assert_ne!(old(a, b).lo.to_bits(), old(b, a).lo.to_bits());
        for left in [a, -a, Dd::from(0.), Dd::from(-0.), Dd::from(2_f64.powi(40))] {
            for right in [b, -b, Dd::from(2_f64.powi(-80))] {
                let x = (left * right).checked().unwrap();
                let y = (right * left).checked().unwrap();
                assert_eq!(x.hi.to_bits(), y.hi.to_bits());
                assert_eq!(x.lo.to_bits(), y.lo.to_bits());
            }
        }
    }
    #[test]
    fn canonical_products_preserve_analytic_dyadic_strong_and_weak_terms() {
        // Exact expansion: (2^40+2^-20)(2^-30-2^-90)=2^10-2^-110.
        let a = Dd {
            hi: 2_f64.powi(40),
            lo: 2_f64.powi(-20),
        }
        .checked()
        .unwrap();
        let b = Dd {
            hi: 2_f64.powi(-30),
            lo: -2_f64.powi(-90),
        }
        .checked()
        .unwrap();
        assert_eq!(
            (a * b).checked().unwrap().raw(),
            [2_f64.powi(10), -2_f64.powi(-110)]
        );
        // Independent power-of-two scaling gives the exact weak counterpart.
        let weak = Dd::from(2_f64.powi(-20)) * (a * b);
        assert_eq!(
            weak.checked().unwrap().raw(),
            [2_f64.powi(-10), -2_f64.powi(-130)]
        );
        assert_eq!(
            ((-a) * b).checked().unwrap().raw(),
            [-2_f64.powi(10), 2_f64.powi(-110)]
        );
    }
    #[test]
    fn low_component_survives_cancellation_and_products() {
        let a = Dd::from(1.) + Dd::from(2_f64.powi(-70));
        assert_eq!((a - Dd::from(1.)).value(), 2_f64.powi(-70));
        let p =
            (Dd::from(1.) + Dd::from(2_f64.powi(-30))) * (Dd::from(1.) - Dd::from(2_f64.powi(-30)));
        assert_eq!((p - Dd::from(1.)).value(), -2_f64.powi(-60));
        let q = Dd::from(1.) / Dd::from(3.);
        assert!((q * Dd::from(3.) - Dd::from(1.)).abs() < 1e-30);
        assert!(Dd::from(f64::NAN).checked().is_err());
        assert!((Dd::from(f64::MAX) * Dd::from(2.)).checked().is_err());
        assert!(Dd { hi: 1., lo: 1. }.checked().is_err());
        let mut raw = vec![];
        for v in [a.hi, a.lo] {
            raw.extend(v.to_le_bytes());
        }
        assert_eq!(decode_raw(&raw, 1).unwrap(), vec![a]);
        assert!(decode_raw(&raw[..8], 1).is_err());
        assert!(decode_raw(&raw, 2).is_err());
    }
}
