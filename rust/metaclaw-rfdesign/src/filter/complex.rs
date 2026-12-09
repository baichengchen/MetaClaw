//! Minimal f64 complex arithmetic with NumPy's operation semantics.
//!
//! Division follows NumPy's complex `divide` loop (Smith's scaling with the
//! zero-divisor branch), and real operands are promoted exactly as NumPy
//! promotes a float array against a complex array, so element formulas stay
//! within rounding of `filterlib.branched_network`.
use std::ops::{Add, Div, Mul, Neg, Sub};

#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct C64 {
    pub re: f64,
    pub im: f64,
}

pub(crate) const ZERO: C64 = C64 { re: 0.0, im: 0.0 };
pub(crate) const ONE: C64 = C64 { re: 1.0, im: 0.0 };
pub(crate) const J: C64 = C64 { re: 0.0, im: 1.0 };

impl C64 {
    pub(crate) const fn new(re: f64, im: f64) -> Self {
        Self { re, im }
    }
    pub(crate) const fn real(re: f64) -> Self {
        Self { re, im: 0.0 }
    }
    pub(crate) const fn nan() -> Self {
        Self { re: f64::NAN, im: f64::NAN }
    }
    /// `np.abs` of a complex value (hypot).
    pub(crate) fn abs(self) -> f64 {
        self.re.hypot(self.im)
    }
    /// `np.angle` (radians).
    pub(crate) fn arg(self) -> f64 {
        self.im.atan2(self.re)
    }
    pub(crate) fn conj(self) -> Self {
        Self { re: self.re, im: -self.im }
    }
    /// `x ** 2` for a complex array (NumPy square).
    pub(crate) fn square(self) -> Self {
        self * self
    }
    pub(crate) fn scale(self, k: f64) -> Self {
        Self { re: self.re * k, im: self.im * k }
    }
    pub(crate) fn is_finite(self) -> bool {
        self.re.is_finite() && self.im.is_finite()
    }
}

impl Add for C64 {
    type Output = C64;
    fn add(self, o: C64) -> C64 {
        C64::new(self.re + o.re, self.im + o.im)
    }
}
impl Sub for C64 {
    type Output = C64;
    fn sub(self, o: C64) -> C64 {
        C64::new(self.re - o.re, self.im - o.im)
    }
}
impl Neg for C64 {
    type Output = C64;
    fn neg(self) -> C64 {
        C64::new(-self.re, -self.im)
    }
}
impl Mul for C64 {
    type Output = C64;
    fn mul(self, o: C64) -> C64 {
        C64::new(self.re * o.re - self.im * o.im, self.re * o.im + self.im * o.re)
    }
}
impl Div for C64 {
    type Output = C64;
    fn div(self, o: C64) -> C64 {
        let (ar, ai, br, bi) = (self.re, self.im, o.re, o.im);
        let (br_abs, bi_abs) = (br.abs(), bi.abs());
        if br_abs >= bi_abs {
            if br_abs == 0.0 && bi_abs == 0.0 {
                C64::new(ar / br_abs, ai / br_abs)
            } else {
                let rat = bi / br;
                let scl = 1.0 / (br + bi * rat);
                C64::new((ar + ai * rat) * scl, (ai - ar * rat) * scl)
            }
        } else {
            let rat = br / bi;
            let scl = 1.0 / (bi + br * rat);
            C64::new((ar * rat + ai) * scl, (ai * rat - ar) * scl)
        }
    }
}
impl Add<f64> for C64 {
    type Output = C64;
    fn add(self, o: f64) -> C64 {
        C64::new(self.re + o, self.im)
    }
}
impl Sub<f64> for C64 {
    type Output = C64;
    fn sub(self, o: f64) -> C64 {
        C64::new(self.re - o, self.im)
    }
}
impl Mul<f64> for C64 {
    type Output = C64;
    /// Complex times a real promoted to complex (exactly a per-part scale for finite values).
    fn mul(self, o: f64) -> C64 {
        self * C64::real(o)
    }
}
impl Div<f64> for C64 {
    type Output = C64;
    /// Complex divided by a real promoted to complex (NumPy multiplies by the reciprocal).
    fn div(self, o: f64) -> C64 {
        self / C64::real(o)
    }
}

/// A 2x2 complex matrix `[[a, b], [c, d]]` (ABCD or Y block).
#[derive(Clone, Copy, Debug)]
pub(crate) struct M2 {
    pub a: C64,
    pub b: C64,
    pub c: C64,
    pub d: C64,
}

impl M2 {
    pub(crate) fn mul(&self, o: &M2) -> M2 {
        M2 {
            a: self.a * o.a + self.b * o.c,
            b: self.a * o.b + self.b * o.d,
            c: self.c * o.a + self.d * o.c,
            d: self.c * o.b + self.d * o.d,
        }
    }
}

/// `solve_batched` for one system: Gaussian elimination with partial pivoting on |re| + |im|
/// (first maximum wins, as `np.argmax`).  Singular pivots produce non-finite entries instead of
/// an error so callers can reject the member, exactly as the batched NumPy routine.
pub(crate) fn solve(mut a: Vec<Vec<C64>>, mut b: Vec<Vec<C64>>) -> Vec<Vec<C64>> {
    let n = a.len();
    let r = b.first().map_or(0, Vec::len);
    for k in 0..n {
        let mut piv = k;
        let mut best = a[k][k].re.abs() + a[k][k].im.abs();
        for (i, row) in a.iter().enumerate().skip(k + 1) {
            let v = row[k].re.abs() + row[k].im.abs();
            // np.argmax returns the first NaN if any; otherwise the first maximum.
            if best.is_nan() {
                break;
            }
            if v.is_nan() || v > best {
                best = v;
                piv = i;
            }
        }
        if piv != k {
            a.swap(k, piv);
            b.swap(k, piv);
        }
        if k + 1 < n {
            let pivot = a[k][k];
            let (a_done, a_rest) = a.split_at_mut(k + 1);
            let (b_done, b_rest) = b.split_at_mut(k + 1);
            let (ak, bk) = (&a_done[k], &b_done[k]);
            for (ai, bi) in a_rest.iter_mut().zip(b_rest) {
                let factor = ai[k] / pivot;
                for (x, &p) in ai[k + 1..n].iter_mut().zip(&ak[k + 1..n]) {
                    let t = factor * p;
                    *x = *x - t;
                }
                for (x, &p) in bi[..r].iter_mut().zip(&bk[..r]) {
                    let t = factor * p;
                    *x = *x - t;
                }
            }
        }
    }
    let mut x = vec![vec![ZERO; r]; n];
    for k in (0..n).rev() {
        for j in 0..r {
            let mut acc = b[k][j];
            if k + 1 < n {
                let mut dot = ZERO;
                let mut first = true;
                for m in k + 1..n {
                    let t = a[k][m] * x[m][j];
                    if first {
                        dot = t;
                        first = false;
                    } else {
                        dot = dot + t;
                    }
                }
                acc = acc - dot;
            }
            x[k][j] = acc / a[k][k];
        }
    }
    x
}
