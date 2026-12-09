//! Binary64 complex arithmetic with the NumPy/CPython formulas used by the
//! Python copper modules: componentwise add/subtract, the plain product,
//! Smith division, FreeBSD square root and `exp(x)(cos y, sin y)`.

use core::ops::{Add, AddAssign, Div, Mul, Neg, Sub, SubAssign};

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct C64 {
    pub re: f64,
    pub im: f64,
}

pub const ZERO: C64 = C64 { re: 0., im: 0. };
pub const ONE: C64 = C64 { re: 1., im: 0. };

impl C64 {
    #[inline]
    pub const fn new(re: f64, im: f64) -> Self {
        Self { re, im }
    }
    #[inline]
    pub const fn real(re: f64) -> Self {
        Self { re, im: 0. }
    }
    /// `1j * x` for a real binary64 `x`.
    #[inline]
    pub const fn imag(im: f64) -> Self {
        Self { re: 0., im }
    }
    #[inline]
    pub fn conj(self) -> Self {
        Self {
            re: self.re,
            im: -self.im,
        }
    }
    /// Real factor promoted to a complex operand, as NumPy does.
    #[inline]
    pub fn scale(self, r: f64) -> Self {
        Self {
            re: r * self.re - 0. * self.im,
            im: r * self.im + 0. * self.re,
        }
    }
    #[inline]
    pub fn norm_sqr(self) -> f64 {
        self.re * self.re + self.im * self.im
    }
    /// `abs(z)`: the C library `hypot`, as NumPy's scalar complex absolute.
    #[inline]
    pub fn abs(self) -> f64 {
        self.re.hypot(self.im)
    }
    #[inline]
    pub fn is_finite(self) -> bool {
        self.re.is_finite() && self.im.is_finite()
    }
    #[inline]
    pub fn is_zero(self) -> bool {
        self.re == 0. && self.im == 0.
    }
    /// `exp(x + iy) = exp(x) (cos y + i sin y)`.
    #[inline]
    pub fn exp(self) -> Self {
        let x = self.re.exp();
        Self {
            re: x * self.im.cos(),
            im: x * self.im.sin(),
        }
    }
    /// `exp(i theta)`.
    #[inline]
    pub fn cis(theta: f64) -> Self {
        Self::imag(theta).exp()
    }
    /// FreeBSD/NumPy `csqrt` (Algorithm 312, CACM 1967) without overflow
    /// scaling, which only applies beyond 1e307.
    pub fn sqrt(self) -> Self {
        let (a, b) = (self.re, self.im);
        if a == 0. && b == 0. {
            return Self { re: 0., im: b };
        }
        if a >= 0. {
            let t = ((a + a.hypot(b)) * 0.5).sqrt();
            Self {
                re: t,
                im: b / (2. * t),
            }
        } else {
            let t = ((-a + a.hypot(b)) * 0.5).sqrt();
            Self {
                re: b.abs() / (2. * t),
                im: t.copysign(b),
            }
        }
    }
    /// NumPy's Smith complex division (true_divide loop).
    #[inline]
    pub fn div_numpy(self, d: Self) -> Self {
        let (in1r, in1i, in2r, in2i) = (self.re, self.im, d.re, d.im);
        let (ar, ai) = (in2r.abs(), in2i.abs());
        if ar >= ai {
            if ar == 0. && ai == 0. {
                return Self {
                    re: in1r / ar,
                    im: in1i / ar,
                };
            }
            let rat = in2i / in2r;
            let scl = 1. / (in2r + in2i * rat);
            Self {
                re: (in1r + in1i * rat) * scl,
                im: (in1i - in1r * rat) * scl,
            }
        } else {
            let rat = in2r / in2i;
            let scl = 1. / (in2i + in2r * rat);
            Self {
                re: (in1r * rat + in1i) * scl,
                im: (in1i * rat - in1r) * scl,
            }
        }
    }
    /// CPython's `complex / complex` (`_Py_c_quot`): Smith with division.
    pub fn div_python(self, d: Self) -> Self {
        let (abs_r, abs_i) = (d.re.abs(), d.im.abs());
        if abs_r >= abs_i {
            if abs_r == 0. {
                return ZERO;
            }
            let ratio = d.im / d.re;
            let denom = d.re + d.im * ratio;
            Self {
                re: (self.re + self.im * ratio) / denom,
                im: (self.im - self.re * ratio) / denom,
            }
        } else {
            let ratio = d.re / d.im;
            let denom = d.re * ratio + d.im;
            Self {
                re: (self.re * ratio + self.im) / denom,
                im: (self.im * ratio - self.re) / denom,
            }
        }
    }
}

impl Add for C64 {
    type Output = Self;
    #[inline]
    fn add(self, o: Self) -> Self {
        Self {
            re: self.re + o.re,
            im: self.im + o.im,
        }
    }
}
impl Sub for C64 {
    type Output = Self;
    #[inline]
    fn sub(self, o: Self) -> Self {
        Self {
            re: self.re - o.re,
            im: self.im - o.im,
        }
    }
}
impl Mul for C64 {
    type Output = Self;
    #[inline]
    fn mul(self, o: Self) -> Self {
        Self {
            re: self.re * o.re - self.im * o.im,
            im: self.re * o.im + self.im * o.re,
        }
    }
}
impl Div for C64 {
    type Output = Self;
    #[inline]
    fn div(self, o: Self) -> Self {
        self.div_numpy(o)
    }
}
impl Neg for C64 {
    type Output = Self;
    #[inline]
    fn neg(self) -> Self {
        Self {
            re: -self.re,
            im: -self.im,
        }
    }
}
impl AddAssign for C64 {
    #[inline]
    fn add_assign(&mut self, o: Self) {
        self.re += o.re;
        self.im += o.im;
    }
}
impl SubAssign for C64 {
    #[inline]
    fn sub_assign(&mut self, o: Self) {
        self.re -= o.re;
        self.im -= o.im;
    }
}

/// NumPy contiguous float64 add reduction: eight interleaved accumulators up
/// to 128 entries, then balanced recursion.
pub fn pairwise_sum(x: &[f64]) -> f64 {
    if x.len() < 8 {
        return x.iter().fold(-0., |s, &v| s + v);
    }
    if x.len() <= 128 {
        let mut r: [f64; 8] = core::array::from_fn(|k| x[k]);
        let mut i = 8;
        while i + 7 < x.len() {
            for k in 0..8 {
                r[k] += x[i + k];
            }
            i += 8;
        }
        let mut s = ((r[0] + r[1]) + (r[2] + r[3])) + ((r[4] + r[5]) + (r[6] + r[7]));
        while i < x.len() {
            s += x[i];
            i += 1;
        }
        s
    } else {
        let half = (x.len() / 2 / 8) * 8;
        pairwise_sum(&x[..half]) + pairwise_sum(&x[half..])
    }
}

/// NumPy complex add reduction: four interleaved complex accumulators up to
/// 64 entries (128 binary64 lanes), then balanced recursion.
pub fn pairwise_sum_complex(x: &[C64]) -> C64 {
    let n = 2 * x.len();
    if n < 8 {
        let mut s = C64::new(-0., -0.);
        for v in x {
            s.re += v.re;
            s.im += v.im;
        }
        return s;
    }
    if n <= 128 {
        let mut r = [x[0], x[1], x[2], x[3]];
        let mut i = 4;
        while i + 3 < x.len() {
            for k in 0..4 {
                r[k].re += x[i + k].re;
                r[k].im += x[i + k].im;
            }
            i += 4;
        }
        let mut s = C64 {
            re: (r[0].re + r[1].re) + (r[2].re + r[3].re),
            im: (r[0].im + r[1].im) + (r[2].im + r[3].im),
        };
        while i < x.len() {
            s.re += x[i].re;
            s.im += x[i].im;
            i += 1;
        }
        s
    } else {
        let mut half = n / 2;
        half -= half % 8;
        let a = pairwise_sum_complex(&x[..half / 2]);
        let b = pairwise_sum_complex(&x[half / 2..]);
        a + b
    }
}

/// Euclidean norm of a complex vector (sequential sum of squares).
pub fn norm(x: &[C64]) -> f64 {
    x.iter().map(|v| v.norm_sqr()).sum::<f64>().sqrt()
}

/// Euclidean norm of a real vector.
pub fn norm_real(x: &[f64]) -> f64 {
    x.iter().map(|v| v * v).sum::<f64>().sqrt()
}
