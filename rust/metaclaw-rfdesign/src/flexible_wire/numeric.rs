use super::{Error, Result};
use serde::{Serialize, Serializer};
use std::ops::{Add, Div, Mul, Neg, Sub};

/// Peak complex phasor. Public serialization preserves explicit real/imaginary pairs.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct C(pub f64, pub f64);
impl Serialize for C {
    fn serialize<S: Serializer>(&self, s: S) -> std::result::Result<S::Ok, S::Error> {
        [self.0, self.1].serialize(s)
    }
}
impl C {
    pub const ZERO: Self = Self(0., 0.);
    pub const J: Self = Self(0., 1.);
    pub fn abs(self) -> f64 {
        self.0.hypot(self.1)
    }
    pub fn conj(self) -> Self {
        Self(self.0, -self.1)
    }
    pub fn finite(self) -> bool {
        self.0.is_finite() && self.1.is_finite()
    }
    pub fn cis(a: f64) -> Self {
        Self(a.cos(), a.sin())
    }
}
impl Add for C {
    type Output = Self;
    fn add(self, o: Self) -> Self {
        Self(self.0 + o.0, self.1 + o.1)
    }
}
impl Sub for C {
    type Output = Self;
    fn sub(self, o: Self) -> Self {
        Self(self.0 - o.0, self.1 - o.1)
    }
}
impl Neg for C {
    type Output = Self;
    fn neg(self) -> Self {
        Self(-self.0, -self.1)
    }
}
impl Mul for C {
    type Output = Self;
    fn mul(self, o: Self) -> Self {
        Self(self.0 * o.0 - self.1 * o.1, self.0 * o.1 + self.1 * o.0)
    }
}
impl Mul<f64> for C {
    type Output = Self;
    fn mul(self, o: f64) -> Self {
        Self(self.0 * o, self.1 * o)
    }
}
impl Div<f64> for C {
    type Output = Self;
    fn div(self, o: f64) -> Self {
        self * (1. / o)
    }
}
impl Div for C {
    type Output = Self;
    fn div(self, o: Self) -> Self {
        if o.0.abs() >= o.1.abs() {
            let r = o.1 / o.0;
            let k = 1. / (o.0 + o.1 * r);
            Self((self.0 + self.1 * r) * k, (self.1 - self.0 * r) * k)
        } else {
            let r = o.0 / o.1;
            let k = 1. / (o.1 + o.0 * r);
            Self((self.0 * r + self.1) * k, (self.1 * r - self.0) * k)
        }
    }
}
pub fn dot(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}
pub fn sub(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    std::array::from_fn(|i| a[i] - b[i])
}
pub fn norm(a: [f64; 3]) -> f64 {
    dot(a, a).sqrt()
}
pub fn point(a: [f64; 3], b: [f64; 3], t: f64) -> [f64; 3] {
    std::array::from_fn(|i| a[i] + t * (b[i] - a[i]))
}
pub fn distance_segment(p: [f64; 3], a: [f64; 3], b: [f64; 3]) -> f64 {
    let ab = sub(b, a);
    let t = (dot(sub(p, a), ab) / dot(ab, ab)).clamp(0., 1.);
    norm(sub(p, point(a, b, t)))
}
/// Independent Legendre roots on [0,1], bounded to the original integration orders.
pub fn gauss(order: usize) -> Result<(Vec<f64>, Vec<f64>)> {
    if !(1..=256).contains(&order) {
        return Err(Error::domain("Gauss order must be 1 to 256"));
    }
    let mut x = vec![0.; order];
    let mut w = vec![0.; order];
    for i in 0..order.div_ceil(2) {
        let mut z = (std::f64::consts::PI * (i as f64 + 0.75) / (order as f64 + 0.5)).cos();
        let mut converged = false;
        for _ in 0..64 {
            let (p, dp) = legendre(order, z);
            let next = z - p / dp;
            if (next - z).abs() <= 4. * f64::EPSILON {
                z = next;
                converged = true;
                break;
            }
            z = next;
        }
        if !converged {
            return Err(Error::numerical("Legendre root did not converge"));
        }
        let (_, dp) = legendre(order, z);
        let weight = 1. / ((1. - z * z) * dp * dp);
        x[i] = (1. - z) / 2.;
        x[order - 1 - i] = (1. + z) / 2.;
        w[i] = weight;
        w[order - 1 - i] = weight;
    }
    Ok((x, w))
}
fn legendre(n: usize, x: f64) -> (f64, f64) {
    let mut p = 1.;
    let mut q = 0.;
    for k in 1..=n {
        let old = p;
        p = ((2 * k - 1) as f64 * x * p - (k - 1) as f64 * q) / k as f64;
        q = old;
    }
    (p, n as f64 * (x * p - q) / (x * x - 1.))
}
/// Partial-pivot complex LU; actual original-operator residual is checked by the caller.
pub fn solve(a: &[C], b: &[f64], cancelled: &dyn Fn() -> bool) -> Result<Vec<C>> {
    let n = b.len();
    if a.len() != n * n || n == 0 || n > 255 {
        return Err(Error::domain("Dense wire dimensions invalid"));
    }
    let mut a = a.to_vec();
    let mut b: Vec<C> = b.iter().map(|x| C(*x, 0.)).collect();
    for k in 0..n {
        super::cancel(cancelled)?;
        let pivot = (k..n)
            .max_by(|i, j| {
                let left = a[i * n + k];
                let b = a[j * n + k];
                (left.0.abs() + left.1.abs())
                    .total_cmp(&(b.0.abs() + b.1.abs()))
                    .then_with(|| j.cmp(i))
            })
            .unwrap();
        if a[pivot * n + k].abs() == 0. || !a[pivot * n + k].finite() {
            return Err(Error::numerical("Singular wire operator"));
        }
        if pivot != k {
            for j in 0..n {
                a.swap(k * n + j, pivot * n + j);
            }
            b.swap(k, pivot);
        }
        for i in k + 1..n {
            let factor = a[i * n + k] / a[k * n + k];
            a[i * n + k] = factor;
            for j in k + 1..n {
                a[i * n + j] = a[i * n + j] - factor * a[k * n + j];
            }
            b[i] = b[i] - factor * b[k];
        }
    }
    for i in (0..n).rev() {
        let mut rhs = b[i];
        for j in i + 1..n {
            rhs = rhs - a[i * n + j] * b[j];
        }
        b[i] = rhs / a[i * n + i];
    }
    if b.iter().any(|v| !v.finite()) {
        return Err(Error::numerical("Nonfinite wire current"));
    }
    Ok(b)
}
