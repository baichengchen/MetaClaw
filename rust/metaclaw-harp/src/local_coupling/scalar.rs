//! Binary32/binary64 arithmetic owner for the closed-PEC hybrid port. NumPy
//! casts round to nearest (overflow to infinity), exactly like Rust `as`.
use core::fmt::Debug;
use core::ops::{Add, AddAssign, Div, Mul, Neg, Sub, SubAssign};

/// Owned storage tagged with its admitted precision.
#[derive(Clone, Debug, PartialEq)]
pub enum Precisioned {
    F32(Vec<f32>),
    F64(Vec<f64>),
}
impl Precisioned {
    pub fn precision(&self) -> &'static str {
        match self {
            Self::F32(_) => "float32",
            Self::F64(_) => "float64",
        }
    }
    pub fn len(&self) -> usize {
        match self {
            Self::F32(v) => v.len(),
            Self::F64(v) => v.len(),
        }
    }
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
    pub fn nbytes(&self) -> usize {
        match self {
            Self::F32(v) => 4 * v.len(),
            Self::F64(v) => 8 * v.len(),
        }
    }
    /// Widened copy (exact for both precisions).
    pub fn to_f64(&self) -> Vec<f64> {
        match self {
            Self::F32(v) => v.iter().map(|&x| f64::from(x)).collect(),
            Self::F64(v) => v.clone(),
        }
    }
}

pub trait Real:
    Copy
    + Default
    + Debug
    + PartialEq
    + PartialOrd
    + Add<Output = Self>
    + Sub<Output = Self>
    + Mul<Output = Self>
    + Div<Output = Self>
    + Neg<Output = Self>
    + AddAssign
    + SubAssign
    + Send
    + Sync
    + 'static
{
    const ZERO: Self;
    const ONE: Self;
    const HALF: Self;
    const EPSILON: Self;
    const MIN_POSITIVE: Self;
    const NAME: &'static str;
    const BYTES: usize;
    fn from_f64(x: f64) -> Self;
    fn to_f64(self) -> f64;
    fn is_finite(self) -> bool;
    fn sqrt(self) -> Self;
    fn abs(self) -> Self;
    fn wrap(values: Vec<Self>) -> Precisioned;
    fn view(values: &Precisioned) -> Option<&[Self]>;
    fn bits(self) -> u64;
}
impl Real for f64 {
    const ZERO: Self = 0.;
    const ONE: Self = 1.;
    const HALF: Self = 0.5;
    const EPSILON: Self = f64::EPSILON;
    const MIN_POSITIVE: Self = f64::MIN_POSITIVE;
    const NAME: &'static str = "float64";
    const BYTES: usize = 8;
    fn from_f64(x: f64) -> Self {
        x
    }
    fn to_f64(self) -> f64 {
        self
    }
    fn is_finite(self) -> bool {
        f64::is_finite(self)
    }
    fn sqrt(self) -> Self {
        f64::sqrt(self)
    }
    fn abs(self) -> Self {
        f64::abs(self)
    }
    fn wrap(values: Vec<Self>) -> Precisioned {
        Precisioned::F64(values)
    }
    fn view(values: &Precisioned) -> Option<&[Self]> {
        match values {
            Precisioned::F64(v) => Some(v),
            Precisioned::F32(_) => None,
        }
    }
    fn bits(self) -> u64 {
        self.to_bits()
    }
}
impl Real for f32 {
    const ZERO: Self = 0.;
    const ONE: Self = 1.;
    const HALF: Self = 0.5;
    const EPSILON: Self = f32::EPSILON;
    const MIN_POSITIVE: Self = f32::MIN_POSITIVE;
    const NAME: &'static str = "float32";
    const BYTES: usize = 4;
    fn from_f64(x: f64) -> Self {
        x as f32
    }
    fn to_f64(self) -> f64 {
        f64::from(self)
    }
    fn is_finite(self) -> bool {
        f32::is_finite(self)
    }
    fn sqrt(self) -> Self {
        f32::sqrt(self)
    }
    fn abs(self) -> Self {
        f32::abs(self)
    }
    fn wrap(values: Vec<Self>) -> Precisioned {
        Precisioned::F32(values)
    }
    fn view(values: &Precisioned) -> Option<&[Self]> {
        match values {
            Precisioned::F32(v) => Some(v),
            Precisioned::F64(_) => None,
        }
    }
    fn bits(self) -> u64 {
        u64::from(self.to_bits())
    }
}

/// Unblocked lower Cholesky in the factor precision (row-major, upper zero).
/// LAPACK `xpotrf` accumulates in a different order; results agree to roundoff.
pub fn cholesky<F: Real>(a: &[F], n: usize) -> Option<Vec<F>> {
    let mut lower = vec![F::ZERO; n * n];
    for i in 0..n {
        for j in 0..=i {
            let mut value = a[i * n + j];
            for k in 0..j {
                value -= lower[i * n + k] * lower[j * n + k];
            }
            if i == j {
                if !value.is_finite() || value <= F::ZERO {
                    return None;
                }
                lower[i * n + j] = value.sqrt();
            } else {
                lower[i * n + j] = value / lower[j * n + j];
            }
        }
    }
    Some(lower)
}
