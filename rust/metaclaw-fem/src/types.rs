//! Scalar and point types, physical constants (identical to the Python library).

/// Complex double; the same type as `nalgebra::Complex<f64>`.
pub type C64 = num_complex::Complex<f64>;
pub type Point2 = [f64; 2];
pub type Point3 = [f64; 3];

/// Absent index (no neighbour, no face, void region).
pub const NONE: u32 = u32::MAX;
/// Vacuum permittivity, F/m (value used by `harp/fem_maxwell.py`).
pub const EPS0: f64 = 8.8541878128e-12;
/// Vacuum permeability, H/m (value used by `harp/fem_maxwell.py`).
pub const MU0: f64 = 1.25663706212e-6;
/// Speed of light, m/s.
pub const C0: f64 = 299_792_458.0;

/// Real or complex field element used by sparse and solver code.
pub trait Scalar:
    Copy
    + Send
    + Sync
    + PartialEq
    + Default
    + core::fmt::Debug
    + 'static
    + core::ops::Add<Output = Self>
    + core::ops::Sub<Output = Self>
    + core::ops::Mul<Output = Self>
    + core::ops::Div<Output = Self>
    + core::ops::Neg<Output = Self>
    + core::ops::AddAssign
    + core::ops::SubAssign
    + core::ops::MulAssign
{
    fn zero() -> Self;
    fn one() -> Self;
    fn from_f64(x: f64) -> Self;
    fn conj(self) -> Self;
    fn abs(self) -> f64;
    fn abs_sq(self) -> f64;
    fn is_finite(self) -> bool;
    fn to_c64(self) -> C64;
}

impl Scalar for f64 {
    fn zero() -> Self {
        0.0
    }
    fn one() -> Self {
        1.0
    }
    fn from_f64(x: f64) -> Self {
        x
    }
    fn conj(self) -> Self {
        self
    }
    fn abs(self) -> f64 {
        f64::abs(self)
    }
    fn abs_sq(self) -> f64 {
        self * self
    }
    fn is_finite(self) -> bool {
        f64::is_finite(self)
    }
    fn to_c64(self) -> C64 {
        C64::new(self, 0.0)
    }
}

impl Scalar for C64 {
    fn zero() -> Self {
        C64::new(0.0, 0.0)
    }
    fn one() -> Self {
        C64::new(1.0, 0.0)
    }
    fn from_f64(x: f64) -> Self {
        C64::new(x, 0.0)
    }
    fn conj(self) -> Self {
        C64::conj(&self)
    }
    fn abs(self) -> f64 {
        self.norm()
    }
    fn abs_sq(self) -> f64 {
        self.norm_sqr()
    }
    fn is_finite(self) -> bool {
        self.re.is_finite() && self.im.is_finite()
    }
    fn to_c64(self) -> C64 {
        self
    }
}
