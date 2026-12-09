//! Host-only reciprocal adjoint conversion. No execution/source certificate.
//! Requires independently verified A^T W = W A for the exact fixed operator.
//! A is the existing normalized positive-time harmonic operator scaled by 1/omega^2.
use crate::{Error, copper_edit::C64 as C};
/// Deliberately distinct from a physical incident source or trajectory identity.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SourceRole {
    VirtualAdjointOnly,
}
#[derive(Clone, Copy, Debug)]
pub struct VirtualElectricIncrement {
    increment_negative_time: C,
}
fn finite(z: C) -> bool {
    z.re.is_finite() && z.im.is_finite()
}
// Normalize before squaring: num-complex's generic division can overflow a
// finite denominator norm and silently return zero. Refuse lost dynamic range
// instead of presenting an underflowed nonzero result as an exact zero.
fn scaled_divide(numerator: C, denominator: C) -> Result<C, Error> {
    if !finite(numerator) || !finite(denominator) || denominator == C::new(0., 0.) {
        return Err(Error::InvalidCoefficient);
    }
    let scale = denominator.re.abs().max(denominator.im.abs());
    let c = denominator.re / scale;
    let d = denominator.im / scale;
    if (denominator.re != 0. && c == 0.) || (denominator.im != 0. && d == 0.) {
        return Err(Error::NonFinite);
    }
    let a = numerator.re / scale;
    let b = numerator.im / scale;
    if !a.is_finite()
        || !b.is_finite()
        || (numerator.re != 0. && a == 0.)
        || (numerator.im != 0. && b == 0.)
    {
        return Err(Error::NonFinite);
    }
    let norm = c * c + d * d; // in [1, 2], never overflow/underflow
    let result = C::new(
        (a / norm) * c + (b / norm) * d,
        (b / norm) * c - (a / norm) * d,
    );
    if !finite(result) || (numerator != C::new(0., 0.) && result == C::new(0., 0.)) {
        Err(Error::NonFinite)
    } else {
        Ok(result)
    }
}
/// Conjugate an existing Hermitian-adjoint RHS and divide by the CPML row weight.
pub fn passive_rhs(adjoint_rhs: C, row_weight: C) -> Result<C, Error> {
    if !finite(adjoint_rhs) || !finite(row_weight) || row_weight == C::new(0., 0.) {
        return Err(Error::InvalidCoefficient);
    }
    let value = scaled_divide(adjoint_rhs.conj(), row_weight)?;
    if finite(value) {
        Ok(value)
    } else {
        Err(Error::NonFinite)
    }
}
pub fn recover_lambda(passive_field: C, row_weight: C) -> Result<C, Error> {
    if !finite(passive_field) || !finite(row_weight) || row_weight == C::new(0., 0.) {
        return Err(Error::InvalidCoefficient);
    }
    let value = (row_weight * passive_field).conj();
    if !finite(value) || (passive_field != C::new(0., 0.) && value == C::new(0., 0.)) {
        Err(Error::NonFinite)
    } else {
        Ok(value)
    }
}
impl VirtualElectricIncrement {
    /// Electric-only injection for A v = rhs. Clock is the electric update's
    /// magnetic half-clock. This does NOT initialize a run or authorize injection.
    pub fn from_scaled_rhs(rhs: C, dt: f64, frequency_hz: f64, loss: f64) -> Result<Self, Error> {
        if !finite(rhs)
            || !dt.is_finite()
            || dt <= 0.
            || !frequency_hz.is_finite()
            || frequency_hz <= 0.
            || !loss.is_finite()
            || loss < 0.
        {
            return Err(Error::InvalidCoefficient);
        }
        let omega = core::f64::consts::TAU * frequency_hz;
        let theta = omega * dt;
        if !theta.is_finite() || theta <= 0. || theta >= core::f64::consts::PI {
            return Err(Error::InvalidClock);
        }
        let wd = 2. * (theta / 2.).sin() / dt;
        let scale = 1. / omega.powi(2);
        let cb = dt / (1. + 0.5 * dt * loss);
        if !wd.is_finite() || !scale.is_finite() || scale <= 0. || !cb.is_finite() || cb <= 0. {
            return Err(Error::InvalidCoefficient);
        }
        let increment_negative_time = scaled_divide(rhs, C::new(0., wd * scale))?.conj() * cb;
        if !finite(increment_negative_time)
            || (rhs != C::new(0., 0.) && increment_negative_time == C::new(0., 0.))
        {
            return Err(Error::NonFinite);
        }
        Ok(Self {
            increment_negative_time,
        })
    }
    pub fn role(&self) -> SourceRole {
        SourceRole::VirtualAdjointOnly
    }
    pub fn increment_negative_time(&self) -> C {
        self.increment_negative_time
    }
}
