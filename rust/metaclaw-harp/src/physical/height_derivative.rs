//! Piecewise exact derivatives of the discrete volume-average material compiler.
//! Fixed mesh, fixed material law/frequency, no source/observer/adjoint derivative.
//! A derivative is not a quantized design step: changed geometry must be re-solved.
//! For each control volume, df/dh = overlap_x * overlap_y / volume_z
//! only while the top lies strictly between max(base,control_zlo) and control_zhi.
//! epsilon and conductivity are affine in f; magnetic inverse-mu is affine in f.
//! These are derivatives of those discrete constitutive averages, not continuum
//! shape calculus or independent-cell optical responses. At aligned top faces the
//! centered derivative generally does not exist. No one-sided gradient is invented.
//! The local radius does not admit scene-clearance changes, remeshing, altered
//! materials, CPML, sources, or observer supports. Objective gradients still need
//! the full coupled forward/adjoint fields and all applicable chain-rule terms.
use super::{EPS0, HeightField, MU0, Material, Solid, sampler64::PhysicalSampler64};
use crate::{Error, tiled_grid::Field};
#[derive(Debug)]
pub enum HeightDerivativeError {
    Invalid(Error),
    Nondifferentiable,
}
impl From<Error> for HeightDerivativeError {
    fn from(e: Error) -> Self {
        Self::Invalid(e)
    }
}
/// Derivatives per metre of one selected pixel height. Radius is a strict upper
/// bound on |delta h| that avoids this sample's active-set breakpoints only.
#[derive(Clone, Copy, Debug)]
pub struct ElectricHeightDerivative {
    pub mass: f64,
    pub ie: f64,
    pub loss: f64,
    pub dielectric_loss: f64,
    pub epsilon: f64,
    pub valid_radius_m: f64,
}
#[derive(Clone, Copy, Debug)]
pub struct MagneticHeightDerivative {
    pub sh: f64,
    pub valid_radius_m: f64,
}
/// Derivatives of the existing trapezoidal-conductivity update coefficients.
#[derive(Clone, Copy, Debug)]
pub struct ElectricStepHeightDerivative {
    pub ca: f64,
    pub cb: f64,
    pub valid_radius_m: f64,
}
pub struct HeightDerivativePlan<'a> {
    sampler: PhysicalSampler64<'a>,
    materials: &'a [Material],
    heights: &'a [HeightField],
}
impl<'a> HeightDerivativePlan<'a> {
    /// Derivative family explicitly permits unaligned dielectric interfaces.
    /// Scene admission, clearance, objectives and source invariance remain caller gates.
    pub fn new(
        axes: &'a [Vec<f64>; 3],
        materials: &'a [Material],
        boxes: &'a [Solid],
        heights: &'a [HeightField],
    ) -> Result<Self, Error> {
        Ok(Self {
            sampler: PhysicalSampler64::new(axes, materials, boxes, heights, true)?,
            materials,
            heights,
        })
    }
    fn fraction_derivative(
        &self,
        field_index: usize,
        pixel: usize,
        b: &[f64; 6],
    ) -> Result<(f64, f64, usize), HeightDerivativeError> {
        let h = self.heights.get(field_index).ok_or(Error::InvalidIndex)?;
        let height = *h.heights_m.get(pixel).ok_or(Error::InvalidIndex)?;
        if height == 0. {
            return Err(HeightDerivativeError::Nondifferentiable);
        }
        let x = pixel % h.shape[0];
        let y = pixel / h.shape[0];
        let indices = [x, y];
        let mut area = 1.;
        for a in 0..2 {
            let lo = h.origin_m[a] + indices[a] as f64 * h.pitch_m[a];
            let hi = h.origin_m[a] + (indices[a] + 1) as f64 * h.pitch_m[a];
            area *= super::overlap(b[2 * a], b[2 * a + 1], lo, hi, 0.) / (b[2 * a + 1] - b[2 * a]);
        }
        if area == 0. || h.origin_m[2] >= b[5] {
            return Ok((0., height, h.material));
        }
        let top = h.origin_m[2] + height;
        let lower = b[4].max(h.origin_m[2]);
        let upper = b[5];
        let radius = height.min((top - lower).abs()).min((top - upper).abs());
        if radius == 0. {
            return Err(HeightDerivativeError::Nondifferentiable);
        }
        let d = if lower < top && top < upper {
            area / (b[5] - b[4])
        } else {
            0.
        };
        Ok((d, radius, h.material))
    }
    pub fn electric(
        &self,
        field_index: usize,
        pixel: usize,
        c: usize,
        q: [u64; 3],
    ) -> Result<ElectricHeightDerivative, HeightDerivativeError> {
        let b = self.sampler.control(Field::Electric, c, q)?;
        let (f, radius, m) = self.fraction_derivative(field_index, pixel, &b)?;
        let material = &self.materials[m];
        let v = self.sampler.electric(c, q)?;
        let de = (material.epsilon_r[c] - 1.) * f;
        let ds = material.sigma_s_m * f;
        let volume = (b[1] - b[0]) * (b[3] - b[2]) * (b[5] - b[4]);
        let loss = (ds / EPS0 - v.loss * de) / v.epsilon;
        Ok(ElectricHeightDerivative {
            mass: EPS0 * volume * de,
            ie: -0.5 * v.ie * de / v.epsilon,
            loss,
            dielectric_loss: loss,
            epsilon: de,
            valid_radius_m: radius,
        })
    }
    pub fn electric_step(
        &self,
        field_index: usize,
        pixel: usize,
        c: usize,
        q: [u64; 3],
        dt: f64,
    ) -> Result<ElectricStepHeightDerivative, HeightDerivativeError> {
        if !dt.is_finite() || dt <= 0. {
            return Err(Error::InvalidClock.into());
        }
        let derivative = self.electric(field_index, pixel, c, q)?;
        let metric = self.sampler.electric(c, q)?;
        let denominator = 1. + dt * metric.loss / 2.;
        Ok(ElectricStepHeightDerivative {
            ca: -dt * derivative.loss / denominator.powi(2),
            cb: -dt * dt * derivative.loss / (2. * denominator.powi(2)),
            valid_radius_m: derivative.valid_radius_m,
        })
    }
    pub fn magnetic(
        &self,
        field_index: usize,
        pixel: usize,
        c: usize,
        q: [u64; 3],
    ) -> Result<MagneticHeightDerivative, HeightDerivativeError> {
        let b = self.sampler.control(Field::Magnetic, c, q)?;
        let (f, radius, m) = self.fraction_derivative(field_index, pixel, &b)?;
        let sh = self.sampler.magnetic(c, q)?;
        let volume = (b[1] - b[0]) * (b[3] - b[2]) * (b[5] - b[4]);
        let inverse_mu = sh * sh * MU0 / volume;
        let d = (1. / self.materials[m].mu_r[c] - 1.) * f;
        Ok(MagneticHeightDerivative {
            sh: 0.5 * sh * d / inverse_mu,
            valid_radius_m: radius,
        })
    }
}
