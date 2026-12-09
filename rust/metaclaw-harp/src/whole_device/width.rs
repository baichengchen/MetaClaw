//! Original WidthFamily electric dual-volume law for one moving x-face box.
//! Nondispersive conductivity and mu=1 are required. No scene compiler guard
//! is weakened; this offline law explicitly handles unaligned material faces.
use super::native::{Descriptor, NativeError};
use crate::physical::{EPS0, Material, PhysicalMesh, Solid};

pub struct WidthFamily<'a, 'm> {
    descriptor: &'a Descriptor<'m>,
    interval: [f64; 2],
    center: f64,
    left: Vec<f64>,
    right: Vec<f64>,
    fixed_fraction: Vec<f64>,
    mass_scale: Vec<f64>,
    loss_scale: Vec<f64>,
    background_mass: Vec<f64>,
    background_loss: Vec<f64>,
    knots: Vec<f64>,
}
impl<'a, 'm> WidthFamily<'a, 'm> {
    pub(super) fn descriptor(&self) -> &'a Descriptor<'m> {
        self.descriptor
    }
    /// Background must be compiled independently with only this insert absent.
    /// Recomposition at the reference width is checked; no clipped subtraction
    /// is used to recover material loss. Widths/knots use original millimetres.
    pub fn prepare(
        descriptor: &'a Descriptor<'m>,
        background: &PhysicalMesh,
        background_g: &[f64],
        port_indices: &[usize],
        insert: &Solid,
        material: &Material,
        interval: [f64; 2],
    ) -> Result<Self, NativeError> {
        if interval.iter().any(|x| !x.is_finite() || *x <= 0.)
            || interval[0] >= interval[1]
            || material.mu_r != [1.; 3]
            || material
                .epsilon_r
                .iter()
                .any(|x| !x.is_finite() || *x <= 0.)
            || !material.sigma_s_m.is_finite()
            || material.sigma_s_m < 0.
            || insert.bounds.iter().any(|x| !x.is_finite())
            || (0..3).any(|a| insert.bounds[2 * a] >= insert.bounds[2 * a + 1])
        {
            return Err(NativeError::Geometry);
        }
        let center = (insert.bounds[0] + insert.bounds[1]) * 0.5;
        let baseline = (insert.bounds[1] - insert.bounds[0]) * 1000.;
        if baseline < interval[0] || baseline > interval[1] {
            return Err(NativeError::Geometry);
        }
        let (background_mass, background_loss) =
            descriptor.coefficients(background, port_indices, background_g)?;
        let mut value = Self {
            descriptor,
            interval,
            center,
            left: vec![],
            right: vec![],
            fixed_fraction: vec![],
            mass_scale: vec![],
            loss_scale: vec![],
            background_mass,
            background_loss,
            knots: interval.to_vec(),
        };
        let mesh = descriptor.reference_mesh();
        for &e in descriptor.electric_indices() {
            let (c, _) = mesh.layout.decode(e, true);
            let control = mesh.control(e, false);
            let mut fraction = 1.;
            for a in 1..3 {
                fraction *= (control[2 * a + 1].min(insert.bounds[2 * a + 1])
                    - control[2 * a].max(insert.bounds[2 * a]))
                .max(0.)
                    / (control[2 * a + 1] - control[2 * a]);
            }
            let volume =
                (control[1] - control[0]) * (control[3] - control[2]) * (control[5] - control[4]);
            value.left.push(control[0]);
            value.right.push(control[1]);
            value.fixed_fraction.push(fraction);
            value
                .mass_scale
                .push(EPS0 * (material.epsilon_r[c] - 1.) * volume / mesh.mass[e]);
            value
                .loss_scale
                .push(material.sigma_s_m * volume / mesh.mass[e]);
            if fraction != 0. {
                for x in [control[0], control[1]] {
                    let knot = 2000. * (x - center).abs();
                    if knot > interval[0] && knot < interval[1] {
                        value.knots.push(knot);
                    }
                }
            }
        }
        value.knots.sort_by(f64::total_cmp);
        value.knots.dedup();
        value.knots = value
            .knots
            .iter()
            .enumerate()
            .filter_map(|(i, &x)| (i == 0 || x - value.knots[i - 1] > 1e-11).then_some(x))
            .collect();
        // Keep exact user-specified endpoints after coincident representation merge.
        value.knots[0] = interval[0];
        let last = value.knots.len() - 1;
        value.knots[last] = interval[1];
        let mut mass = vec![0.; descriptor.dimension()];
        let mut loss = mass.clone();
        value.coefficients_into(baseline, &mut mass, &mut loss)?;
        let loss_peak = descriptor
            .baseline_loss()
            .iter()
            .fold(1f64, |a, b| a.max(b.abs()));
        if mass.iter().any(|x| (*x - 1.).abs() > 3e-14)
            || loss
                .iter()
                .zip(descriptor.baseline_loss())
                .any(|(a, b)| (a - b).abs() > 3e-14 * loss_peak)
        {
            return Err(NativeError::Geometry);
        }
        Ok(value)
    }
    pub fn knots(&self) -> &[f64] {
        &self.knots
    }
    /// Reuse caller buffers. The affine law includes every overlap breakpoint,
    /// and performs no simulation, fitted constitutive approximation or cache.
    pub fn coefficients_into(
        &self,
        width_mm: f64,
        mass: &mut [f64],
        loss: &mut [f64],
    ) -> Result<(), NativeError> {
        if !width_mm.is_finite() || width_mm < self.interval[0] || width_mm > self.interval[1] {
            return Err(NativeError::Geometry);
        }
        if mass.len() != self.descriptor.dimension() || loss.len() != mass.len() {
            return Err(NativeError::Shape);
        }
        mass.copy_from_slice(&self.background_mass);
        loss.copy_from_slice(&self.background_loss);
        let lo = self.center - width_mm * 0.0005;
        let hi = self.center + width_mm * 0.0005;
        for e in 0..self.left.len() {
            let f = (self.right[e].min(hi) - self.left[e].max(lo)).max(0.)
                / (self.right[e] - self.left[e])
                * self.fixed_fraction[e];
            mass[e] += self.mass_scale[e] * f;
            loss[e] += self.loss_scale[e] * f;
        }
        if mass.iter().any(|x| !x.is_finite() || *x <= 0.)
            || loss.iter().any(|x| !x.is_finite() || *x < 0.)
        {
            return Err(NativeError::NonFinite);
        }
        Ok(())
    }
}
