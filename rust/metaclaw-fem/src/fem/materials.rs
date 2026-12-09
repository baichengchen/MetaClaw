//! Passive isotropic material laws for peak phasors with exp(+j omega t).

use std::f64::consts::{PI, TAU};

use crate::types::{EPS0, MU0};
use crate::{C64, FemError, Result};

/// Relative constitutive parameters of an isotropic material.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Material {
    /// Real relative permittivity.
    pub epsilon_r: f64,
    /// Relative permeability.
    pub mu_r: f64,
    /// Electric conductivity in S/m.
    pub conductivity_s_m: f64,
    /// Dielectric loss tangent.
    pub loss_tangent: f64,
}

impl Material {
    /// Return the lossless vacuum material.
    pub fn vacuum() -> Self {
        Self {
            epsilon_r: 1.0,
            mu_r: 1.0,
            conductivity_s_m: 0.0,
            loss_tangent: 0.0,
        }
    }

    /// Evaluate eps_r (1 - j tan d) - j sigma / (omega EPS0), with omega = 2 pi f.
    pub fn epsilon(&self, frequency_hz: f64) -> Result<C64> {
        self.validate()?;
        positive(frequency_hz, "frequency")?;
        let permittivity_scale = TAU * EPS0;
        let denominator = permittivity_scale * frequency_hz;
        let conductive_loss = if denominator < f64::MIN_POSITIVE {
            // Divide by frequency first when the normal denominator would lose precision.
            (self.conductivity_s_m / frequency_hz) / permittivity_scale
        } else {
            self.conductivity_s_m / denominator
        };
        let loss = self.epsilon_r * self.loss_tangent + conductive_loss;
        if !loss.is_finite() {
            return Err(FemError::Numerical(
                "material permittivity loss is nonfinite".into(),
            ));
        }
        Ok(C64::new(self.epsilon_r, -loss))
    }

    /// Require finite positive relative permittivity and permeability and finite nonnegative losses.
    pub fn validate(&self) -> Result<()> {
        positive(self.epsilon_r, "relative permittivity")?;
        positive(self.mu_r, "relative permeability")?;
        for (value, name) in [
            (self.conductivity_s_m, "conductivity"),
            (self.loss_tangent, "loss tangent"),
        ] {
            if !value.is_finite() || value < 0.0 {
                return Err(FemError::Invalid(format!(
                    "{name} must be finite and nonnegative"
                )));
            }
        }
        Ok(())
    }
}

fn positive(value: f64, name: &str) -> Result<()> {
    if !value.is_finite() || value <= 0.0 {
        return Err(FemError::Invalid(format!(
            "{name} must be finite and positive"
        )));
    }
    Ok(())
}

/// Evaluate the good-conductor Leontovich impedance (1 + j) sqrt(pi f MU0 mu_r / sigma).
pub fn conductor_surface_impedance(
    frequency_hz: f64,
    conductivity_s_m: f64,
    mu_r: f64,
) -> Result<C64> {
    positive(frequency_hz, "frequency")?;
    positive(conductivity_s_m, "conductor conductivity")?;
    positive(mu_r, "conductor relative permeability")?;
    let component = ((PI * MU0) * frequency_hz * mu_r / conductivity_s_m).sqrt();
    if !component.is_finite() {
        return Err(FemError::Numerical(
            "conductor surface impedance is nonfinite".into(),
        ));
    }
    Ok(C64::new(component, component))
}

/// Return each literal region name, relative permittivity at the frequency, and inverse mu_r.
pub fn material_readback(
    region_names: &[String],
    materials: &[Material],
    frequency_hz: f64,
) -> Result<Vec<(String, C64, f64)>> {
    if region_names.len() != materials.len() {
        return Err(FemError::Invalid(
            "material readback needs one material per region name".into(),
        ));
    }
    positive(frequency_hz, "frequency")?;
    region_names
        .iter()
        .zip(materials)
        .map(|(name, material)| {
            let epsilon = material.epsilon(frequency_hz)?;
            let inverse_mu = material.mu_r.recip();
            if !inverse_mu.is_finite() {
                return Err(FemError::Numerical(format!(
                    "inverse relative permeability for region {name} is nonfinite"
                )));
            }
            Ok((name.clone(), epsilon, inverse_mu))
        })
        .collect()
}
