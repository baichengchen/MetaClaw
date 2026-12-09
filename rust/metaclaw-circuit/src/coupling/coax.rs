//! Independent uniform-coax reference with finite-conductivity radial diffusion.
//!
//! A one-dimensional radial finite-element magnetic-diffusion problem supplies
//! each conductor's internal series impedance. The exterior L and C are the
//! exact homogeneous TEM values. This is a reference for a declared uniform
//! single-mode coupon, not an extracted-layout or arbitrary-geometry model.
use crate::{Error, Result};
use num_complex::Complex64 as C;
use serde::{Deserialize, Serialize};

const MU0: f64 = 1.256_637_062_12e-6;
const EPS0: f64 = 8.854_187_812_8e-12;
const TAU: f64 = std::f64::consts::TAU;
mod field_loss;
mod field_loss_compare;
mod loading;
mod planar;
mod port_plane;
mod reduction;
mod thermal;
mod validation;
pub use field_loss::{
    BalancedLossDesign, BalancedLossMeasurements, CoherentLossDrive, CoherentPowerConsistency,
    FieldLossControls, FieldLossThermalReference, balanced_loss_sources,
    coherent_power_consistency, field_loss_thermal_reference,
    field_loss_thermal_reference_with_design, real_reference_voltage_basis,
};
pub use field_loss_compare::{
    FieldLossModelComparison, compare_field_loss_model, compare_field_loss_model_with_design,
};
pub use loading::{
    DutLoadingControls, DutPortHarmonic, NativeDutLoadingAudit, NativeDutLoadingRow,
    audit_native_dut_loading, audit_native_dut_loading_with_limits,
};
pub use planar::{
    PlanarCoaxControls, PlanarCoaxReduction, planar_slab_impedance, reduce_planar_coax,
    reduce_planar_coax_with_limits,
};
pub use port_plane::{
    CoherentPortPlaneCalibration, CoherentPortPlaneFields, PortPlaneIntegralLevel,
    PortPlaneIntegralSeries, PortPlaneRoster, PortPlaneVectorRefinement,
    TerminalIntegralRefinement, TerminalMatrixRefinement, TerminalRefinementFamily,
    TerminalRefinementInput, TerminalRefinementLevel, TerminalRefinementModel,
    calibrate_coherent_port_planes, coherent_port_plane_roster,
    coherent_port_plane_roster_with_counts, compare_terminal_integral_refinements,
    integrate_coherent_port_planes_with_counts,
};
pub use reduction::{
    CoaxReduction, CoaxReductionControls, CoaxReductionMethod, reduce_uniform_coax,
    reduce_uniform_coax_with_limits,
};
pub use thermal::{TerminalThermalCsd, terminal_thermal_csd};
pub use validation::{
    CoaxReferenceLaw, CoaxValidationControls, NativeCoaxComparison, NativeCoaxMeshComparison,
    NativeCoaxObservation, NativeGammaRefinementRow, NativeIntegral, NativeModelComparison,
    NativeObservationComparison, NativePortGamma, NativePortSpectrum, NativePortSpectrumComparison,
    NativePortSpectrumRefinement, NativeQuadratureGroup, NativeSweepComparison,
    RawCoaxIncidentScattering, RawUnqualifiedCoaxFields, compare_model_native_coax,
    compare_model_native_coax_with_limits, compare_native_coax, compare_native_coax_meshes,
    compare_native_port_spectra, compare_native_port_spectrum, compare_native_sweeps,
    diagnose_native_coax_fields, sample_scattering,
};

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct UniformCoax {
    pub inner_radius_m: f64,
    pub outer_bore_radius_m: f64,
    pub outer_radius_m: f64,
    pub length_m: f64,
    pub conductivity_s_m: f64,
    pub dielectric_relative_permittivity: f64,
    pub reference_ohms: f64,
}
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct CoaxResponse {
    pub frequency_hz: f64,
    pub radial_cells: usize,
    pub admittance_s: Vec<crate::hb::Fourier>,
    pub scattering: Vec<crate::hb::Fourier>,
    pub inner_impedance_ohm_m: crate::hb::Fourier,
    pub outer_impedance_ohm_m: crate::hb::Fourier,
    pub characteristic_impedance_ohm: crate::hb::Fourier,
    pub propagation_per_m: crate::hb::Fourier,
    pub external_inductance_h_m: f64,
    pub capacitance_f_m: f64,
}
impl UniformCoax {
    pub fn validate(&self) -> Result<()> {
        let values = [
            self.inner_radius_m,
            self.outer_bore_radius_m,
            self.outer_radius_m,
            self.length_m,
            self.conductivity_s_m,
            self.dielectric_relative_permittivity,
            self.reference_ohms,
        ];
        if values.iter().any(|v| !v.is_finite() || *v <= 0.)
            || self.inner_radius_m >= self.outer_bore_radius_m
            || self.outer_bore_radius_m >= self.outer_radius_m
        {
            return Err(Error::InvalidInput(
                "positive ordered uniform-coax geometry/material".into(),
            ));
        }
        Ok(())
    }
    pub fn dc_series_resistance_ohm(&self) -> Result<f64> {
        self.validate()?;
        Ok(
            self.length_m / (self.conductivity_s_m * std::f64::consts::PI)
                * (1. / self.inner_radius_m.powi(2)
                    + 1. / (self.outer_radius_m.powi(2) - self.outer_bore_radius_m.powi(2))),
        )
    }
    pub fn response(&self, frequency_hz: f64, radial_cells: usize) -> Result<CoaxResponse> {
        self.validate()?;
        if !frequency_hz.is_finite() || frequency_hz < 0. {
            return Err(Error::InvalidInput(
                "finite nonnegative coax frequency".into(),
            ));
        }
        if !(16..=4096).contains(&radial_cells) {
            return Err(Error::Budget);
        }
        let inner = radial_impedance(
            0.,
            self.inner_radius_m,
            self.conductivity_s_m,
            frequency_hz,
            radial_cells,
            false,
        )?;
        let outer = radial_impedance(
            self.outer_bore_radius_m,
            self.outer_radius_m,
            self.conductivity_s_m,
            frequency_hz,
            radial_cells,
            true,
        )?;
        self.response_from_internal_impedances(frequency_hz, radial_cells, inner, outer)
    }
    /// Source-derived thick planar surface-impedance approximation, used to
    /// diagnose the finite-cylinder/reference difference. This is not a DC
    /// model and does not fit or calibrate any native observation.
    pub fn half_space_response(&self, frequency_hz: f64) -> Result<CoaxResponse> {
        self.validate()?;
        if !frequency_hz.is_finite() || frequency_hz <= 0. {
            return Err(Error::InvalidInput(
                "positive RF frequency for planar half-space impedance".into(),
            ));
        }
        let resistance = (TAU * frequency_hz * MU0 / (2. * self.conductivity_s_m)).sqrt();
        let surface = C::new(resistance, resistance);
        self.response_from_internal_impedances(
            frequency_hz,
            0,
            surface / (TAU * self.inner_radius_m),
            surface / (TAU * self.outer_bore_radius_m),
        )
    }
    fn response_from_internal_impedances(
        &self,
        frequency_hz: f64,
        radial_cells: usize,
        inner: C,
        outer: C,
    ) -> Result<CoaxResponse> {
        let logarithm = (self.outer_bore_radius_m / self.inner_radius_m).ln();
        let l = MU0 / TAU * logarithm;
        let c = TAU * EPS0 * self.dielectric_relative_permittivity / logarithm;
        let w = TAU * frequency_hz;
        let z = inner + outer + C::new(0., w * l);
        let y = C::new(0., w * c);
        let (a, b, cc, gamma, zc) = if frequency_hz == 0. {
            (
                C::new(1., 0.),
                z * self.length_m,
                C::new(0., 0.),
                C::new(0., 0.),
                C::new(0., 0.),
            )
        } else {
            let gamma = (z * y).sqrt();
            let zc = (z / y).sqrt();
            let angle = gamma * self.length_m;
            (
                angle.cosh(),
                zc * angle.sinh(),
                angle.sinh() / zc,
                gamma,
                zc,
            )
        };
        let denom = 2. * a + b / self.reference_ohms + cc * self.reference_ohms;
        let reflection = (b / self.reference_ohms - cc * self.reference_ohms) / denom;
        let transmission = 2. / denom;
        let admittance = [a / b, -1. / b, -1. / b, a / b];
        let scattering = [reflection, transmission, transmission, reflection];
        if admittance
            .iter()
            .chain(&scattering)
            .any(|v| !v.re.is_finite() || !v.im.is_finite())
        {
            return Err(Error::NonFinite);
        }
        Ok(CoaxResponse {
            frequency_hz,
            radial_cells,
            admittance_s: admittance.into_iter().map(Into::into).collect(),
            scattering: scattering.into_iter().map(Into::into).collect(),
            inner_impedance_ohm_m: inner.into(),
            outer_impedance_ohm_m: outer.into(),
            characteristic_impedance_ohm: zc.into(),
            propagation_per_m: gamma.into(),
            external_inductance_h_m: l,
            capacitance_f_m: c,
        })
    }
    /// Voltage/current at z, RMS phasors for an actual 1 W P1 incident wave,
    /// P2 unexcited and terminated in the declared real reference impedance.
    pub fn rms_voltage_current(&self, response: &CoaxResponse, z_m: f64) -> Result<(C, C)> {
        self.validate()?;
        if !z_m.is_finite() || z_m < 0. || z_m > self.length_m {
            return Err(Error::InvalidInput(
                "coax axial position inside declared line".into(),
            ));
        }
        let reflection = C::from(response.scattering[0]);
        let v0 = self.reference_ohms.sqrt() * (1. + reflection);
        let i0 = (1. - reflection) / self.reference_ohms.sqrt();
        if response.frequency_hz == 0. {
            return Ok((
                v0 - i0 * self.dc_series_resistance_ohm()? * z_m / self.length_m,
                i0,
            ));
        }
        let zc = C::from(response.characteristic_impedance_ohm);
        let angle = C::from(response.propagation_per_m) * z_m;
        Ok((
            angle.cosh() * v0 - zc * angle.sinh() * i0,
            -angle.sinh() / zc * v0 + angle.cosh() * i0,
        ))
    }
    pub fn rms_fields(
        &self,
        response: &CoaxResponse,
        point_m: [f64; 3],
    ) -> Result<([C; 3], [C; 3])> {
        let [x, y, z] = point_m;
        let r = x.hypot(y);
        if !r.is_finite() || r <= self.inner_radius_m || r >= self.outer_bore_radius_m {
            return Err(Error::InvalidInput(
                "coax reference point strictly inside dielectric".into(),
            ));
        }
        let (v, i) = self.rms_voltage_current(response, z)?;
        let e = v / (r * r * (self.outer_bore_radius_m / self.inner_radius_m).ln());
        let h = i / (TAU * r * r);
        Ok((
            [e * x, e * y, C::new(0., 0.)],
            [-h * y, h * x, C::new(0., 0.)],
        ))
    }
}

/// Lumped radial FE: (K + s M) E = s I b. At s=0 the null mode
/// has the exact uniform DC resistance. Positive K and M preserve dissipation.
fn radial_impedance(
    r0: f64,
    r1: f64,
    sigma: f64,
    frequency_hz: f64,
    cells: usize,
    inner_surface: bool,
) -> Result<C> {
    let area = std::f64::consts::PI * (r1 * r1 - r0 * r0);
    if frequency_hz == 0. {
        return Ok(C::new(1. / (sigma * area), 0.));
    }
    let edges: Vec<f64> = (0..=cells)
        .map(|j| {
            let u = j as f64 / cells as f64;
            if inner_surface {
                r0 + (r1 - r0) * u.powi(3)
            } else {
                r1 - (r1 - r0) * (1. - u).powi(3)
            }
        })
        .collect();
    let n = cells + 1;
    let mut diag = vec![C::new(0., 0.); n];
    let mut upper = vec![C::new(0., 0.); cells];
    let mut rhs = vec![C::new(0., 0.); n];
    let s = C::new(0., TAU * frequency_hz);
    for j in 0..cells {
        let lo = edges[j];
        let hi = edges[j + 1];
        let stiffness = TAU * (hi + lo) / (2. * MU0 * (hi - lo));
        // Consistent radial FE mass, exactly integrated with linear shape
        // functions; retain the off-diagonal terms at a skin interface.
        let dr = hi - lo;
        let mass_lo = TAU * sigma * dr * (lo / 3. + dr / 12.);
        let mass_hi = TAU * sigma * dr * (lo / 3. + dr / 4.);
        let mass_cross = TAU * sigma * dr * (lo / 6. + dr / 12.);
        diag[j] += stiffness + s * mass_lo;
        diag[j + 1] += stiffness + s * mass_hi;
        upper[j] = C::new(-stiffness, 0.) + s * mass_cross;
    }
    let surface = if inner_surface { 0 } else { cells };
    rhs[surface] = s;
    for j in 1..n {
        let multiplier = upper[j - 1] / diag[j - 1];
        let previous_rhs = rhs[j - 1];
        diag[j] -= multiplier * upper[j - 1];
        rhs[j] -= multiplier * previous_rhs;
    }
    let mut field = vec![C::new(0., 0.); n];
    field[n - 1] = rhs[n - 1] / diag[n - 1];
    for j in (0..n - 1).rev() {
        field[j] = (rhs[j] - upper[j] * field[j + 1]) / diag[j];
    }
    let value = field[surface];
    if !value.re.is_finite() || !value.im.is_finite() || value.re <= 0. {
        return Err(Error::InvalidInput(
            "radial diffusion lost finite positive dissipation".into(),
        ));
    }
    Ok(value)
}
