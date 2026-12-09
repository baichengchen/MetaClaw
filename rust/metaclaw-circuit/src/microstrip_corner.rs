//! Unmitered equal-width microstrip bend. The L–C–L fit is from the Keysight
//! Distributed Components manual, pp. 52–53 (Kirschning, Jansen and Koster).
//! https://edadownload.software.keysight.com/eedl/ads/2011_01/pdf/ccdist.pdf

use crate::{Error, Result};
use num_complex::Complex64;
use serde::Serialize;

pub const MODEL: &str = "mcorn_kjk_pec_v1";
pub const FEATURE: &str = "quasistatic_microstrip_corner_v1";
pub const MAXIMUM_FREQUENCY_HZ: f64 = 14e9;
pub const MAXIMUM_FREQUENCY_HEIGHT_HZ_M: f64 = 12e6;
pub const MINIMUM_RELATIVE_PERMITTIVITY: f64 = 2.36;
pub const MAXIMUM_RELATIVE_PERMITTIVITY: f64 = 10.4;
pub const MAXIMUM_WIDTH_HEIGHT_RATIO: f64 = 6.;

pub fn minimum_width_height_ratio() -> f64 {
    (1.35_f64.ln() / 0.18).powf(1. / 1.39)
}

#[derive(Clone, Copy, Debug, Serialize)]
pub struct Corner {
    pub width_m: f64,
    pub height_m: f64,
    pub relative_permittivity: f64,
    pub series_arm_inductance_h: f64,
    pub shunt_capacitance_f: f64,
}

/// ABCD correction to DC identity. The terminal currents both enter the bend,
/// so the chain matrix acts on `[Vb, -Ib]`.
pub(crate) struct ChainCorrection {
    pub identity_minus_diagonal: f64,
    pub series_ohms: Complex64,
    pub shunt_siemens: Complex64,
}

impl Corner {
    pub fn new(
        model: &str,
        width_m: f64,
        height_m: f64,
        relative_permittivity: f64,
    ) -> Result<Self> {
        if model != MODEL {
            return Err(Error::Unsupported(format!(
                "explicit {MODEL} corner model required"
            )));
        }
        crate::finite(&[width_m, height_m, relative_permittivity])?;
        if width_m <= 0. || height_m <= 0. {
            return Err(Error::InvalidInput(
                "MCORN needs positive width and height in metres".into(),
            ));
        }
        let ratio = width_m / height_m;
        if !ratio.is_finite()
            || ratio <= minimum_width_height_ratio()
            || ratio > MAXIMUM_WIDTH_HEIGHT_RATIO
            || !(MINIMUM_RELATIVE_PERMITTIVITY..=MAXIMUM_RELATIVE_PERMITTIVITY)
                .contains(&relative_permittivity)
        {
            return Err(Error::Unsupported(
                "MCORN requires positive fitted inductance, W/H <= 6 and Er in [2.36,10.4]".into(),
            ));
        }
        let series_arm_inductance_h =
            -220.6356e-9 * height_m * (1.35_f64.ln() - 0.18 * ratio.powf(1.39)).exp_m1();
        let shunt_capacitance_f = 1e-12
            * width_m
            * (2.6 * relative_permittivity + 5.64 + ratio * (10.35 * relative_permittivity + 2.5));
        crate::finite(&[series_arm_inductance_h, shunt_capacitance_f])?;
        if series_arm_inductance_h <= 0. || shunt_capacitance_f <= 0. {
            return Err(Error::InvalidInput(
                "MCORN inductance or capacitance is unrepresentable".into(),
            ));
        }
        Ok(Self {
            width_m,
            height_m,
            relative_permittivity,
            series_arm_inductance_h,
            shunt_capacitance_f,
        })
    }

    pub(crate) fn admit_frequency(&self, hz: f64) -> Result<()> {
        crate::finite(&[hz])?;
        if hz.abs() > MAXIMUM_FREQUENCY_HZ
            || hz.abs() * self.height_m > MAXIMUM_FREQUENCY_HEIGHT_HZ_M
        {
            return Err(Error::Unsupported(
                "MCORN requires |f| <= 14 GHz and |f| * H <= 12e6 Hz m".into(),
            ));
        }
        Ok(())
    }

    pub(crate) fn chain_correction(&self, hz: f64) -> Result<ChainCorrection> {
        self.admit_frequency(hz)?;
        let omega = std::f64::consts::TAU * hz;
        let reactance = omega * self.series_arm_inductance_h;
        let susceptance = omega * self.shunt_capacitance_f;
        let identity_minus_diagonal = reactance * susceptance;
        let series = reactance * (2. - identity_minus_diagonal);
        crate::finite(&[identity_minus_diagonal, series, susceptance])?;
        Ok(ChainCorrection {
            identity_minus_diagonal,
            series_ohms: Complex64::new(0., series),
            shunt_siemens: Complex64::new(0., susceptance),
        })
    }
}
