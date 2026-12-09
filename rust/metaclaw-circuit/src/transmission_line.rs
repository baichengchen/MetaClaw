//! Distributed-line parameter contracts, separate from geometry qualification.
//! HJ zero-thickness quasistatic equations: Qucs technical manual 11.4–11.6,
//! 11.15–11.18, https://qucs.github.io/tech/node75.html . No conductor/dielectric
//! loss, finite thickness, dispersion, enclosure or full-wave model is implied.
use crate::{Error, Result};
use serde::{Deserialize, Serialize};

pub const HJ_QUASISTATIC_PEC_MODEL: &str = "hj_quasistatic_pec_v1";
pub const VACUUM_LIGHT_SPEED_M_S: f64 = 299_792_458.;
pub const VACUUM_IMPEDANCE_OHMS: f64 = 376.730_313_668;
pub const MAXIMUM_PHASE_RADIANS: f64 = 1e5;
pub const MAXIMUM_NORMALIZED_FREQUENCY: f64 = 1e-4;

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct QuasistaticMicrostrip {
    pub impedance_ohms: f64,
    pub effective_relative_permittivity: f64,
    pub delay_s: f64,
    pub width_height_ratio: f64,
    pub length_height_ratio: f64,
    pub maximum_frequency_hz: f64,
}

pub fn phase(frequency_hz: f64, delay_s: f64) -> Result<f64> {
    if !frequency_hz.is_finite() || !delay_s.is_finite() || delay_s < 0. {
        return Err(Error::InvalidInput(
            "finite line frequency and nonnegative delay required".into(),
        ));
    }
    let cycles = frequency_hz * delay_s;
    let phase = std::f64::consts::TAU * cycles;
    if !cycles.is_finite() || !phase.is_finite() || phase.abs() > MAXIMUM_PHASE_RADIANS {
        return Err(Error::Unsupported(
            "distributed-line phase exceeds 1e5 radians numerical admission".into(),
        ));
    }
    if frequency_hz != 0. && delay_s != 0. && (cycles == 0. || phase == 0.) {
        return Err(Error::InvalidInput(
            "distributed-line phase underflow".into(),
        ));
    }
    Ok(phase)
}

pub fn quasistatic_microstrip(
    model: &str,
    width_m: f64,
    height_m: f64,
    length_m: f64,
    relative_permittivity: f64,
) -> Result<QuasistaticMicrostrip> {
    if model != HJ_QUASISTATIC_PEC_MODEL {
        return Err(Error::Unsupported(
            "explicit hj_quasistatic_pec_v1 microstrip model required".into(),
        ));
    }
    if ![width_m, height_m, length_m, relative_permittivity]
        .iter()
        .all(|x| x.is_finite())
        || width_m <= 0.
        || height_m <= 0.
        || length_m < 0.
        || !(1. ..=20.).contains(&relative_permittivity)
    {
        return Err(Error::InvalidInput("HJ microstrip requires positive W/H, nonnegative L and relative permittivity in [1,20]".into()));
    }
    let u = width_m / height_m;
    if !u.is_finite() || !(0.1..=10.).contains(&u) {
        return Err(Error::Unsupported(
            "HJ microstrip width/height ratio must be in [0.1,10]".into(),
        ));
    }
    let length_height_ratio = length_m / height_m;
    if !length_height_ratio.is_finite() || length_height_ratio > 100. {
        return Err(Error::Unsupported(
            "HJ microstrip length/height ratio must be at most 100".into(),
        ));
    }
    let u4 = u.powi(4);
    let a = 1.
        + ((u4 + (u / 52.).powi(2)) / (u4 + 0.432)).ln() / 49.
        + (1. + (u / 18.1).powi(3)).ln() / 18.7;
    let b = 0.564 * ((relative_permittivity - 0.9) / (relative_permittivity + 3.)).powf(0.053);
    let effective = (relative_permittivity + 1.) / 2.
        + (relative_permittivity - 1.) / 2. * (1. + 10. / u).powf(-a * b);
    let fu = 6. + (std::f64::consts::TAU - 6.) * (-(30.666 / u).powf(0.7528)).exp();
    let impedance = VACUUM_IMPEDANCE_OHMS / (std::f64::consts::TAU * effective.sqrt())
        * (fu / u + (1. + (2. / u).powi(2)).sqrt()).ln();
    let delay = (length_m / VACUUM_LIGHT_SPEED_M_S) * effective.sqrt();
    let maximum_frequency = MAXIMUM_NORMALIZED_FREQUENCY * VACUUM_LIGHT_SPEED_M_S / height_m;
    if ![impedance, effective, delay, maximum_frequency]
        .iter()
        .all(|x| x.is_finite())
        || impedance <= 0.
        || effective < 1.
        || delay < 0.
        || maximum_frequency <= 0.
        || height_m / VACUUM_LIGHT_SPEED_M_S == 0.
        || length_m > 0. && delay == 0.
    {
        return Err(Error::InvalidInput(
            "nonfinite or underflowed HJ microstrip derived parameters".into(),
        ));
    }
    Ok(QuasistaticMicrostrip {
        impedance_ohms: impedance,
        effective_relative_permittivity: effective,
        delay_s: delay,
        width_height_ratio: u,
        length_height_ratio,
        maximum_frequency_hz: maximum_frequency,
    })
}

pub fn admit_microstrip_frequency(
    frequency_hz: f64,
    height_m: f64,
    parameters: &QuasistaticMicrostrip,
) -> Result<()> {
    if !frequency_hz.is_finite() {
        return Err(Error::NonFinite);
    }
    let normalized = frequency_hz.abs() * (height_m / VACUUM_LIGHT_SPEED_M_S);
    if !normalized.is_finite() || frequency_hz.abs() > parameters.maximum_frequency_hz {
        return Err(Error::Unsupported(
            "HJ quasistatic microstrip requires abs(f)*height/c <= 1e-4".into(),
        ));
    }
    if frequency_hz != 0. && normalized == 0. {
        return Err(Error::InvalidInput(
            "HJ normalized frequency underflow".into(),
        ));
    }
    phase(frequency_hz, parameters.delay_s)?;
    Ok(())
}
