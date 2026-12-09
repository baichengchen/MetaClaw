//! Open, centered microstrip width step with a quasistatic T equivalent.
//! The Gupta capacitance and total inductance are documented in equations
//! 11.202–11.206 of https://qucs.github.io/tech/node80.html . Each arm's
//! inductance share uses the static Hammerstad–Jensen line inductance.

use crate::transmission_line::{
    HJ_QUASISTATIC_PEC_MODEL, VACUUM_LIGHT_SPEED_M_S, quasistatic_microstrip,
};
use crate::{Error, Result, finite};
use num_complex::Complex64;
use serde::Serialize;

pub const MODEL: &str = "mstep_gupta_hj_pec_v1";
pub const FEATURE: &str = "quasistatic_microstrip_step_v1";
pub const WIDTH_RATIO: [f64; 2] = [1.5, 3.5];
pub const RELATIVE_PERMITTIVITY: [f64; 2] = [1., 10.];

#[derive(Clone, Copy, Debug, Serialize)]
pub struct Step {
    pub width_a_m: f64,
    pub width_b_m: f64,
    pub height_m: f64,
    pub relative_permittivity: f64,
    pub series_a_h: f64,
    pub series_b_h: f64,
    pub shunt_capacitance_f: f64,
    pub maximum_frequency_hz: f64,
}

/// ABCD correction relative to a DC short, acting on `[Vb, -Ib]`.
pub(crate) struct ChainCorrection {
    pub one_minus_a: f64,
    pub one_minus_d: f64,
    pub series_ohms: Complex64,
    pub shunt_siemens: Complex64,
}

impl Step {
    pub fn new(
        model: &str,
        width_a_m: f64,
        width_b_m: f64,
        height_m: f64,
        relative_permittivity: f64,
    ) -> Result<Self> {
        if model != MODEL {
            return Err(Error::Unsupported(format!(
                "explicit {MODEL} step model required"
            )));
        }
        finite(&[width_a_m, width_b_m, height_m, relative_permittivity])?;
        if width_a_m <= 0. || width_b_m <= 0. || height_m <= 0. {
            return Err(Error::InvalidInput(
                "MSTEP needs positive widths and height in metres".into(),
            ));
        }
        let narrow = width_a_m.min(width_b_m);
        let ratio = width_a_m.max(width_b_m) / narrow;
        if narrow != height_m
            || !(WIDTH_RATIO[0]..=WIDTH_RATIO[1]).contains(&ratio)
            || !(RELATIVE_PERMITTIVITY[0]..=RELATIVE_PERMITTIVITY[1])
                .contains(&relative_permittivity)
        {
            return Err(Error::Unsupported(
                "MSTEP requires the narrow width equal to substrate height, wide/narrow in [1.5,3.5] and Er in [1,10]".into(),
            ));
        }
        let log_er = relative_permittivity.log10();
        let shunt_capacitance_f =
            1e-12 * narrow * ratio.sqrt() * ((10.1 * log_er + 2.33) * ratio - 12.6 * log_er - 3.17);
        let delta = ratio - 1.;
        let total_inductance_h =
            1e-9 * height_m * (delta * (40.5 + 0.2 * delta) - 75. * ratio.log10());
        let resolve = |width| {
            quasistatic_microstrip(
                HJ_QUASISTATIC_PEC_MODEL,
                width,
                height_m,
                0.,
                relative_permittivity,
            )
        };
        let a = resolve(width_a_m)?;
        let b = resolve(width_b_m)?;
        let la =
            a.impedance_ohms * a.effective_relative_permittivity.sqrt() / VACUUM_LIGHT_SPEED_M_S;
        let lb =
            b.impedance_ohms * b.effective_relative_permittivity.sqrt() / VACUUM_LIGHT_SPEED_M_S;
        let series_a_h = total_inductance_h * (la / (la + lb));
        let series_b_h = total_inductance_h * (lb / (la + lb));
        finite(&[series_a_h, series_b_h, shunt_capacitance_f])?;
        if series_a_h <= 0. || series_b_h <= 0. || shunt_capacitance_f <= 0. {
            return Err(Error::InvalidInput(
                "MSTEP inductances or capacitance are unrepresentable".into(),
            ));
        }
        Ok(Self {
            width_a_m,
            width_b_m,
            height_m,
            relative_permittivity,
            series_a_h,
            series_b_h,
            shunt_capacitance_f,
            maximum_frequency_hz: a.maximum_frequency_hz,
        })
    }

    pub(crate) fn admit_frequency(&self, hz: f64) -> Result<()> {
        finite(&[hz])?;
        if hz.abs() > self.maximum_frequency_hz {
            return Err(Error::Unsupported(
                "MSTEP requires |f| * H / c <= 1e-4".into(),
            ));
        }
        if hz != 0. && (hz * (self.height_m / VACUUM_LIGHT_SPEED_M_S)) == 0. {
            return Err(Error::InvalidInput(
                "MSTEP normalized frequency underflow".into(),
            ));
        }
        Ok(())
    }

    pub(crate) fn chain_correction(&self, hz: f64) -> Result<ChainCorrection> {
        self.admit_frequency(hz)?;
        let x_a = (hz * self.series_a_h) * std::f64::consts::TAU;
        let x_b = (hz * self.series_b_h) * std::f64::consts::TAU;
        let susceptance = (hz * self.shunt_capacitance_f) * std::f64::consts::TAU;
        let one_minus_a = x_a * susceptance;
        let one_minus_d = x_b * susceptance;
        let series = x_a + x_b - one_minus_a * x_b;
        finite(&[one_minus_a, one_minus_d, series, susceptance])?;
        Ok(ChainCorrection {
            one_minus_a,
            one_minus_d,
            series_ohms: Complex64::new(0., series),
            shunt_siemens: Complex64::new(0., susceptance),
        })
    }
}
