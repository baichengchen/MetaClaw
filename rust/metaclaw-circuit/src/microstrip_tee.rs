//! Open PEC microstrip tee at the three arm-edge reference planes.
//! Hammerstad's junction fit follows equations 11.207–11.216 of
//! https://qucs.github.io/tech/node81.html with static Hammerstad–Jensen arms.
//! Signed arm lengths are frequency-domain reference-plane shifts.

use crate::transmission_line::{
    HJ_QUASISTATIC_PEC_MODEL, VACUUM_IMPEDANCE_OHMS, VACUUM_LIGHT_SPEED_M_S, quasistatic_microstrip,
};
use crate::{Error, Result, finite};
use serde::Serialize;
use std::f64::consts::{PI, TAU};

pub const MODEL: &str = "mtee_hammerstad_hj_pec_v1";
pub const FEATURE: &str = "frequency_microstrip_tee_v1";
pub const WIDTH_HEIGHT_RATIO: [f64; 2] = [0.5, 4.];
pub const RELATIVE_PERMITTIVITY: [f64; 2] = [2., 10.];
pub const MAX_NORMALIZED_FREQUENCY: f64 = 0.02;

#[derive(Clone, Copy, Debug, Serialize)]
pub struct Tee {
    pub widths_m: [f64; 3],
    pub height_m: f64,
    pub relative_permittivity: f64,
    pub normalized_frequency_limit_hz: f64,
    pub lowest_higher_mode_cutoff_hz: f64,
    pub arms: [Arm; 3],
}

#[derive(Clone, Copy, Debug, Serialize)]
pub struct Arm {
    pub impedance_ohms: f64,
    pub effective_permittivity: f64,
    pub parallel_plate_width_m: f64,
    pub higher_mode_cutoff_hz: f64,
}

/// Order is main A, main B and side. Currents enter each arm from its port.
pub struct FrequencyPoint {
    pub phase_rad: [f64; 3],
    pub signed_lengths_m: [f64; 3],
    pub turns_ratio: [f64; 3],
    pub junction_susceptance_s: f64,
}

impl Tee {
    pub fn new(
        model: &str,
        widths_m: [f64; 3],
        height_m: f64,
        relative_permittivity: f64,
    ) -> Result<Self> {
        if model != MODEL {
            return Err(Error::Unsupported(format!(
                "explicit {MODEL} tee model required"
            )));
        }
        finite(&widths_m)?;
        finite(&[height_m, relative_permittivity])?;
        if height_m <= 0. || widths_m.iter().any(|&width| width <= 0.) {
            return Err(Error::InvalidInput(
                "MTEE needs three positive widths and positive substrate height in metres".into(),
            ));
        }
        let ratio_range = WIDTH_HEIGHT_RATIO[0]..=WIDTH_HEIGHT_RATIO[1];
        let er_range = RELATIVE_PERMITTIVITY[0]..=RELATIVE_PERMITTIVITY[1];
        if !er_range.contains(&relative_permittivity)
            || !widths_m
                .iter()
                .all(|width| ratio_range.contains(&(width / height_m)))
        {
            return Err(Error::Unsupported(
                "MTEE requires all three W/H ratios in [0.5,4] and Er in [2,10]".into(),
            ));
        }

        let arm = |width| -> Result<Arm> {
            let line = quasistatic_microstrip(
                HJ_QUASISTATIC_PEC_MODEL,
                width,
                height_m,
                0.,
                relative_permittivity,
            )?;
            let impedance_ohms = line.impedance_ohms;
            let effective_permittivity = line.effective_relative_permittivity;
            let higher_mode_cutoff_hz = (4e5 * impedance_ohms) / height_m;
            let parallel_plate_width_m = (VACUUM_IMPEDANCE_OHMS
                / (effective_permittivity.sqrt() * impedance_ohms))
                * height_m;
            finite(&[higher_mode_cutoff_hz, parallel_plate_width_m])?;
            if higher_mode_cutoff_hz <= 0. || parallel_plate_width_m <= 0. {
                return Err(Error::InvalidInput(
                    "MTEE arm cutoff or parallel-plate width is unrepresentable".into(),
                ));
            }
            Ok(Arm {
                impedance_ohms,
                effective_permittivity,
                parallel_plate_width_m,
                higher_mode_cutoff_hz,
            })
        };
        let arms = [arm(widths_m[0])?, arm(widths_m[1])?, arm(widths_m[2])?];
        let lowest_higher_mode_cutoff_hz = arms
            .iter()
            .map(|arm| arm.higher_mode_cutoff_hz)
            .fold(f64::INFINITY, f64::min);
        let normalized_frequency_limit_hz =
            MAX_NORMALIZED_FREQUENCY * VACUUM_LIGHT_SPEED_M_S / height_m;
        finite(&[normalized_frequency_limit_hz])?;
        Ok(Self {
            widths_m,
            height_m,
            relative_permittivity,
            normalized_frequency_limit_hz,
            lowest_higher_mode_cutoff_hz,
            arms,
        })
    }

    pub fn at_frequency(&self, hz: f64) -> Result<FrequencyPoint> {
        finite(&[hz])?;
        if hz.abs() > self.normalized_frequency_limit_hz
            || hz.abs() >= self.lowest_higher_mode_cutoff_hz
        {
            return Err(Error::Unsupported(
                "MTEE requires |f| * H / c <= 0.02 and |f| below the lowest arm cutoff".into(),
            ));
        }
        // Signed fH/c gives conjugate symmetry and avoids multiplying very
        // large dimensional quantities in the fit.
        let frequency_scaled = hz * (self.height_m / VACUUM_LIGHT_SPEED_M_S);
        if hz != 0. && frequency_scaled == 0. {
            return Err(Error::InvalidInput(
                "MTEE normalized frequency underflow".into(),
            ));
        }
        let [a, b, _] = self.arms;
        let [za, zb, zs] = self.arms.map(|arm| arm.impedance_ohms);
        let [da, db, ds] = self
            .arms
            .map(|arm| arm.parallel_plate_width_m / self.height_m);
        let ra = za / zs;
        let rb = zb / zs;
        let r = (ra * rb).sqrt();
        let fa = hz / a.higher_mode_cutoff_hz;
        let fb = hz / b.higher_mode_cutoff_hz;
        let q = fa * fb;
        let displacement_a = 0.055 * ds * ra * (1. - 2. * ra * fa.powi(2));
        let displacement_b = 0.055 * ds * rb * (1. - 2. * rb * fb.powi(2));
        let main_width = (da * db).sqrt();
        let displacement_side =
            main_width * (0.5 - r * (0.05 + 0.7 * (-1.6 * r).exp() + 0.25 * r * q - 0.17 * r.ln()));
        let ta2 =
            1. - PI * fa.powi(2) * (ra.powi(2) / 12. + (0.5 - displacement_side / da).powi(2));
        let tb2 =
            1. - PI * fb.powi(2) * (rb.powi(2) / 12. + (0.5 - displacement_side / db).powi(2));
        finite(&[ta2, tb2, displacement_a, displacement_b, displacement_side])?;
        if ta2 <= 0. || tb2 <= 0. || displacement_a < 0. || displacement_b < 0. {
            return Err(Error::Unsupported(
                "MTEE junction fit requires nonnegative main-arm displacements and strictly positive transformer squares".into(),
            ));
        }
        let turns_ratio = [ta2.sqrt(), tb2.sqrt(), 1.];
        let er = self.relative_permittivity;
        let junction_susceptance_s = 5.5
            * main_width
            * frequency_scaled
            * (a.effective_permittivity * b.effective_permittivity)
                .sqrt()
                .sqrt()
            * (er + 2.)
            / (er * zs * turns_ratio[0] * turns_ratio[1])
            * (displacement_a * displacement_b).sqrt()
            / ds
            * (1. + 0.9 * r.ln() + 4.5 * r * q
                - 4.4 * (-1.3 * r).exp()
                - 20. * (zs / VACUUM_IMPEDANCE_OHMS).powi(2));
        let [wa, wb, ws] = self.widths_m.map(|width| width / self.height_m);
        let length_height = [
            0.5 * ws - displacement_a,
            0.5 * ws - displacement_b,
            0.5 * wa.max(wb) - displacement_side,
        ];
        let signed_lengths_m = length_height.map(|length| length * self.height_m);
        let phase_rad = std::array::from_fn(|i| {
            TAU * frequency_scaled * length_height[i] * self.arms[i].effective_permittivity.sqrt()
        });
        finite(&signed_lengths_m)?;
        finite(&phase_rad)?;
        finite(&[junction_susceptance_s])?;
        Ok(FrequencyPoint {
            phase_rad,
            signed_lengths_m,
            turns_ratio,
            junction_susceptance_s,
        })
    }
}
