//! Generic long-channel MOS current and explicit paired terminal charge.
//!
//! Physical order is drain, gate, source, bulk. Device currents enter the
//! terminals. The enhancement-channel law follows the Shichman–Hodges
//! description in Berkeley UCB/ERL M80/7. Body junctions use reverse/zero-bias
//! Shockley current at nominal 300.15 K. Named capacitances are specified
//! linear charges, independent of the square-law channel and its bias region.
use super::bjt::{BOLTZMANN_J_PER_K, ELEMENTARY_CHARGE_C};
use crate::{Error, Result, finite};
use serde::{Deserialize, Serialize};

pub const MODEL: &str = "mos_level1_four_terminal_v1";
pub const FEATURE: &str = "generic_four_terminal_mosfet_v1";
pub const TEMPERATURE_K: f64 = 300.15;
const THERMAL_VOLTAGE: f64 = BOLTZMANN_J_PER_K * TEMPERATURE_K / ELEMENTARY_CHARGE_C;
const GATE: usize = 1;
const BULK: usize = 3;
const CHARGE_PAIRS: [(usize, usize); 5] =
    [(GATE, 2), (GATE, 0), (GATE, BULK), (BULK, 2), (BULK, 0)];

#[derive(Clone, Copy, Debug, Deserialize, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Polarity {
    Nmos,
    Pmos,
}

impl Polarity {
    fn sign(self) -> f64 {
        match self {
            Self::Nmos => 1.,
            Self::Pmos => -1.,
        }
    }
}

#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct Parameters {
    pub model: String,
    pub polarity: Polarity,
    pub width_m: f64,
    pub length_m: f64,
    pub threshold_magnitude_v: f64,
    pub transconductance_a_per_v2: f64,
    pub body_coefficient_sqrt_v: f64,
    pub surface_potential_v: f64,
    pub channel_modulation_per_v: f64,
    pub junction_saturation_a: f64,
    /// In order gate-source, gate-drain, gate-bulk, bulk-source, bulk-drain.
    pub capacitances_f: [f64; 5],
}

#[derive(Debug)]
pub struct Evaluation {
    pub currents_a: [f64; 4],
    pub conductance_s: [[f64; 4]; 4],
}

impl Parameters {
    fn beta(&self) -> f64 {
        self.transconductance_a_per_v2 * (self.width_m / self.length_m)
    }

    pub fn validate(&self) -> Result<()> {
        if self.model != MODEL {
            return Err(Error::Unsupported(format!(
                "explicit {MODEL} model required"
            )));
        }
        let positive = [
            self.width_m,
            self.length_m,
            self.threshold_magnitude_v,
            self.transconductance_a_per_v2,
            self.surface_potential_v,
            self.beta(),
        ];
        let nonnegative = [
            self.body_coefficient_sqrt_v,
            self.channel_modulation_per_v,
            self.junction_saturation_a,
        ];
        if positive.iter().any(|x| !x.is_finite() || *x <= 0.)
            || nonnegative
                .iter()
                .chain(self.capacitances_f.iter())
                .any(|x| !x.is_finite() || *x < 0.)
        {
            return Err(Error::InvalidInput(
                "invalid finite enhancement MOS model parameters".into(),
            ));
        }
        Ok(())
    }

    pub fn evaluate(&self, volts: [f64; 4]) -> Result<Evaluation> {
        self.validate()?;
        finite(&volts)?;
        let sign = self.polarity.sign();
        let d_to_s = sign * (volts[0] - volts[2]);
        let (drain, source) = if d_to_s >= 0. { (0, 2) } else { (2, 0) };
        let vds = d_to_s.abs();
        let vgs = sign * (volts[GATE] - volts[source]);
        let vsb = sign * (volts[source] - volts[BULK]);
        let vdb = sign * (volts[drain] - volts[BULK]);
        finite(&[vds, vgs, vsb, vdb])?;
        if vsb < 0. || vdb < 0. {
            return Err(Error::Unsupported(
                "MOS bulk junctions require reverse or zero bias".into(),
            ));
        }
        let root = (self.surface_potential_v + vsb).sqrt();
        let threshold = self.threshold_magnitude_v
            + self.body_coefficient_sqrt_v * (root - self.surface_potential_v.sqrt());
        finite(&[root, threshold])?;
        let overdrive = vgs - threshold;
        let beta = self.beta();
        let channel_factor = 1. + self.channel_modulation_per_v * vds;
        let (base, d_gate, d_drain) = if overdrive <= 0. {
            (0., 0., 0.)
        } else if vds < overdrive {
            (vds * (overdrive - vds / 2.), vds, overdrive - vds)
        } else {
            (overdrive * overdrive / 2., overdrive, 0.)
        };
        let channel = beta * channel_factor * base;
        let gm = beta * channel_factor * d_gate;
        let gd = beta * (channel_factor * d_drain + self.channel_modulation_per_v * base);
        let gb = gm * self.body_coefficient_sqrt_v / (2. * root);
        let mut currents_a = [0.; 4];
        let mut conductance_s = [[0.; 4]; 4];
        currents_a[drain] = sign * channel;
        currents_a[source] = -currents_a[drain];
        conductance_s[drain][drain] = gd;
        conductance_s[drain][GATE] = gm;
        conductance_s[drain][BULK] = gb;
        conductance_s[drain][source] = -(gd + gm + gb);
        conductance_s[source] = conductance_s[drain].map(|v| -v);
        for (terminal, reverse_voltage) in [(drain, vdb), (source, vsb)] {
            let exponent = -reverse_voltage / THERMAL_VOLTAGE;
            let current = sign * self.junction_saturation_a * exponent.exp_m1();
            let slope = self.junction_saturation_a * exponent.exp() / THERMAL_VOLTAGE;
            currents_a[BULK] += current;
            currents_a[terminal] -= current;
            stamp_branch(&mut conductance_s, BULK, terminal, slope);
        }
        finite(&currents_a)?;
        for row in &conductance_s {
            finite(row)?;
        }
        Ok(Evaluation {
            currents_a,
            conductance_s,
        })
    }

    pub fn charge_matrix(&self) -> Result<[[f64; 4]; 4]> {
        self.validate()?;
        let mut capacitance = [[0.; 4]; 4];
        for ((left, right), value) in CHARGE_PAIRS.into_iter().zip(self.capacitances_f) {
            stamp_branch(&mut capacitance, left, right, value);
        }
        for row in &capacitance {
            finite(row)?;
        }
        Ok(capacitance)
    }

    pub fn charges(&self, volts: [f64; 4]) -> Result<[f64; 4]> {
        self.validate()?;
        let mut charge = [0.; 4];
        for ((left, right), value) in CHARGE_PAIRS.into_iter().zip(self.capacitances_f) {
            let pair = value * (volts[left] - volts[right]);
            charge[left] += pair;
            charge[right] -= pair;
        }
        finite(&charge)?;
        Ok(charge)
    }
}

fn stamp_branch(matrix: &mut [[f64; 4]; 4], left: usize, right: usize, value: f64) {
    matrix[left][left] += value;
    matrix[right][right] += value;
    matrix[left][right] -= value;
    matrix[right][left] -= value;
}
