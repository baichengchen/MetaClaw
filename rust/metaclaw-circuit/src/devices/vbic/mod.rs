//! Exposed-state VBIC four-terminal electrical/thermal device.
//!
//! The complete nonzero mechanism set of the frozen IHP npn13G2 card is
//! implemented from the original public-domain committee mathematical model,
//! with the published v1.3 two-state excess-phase equations. This is actual
//! charge/current physics, not a call through an external circuit simulator.
//! See PROVENANCE.md for original sources, parameter notices and exact scope.
mod analysis;
mod circuit;
pub use circuit::AmplifierCircuit;
mod dual;
mod evaluate;
mod noise;
pub use analysis::{ClampedDevice, OperatingPoint};
pub use noise::{NOISE_CHANNELS, NOISE_SEMANTICS_ID, VbicNoise};
mod parameters;
pub mod standard;
use crate::{Error, Result};
pub use parameters::{IhpCorner, IhpRecipe, ReferenceProfile, VbicParameters};
use serde::{Deserialize, Serialize};
pub use standard::{
    Bfq790Package, ProspectiveNumericalRegion, StandardCard, StandardVbicParameters, ThermalProfile,
};
pub const TERMINAL_COUNT: usize = 4;
pub const INTERNAL_COUNT: usize = 11;
pub const FULL_STATE_COUNT: usize = 15;
pub const STATE_NAMES: [&str; 15] = [
    "c",
    "b",
    "e",
    "bn",
    "cx",
    "ci",
    "bx",
    "bi",
    "ei",
    "bp",
    "si",
    "xf1",
    "xf2",
    "temperature_rise_k",
    "s1",
];
pub const MODEL_ID: &str = "vbic13-4t-ihp-nonzero-physics/1";
pub const BOLTZMANN: f64 = 1.380_662e-23;
pub const CHARGE: f64 = 1.602_189e-19;

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct NoisePrimitive {
    pub name: String,
    /// Current injected between these full-state electrical equation rows.
    pub positive: usize,
    pub negative: usize,
    /// One-sided PSD. Periodic noise uses half this value as a two-sided PSD.
    pub white_a2_per_hz: f64,
    /// One-sided flicker PSD = coefficient / |frequency_hz|^exponent.
    pub flicker_coefficient: f64,
    pub flicker_exponent: f64,
}
impl NoisePrimitive {
    pub fn one_sided_psd(&self, frequency_hz: f64) -> Result<f64> {
        if !frequency_hz.is_finite() || frequency_hz <= 0. {
            return Err(Error::InvalidInput("positive VBIC noise frequency".into()));
        }
        let value = self.white_a2_per_hz
            + self.flicker_coefficient / frequency_hz.powf(self.flicker_exponent);
        if !value.is_finite() || value < 0. {
            Err(Error::NonFinite)
        } else {
            Ok(value)
        }
    }
}
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Evaluation {
    pub charge: Vec<f64>,
    pub current: Vec<f64>,
    pub charge_jacobian: Vec<Vec<f64>>,
    pub current_jacobian: Vec<Vec<f64>>,
    pub noise: Vec<NoisePrimitive>,
    pub temperature_k: f64,
    pub dissipated_power_w: f64,
    pub forward_transport_a: f64,
    pub reverse_transport_a: f64,
    pub normalized_base_charge: f64,
}
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct StressReport {
    pub within_model_card_stress: bool,
    pub vbe_v: f64,
    pub vce_v: f64,
    pub junction_temperature_k: f64,
    pub collector_current_a: f64,
    pub supplied_total_collector_current: bool,
    pub maximum_collector_current_a: f64,
    pub violations: Vec<String>,
    pub physical_qualified: bool,
}
impl VbicParameters {
    /// This is an operating-domain check, not foundry/silicon qualification.
    /// Supply total collector current including dQ/dt for RF/transient stress;
    /// None reports the deterministic conduction component explicitly.
    pub fn stress(
        &self,
        state: &[f64],
        ambient_temperature_k: f64,
        total_collector_current_a: Option<f64>,
    ) -> Result<StressReport> {
        let e = self.evaluate(state, ambient_temperature_k)?;
        let current = total_collector_current_a.unwrap_or(e.current[0]);
        if !current.is_finite() {
            return Err(Error::NonFinite);
        }
        let vbe = self.polarity * (state[1] - state[2]);
        let vce = self.polarity * (state[0] - state[2]);
        let limit = 0.003 * self.nx as f64;
        let mut violations = Vec::new();
        if !(0.65..=0.96).contains(&vbe) {
            violations.push("external VBE outside card accuracy range .65.. .96V".into());
        }
        if !(0.4..=1.6).contains(&vce) {
            violations.push("external VCE outside conservative .4..1.6V intersection".into());
        }
        if !(233.15..=398.15).contains(&e.temperature_k) {
            violations.push("junction temperature outside -40..125C card range".into());
        }
        if current * self.polarity <= 0. || current.abs() >= limit {
            violations
                .push("collector current outside positive accuracy range below .003*Nx A".into());
        }
        Ok(StressReport {
            within_model_card_stress: violations.is_empty(),
            vbe_v: vbe,
            vce_v: vce,
            junction_temperature_k: e.temperature_k,
            collector_current_a: current,
            supplied_total_collector_current: total_collector_current_a.is_some(),
            maximum_collector_current_a: limit,
            violations,
            physical_qualified: false,
        })
    }
    pub fn evaluate_slices(
        &self,
        pins: [f64; 4],
        internal: &[f64],
        ambient_temperature_k: f64,
    ) -> Result<Evaluation> {
        if internal.len() != INTERNAL_COUNT {
            return Err(Error::Dimension);
        }
        let mut state = [0.; FULL_STATE_COUNT];
        state[..4].copy_from_slice(&pins);
        state[4..].copy_from_slice(internal);
        self.evaluate(&state, ambient_temperature_k)
    }
    pub fn evaluate(&self, state: &[f64], ambient_temperature_k: f64) -> Result<Evaluation> {
        evaluate::evaluate(self, state, ambient_temperature_k)
    }
    /// Exact constitutive charge change. Linear delay/thermal storage uses
    /// coefficient * (to-from), avoiding subtraction of a large DC charge.
    /// Nonlinear electrical branches retain their original evaluated charges.
    pub fn charge_increment(
        &self,
        from: &[f64],
        to: &[f64],
        ambient_temperature_k: f64,
    ) -> Result<Vec<f64>> {
        let a = self.evaluate(from, ambient_temperature_k)?;
        let b = self.evaluate(to, ambient_temperature_k)?;
        let mut difference: Vec<_> = b.charge.iter().zip(&a.charge).map(|(b, a)| b - a).collect();
        difference[11] = self.td * (to[11] - from[11]);
        difference[12] = (self.td / 3.) * (to[12] - from[12]);
        difference[13] = self.cth * (to[13] - from[13]);
        crate::finite(&difference)?;
        Ok(difference)
    }
    /// A seed only; it does not bypass fresh current/charge residuals.
    pub fn initial_internal(&self, pins: [f64; 4]) -> [f64; INTERNAL_COUNT] {
        [
            pins[0], pins[0], pins[1], pins[1], pins[2], pins[0], pins[3], 0., 0., 0., pins[3],
        ]
    }
}
