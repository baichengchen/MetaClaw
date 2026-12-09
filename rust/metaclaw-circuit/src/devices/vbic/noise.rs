//! Device-defined spectral injection into all exposed equation coordinates.
use super::VbicParameters;
use crate::devices::bjt::{BOLTZMANN_J_PER_K, BjtThermalConvention};
use crate::{Error, Result, periodic::NoiseModel};
use num_complex::Complex64;

/// Independent white shot and colored flicker processes have different bias
/// modulation laws. This supersedes the stationary-equivalent fused channels.
pub const NOISE_SEMANTICS_ID: &str = "metaclaw.vbic-independent-shot-flicker/3";
pub const NOISE_CHANNELS: [&str; 16] = [
    "ibei-shot",
    "ibei-flicker",
    "ibex-shot",
    "ibex-flicker",
    "forward-transport-shot",
    "ibep-shot",
    "ibep-flicker",
    "rcx-thermal",
    "rci-thermal",
    "rbx-thermal",
    "rbi-thermal",
    "re-thermal",
    "rbp-thermal",
    "rs-thermal",
    "wrapper-substrate-thermal",
    "parasitic-transport-shot",
];
const STATIONARY_PRIMITIVES: [&str; 13] = [
    "ibei-shot-flicker",
    "ibex-shot-flicker",
    "forward-transport-shot",
    "ibep-shot-flicker",
    "rcx-thermal",
    "rci-thermal",
    "rbx-thermal",
    "rbi-thermal",
    "re-thermal",
    "rbp-thermal",
    "rs-thermal",
    "wrapper-substrate-thermal",
    "parasitic-transport-shot",
];

/// An electrical current source model in the full fifteen-coordinate device
/// stamp. A circuit composes these rows into its MNA coordinates; no independent
/// white/flicker source is invented for the thermal heat-flow equation.
pub struct VbicNoise<'a> {
    pub parameters: &'a VbicParameters,
    pub ambient_temperature_k: f64,
}
impl VbicNoise<'_> {
    pub fn injection(&self, state: &[f64], frequency_hz: f64) -> Result<Vec<Vec<Complex64>>> {
        self.injection_with_passive_thermal_convention(
            state,
            frequency_hz,
            BjtThermalConvention::Si2019,
        )
    }
    /// The wrapper substrate resistance is an external passive element. Only
    /// that channel follows this declared passive convention; intrinsic VBIC
    /// resistor/shot equations retain the original model's own constants.
    pub fn injection_with_passive_thermal_convention(
        &self,
        state: &[f64],
        frequency_hz: f64,
        convention: BjtThermalConvention,
    ) -> Result<Vec<Vec<Complex64>>> {
        if !frequency_hz.is_finite() || frequency_hz == 0. {
            return Err(Error::Unsupported(
                "VBIC flicker spectrum requires nonzero physical frequency".into(),
            ));
        }
        let e = self
            .parameters
            .evaluate(state, self.ambient_temperature_k)?;
        if e.noise.len() != STATIONARY_PRIMITIVES.len()
            || e.noise
                .iter()
                .zip(STATIONARY_PRIMITIVES)
                .any(|(a, b)| a.name != b)
        {
            return Err(Error::InvalidInput(
                "VBIC noise channel roster changed".into(),
            ));
        }
        let mut b = vec![vec![Complex64::default(); NOISE_CHANNELS.len()]; 15];
        // Existing evaluated primitives retain their stationary sum API.
        // Each periodic column instead represents one independent process.
        let layout = [
            (0, false),
            (0, true),
            (1, false),
            (1, true),
            (2, false),
            (3, false),
            (3, true),
            (4, false),
            (5, false),
            (6, false),
            (7, false),
            (8, false),
            (9, false),
            (10, false),
            (11, false),
            (12, false),
        ];
        for (channel, (primitive, flicker)) in layout.into_iter().enumerate() {
            let source = &e.noise[primitive];
            let wrapper_factor = if source.name == "wrapper-substrate-thermal" {
                convention.constants()[0] / BOLTZMANN_J_PER_K
            } else {
                1.
            };
            // Validate the original stationary primitive as well as the
            // selected component. Neither zero PSD nor zero KFN removes a
            // channel from the stable physical process roster.
            source.one_sided_psd(frequency_hz.abs())?;
            let psd = if flicker {
                source.flicker_coefficient / frequency_hz.abs().powf(source.flicker_exponent)
            } else {
                source.white_a2_per_hz
            };
            if !psd.is_finite() || psd < 0. {
                return Err(Error::NonFinite);
            }
            if !matches!(primitive, 0 | 1 | 3) && source.flicker_coefficient != 0. {
                return Err(Error::Unsupported(
                    "Unmapped independent VBIC flicker source".into(),
                ));
            }
            let amplitude = Complex64::new((wrapper_factor * psd / 2.).sqrt(), 0.);
            b[source.positive][channel] += amplitude;
            b[source.negative][channel] -= amplitude;
        }
        Ok(b)
    }
}
impl NoiseModel for VbicNoise<'_> {
    fn channel_names(&self) -> Vec<String> {
        NOISE_CHANNELS
            .iter()
            .map(|name| (*name).to_string())
            .collect()
    }
    fn stationary_covariance(&self, frequency_hz: f64) -> Result<Vec<Vec<Complex64>>> {
        if !frequency_hz.is_finite() || frequency_hz == 0. {
            return Err(Error::Unsupported(
                "VBIC flicker spectrum requires nonzero physical frequency".into(),
            ));
        }
        Ok((0..NOISE_CHANNELS.len())
            .map(|r| {
                (0..NOISE_CHANNELS.len())
                    .map(|c| Complex64::new(f64::from(r == c), 0.))
                    .collect()
            })
            .collect())
    }
    fn coupling(
        &self,
        time_s: f64,
        state: &[f64],
        frequency_hz: f64,
    ) -> Result<Vec<Vec<Complex64>>> {
        if !time_s.is_finite() {
            return Err(Error::NonFinite);
        }
        self.injection(state, frequency_hz)
    }
}
