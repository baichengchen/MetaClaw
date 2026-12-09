//! Independent shot/flicker process columns; no invented thermal-flow noise.
use super::*;
use num_complex::Complex64;
pub const STANDARD_NOISE_CHANNELS: [&str; 15] = [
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
    "parasitic-transport-shot",
];
impl StandardVbicParameters {
    pub fn noise_injection(
        &self,
        state: &[f64],
        ambient: f64,
        frequency: f64,
    ) -> Result<Vec<Vec<Complex64>>> {
        self.admit_noise()?;
        self.admit_frequencies(&[frequency])?;
        if frequency == 0. {
            return Err(Error::Unsupported(
                "nonzero physical frequency required for standard VBIC flicker".into(),
            ));
        }
        let e = self.evaluate(state, ambient)?;
        if e.noise.len() != CORE_NOISE_NAMES.len()
            || e.noise
                .iter()
                .zip(CORE_NOISE_NAMES)
                .any(|(a, b)| a.name != b)
        {
            return Err(Error::InvalidInput("standard VBIC primitive roster".into()));
        }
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
        ];
        let mut out = vec![vec![Complex64::default(); 15]; CORE_STATE_COUNT];
        for (channel, (primitive, flicker)) in layout.into_iter().enumerate() {
            let source = &e.noise[primitive];
            source.one_sided_psd(frequency.abs())?;
            let psd = if flicker {
                source.flicker_coefficient / frequency.abs().powf(source.flicker_exponent)
            } else {
                source.white_a2_per_hz
            };
            if !psd.is_finite() || psd < 0. {
                return Err(Error::NonFinite);
            }
            let amplitude = Complex64::new((psd / 2.).sqrt(), 0.);
            out[source.positive][channel] += amplitude;
            out[source.negative][channel] -= amplitude;
        }
        Ok(out)
    }
}
