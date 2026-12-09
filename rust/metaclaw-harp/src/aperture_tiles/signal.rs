//! Complex Gaussian pulse and the per-step table of injection values and DFT
//! weights.
//!
//! A sheet with complex pattern `a` is driven as `Re[a p(t)]`,
//! `p(t) = exp(-(t-d)^2 / (2 s^2)) exp(j (2 pi fc (t-d) + phase))`. At the
//! analysis frequency its spectrum is `a P/2` plus `conj(a)` times the
//! negative-frequency image of the pulse. The image of the Gaussian itself is
//! below 1e-100; what remains is the turn-on step at t = 0, of relative size
//! about `exp(-d^2 / (2 s^2)) / (2 omega s sqrt(2 pi))`: 7e-8 for the usual
//! `d = 5 s`, 6e-6 at the admitted minimum `d = 4 s`. To that accuracy one
//! time-domain run gives the response to the phasor pattern `a`.
use super::abi::{STEP_WORDS, step};
use rustfft::num_complex::Complex64;

/// Pulse parameters (seconds, hertz, radians).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Pulse {
    pub carrier_hz: f64,
    pub sigma_s: f64,
    pub delay_s: f64,
    /// `-pi/2` makes the real part the periodic-cell solver's sine pulse.
    pub phase_rad: f64,
}

impl Pulse {
    pub fn value(&self, t: f64) -> Complex64 {
        let u = t - self.delay_s;
        let envelope = (-(u * u) / (2.0 * self.sigma_s * self.sigma_s)).exp();
        Complex64::from_polar(
            envelope,
            2.0 * std::f64::consts::PI * self.carrier_hz * u + self.phase_rad,
        )
    }

    /// Refuse pulses whose negative-frequency image at `frequency_hz` or whose
    /// turn-on step is not negligible.
    pub fn admit(&self, frequency_hz: f64) -> Result<(), String> {
        for (name, value) in [
            ("pulse.carrier_hz", self.carrier_hz),
            ("pulse.sigma_s", self.sigma_s),
            ("pulse.delay_s", self.delay_s),
        ] {
            if !(value.is_finite() && value > 0.0) {
                return Err(format!("{name}: must be positive and finite"));
            }
        }
        if self.delay_s < 4.0 * self.sigma_s {
            return Err("pulse.delay_s: must be at least 4 sigma_s".into());
        }
        let two_pi = 2.0 * std::f64::consts::PI;
        let image = two_pi * (frequency_hz + self.carrier_hz) * self.sigma_s;
        if image < 12.0 {
            return Err(
                "pulse.sigma_s: too short, the negative-frequency image is not negligible".into(),
            );
        }
        let offset = two_pi * (frequency_hz - self.carrier_hz) * self.sigma_s;
        if offset.abs() > 3.0 {
            return Err(
                "pulse.carrier_hz: the analysis frequency is outside the pulse band".into(),
            );
        }
        Ok(())
    }
}

/// Per-step words for `steps` steps and the pulse spectra at the analysis
/// frequency.
#[derive(Clone, Debug, PartialEq)]
pub struct StepTable {
    pub steps: usize,
    pub dt: f64,
    pub frequency_hz: f64,
    pub gather_stride: usize,
    pub words: Vec<f64>,
    /// `sum_n p((n - 1/2) dt) exp(-j omega (n - 1/2) dt) dt`.
    pub p_hat: Complex64,
    /// `sum_n p(n dt) exp(-j omega n dt) dt`.
    pub q_hat: Complex64,
}

impl StepTable {
    pub fn new(
        pulse: &Pulse,
        frequency_hz: f64,
        dt: f64,
        steps: usize,
        gather_stride: usize,
    ) -> Self {
        let omega = 2.0 * std::f64::consts::PI * frequency_hz;
        let stride = gather_stride.max(1);
        let mut words = vec![0.0; steps * STEP_WORDS];
        let (mut p_hat, mut q_hat) = (Complex64::new(0.0, 0.0), Complex64::new(0.0, 0.0));
        for (row, w) in words.as_chunks_mut::<STEP_WORDS>().0.iter_mut().enumerate() {
            let n = (row + 1) as f64;
            let t_e = n * dt;
            let t_h = (n + 0.5) * dt;
            let t_j = (n - 0.5) * dt;
            let p = pulse.value(t_j);
            let q = pulse.value(t_e);
            let we = Complex64::from_polar(dt, -omega * t_e);
            let wh = Complex64::from_polar(dt, -omega * t_h);
            w[step::PR] = p.re;
            w[step::PI] = p.im;
            w[step::QR] = q.re;
            w[step::QI] = q.im;
            w[step::WE_R] = we.re;
            w[step::WE_I] = we.im;
            w[step::WH_R] = wh.re;
            w[step::WH_I] = wh.im;
            w[step::GW_R] = we.re * stride as f64;
            w[step::GW_I] = we.im * stride as f64;
            p_hat += p * Complex64::from_polar(dt, -omega * t_j);
            q_hat += q * we;
        }
        Self {
            steps,
            dt,
            frequency_hz,
            gather_stride: stride,
            words,
            p_hat,
            q_hat,
        }
    }

    /// `(2 / dt) sin(omega dt / 2)`: the discrete-time angular frequency.
    pub fn omega_discrete(&self) -> f64 {
        let omega = 2.0 * std::f64::consts::PI * self.frequency_hz;
        2.0 / self.dt * (omega * self.dt / 2.0).sin()
    }

    /// `cos(omega dt / 2)`: the semi-implicit conduction factor.
    pub fn conduction_factor(&self) -> f64 {
        (std::f64::consts::PI * self.frequency_hz * self.dt).cos()
    }
}

/// Largest gather stride whose sampling rate is at least ten times the top of
/// the pulse band (`carrier + 8 / (2 pi sigma)`), as the periodic-cell volume DFT.
pub fn gather_stride(pulse: &Pulse, frequency_hz: f64, dt: f64) -> usize {
    let band = pulse.carrier_hz + 8.0 / (2.0 * std::f64::consts::PI * pulse.sigma_s);
    ((1.0 / (dt * 10.0 * band.max(frequency_hz))).floor() as usize).max(1)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn quadrature_pulse_has_a_one_sided_spectrum() {
        let pulse = Pulse {
            carrier_hz: 60.0e9,
            sigma_s: 3.0e-11,
            delay_s: 1.5e-10,
            phase_rad: 0.3,
        };
        pulse.admit(60.0e9).unwrap();
        let dt = 2.0e-13;
        let table = StepTable::new(&pulse, 60.0e9, dt, 3000, 4);
        // Spectrum of the real part alone is P/2: the conjugate image vanishes.
        let omega = 2.0 * std::f64::consts::PI * 60.0e9;
        let mut real_only = Complex64::new(0.0, 0.0);
        for n in 1..=3000 {
            let t = (n as f64 - 0.5) * dt;
            real_only += Complex64::from_polar(dt, -omega * t) * pulse.value(t).re;
        }
        // The turn-on step at t = 0 leaves an image of about 7e-8.
        let image = (real_only - table.p_hat * 0.5).norm() / table.p_hat.norm();
        assert!(image < 2e-7, "image {image:e}");
        assert!(image > 1e-9, "image {image:e}");
        assert!((table.p_hat.norm() - 3.0e-11 * (2.0 * std::f64::consts::PI).sqrt()).abs() < 1e-14);
        assert_eq!(table.words.len(), 3000 * STEP_WORDS);
        assert_eq!(table.words[step::GW_R], 4.0 * table.words[step::WE_R]);
    }

    #[test]
    fn short_or_detuned_pulses_are_refused() {
        let good = Pulse {
            carrier_hz: 60.0e9,
            sigma_s: 3.0e-11,
            delay_s: 1.5e-10,
            phase_rad: 0.0,
        };
        assert!(good.admit(60.0e9).is_ok());
        assert!(
            Pulse {
                sigma_s: 1.0e-12,
                ..good
            }
            .admit(60.0e9)
            .is_err()
        );
        assert!(
            Pulse {
                delay_s: 1.0e-11,
                ..good
            }
            .admit(60.0e9)
            .is_err()
        );
        assert!(good.admit(90.0e9).is_err());
    }

    #[test]
    fn stride_follows_the_pulse_band() {
        let pulse = Pulse {
            carrier_hz: 60.0e9,
            sigma_s: 3.0e-11,
            delay_s: 1.5e-10,
            phase_rad: 0.0,
        };
        assert_eq!(gather_stride(&pulse, 60.0e9, 2.2e-13), 4);
        assert_eq!(gather_stride(&pulse, 60.0e9, 1.0e-12), 1);
    }
}
