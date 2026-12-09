//! Finite, zero-charge Gaussian drive on the electric Yee clock.
use std::f64::consts::TAU;

#[derive(Clone, Copy)]
pub(crate) struct Band {
    pub low: f64,
    pub high: f64,
}

impl Band {
    pub fn guard(low: f64, high: f64) -> Self {
        let margin = (high - low) / 4.;
        Self {
            low: (low - margin).max(low / 2.),
            high: high + margin,
        }
    }
    pub fn width(self) -> f64 {
        self.high - self.low
    }
    pub fn pulse(self) -> Pulse {
        Pulse {
            frequency: self.low + self.width() / 2.,
            sigma: 1.183 / self.width(),
        }
    }
}

#[derive(Clone, Copy)]
pub(crate) struct Pulse {
    pub frequency: f64,
    pub sigma: f64,
}

impl Pulse {
    pub fn first_free(self, dt: f64) -> usize {
        ((16. * self.sigma / dt).ceil() as usize).saturating_add(2)
    }

    pub fn samples(self, dt: f64, steps: usize) -> Option<Vec<f64>> {
        let free = self.first_free(dt);
        if free >= steps {
            return None;
        }
        let mut prior = 0.;
        let mut pulse = vec![0.; steps];
        for (n, sample) in pulse[..free - 1].iter_mut().enumerate() {
            let t = (n + 1) as f64 * dt - 8. * self.sigma;
            let next = (-0.5 * (t / self.sigma).powi(2)).exp() * (TAU * self.frequency * t).sin();
            *sample = next - prior;
            prior = next;
        }
        pulse[free - 1] = -prior;
        Some(pulse)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::filter_observers::C64;

    #[test]
    fn pulse_has_zero_charge_and_covers_band() {
        let band = Band::guard(9e9, 19e9);
        let dt = 1.540666561237143e-12;
        let pulse = band.pulse();
        let free = pulse.first_free(dt);
        let v = pulse.samples(dt, free + 256).unwrap();
        let max = v.iter().map(|x| x.abs()).fold(0., f64::max);
        assert!(v.iter().sum::<f64>().abs() <= 1e-15 * max);
        assert!(v[free..].iter().all(|&x| x == 0.));
        let dft = |f| {
            let angle = -TAU * f * dt;
            v[..free]
                .iter()
                .enumerate()
                .map(|(n, &p)| C64::from_polar(p, angle * n as f64))
                .sum::<C64>()
                .norm()
                / (C64::new(1., 0.) - C64::from_polar(1., angle)).norm()
        };
        let peak = dft(pulse.frequency);
        assert!(dft(band.low) >= 1e-3 * peak && dft(band.high) >= 1e-3 * peak);
    }
}
