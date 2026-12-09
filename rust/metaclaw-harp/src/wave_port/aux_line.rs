//! Broadband incident field on the exact one-dimensional Yee restriction.
use super::full_wave::ModeFamily;
use std::f64::consts::TAU;

#[derive(Clone, Debug)]
pub struct AuxLine {
    pub family: ModeFamily,
    pub eps: f64,
    pub mu: f64,
    pub kc2: f64,
    pub delta: f64,
    pub dt: f64,
    pub f0: f64,
    pub t0: f64,
    pub period_t: f64,
    pub vinc: Vec<f64>,
    pub iinc: Vec<f64>,
}

pub fn pulse(f_lo: f64, f_hi: f64, fc: f64) -> Result<(f64, f64, f64), String> {
    let f0 = (f_lo + f_hi) * 0.5;
    if !(0. < f_lo && f_lo <= f_hi && fc >= 0. && fc < f_lo && f0.is_finite()) {
        return Err("Wave-port frequencies must be positive, increasing and below Nyquist.".into());
    }
    let half_band = f0 - f_lo;
    let period_t = if fc > 0. {
        if half_band / (f0 - fc) > 0.645 {
            return Err("The frequency roster is too wide for one pulse above cutoff.".into());
        }
        1.185 / (f0 - fc)
    } else {
        // A singleton has no band edge. Use half its center frequency.
        0.683 / if half_band > 0. { half_band } else { 0.5 * f0 }
    };
    Ok((f0, 7.5 * period_t, period_t))
}

impl AuxLine {
    #[allow(clippy::too_many_arguments)]
    pub fn build(
        family: ModeFamily,
        eps: f64,
        mu: f64,
        kc2: f64,
        delta: f64,
        dt: f64,
        f_lo: f64,
        f_hi: f64,
        fc: f64,
        steps: usize,
    ) -> Result<Self, String> {
        let (f0, t0, period_t) = pulse(f_lo, f_hi, fc)?;
        if ![eps, mu, delta, dt]
            .iter()
            .all(|x| x.is_finite() && *x > 0.)
            || !kc2.is_finite()
            || kc2 < 0.
            || !(1..=1_000_000).contains(&steps)
            || f_hi * dt >= 0.5
            || dt * dt * (4. / delta.powi(2) + kc2) >= 4. * eps * mu
        {
            return Err("Wave auxiliary line violates its discrete clock or CFL bound.".into());
        }
        let mut result = Self {
            family,
            eps,
            mu,
            kc2,
            delta,
            dt,
            f0,
            t0,
            period_t,
            vinc: Vec::with_capacity(steps),
            iinc: Vec::with_capacity(steps),
        };
        result.propagate(steps, 0, &mut |_, _, _| {});
        Ok(result)
    }

    pub(crate) fn propagate(
        &mut self,
        steps: usize,
        probe_radius: usize,
        probe: &mut impl FnMut(usize, &[f64], usize),
    ) {
        let center = steps / 2 + 16;
        let source = center - 8;
        let n = 2 * center;
        let mut v = vec![0.; n + 1];
        let mut i = vec![0.; n];
        let mut extra = vec![0.; n + 1];
        let tm = self.family == ModeFamily::Tm;
        let dt_mu = self.dt / self.mu;
        let dt_eps = self.dt / self.eps;
        let di = dt_mu / self.delta;
        let dv = dt_eps / self.delta;
        let coupling = dt_eps * self.kc2;
        for step in 0..steps {
            self.vinc.push(v[center]);
            // The intersection of the pulse and observation light cones
            // excludes sites which cannot affect any remaining sample.
            let reach = steps - step + 1 + probe_radius;
            let lo = source
                .saturating_sub(step + 2)
                .max(center.saturating_sub(reach))
                .max(1);
            let hi = (source + step + 2).min(center + reach).min(n - 1);
            if tm {
                for j in lo - 1..=hi {
                    i[j] -= dt_mu * ((v[j + 1] - v[j]) / self.delta - extra[j]);
                }
            } else {
                for j in lo - 1..=hi {
                    i[j] -= di * (v[j + 1] - v[j]);
                }
            }
            self.iinc.push(i[center - 1]);
            if self.kc2 == 0. || tm {
                for j in lo..=hi {
                    v[j] -= dv * (i[j] - i[j - 1]);
                }
                if tm {
                    for j in lo - 1..=hi {
                        extra[j] -= coupling * i[j];
                    }
                }
            } else {
                for j in lo..=hi {
                    extra[j] -= dt_mu * v[j];
                    v[j] = v[j] - dv * (i[j] - i[j - 1]) + coupling * extra[j];
                }
            }
            let t = (step + 1) as f64 * self.dt - self.t0;
            if (lo..=hi).contains(&source) {
                v[source] += (-0.5 * (t / self.period_t).powi(2)).exp() * (TAU * self.f0 * t).cos();
            }
            probe(step, &v, center);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::physical::{EPS0, MU0};
    use nalgebra::Complex;
    #[test]
    fn te10_auxiliary_dispersion_and_staggered_admittance() {
        let delta = 0.02286 / 64.;
        let dt = 0.95 * delta * (EPS0 * MU0 / 3.).sqrt();
        let kc2 = (2. / delta * (std::f64::consts::PI / 128.).sin()).powi(2);
        let fc = (dt * (kc2 / (EPS0 * MU0)).sqrt() / 2.).asin() / (std::f64::consts::PI * dt);
        let steps = 12_000;
        let mut line = AuxLine::build(
            ModeFamily::Te,
            EPS0,
            MU0,
            kc2,
            delta,
            dt,
            8.2e9,
            12.4e9,
            fc,
            steps,
        )
        .unwrap();
        let cutoff_ratio = (-0.5 * (TAU * line.period_t * (line.f0 - fc)).powi(2)).exp();
        assert!(cutoff_ratio <= 1e-12, "{cutoff_ratio}");
        let w = TAU * 10e9;
        let wh = 2. * (w * dt / 2.).sin() / dt;
        let k = (EPS0 * MU0 * wh * wh - kc2).sqrt();
        let beta = 2. / delta * (k * delta / 2.).asin();
        let admittance = k / (wh * MU0);
        let ft = |x: &[f64], offset: f64| {
            x.iter()
                .enumerate()
                .map(|(n, v)| Complex::from_polar(1., -w * ((n as f64 + offset) * dt)) * v)
                .sum::<Complex<f64>>()
        };
        let actual = ft(&line.iinc, 0.5) / ft(&line.vinc, 0.);
        let expected = Complex::from_polar(admittance, beta * delta / 2.);
        assert!(
            (actual / expected - 1.).norm() < 1e-9,
            "{actual:?} {expected:?}"
        );
        line.vinc.clear();
        line.iinc.clear();
        let mut probes = [Complex::new(0., 0.); 16];
        line.propagate(steps, 16, &mut |n, v, center| {
            let z = Complex::from_polar(1., -w * ((n + 1) as f64 * dt));
            for (j, x) in probes.iter_mut().enumerate() {
                *x += z * v[center + j];
            }
        });
        let numerator: f64 = (1..15)
            .map(|j| ((probes[j - 1] + probes[j + 1]) * probes[j].conj()).re)
            .sum();
        let denominator: f64 = (1..15).map(|j| 2. * probes[j].norm_sqr()).sum();
        assert!(((numerator / denominator).acos() / delta / beta - 1.).abs() < 1e-10);
    }
}
