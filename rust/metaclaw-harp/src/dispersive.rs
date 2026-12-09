//! Passive, causal multipole Debye dielectrics.
//!
//! With `exp(+i omega t)`, epsilon = epsilon_inf + sum(delta/(1+i omega tau)).
//! A stored polarization is relative to epsilon_inf and has electric-field
//! units. Trapezoidal integration gives P' = a P + b(E'+E), where
//! a=(2 tau-dt)/(2 tau+dt), b=(delta/epsilon_inf)dt/(2 tau+dt).
//! Ampere's law and this recurrence are solved together, not operator-split.
//! Positive epsilon_inf, tau and delta make the material passive. The material
//! imposes no additional time-step restriction: the Yee CFL bound must use the
//! instantaneous epsilon_inf (not epsilon at the reference frequency).
//!
//! The arithmetic below is allocation-free and available to the NVPTX crate.
//! Preparation, the D-S fit and JSON contracts are host-only.

/// One pole, before local material-volume/epsilon_inf normalization.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DebyePole {
    pub delta_epsilon: f64,
    pub tau_seconds: f64,
}

/// Trapezoidal recurrence coefficients; b is normalized to local epsilon_inf.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AdePole {
    pub a: f64,
    pub b: f64,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AdePole32 {
    pub a: f32,
    pub b: f32,
}

impl DebyePole {
    /// Pass delta/epsilon_inf as delta_epsilon for normalized field storage.
    pub fn coefficients(self, dt: f64) -> Result<AdePole, &'static str> {
        if !self.delta_epsilon.is_finite()
            || self.delta_epsilon < 0.
            || !self.tau_seconds.is_finite()
            || self.tau_seconds <= 0.
            || !dt.is_finite()
            || dt <= 0.
        {
            return Err(
                "Debye poles require finite nonnegative weights and positive relaxation times and dt.",
            );
        }
        // Ratio form avoids overflow in 2*tau for a valid finite input.
        let r = 0.5 * dt / self.tau_seconds;
        let (a, b) = if r.is_infinite() {
            (-1., self.delta_epsilon)
        } else {
            ((1. - r) / (1. + r), self.delta_epsilon * (r / (1. + r)))
        };
        if !a.is_finite() || !b.is_finite() {
            return Err("Debye coefficients overflow the selected precision.");
        }
        Ok(AdePole { a, b })
    }
}

impl AdePole {
    pub fn as_f32(self) -> AdePole32 {
        AdePole32 {
            a: self.a as f32,
            b: self.b as f32,
        }
    }
}

/// Sparse material-current forcing for a preconditioned E update. The caller
/// folds `-sum(b)*Eold` into ca and divides ca, cb and this forcing by
/// `1 + conductivity_term + sum(b)`. Pole coefficients and states share the
/// same local epsilon_inf normalization.
#[inline(always)]
pub fn polarization_forcing64(poles: &[AdePole], polarization: &[f64]) -> f64 {
    let mut value = 0.;
    for (pole, p) in poles.iter().zip(polarization) {
        value += (1. - pole.a) * p;
    }
    value
}

#[inline(always)]
pub fn polarization_forcing32(poles: &[AdePole32], polarization: &[f32]) -> f32 {
    let mut value = 0.;
    for (pole, p) in poles.iter().zip(polarization) {
        value += (1. - pole.a) * p;
    }
    value
}

/// Commit after every source and port update has changed the new E value.
#[inline(always)]
pub fn advance_polarization64(e_old: f64, e_new: f64, poles: &[AdePole], polarization: &mut [f64]) {
    for (pole, p) in poles.iter().zip(polarization) {
        *p = pole.a * *p + pole.b * (e_new + e_old);
    }
}

#[inline(always)]
pub fn advance_polarization32(
    e_old: f32,
    e_new: f32,
    poles: &[AdePole32],
    polarization: &mut [f32],
) {
    for (pole, p) in poles.iter().zip(polarization) {
        *p = pole.a * *p + pole.b * (e_new + e_old);
    }
}

/// Correct the ordinary (epsilon_inf + conductivity) E update and advance P.
/// `loss_scale=1/(1+sigma*dt/(2*epsilon0*epsilon_inf))`. Each slice has one
/// element per pole, with matching length validated by the host. P starts at 0
/// for a fresh solve. No scratch array, allocation or device synchronization.
#[inline(always)]
pub fn update_e64(
    e_base: f64,
    e_old: f64,
    loss_scale: f64,
    poles: &[AdePole],
    polarization: &mut [f64],
) -> f64 {
    let mut forcing = 0.;
    let mut sum_b = 0.;
    for (pole, &p) in poles.iter().zip(polarization.iter()) {
        forcing += (1. - pole.a) * p - pole.b * e_old;
        sum_b += pole.b;
    }
    let e = (e_base + loss_scale * forcing) / (1. + loss_scale * sum_b);
    for (pole, p) in poles.iter().zip(polarization.iter_mut()) {
        *p = pole.a * *p + pole.b * (e + e_old);
    }
    e
}

#[inline(always)]
pub fn update_e32(
    e_base: f32,
    e_old: f32,
    loss_scale: f32,
    poles: &[AdePole32],
    polarization: &mut [f32],
) -> f32 {
    let mut forcing = 0.;
    let mut sum_b = 0.;
    for (pole, &p) in poles.iter().zip(polarization.iter()) {
        forcing += (1. - pole.a) * p - pole.b * e_old;
        sum_b += pole.b;
    }
    let e = (e_base + loss_scale * forcing) / (1. + loss_scale * sum_b);
    for (pole, p) in poles.iter().zip(polarization.iter_mut()) {
        *p = pole.a * *p + pole.b * (e + e_old);
    }
    e
}

#[cfg(feature = "std")]
mod host {
    use super::*;
    use serde_json::{Value, json};

    /// Frozen admission limits, independent of a particular requested fit.
    pub const MAX_REAL_RELATIVE_ERROR: f64 = 1e-3;
    pub const MAX_LOSS_PEAK_RELATIVE_ERROR: f64 = 1e-2;
    const FIT_SAMPLES: usize = 161;
    const CHECK_SAMPLES: usize = 641;
    const CORNER_MARGIN: f64 = 1000.;

    #[derive(Clone, Debug)]
    pub struct DebyeMaterial {
        pub epsilon_inf: f64,
        pub poles: Vec<DebyePole>,
        pub fit: Option<FitReport>,
    }

    #[derive(Clone, Copy, Debug)]
    pub struct DsSpec {
        pub eps_r: f64,
        pub tan_delta: f64,
        pub at_hz: f64,
        /// Admitted solve/fit band; relaxation corners are 3 decades outside.
        pub f_low_hz: f64,
        pub f_high_hz: f64,
    }

    #[derive(Clone, Debug)]
    pub struct FitReport {
        pub pole_count: usize,
        pub real_relative_error: f64,
        pub loss_peak_relative_error: f64,
        pub check_frequency_count: usize,
        pub corner_low_hz: f64,
        pub corner_high_hz: f64,
        pub f_low_hz: f64,
        pub f_high_hz: f64,
    }

    impl FitReport {
        pub fn to_json(&self) -> Value {
            json!({
                "model":"djordjevic_sarkar", "pole_count":self.pole_count,
                "real_relative_error":self.real_relative_error,
                "loss_peak_relative_error":self.loss_peak_relative_error,
                "real_relative_error_limit":MAX_REAL_RELATIVE_ERROR,
                "loss_peak_relative_error_limit":MAX_LOSS_PEAK_RELATIVE_ERROR,
                "check_frequency_count":self.check_frequency_count,
                "corner_low_hz":self.corner_low_hz,"corner_high_hz":self.corner_high_hz,
                "f_low_hz":self.f_low_hz,"f_high_hz":self.f_high_hz,
                "error_scope":"continuous fitted permittivity; not Yee discretization or physical qualification"
            })
        }
    }

    impl DebyeMaterial {
        pub fn validate(&self) -> Result<(), String> {
            if !self.epsilon_inf.is_finite() || self.epsilon_inf < 1. {
                return Err("Dispersive epsilon_inf must be finite and at least one.".into());
            }
            if self.poles.len() > 32 {
                return Err("Dispersive material supports at most 32 Debye poles.".into());
            }
            for p in &self.poles {
                p.coefficients(1.).map_err(String::from)?;
            }
            if !self
                .poles
                .iter()
                .fold(self.epsilon_inf, |value, p| value + p.delta_epsilon)
                .is_finite()
            {
                return Err("Debye static permittivity overflows the supported precision.".into());
            }
            Ok(())
        }

        /// Returns (epsilon real, positive dielectric loss) for exp(+i omega t).
        pub fn permittivity(&self, f_hz: f64) -> (f64, f64) {
            let mut real = self.epsilon_inf;
            let mut loss = 0.;
            for pole in &self.poles {
                let x = core::f64::consts::TAU * f_hz * pole.tau_seconds;
                if x.abs() <= 1. {
                    let r = pole.delta_epsilon / (1. + x * x);
                    real += r;
                    loss += r * x;
                } else {
                    let inverse = 1. / x;
                    let l = pole.delta_epsilon * inverse / (1. + inverse * inverse);
                    real += l * inverse;
                    loss += l;
                }
            }
            (real, loss)
        }
    }

    impl DsSpec {
        fn validate(&self) -> Result<(), String> {
            if ![
                self.eps_r,
                self.tan_delta,
                self.at_hz,
                self.f_low_hz,
                self.f_high_hz,
            ]
            .iter()
            .all(|v| v.is_finite())
                || self.eps_r < 1.
                || self.tan_delta < 0.
                || self.tan_delta > 10.
                || self.f_low_hz <= 0.
                || self.f_high_hz < self.f_low_hz
                || self.at_hz <= 0.
                || !(self.f_high_hz * CORNER_MARGIN).is_finite()
                || self.f_low_hz / CORNER_MARGIN == 0.
            {
                return Err("Djordjevic-Sarkar requires finite positive frequencies, eps_r >= 1, nonnegative loss, and an ordered solve band.".into());
            }
            let (epsilon_inf, _) = self.constants();
            if !epsilon_inf.is_finite() || epsilon_inf < 1. {
                return Err("Djordjevic-Sarkar fit requires epsilon_inf at least one; reduce loss or narrow the declared band.".into());
            }
            Ok(())
        }

        pub fn corners(&self) -> (f64, f64) {
            (
                self.f_low_hz / CORNER_MARGIN,
                self.f_high_hz * CORNER_MARGIN,
            )
        }

        fn constants(&self) -> (f64, f64) {
            let (low, high) = self.corners();
            let angle = angle_difference(high, low, self.at_hz);
            let k = self.eps_r * self.tan_delta / angle;
            // log(hypot(high,f)/hypot(low,f)) written in scaled form.
            let real = log_magnitude_ratio(high, low, self.at_hz);
            (self.eps_r - k * real, k)
        }

        pub fn permittivity(&self, f_hz: f64) -> (f64, f64) {
            let (epsilon_inf, k) = self.constants();
            let (low, high) = self.corners();
            (
                epsilon_inf + k * log_magnitude_ratio(high, low, f_hz),
                k * angle_difference(high, low, f_hz),
            )
        }
    }

    fn log_magnitude_ratio(high: f64, low: f64, f: f64) -> f64 {
        let scale = high.max(f);
        0.5 * (((high / scale).powi(2) + (f / scale).powi(2)).ln()
            - ((low / scale).powi(2) + (f / scale).powi(2)).ln())
    }

    fn angle_difference(high: f64, low: f64, f: f64) -> f64 {
        let scale = high.max(f);
        let (h, l, w) = (high / scale, low / scale, f / scale);
        (w * (h - l)).atan2(h * l + w * w)
    }

    fn log_frequency(low: f64, high: f64, k: usize, count: usize) -> f64 {
        if low == high {
            low
        } else {
            (low.ln() + (high.ln() - low.ln()) * k as f64 / (count - 1) as f64).exp()
        }
    }

    /// Adapt normalized columns to the existing repo-owned Lawson-Hanson
    /// implementation. The fit has at most 32 unknowns and a fixed bound of
    /// 50 secondary active-set iterations per unknown. No new optimizer or
    /// numerical dependency is introduced.
    fn fit_weights(columns: &[Vec<f64>], target: &[f64]) -> Result<Vec<f64>, String> {
        let norms: Vec<f64> = columns
            .iter()
            .map(|c| c.iter().map(|v| v * v).sum::<f64>().sqrt())
            .collect();
        if norms.iter().any(|n| !n.is_finite() || *n <= 0.) {
            return Err("Djordjevic-Sarkar fit has an invalid Debye basis column.".into());
        }
        let mut row_major = Vec::with_capacity(target.len() * columns.len());
        for row in 0..target.len() {
            for (column, norm) in columns.iter().zip(&norms) {
                row_major.push(column[row] / norm);
            }
        }
        let (weights, _) = crate::surface_copper::nnls(
            &row_major,
            target.len(),
            columns.len(),
            target,
            50 * columns.len(),
        )
        .map_err(|error| format!("Djordjevic-Sarkar nonnegative fit failed: {error}."))?;
        Ok(weights.iter().zip(norms).map(|(v, n)| v / n).collect())
    }

    /// Fit fixed log-spaced relaxation times with nonnegative least squares.
    /// The continuous D-S corners are 1000 below/above the declared solve band.
    /// Tries 16, 24, then 32 poles; checks a denser independent 641-point grid.
    /// It refuses the request if frozen real or loss error limits are exceeded.
    pub fn fit_djordjevic_sarkar(spec: DsSpec) -> Result<DebyeMaterial, String> {
        fit_with_counts(spec, &[16, 24, 32])
    }

    /// Default loss-tangent fitting tries smaller positive bases first.
    /// Every candidate must pass the same independent-grid frozen limits.
    pub fn fit_djordjevic_sarkar_compact(spec: DsSpec) -> Result<DebyeMaterial, String> {
        let counts: Vec<usize> = (1..=32).collect();
        fit_with_counts(spec, &counts)
    }

    fn fit_with_counts(spec: DsSpec, counts: &[usize]) -> Result<DebyeMaterial, String> {
        spec.validate()?;
        let (epsilon_inf, _) = spec.constants();
        let (low, high) = spec.corners();
        if spec.tan_delta == 0. {
            return Ok(DebyeMaterial {
                epsilon_inf,
                poles: Vec::new(),
                fit: Some(FitReport {
                    pole_count: 0,
                    real_relative_error: 0.,
                    loss_peak_relative_error: 0.,
                    check_frequency_count: CHECK_SAMPLES,
                    corner_low_hz: low,
                    corner_high_hz: high,
                    f_low_hz: spec.f_low_hz,
                    f_high_hz: spec.f_high_hz,
                }),
            });
        }
        let peak_loss = (0..CHECK_SAMPLES)
            .map(|i| {
                spec.permittivity(log_frequency(
                    spec.f_low_hz,
                    spec.f_high_hz,
                    i,
                    CHECK_SAMPLES,
                ))
                .1
            })
            .fold(0f64, f64::max);
        let mut failure = (f64::INFINITY, f64::INFINITY);
        for &count in counts {
            let step = (high.ln() - low.ln()) / count as f64;
            let taus: Vec<f64> = (0..count)
                .map(|i| 1. / (core::f64::consts::TAU * (low.ln() + (i as f64 + 0.5) * step).exp()))
                .collect();
            let mut columns = vec![vec![0.; 2 * FIT_SAMPLES]; count];
            let mut target = vec![0.; 2 * FIT_SAMPLES];
            for i in 0..FIT_SAMPLES {
                let f = log_frequency(spec.f_low_hz, spec.f_high_hz, i, FIT_SAMPLES);
                let (real, loss) = spec.permittivity(f);
                target[2 * i] = (real - epsilon_inf) / spec.eps_r;
                target[2 * i + 1] = loss / peak_loss;
                for (column, tau) in columns.iter_mut().zip(&taus) {
                    let x = core::f64::consts::TAU * f * tau;
                    column[2 * i] = 1. / ((1. + x * x) * spec.eps_r);
                    column[2 * i + 1] = x / ((1. + x * x) * peak_loss);
                }
            }
            let weights = fit_weights(&columns, &target)?;
            let mut material = DebyeMaterial {
                epsilon_inf,
                poles: weights
                    .into_iter()
                    .zip(taus)
                    .filter(|(delta, _)| *delta > 0.)
                    .map(|(delta, tau)| DebyePole {
                        delta_epsilon: delta,
                        tau_seconds: tau,
                    })
                    .collect(),
                fit: None,
            };
            material.validate()?;
            let mut real_error = 0f64;
            let mut loss_error = 0f64;
            for i in 0..CHECK_SAMPLES {
                let f = log_frequency(spec.f_low_hz, spec.f_high_hz, i, CHECK_SAMPLES);
                let expected = spec.permittivity(f);
                let actual = material.permittivity(f);
                real_error = real_error.max((actual.0 - expected.0).abs() / expected.0);
                loss_error = loss_error.max((actual.1 - expected.1).abs() / peak_loss);
            }
            failure = (real_error, loss_error);
            if real_error <= MAX_REAL_RELATIVE_ERROR && loss_error <= MAX_LOSS_PEAK_RELATIVE_ERROR {
                material.fit = Some(FitReport {
                    pole_count: material.poles.len(),
                    real_relative_error: real_error,
                    loss_peak_relative_error: loss_error,
                    check_frequency_count: CHECK_SAMPLES,
                    corner_low_hz: low,
                    corner_high_hz: high,
                    f_low_hz: spec.f_low_hz,
                    f_high_hz: spec.f_high_hz,
                });
                return Ok(material);
            }
        }
        Err(format!(
            "Djordjevic-Sarkar Debye fit exceeds frozen limits: real relative error {:.6e}, loss peak-relative error {:.6e}.",
            failure.0, failure.1
        ))
    }

    fn number(v: &Value, key: &str) -> Result<f64, String> {
        v.get(key)
            .and_then(Value::as_f64)
            .filter(|x| x.is_finite())
            .ok_or_else(|| format!("Dispersive material requires finite {key}."))
    }

    fn fields(v: &Value, required: &[&str], optional: &[&str]) -> Result<(), String> {
        let o = v
            .as_object()
            .ok_or("Dispersive material must be an object.")?;
        if required.iter().any(|k| !o.contains_key(*k))
            || o.keys()
                .any(|k| !required.contains(&k.as_str()) && !optional.contains(&k.as_str()))
        {
            return Err("Dispersive material has missing or unknown fields.".into());
        }
        Ok(())
    }

    /// Additive loss contract. Explicit Debye outer epsilon_r denotes the
    /// instantaneous permittivity (optional epsilon_inf overrides it). D-S
    /// eps_r denotes measured real permittivity at at_hz. The whole requested
    /// sweep must lie inside the declared fitted band.
    pub fn from_loss_json(
        loss: &Value,
        epsilon_r: f64,
        solve_band: [f64; 2],
    ) -> Result<DebyeMaterial, String> {
        let material = match loss["kind"].as_str() {
            Some("debye") => {
                fields(loss, &["kind", "poles"], &["epsilon_inf"])?;
                let values = loss["poles"]
                    .as_array()
                    .ok_or("Debye poles must be an array.")?;
                if values.is_empty() || values.len() > 32 {
                    return Err("Explicit Debye material requires 1 to 32 poles.".into());
                }
                let poles = values
                    .iter()
                    .map(|p| {
                        fields(p, &["delta_epsilon", "tau_seconds"], &[])?;
                        Ok(DebyePole {
                            delta_epsilon: number(p, "delta_epsilon")?,
                            tau_seconds: number(p, "tau_seconds")?,
                        })
                    })
                    .collect::<Result<Vec<_>, String>>()?;
                DebyeMaterial {
                    epsilon_inf: loss
                        .get("epsilon_inf")
                        .map_or(Ok(epsilon_r), |_| number(loss, "epsilon_inf"))?,
                    poles,
                    fit: None,
                }
            }
            Some("djordjevic_sarkar") => {
                fields(
                    loss,
                    &[
                        "kind",
                        "eps_r",
                        "tan_delta",
                        "at_hz",
                        "f_low_hz",
                        "f_high_hz",
                    ],
                    &[],
                )?;
                let spec = DsSpec {
                    eps_r: number(loss, "eps_r")?,
                    tan_delta: number(loss, "tan_delta")?,
                    at_hz: number(loss, "at_hz")?,
                    f_low_hz: number(loss, "f_low_hz")?,
                    f_high_hz: number(loss, "f_high_hz")?,
                };
                if solve_band[0] < spec.f_low_hz || solve_band[1] > spec.f_high_hz {
                    return Err(
                        "Requested frequencies lie outside the Djordjevic-Sarkar fitted band."
                            .into(),
                    );
                }
                fit_djordjevic_sarkar(spec)?
            }
            _ => return Err("Unsupported dispersive material loss kind.".into()),
        };
        material.validate()?;
        Ok(material)
    }
}

#[cfg(feature = "std")]
pub use host::*;

#[cfg(all(test, feature = "std"))]
mod tests {
    use super::*;

    #[test]
    fn ade_susceptibility_twenty_frequencies() {
        let p = DebyePole {
            delta_epsilon: 2.4,
            tau_seconds: 0.37,
        };
        let dt = 0.013;
        let c = p.coefficients(dt).unwrap();
        let mut worst = 0f64;
        for n in 0..20 {
            let theta = 0.007 * (0.824_f64 / 0.007).powf(n as f64 / 19.);
            let (zr, zi) = (theta.cos(), theta.sin());
            // b(z+1)/(z-a), the transfer function of the implemented recurrence.
            let denominator = (zr - c.a).powi(2) + zi * zi;
            let actual = (
                c.b * ((zr + 1.) * (zr - c.a) + zi * zi) / denominator,
                c.b * (zi * (zr - c.a) - (zr + 1.) * zi) / denominator,
            );
            let w = 2. / dt * (0.5 * theta).tan();
            let expected = (
                p.delta_epsilon / (1. + (w * p.tau_seconds).powi(2)),
                -p.delta_epsilon * w * p.tau_seconds / (1. + (w * p.tau_seconds).powi(2)),
            );
            worst = worst.max((actual.0 - expected.0).hypot(actual.1 - expected.1));
            // Recurrence, initialized at its exact sinusoidal steady state.
            let mut polarization = actual.0;
            for k in 1..=1000 {
                let old = ((k - 1) as f64 * theta).cos();
                let new = (k as f64 * theta).cos();
                polarization = c.a * polarization + c.b * (new + old);
                let phase = k as f64 * theta;
                let exact = actual.0 * phase.cos() - actual.1 * phase.sin();
                worst = worst.max((polarization - exact).abs());
            }
        }
        println!("ADE 20-frequency maximum absolute susceptibility/recurrence error: {worst:.15e}");
        assert!(worst < 1e-6, "{worst}");
    }

    #[test]
    fn implicit_ampere_step_and_precision() {
        let poles = [
            DebyePole {
                delta_epsilon: 0.5,
                tau_seconds: 0.4,
            }
            .coefficients(0.03)
            .unwrap(),
            DebyePole {
                delta_epsilon: 0.7,
                tau_seconds: 2.,
            }
            .coefficients(0.03)
            .unwrap(),
        ];
        let mut p = [0.1, 0.2];
        let before = p;
        let old = 0.7;
        let base = 0.9;
        let scale = 0.8;
        let e = update_e64(base, old, scale, &poles, &mut p);
        let ampere_residual =
            e - base + scale * (p.iter().sum::<f64>() - before.iter().sum::<f64>());
        assert!(ampere_residual.abs() < 1e-14);
        for (i, c) in poles.iter().enumerate() {
            assert!((p[i] - c.a * before[i] - c.b * (old + e)).abs() < 1e-14);
        }
        let mut p32 = before.map(|v| v as f32);
        let e32 = update_e32(
            base as f32,
            old as f32,
            scale as f32,
            &poles.map(AdePole::as_f32),
            &mut p32,
        );
        assert!((e - e32 as f64).abs() < 1e-6);
    }

    #[test]
    fn negative_decay_coefficient_preserves_passive_energy_balance() {
        let delta = 2.4;
        let tau = 0.003;
        let dt = 0.02;
        let coefficient = DebyePole {
            delta_epsilon: delta,
            tau_seconds: tau,
        }
        .coefficients(dt)
        .unwrap();
        assert!(coefficient.a < 0. && coefficient.a > -1.);
        let mut polarization = [0.];
        let mut electric = 1.;
        for _ in 0..1000 {
            let old_p = polarization[0];
            let old_energy = 0.5 * electric * electric + 0.5 * old_p * old_p / delta;
            electric = update_e64(electric, electric, 1., &[coefficient], &mut polarization);
            let new_energy =
                0.5 * electric * electric + 0.5 * polarization[0] * polarization[0] / delta;
            let dissipation = tau * (polarization[0] - old_p).powi(2) / (dt * delta);
            assert!((electric + polarization[0] - 1.).abs() < 1e-12);
            assert!(new_energy <= old_energy + 1e-14);
            assert!((old_energy - new_energy - dissipation).abs() < 1e-12);
        }
    }

    #[test]
    fn passive_fit_and_frozen_error_limits() {
        for (low, high, at, tangent) in [
            (1e9, 10e9, 2.4e9, 0.02),
            (1e6, 100e9, 1e9, 0.04),
            (6e9, 6e9, 6e9, 0.025),
        ] {
            let spec = DsSpec {
                eps_r: 4.4,
                tan_delta: tangent,
                at_hz: at,
                f_low_hz: low,
                f_high_hz: high,
            };
            let material = fit_djordjevic_sarkar(spec).unwrap();
            let report = material.fit.unwrap();
            println!(
                "DS {low:.3e}..{high:.3e}: {} poles, real {:.12e}, loss {:.12e}",
                report.pole_count, report.real_relative_error, report.loss_peak_relative_error
            );
            assert!(report.real_relative_error <= MAX_REAL_RELATIVE_ERROR);
            assert!(report.loss_peak_relative_error <= MAX_LOSS_PEAK_RELATIVE_ERROR);
            assert!(
                material
                    .poles
                    .iter()
                    .all(|p| p.delta_epsilon >= 0. && p.tau_seconds > 0.)
            );
            let measured = spec.permittivity(at);
            assert!((measured.0 - 4.4).abs() < 1e-12);
            assert!((measured.1 - 4.4 * tangent).abs() < 1e-12);
        }
    }

    #[test]
    fn invalid_or_nonpassive_models_refused() {
        for dt in [1e-12, 0.1, 2., 1e12] {
            let c = DebyePole {
                delta_epsilon: 2.,
                tau_seconds: 1.,
            }
            .coefficients(dt)
            .unwrap();
            assert!(c.a.abs() <= 1. && c.b >= 0. && c.b <= 2.);
        }
        assert!(
            DebyePole {
                delta_epsilon: -1.,
                tau_seconds: 1.
            }
            .coefficients(0.1)
            .is_err()
        );
        assert!(
            DebyePole {
                delta_epsilon: 1.,
                tau_seconds: 0.
            }
            .coefficients(0.1)
            .is_err()
        );
        let spec = DsSpec {
            eps_r: 4.4,
            tan_delta: 1.,
            at_hz: 1e9,
            f_low_hz: 1e6,
            f_high_hz: 1e12,
        };
        assert!(fit_djordjevic_sarkar(spec).is_err());
        let value = serde_json::json!({"kind":"djordjevic_sarkar","eps_r":4.4,"tan_delta":0.02,"at_hz":2e9,"f_low_hz":1e9,"f_high_hz":3e9});
        assert!(from_loss_json(&value, 4.4, [0.5e9, 3e9]).is_err());
        let value =
            serde_json::json!({"kind":"debye","poles":[{"delta_epsilon":1.,"tau_seconds":1e-9}]});
        assert_eq!(
            from_loss_json(&value, 2., [1e9, 2e9]).unwrap().epsilon_inf,
            2.
        );
    }
}
