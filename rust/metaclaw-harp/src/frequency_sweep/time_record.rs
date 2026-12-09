//! Opt-in one-port time record and an online rational-fit stopping monitor.
//!
//! The solver supplies collocated incident/reflected power waves at the
//! declared interval. The adapter never reads fields or alters a timestep.
//! Recording costs 16 bytes per sample, no field-cell work, and no allocation
//! after construction. A GPU owner should download chunks only at checkpoints.

use super::rational::{
    C64, FitError, FitOptions, FitResult, PassivityReport, RationalModel, fit_time_series,
};

#[derive(Debug)]
pub struct PortTimeRecord {
    dt_s: f64,
    capacity: usize,
    incident: Vec<f64>,
    reflected: Vec<f64>,
}
impl PortTimeRecord {
    pub fn new(dt_s: f64, maximum_samples: usize) -> FitResult<Self> {
        if !dt_s.is_finite() || dt_s <= 0.0 || !(2..=20_000_000).contains(&maximum_samples) {
            return Err(FitError(
                "Port recording requires a finite timestep and a bounded capacity.".into(),
            ));
        }
        Ok(Self {
            dt_s,
            capacity: maximum_samples,
            incident: Vec::with_capacity(maximum_samples),
            reflected: Vec::with_capacity(maximum_samples),
        })
    }
    pub fn dt_s(&self) -> f64 {
        self.dt_s
    }
    pub fn len(&self) -> usize {
        self.incident.len()
    }
    pub fn is_empty(&self) -> bool {
        self.incident.is_empty()
    }
    pub fn incident(&self) -> &[f64] {
        &self.incident
    }
    pub fn reflected(&self) -> &[f64] {
        &self.reflected
    }
    pub fn allocated_sample_bytes(&self) -> usize {
        self.capacity * 16
    }
    /// Step indices begin at zero; chunk retries or missing samples are refused.
    pub fn push_waves(&mut self, sample: usize, incident: f64, reflected: f64) -> FitResult<()> {
        if sample != self.len()
            || self.len() == self.capacity
            || !incident.is_finite()
            || !reflected.is_finite()
        {
            return Err(FitError(
                "Port sample is non-finite, out of sequence, or beyond the reserved capacity."
                    .into(),
            ));
        }
        if sample == 0 && (incident != 0.0 || reflected != 0.0) {
            return Err(FitError(
                "Port recording requires an explicit zero-state first sample.".into(),
            ));
        }
        self.incident.push(incident);
        self.reflected.push(reflected);
        Ok(())
    }
    /// V and I must already refer to the same physical time; leapfrog H cannot
    /// be passed without the solver's own collocation correction. I enters the
    /// network, Z0 is positive real, and a,b have units sqrt(watt).
    pub fn push_collocated_vi(
        &mut self,
        sample: usize,
        voltage: f64,
        current: f64,
        reference_ohm: f64,
    ) -> FitResult<()> {
        if !reference_ohm.is_finite()
            || reference_ohm <= 0.0
            || !voltage.is_finite()
            || !current.is_finite()
        {
            return Err(FitError(
                "Port-wave conversion requires finite collocated V/I and positive real impedance."
                    .into(),
            ));
        }
        let denominator = 2.0 * reference_ohm.sqrt();
        self.push_waves(
            sample,
            (voltage + reference_ohm * current) / denominator,
            (voltage - reference_ohm * current) / denominator,
        )
    }
    pub fn append_waves(
        &mut self,
        first_sample: usize,
        incident: &[f64],
        reflected: &[f64],
    ) -> FitResult<()> {
        // Validate the complete chunk before mutation so a rejected upload does
        // not leave the record half-appended.
        if first_sample != self.len()
            || incident.len() != reflected.len()
            || incident.len() > self.capacity - self.len()
            || incident.iter().chain(reflected).any(|v| !v.is_finite())
            || (first_sample == 0
                && !incident.is_empty()
                && (incident[0] != 0.0 || reflected[0] != 0.0))
        {
            return Err(FitError(
                "Port-wave chunk is non-finite, out of sequence, or beyond the reserved capacity."
                    .into(),
            ));
        }
        self.incident.extend_from_slice(incident);
        self.reflected.extend_from_slice(reflected);
        Ok(())
    }
}

#[derive(Clone, Debug)]
pub struct EarlyStopPolicy {
    pub fit: FitOptions,
    pub orders: Vec<usize>,
    pub minimum_samples: usize,
    pub checkpoint_every_samples: usize,
    pub checkpoint_growth: f64,
    pub pulse_end_samples: usize,
    pub consecutive_agreements: usize,
    pub target_complex_error: f64,
    pub holdout_fraction: f64,
    pub minimum_incident_spectrum_fraction: f64,
    pub residual_frequency_points: usize,
}
impl EarlyStopPolicy {
    pub fn validate(&self) -> FitResult<()> {
        self.fit.validate()?;
        if self.orders.is_empty()
            || self
                .orders
                .iter()
                .any(|&n| !(2..=16).contains(&n) || n % 2 != 0)
            || self.orders.windows(2).any(|w| w[0] >= w[1])
            || self.minimum_samples < 8 * self.orders.last().copied().unwrap_or(0) + 4
            || self.checkpoint_every_samples < 100
            || !(1.0..=2.0).contains(&self.checkpoint_growth)
            || self.fit.passivity_points < 4097
            || self.fit.passivity_tolerance > 1e-6
            || !(2..=16).contains(&self.consecutive_agreements)
            || !self.target_complex_error.is_finite()
            || !(1e-8..=0.1).contains(&self.target_complex_error)
            || !self.holdout_fraction.is_finite()
            || !(0.1..=0.5).contains(&self.holdout_fraction)
            || !self.minimum_incident_spectrum_fraction.is_finite()
            || !(1e-12..=0.1).contains(&self.minimum_incident_spectrum_fraction)
            || !(65..=4097).contains(&self.residual_frequency_points)
        {
            return Err(FitError(
                "Rational early-stop policy is outside its supported bounds.".into(),
            ));
        }
        Ok(())
    }
    /// Next checkpoint in native steps. The record's extra zero is excluded.
    pub fn next_checkpoint(&self, previous_steps: usize, dt: f64) -> usize {
        if previous_steps == 0 {
            let periods = (10.0 / (dt * self.fit.band_hz[0])).ceil() as usize;
            self.minimum_samples
                .saturating_sub(1)
                .max(self.pulse_end_samples.saturating_mul(2))
                .max(periods)
        } else {
            previous_steps
                .saturating_add(self.checkpoint_every_samples)
                .max((self.checkpoint_growth * previous_steps as f64).ceil() as usize)
        }
    }
}

#[derive(Clone, Debug)]
pub struct FitCheckpoint {
    pub samples: usize,
    pub model: Option<RationalModel>,
    pub passivity: Option<PassivityReport>,
    pub successive_model_difference: Option<f64>,
    /// Finite-record spectral residual estimate on the declared frequency grid.
    pub training_residual_error: Option<f64>,
    /// Prediction error on data excluded from the prefix fit.
    pub holdout_residual_error: Option<f64>,
    pub estimated_complex_error: Option<f64>,
    pub consecutive_agreements: usize,
    pub stop: bool,
    pub refusal: Option<String>,
}

#[derive(Debug)]
pub struct EarlyStopMonitor {
    policy: EarlyStopPolicy,
    previous: Option<RationalModel>,
    last_samples: usize,
    agreed: usize,
    terminal: bool,
}
impl EarlyStopMonitor {
    pub fn new(policy: EarlyStopPolicy) -> FitResult<Self> {
        policy.validate()?;
        Ok(Self {
            policy,
            previous: None,
            last_samples: 0,
            agreed: 0,
            terminal: false,
        })
    }
    pub fn policy(&self) -> &EarlyStopPolicy {
        &self.policy
    }
    /// Evaluate only at a checkpoint; failed identification records a refusal
    /// and continues the transient. A stop requires two or more independent
    /// successive windows, held-out prediction, excitation and passivity.
    pub fn checkpoint(&mut self, record: &PortTimeRecord) -> FitResult<Option<FitCheckpoint>> {
        if self.terminal {
            return Err(FitError(
                "A completed rational stop monitor cannot consume more samples.".into(),
            ));
        }
        let n = record.len();
        if n < self.last_samples {
            return Err(FitError(
                "Rational stop monitor cannot rewind its port record.".into(),
            ));
        }
        if n.saturating_sub(1)
            < self
                .policy
                .next_checkpoint(self.last_samples.saturating_sub(1), record.dt_s)
        {
            return Ok(None);
        }
        self.last_samples = n;
        let mut report = FitCheckpoint {
            samples: n,
            model: None,
            passivity: None,
            successive_model_difference: None,
            training_residual_error: None,
            holdout_residual_error: None,
            estimated_complex_error: None,
            consecutive_agreements: 0,
            stop: false,
            refusal: None,
        };
        match self.evaluate(record, &mut report) {
            Ok(()) => {}
            Err(error) => {
                self.agreed = 0;
                self.previous = None;
                report.refusal = Some(error.to_string());
            }
        }
        report.consecutive_agreements = self.agreed;
        self.terminal = report.stop;
        Ok(Some(report))
    }
    fn evaluate(&mut self, record: &PortTimeRecord, report: &mut FitCheckpoint) -> FitResult<()> {
        if record.dt_s * self.policy.fit.band_hz[0] * ((record.len() - 1) as f64) < 10.0 {
            return Err(FitError(
                "Rational stopping requires at least ten periods at the lower band edge.".into(),
            ));
        }
        let mut admitted = Vec::new();
        let mut refusal = FitError("No rational order was admitted.".into());
        for &order in &self.policy.orders {
            let mut options = self.policy.fit.clone();
            options.order = order;
            match self.evaluate_order(record, &options) {
                Ok(candidate) => admitted.push(candidate),
                Err(error) => refusal = error,
            }
        }
        let best = admitted
            .iter()
            .map(|(_, _, e_train, e_hold)| e_train + e_hold)
            .fold(f64::INFINITY, f64::min);
        let (current, passivity, training_error, holdout_error) = admitted
            .into_iter()
            .find(|(_, _, e_train, e_hold)| e_train + e_hold <= 1.25 * best)
            .ok_or(refusal)?;
        report.passivity = Some(passivity);
        report.model = Some(current.clone());
        report.training_residual_error = Some(training_error);
        report.holdout_residual_error = Some(holdout_error);
        let difference = if let Some(previous) = &self.previous {
            let mut difference = 0f64;
            let [lo, hi] = self.policy.fit.band_hz;
            for i in 0..8193 {
                let f = if i == 8192 {
                    hi
                } else {
                    lo + (hi - lo) * i as f64 / 8192.0
                };
                difference = difference.max((previous.evaluate(f)? - current.evaluate(f)?).norm());
            }
            for f in previous
                .resonances()?
                .into_iter()
                .chain(current.resonances()?)
                .map(|r| r.frequency_hz)
                .filter(|f| (lo..=hi).contains(f))
            {
                difference = difference.max((previous.evaluate(f)? - current.evaluate(f)?).norm());
            }
            Some(difference)
        } else {
            None
        };
        report.successive_model_difference = difference;
        report.estimated_complex_error = difference.map(|d| d + training_error + holdout_error);
        let passes = report
            .estimated_complex_error
            .is_some_and(|e| e <= self.policy.target_complex_error);
        self.agreed = if passes { self.agreed + 1 } else { 0 };
        self.previous = Some(current);
        report.stop = self.agreed >= self.policy.consecutive_agreements;
        Ok(())
    }
    fn evaluate_order(
        &self,
        record: &PortTimeRecord,
        options: &FitOptions,
    ) -> FitResult<(RationalModel, PassivityReport, f64, f64)> {
        let train = ((record.len() as f64) * (1.0 - self.policy.holdout_fraction)).floor() as usize;
        let prefix = fit_time_series(
            record.dt_s,
            &record.incident[..train],
            &record.reflected[..train],
            options,
        )?;
        let current = fit_time_series(record.dt_s, &record.incident, &record.reflected, options)?;
        let passivity = current.passivity_report(
            self.policy.fit.passivity_points,
            self.policy.fit.passivity_tolerance,
        )?;
        if !passivity.sampled_passive {
            return Err(FitError(
                "Rational stopping refused a model that fails band passivity.".into(),
            ));
        }
        let prefix_prediction = prefix.predict_record(record.dt_s, &record.incident)?;
        let prediction = current.predict_record(record.dt_s, &record.incident)?;
        let mut frequencies: Vec<f64> = (0..self.policy.residual_frequency_points)
            .map(|i| {
                self.policy.fit.band_hz[0]
                    + (self.policy.fit.band_hz[1] - self.policy.fit.band_hz[0]) * i as f64
                        / (self.policy.residual_frequency_points - 1) as f64
            })
            .collect();
        for resonance in current.resonances()? {
            if resonance.frequency_hz >= self.policy.fit.band_hz[0]
                && resonance.frequency_hz <= self.policy.fit.band_hz[1]
            {
                frequencies.push(resonance.frequency_hz);
            }
        }
        let input_spectrum: Vec<C64> = frequencies
            .iter()
            .map(|&f| dft(&record.incident, record.dt_s, f, 0))
            .collect();
        let peak = input_spectrum.iter().fold(0f64, |m, z| m.max(z.norm()));
        if peak == 0.0
            || input_spectrum
                .iter()
                .any(|z| z.norm() < peak * self.policy.minimum_incident_spectrum_fraction)
        {
            return Err(FitError(
                "Incident port spectrum does not excite the full requested fitting band.".into(),
            ));
        }
        let residual: Vec<f64> = prediction
            .iter()
            .zip(&record.reflected)
            .map(|(p, y)| p - y)
            .collect();
        let holdout: Vec<f64> = prefix_prediction[train..]
            .iter()
            .zip(&record.reflected[train..])
            .map(|(p, y)| p - y)
            .collect();
        let mut training_error = 0f64;
        let mut holdout_error = 0f64;
        for (&f, input) in frequencies.iter().zip(&input_spectrum) {
            training_error =
                training_error.max(dft(&residual, record.dt_s, f, 0).norm() / input.norm());
            holdout_error =
                holdout_error.max(dft(&holdout, record.dt_s, f, train).norm() / input.norm());
        }
        Ok((current, passivity, training_error, holdout_error))
    }
}

/// Compensated oscillator recurrence avoids one trigonometric call per sample.
/// The same rectangular quadrature is used for numerator and denominator.
pub(super) fn dft(signal: &[f64], dt: f64, frequency: f64, first_sample: usize) -> C64 {
    let angle = -std::f64::consts::TAU * frequency * dt;
    let step = C64::from_polar(1.0, angle);
    let mut phase = C64::from_polar(1.0, angle * first_sample as f64);
    let mut sum = C64::new(0.0, 0.0);
    let mut compensation = C64::new(0.0, 0.0);
    for (i, &value) in signal.iter().enumerate() {
        let term = phase * value - compensation;
        let next = sum + term;
        compensation = (next - sum) - term;
        sum = next;
        phase *= step;
        if i % 1024 == 1023 {
            phase = C64::from_polar(1.0, angle * (first_sample + i + 1) as f64);
        }
    }
    sum * dt
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn bounded_record_refuses_bad_chunks_without_mutation() {
        let mut record = PortTimeRecord::new(1e-11, 4).unwrap();
        assert!(record.push_waves(1, 0.0, 0.0).is_err());
        record.push_collocated_vi(0, 0.0, 0.0, 50.0).unwrap();
        assert!(
            record
                .append_waves(1, &[1.0, f64::NAN], &[0.0, 0.0])
                .is_err()
        );
        assert_eq!(record.len(), 1);
        record.push_collocated_vi(1, 2.0, 0.04, 50.0).unwrap();
        assert_eq!(record.reflected()[1], 0.0);
        assert_eq!(record.allocated_sample_bytes(), 64);
    }
    #[test]
    fn unexcited_record_never_stops() {
        let policy = EarlyStopPolicy {
            orders: vec![2],
            checkpoint_growth: 1.0,
            pulse_end_samples: 0,
            fit: FitOptions::for_band([0.8e9, 1.2e9], 2),
            minimum_samples: 100,
            checkpoint_every_samples: 100,
            consecutive_agreements: 2,
            target_complex_error: 0.01,
            holdout_fraction: 0.25,
            minimum_incident_spectrum_fraction: 1e-6,
            residual_frequency_points: 65,
        };
        let mut monitor = EarlyStopMonitor::new(policy).unwrap();
        let mut record = PortTimeRecord::new(1e-10, 1000).unwrap();
        record
            .append_waves(0, &vec![0.0; 500], &vec![0.0; 500])
            .unwrap();
        let checkpoint = monitor.checkpoint(&record).unwrap().unwrap();
        assert!(!checkpoint.stop);
        assert!(checkpoint.refusal.is_some());
        assert_eq!(checkpoint.consecutive_agreements, 0);
    }
    #[test]
    fn monitor_survives_order_refusal() {
        use super::super::rational::FitDiagnostics;
        let omega = std::f64::consts::TAU * 1e9;
        let p = C64::new(-omega / 6000.0, omega);
        let r = C64::new(-p.re * 0.35, 0.0);
        let dt = 2e-11;
        let truth = RationalModel {
            dt_s: Some(dt),
            band_hz: [0.8e9, 1.2e9],
            poles: vec![p, p.conj()],
            residues: vec![r, r.conj()],
            direct: 0.1,
            diagnostics: FitDiagnostics::default(),
        };
        let mut input: Vec<f64> = (0..5000)
            .map(|i| {
                let t = i as f64 * dt;
                let x = (t - 1e-9) / 0.25e-9;
                (-x * x).exp() * (omega * t).sin()
            })
            .collect();
        input[0] = 0.0;
        let output = truth.predict_record(dt, &input).unwrap();
        let mut unidentifiable = FitOptions::for_band(truth.band_hz, 6);
        unidentifiable.rank_tolerance = 1e-8;
        assert!(fit_time_series(dt, &input, &output, &unidentifiable).is_err());
        let mut fit = FitOptions::for_band(truth.band_hz, 2);
        fit.rank_tolerance = 1e-8;
        let policy = EarlyStopPolicy {
            orders: vec![2, 4, 6],
            checkpoint_growth: 1.0,
            pulse_end_samples: 0,
            fit,
            minimum_samples: 3000,
            checkpoint_every_samples: 1000,
            consecutive_agreements: 2,
            target_complex_error: 0.01,
            holdout_fraction: 0.25,
            minimum_incident_spectrum_fraction: 1e-6,
            residual_frequency_points: 65,
        };
        let mut monitor = EarlyStopMonitor::new(policy).unwrap();
        let mut record = PortTimeRecord::new(dt, 5000).unwrap();
        for end in [3000, 4000, 5000] {
            let start = record.len();
            record
                .append_waves(start, &input[start..end], &output[start..end])
                .unwrap();
            let checkpoint = monitor.checkpoint(&record).unwrap().unwrap();
            assert!(checkpoint.refusal.is_none(), "{:?}", checkpoint);
            assert_eq!(checkpoint.stop, end == 5000, "{:?}", checkpoint);
            if end == 5000 {
                assert!(checkpoint.estimated_complex_error.unwrap() < 1e-6);
                assert_eq!(checkpoint.model.unwrap().poles.len(), 2);
            }
        }
    }
}
