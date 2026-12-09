use super::polynomial::{FourierProjectionEvidence, Polynomial, from_actual_trajectory};
use super::*;
#[cfg(test)]
#[path = "retained_audit.rs"]
mod retained_audit;
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct TailRow {
    pub coordinate: usize,
    pub ac_inband_norm: f64,
    pub fixed_floor: f64,
    pub outband_norm: f64,
    pub outband_ratio: f64,
    pub edge_norm: f64,
    pub edge_ratio: f64,
    pub common_grid_change_norm: f64,
    pub common_grid_change_ratio: f64,
}
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct SignalAudit {
    pub quantity: String,
    pub rows: Vec<TailRow>,
}
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct PolynomialAudit {
    pub representation: String,
    pub samples: [usize; 2],
    pub workspace_bound_bytes: usize,
    pub observed_above_model_band_bins: usize,
    pub signals: Vec<SignalAudit>,
    pub hb_unrepresented_residual_max_ratio: Option<f64>,
    pub finite_representations_only: bool,
}
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ActualRowSpectrum {
    pub coordinate: usize,
    pub ac_inband_norms: [f64; 4],
    pub out_of_band_norms: Option<[f64; 4]>,
    pub nyquist_ambiguous_norms: [f64; 4],
}
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ActualGridObservation {
    pub endpoint_rows: Vec<ActualRowSpectrum>,
    pub stage_rows: Vec<ActualRowSpectrum>,
    pub band_qualification_uses_finest_only: bool,
    pub steps: usize,
    pub numerical_nyquist_hz: f64,
    pub physical_model_band_hz: f64,
    pub above_band_bins: usize,
    pub above_band_status: String,
    pub every_state_and_q_f_row_present: bool,
}
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct FiniteSpectralEvidence {
    pub schema: String,
    pub physical_model_band_hz: f64,
    pub actual_grids: Vec<ActualGridObservation>,
    pub finest_fourier_projection: FourierProjectionEvidence,
    pub audits: Vec<PolynomialAudit>,
    pub relative_tail_limit: f64,
    pub fixed_normalized_floor: f64,
    pub alias_edge_limit: f64,
    pub all_finite_checks_passed: bool,
    pub continuous_spectral_tail_proved: bool,
    pub total_physical_error_bound_established: bool,
}
struct Samples {
    x: Vec<Vec<Z>>,
    q: Vec<Vec<Z>>,
    f: Vec<Vec<Z>>,
    count: usize,
}
fn sampled(model: &impl DaeModel, p: &Polynomial, count: usize) -> Result<Samples> {
    let n = p.coefficients.len();
    let x = p.samples(count, 0., false)?;
    let mut q = vec![vec![Z::new(0., 0.); count]; n];
    let mut f = q.clone();
    let mut state = vec![0.; n];
    let mut qo = vec![0.; n];
    let mut fo = vec![0.; n];
    for j in 0..count {
        for row in 0..n {
            state[row] = x[row][j];
        }
        model.charge(&state, &mut qo)?;
        model.current(&state, &mut fo)?;
        crate::finite(&qo)?;
        crate::finite(&fo)?;
        for row in 0..n {
            q[row][j] = Z::new(qo[row], 0.);
            f[row][j] = Z::new(fo[row], 0.);
        }
    }
    let plan = rustfft::FftPlanner::<f64>::new().plan_fft_forward(count);
    let mut xf = x
        .into_iter()
        .map(|r| r.into_iter().map(|x| Z::new(x, 0.)).collect::<Vec<_>>())
        .collect::<Vec<_>>();
    for data in [&mut xf, &mut q, &mut f] {
        for row in data {
            plan.process(row);
            for c in row {
                *c /= count as f64;
            }
        }
    }
    Ok(Samples { x: xf, q, f, count })
}
fn harmonic(j: usize, n: usize) -> i64 {
    if j <= n / 2 {
        j as i64
    } else {
        j as i64 - n as i64
    }
}
fn coefficient(
    s: &Samples,
    quantity: usize,
    row: usize,
    k: i64,
    period: f64,
    state_scale: f64,
    equation_scale: f64,
) -> Z {
    let i = k.rem_euclid(s.count as i64) as usize;
    match quantity {
        0 => s.x[row][i] / state_scale,
        1 => s.f[row][i] / equation_scale,
        2 => s.q[row][i] / (period * equation_scale),
        _ => s.q[row][i] * Z::new(0., std::f64::consts::TAU * k as f64 / period) / equation_scale,
    }
}
pub fn audit_grid_size(binding: &PhysicalPeriodicBinding, band: f64) -> Result<(usize, usize)> {
    binding.validate()?;
    if !band.is_finite() || band <= 0. {
        return Err(Error::InvalidInput("finite model band required".into()));
    }
    let h = binding
        .harmonic_ids
        .iter()
        .map(|k| k.unsigned_abs() as usize)
        .max()
        .ok_or(Error::Dimension)?;
    let band_h = band * binding.period_s;
    if !band_h.is_finite() || band_h > usize::MAX as f64 - 1. {
        return Err(Error::Budget);
    }
    let need = 8usize
        .checked_mul(
            binding.grids[2]
                .max(
                    h.checked_mul(2)
                        .and_then(|x| x.checked_add(1))
                        .ok_or(Error::Budget)?,
                )
                .max(
                    (band_h.ceil() as usize)
                        .checked_add(1)
                        .ok_or(Error::Budget)?,
                ),
        )
        .ok_or(Error::Budget)?;
    let m = need.checked_next_power_of_two().ok_or(Error::Budget)?;
    let fine = m.checked_mul(2).ok_or(Error::Budget)?;
    let bytes = binding
        .dimension
        .checked_mul(fine)
        .and_then(|x| x.checked_mul(12))
        .and_then(|x| x.checked_mul(std::mem::size_of::<Z>()))
        .and_then(|x| x.checked_add(8 * 1024 * 1024))
        .ok_or(Error::Budget)?;
    if fine > binding.controls.maximum_audit_samples
        || fine > 65536
        || bytes > binding.controls.maximum_audit_workspace_bytes
        || bytes > 512 * 1024 * 1024
    {
        return Err(Error::AnalysisFailure {
            stage: "finite spectral audit budget cannot observe the declared band/tail".into(),
            receipt: serde_json::json!({"required_samples":fine,"required_workspace_bytes":bytes,"maximum_samples":binding.controls.maximum_audit_samples,"maximum_workspace_bytes":binding.controls.maximum_audit_workspace_bytes,"band_times_period":band_h}),
        });
    }
    if (fine / 2) as f64 / binding.period_s <= band {
        return Err(Error::Unsupported(
            "out-of-band spectrum remains UNOBSERVED".into(),
        ));
    }
    Ok((m, bytes))
}
fn audit_polynomial(
    model: &impl DaeModel,
    p: &Polynomial,
    binding: &PhysicalPeriodicBinding,
    band: f64,
    kind: &str,
    hb_residual: bool,
) -> Result<PolynomialAudit> {
    let (m, workspace) = audit_grid_size(binding, band)?;
    if p.maximum >= m / 2 {
        return Err(Error::Budget);
    }
    let a = sampled(model, p, m)?;
    let b = sampled(model, p, 2 * m)?;
    let mut signals = Vec::new();
    let mut observed = 0;
    for quantity in 0..4 {
        let mut rows = Vec::new();
        for row in 0..binding.dimension {
            let mut ac = 0f64;
            let mut tail = 0f64;
            let mut edge = 0f64;
            let mut change = 0f64;
            for j in 0..b.count {
                let k = harmonic(j, b.count);
                let f = k.unsigned_abs() as f64 / binding.period_s;
                let v = coefficient(
                    &b,
                    quantity,
                    row,
                    k,
                    binding.period_s,
                    binding.state_scales[row],
                    binding.equation_scales[row],
                );
                if f <= band && k != 0 {
                    ac = ac.hypot(v.norm())
                }
                if f > band {
                    tail = tail.hypot(v.norm());
                    if row == 0 && quantity == 0 {
                        observed += 1;
                    }
                }
                if k.unsigned_abs() as usize > 3 * b.count / 8 {
                    edge = edge.hypot(v.norm());
                }
                if (k.unsigned_abs() as usize) < m / 2 {
                    let av = coefficient(
                        &a,
                        quantity,
                        row,
                        k,
                        binding.period_s,
                        binding.state_scales[row],
                        binding.equation_scales[row],
                    );
                    change = change.hypot((v - av).norm());
                }
            }
            let denominator = ac.max(1e-3);
            let r = TailRow {
                coordinate: row,
                ac_inband_norm: ac,
                fixed_floor: 1e-3,
                outband_norm: tail,
                outband_ratio: tail / denominator,
                edge_norm: edge,
                edge_ratio: edge / denominator,
                common_grid_change_norm: change,
                common_grid_change_ratio: change / denominator,
            };
            if !r.outband_ratio.is_finite()
                || !r.edge_ratio.is_finite()
                || !r.common_grid_change_ratio.is_finite()
                || r.outband_ratio > 1e-6
                || r.edge_ratio > 1.25e-7
                || r.common_grid_change_ratio > 1.25e-7
            {
                return Err(Error::AnalysisFailure {
                    stage: "finite full-coordinate spectral tail/alias refusal".into(),
                    receipt: serde_json::json!({"representation":kind,"quantity":quantity,"row":r,"samples":[m,2*m],"dc_excluded_from_denominator":true}),
                });
            }
            rows.push(r);
        }
        signals.push(SignalAudit {
            quantity: [
                "state/stateScale",
                "F/equationScale",
                "Q/(T*equationScale)",
                "jomegaQ/equationScale",
            ][quantity]
                .into(),
            rows,
        });
    }
    let residual = if hb_residual {
        let retained = binding
            .harmonic_ids
            .iter()
            .copied()
            .collect::<std::collections::BTreeSet<_>>();
        let source = binding
            .source
            .iter()
            .map(|c| {
                (
                    (c.equation, binding.harmonic_ids[c.mode_index]),
                    Z::new(c.re, c.im) / binding.equation_scales[c.equation],
                )
            })
            .collect::<std::collections::BTreeMap<_, _>>();
        let mut worst = 0f64;
        let mut projected = 0f64;
        for row in 0..binding.dimension {
            let mut tail = 0f64;
            let mut ac = 0f64;
            for j in 0..b.count {
                let k = harmonic(j, b.count);
                let f = coefficient(
                    &b,
                    1,
                    row,
                    k,
                    binding.period_s,
                    binding.state_scales[row],
                    binding.equation_scales[row],
                );
                let q = coefficient(
                    &b,
                    3,
                    row,
                    k,
                    binding.period_s,
                    binding.state_scales[row],
                    binding.equation_scales[row],
                );
                let s = source.get(&(row, k)).copied().unwrap_or_default();
                if k != 0 && retained.contains(&k) {
                    ac = ac.hypot(f.norm()).hypot(q.norm()).hypot(s.norm());
                }
                if retained.contains(&k) {
                    projected = projected.hypot((f + q - s).norm());
                } else {
                    tail = tail.hypot((f + q - s).norm());
                }
            }
            let ratio = tail / ac.max(1e-3);
            if !ratio.is_finite() || ratio > 1e-6 {
                return Err(Error::AnalysisFailure {
                    stage: "unrepresented HB DAE residual tail".into(),
                    receipt: serde_json::json!({"row":row,"ratio":ratio}),
                });
            }
            worst = worst.max(ratio);
        }
        if !projected.is_finite() || projected > 1e-11 {
            return Err(Error::AnalysisFailure {
                stage: "independent dense HB true residual refusal".into(),
                receipt: serde_json::json!({"residual_norm":projected,"tolerance":1e-11}),
            });
        }
        Some(worst)
    } else {
        None
    };
    Ok(PolynomialAudit {
        representation: kind.into(),
        samples: [m, 2 * m],
        workspace_bound_bytes: workspace,
        observed_above_model_band_bins: observed,
        signals,
        hb_unrepresented_residual_max_ratio: residual,
        finite_representations_only: true,
    })
}
fn actual_rows(
    model: &impl DaeModel,
    values: &[Vec<f64>],
    binding: &PhysicalPeriodicBinding,
    band: f64,
    observed: bool,
    finest: bool,
) -> Result<Vec<ActualRowSpectrum>> {
    let n = values.len();
    let dim = binding.dimension;
    let mut q = vec![vec![0.; dim]; n];
    let mut f = q.clone();
    for j in 0..n {
        model.charge(&values[j], &mut q[j])?;
        model.current(&values[j], &mut f[j])?;
        crate::finite(&q[j])?;
        crate::finite(&f[j])?;
    }
    let s = Samples {
        x: super::polynomial::transform(values, n)?,
        q: super::polynomial::transform(&q, n)?,
        f: super::polynomial::transform(&f, n)?,
        count: n,
    };
    let mut rows = Vec::new();
    for row in 0..dim {
        let mut ac = [0f64; 4];
        let mut tail = [0f64; 4];
        let mut nyquist = [0f64; 4];
        for quantity in 0..4 {
            for j in 0..n {
                let k = harmonic(j, n);
                let v = coefficient(
                    &s,
                    quantity,
                    row,
                    k,
                    binding.period_s,
                    binding.state_scales[row],
                    binding.equation_scales[row],
                );
                let freq = k.unsigned_abs() as f64 / binding.period_s;
                if k != 0 && freq <= band {
                    ac[quantity] = ac[quantity].hypot(v.norm());
                }
                if freq > band {
                    tail[quantity] = tail[quantity].hypot(v.norm());
                }
                if j == n / 2 {
                    nyquist[quantity] = v.norm();
                }
            }
            if finest && observed && tail[quantity] > 1e-6 * ac[quantity].max(1e-3) {
                return Err(Error::AnalysisFailure {
                    stage: "actual finest-grid out-of-band observed spectrum refusal".into(),
                    receipt: serde_json::json!({"row":row,"quantity":quantity,"tail":tail[quantity],"ac_reference":ac[quantity],"dc_excluded":true}),
                });
            }
        }
        rows.push(ActualRowSpectrum {
            coordinate: row,
            ac_inband_norms: ac,
            out_of_band_norms: observed.then_some(tail),
            nyquist_ambiguous_norms: nyquist,
        });
    }
    Ok(rows)
}
#[derive(Clone, Debug, Serialize)]
pub(crate) struct VerifiedOrbitWitness {
    #[serde(skip)]
    saved: crate::periodic::Trajectory,
    #[serde(skip)]
    options: serde_json::Value,
    #[serde(skip)]
    source_samples: Vec<Vec<f64>>,
    #[serde(skip)]
    stage_source_samples: Vec<Vec<f64>>,
    #[serde(skip)]
    state_scales: Vec<f64>,
    #[serde(skip)]
    period_s: f64,
    #[serde(skip)]
    autonomous: bool,
    pub evidence: FiniteSpectralEvidence,
}
fn contract_band(binding: &PhysicalPeriodicBinding) -> Result<f64> {
    let band = binding
        .expected_model_contracts
        .iter()
        .map(|c| c.maximum_admitted_frequency_hz)
        .fold(f64::INFINITY, f64::min);
    if !band.is_finite() || band <= 0. {
        return Err(Error::Unsupported(
            "missing finite declared physical model band".into(),
        ));
    }
    Ok(band)
}
pub fn verify_orbits(
    model: &impl DaeModel,
    orbits: &mut [crate::periodic::PeriodicOrbit],
    lattice: &hb::Lattice,
    spectrum: &hb::Spectrum,
    options: &crate::periodic::TimeOptions,
) -> Result<FiniteSpectralEvidence> {
    if orbits.len() != 3 {
        return Err(Error::Dimension);
    }
    let binding = orbits[2]
        .trajectory
        .periodic_reference
        .as_ref()
        .and_then(|a| a.context.physical_spectral.as_deref())
        .ok_or_else(|| {
            Error::Unsupported(
                "bound finite reference required before spectral verification".into(),
            )
        })?
        .clone();
    binding.validate_options(options)?;
    if *lattice != binding.lattice {
        return Err(Error::InvalidInput(
            "HB spectrum does not match actual bound physical lattice".into(),
        ));
    }
    let band = contract_band(&binding)?;
    audit_grid_size(&binding, band)?;
    // Check the complete three-grid binding and current model before any audit
    // q/f call, including contracts changed since the trajectories were solved.
    for (index, orbit) in orbits.iter().enumerate() {
        let t = &orbit.trajectory;
        let saved = t.periodic_reference.as_ref().ok_or(Error::Dimension)?;
        if saved.context.physical_spectral.as_deref() != Some(&binding)
            || saved.context.steps != binding.grids[index]
            || t.states.len() != binding.grids[index] + 1
            || t.stage_states.len() != binding.grids[index]
        {
            return Err(Error::InvalidInput(
                "stale/missing actual three-grid spectral source binding".into(),
            ));
        }
        crate::periodic_reference::admit_trajectory(
            model,
            t,
            options,
            crate::PeriodicPurpose::Variational,
        )?;
        if orbit.period_s != binding.period_s
            || orbit.autonomous
            || orbit.source_samples.len() != t.states.len()
            || orbit.stage_source_samples.len() != t.stage_states.len()
        {
            return Err(Error::InvalidInput(
                "actual finite orbit/source shape binding".into(),
            ));
        }
        let mut expected = vec![0.; binding.dimension];
        for (index, stored) in orbit.source_samples.iter().enumerate() {
            binding.value(t.start_time_s + index as f64 * t.step_s, &mut expected)?;
            if stored != &expected {
                return Err(Error::InvalidInput(
                    "saved endpoint forcing differs from the bound physical Fourier source".into(),
                ));
            }
        }
        let gamma = 2. - 2f64.sqrt();
        for (index, stored) in orbit.stage_source_samples.iter().enumerate() {
            binding.value(
                t.start_time_s + (index as f64 + gamma) * t.step_s,
                &mut expected,
            )?;
            if stored != &expected {
                return Err(Error::InvalidInput(
                    "saved stage forcing differs from the bound physical Fourier source".into(),
                ));
            }
        }
    }
    let mut grids = Vec::new();
    for (index, orbit) in orbits.iter().enumerate() {
        let t = &orbit.trajectory;
        let saved = t.periodic_reference.as_ref().ok_or(Error::Dimension)?;
        if saved.context.physical_spectral.as_deref() != Some(&binding)
            || saved.context.steps != binding.grids[index]
            || t.states.len() != binding.grids[index] + 1
            || t.stage_states.len() != binding.grids[index]
        {
            return Err(Error::InvalidInput(
                "stale/missing actual three-grid spectral source binding".into(),
            ));
        }
        let n = binding.grids[index];
        let above = (0..n)
            .filter(|j| harmonic(*j, n).unsigned_abs() as f64 / binding.period_s > band)
            .count();
        let endpoint_rows =
            actual_rows(model, &t.states[..n], &binding, band, above > 0, index == 2)?;
        let stage_rows = actual_rows(
            model,
            &t.stage_states,
            &binding,
            band,
            above > 0,
            index == 2,
        )?;
        grids.push(ActualGridObservation{endpoint_rows,stage_rows,band_qualification_uses_finest_only:index==2,steps:n,numerical_nyquist_hz:(n/2) as f64/binding.period_s,physical_model_band_hz:band,above_band_bins:above,above_band_status:if above==0{"UNOBSERVED".into()}else{"OBSERVED finite actual endpoint/stage DFT bins; dense polynomial audits independently required".into()},every_state_and_q_f_row_present:true});
    }
    let hb = Polynomial::from_hb(lattice, spectrum, binding.period_s)?;
    let (endpoint, stage, projection) =
        from_actual_trajectory(&orbits[2].trajectory, &binding.state_scales)?;
    let audits = vec![
        audit_polynomial(
            model,
            &hb,
            &binding,
            band,
            "actual retained HB polynomial",
            true,
        )?,
        audit_polynomial(
            model,
            &endpoint,
            &binding,
            band,
            "actual finest endpoint Fourier representation",
            false,
        )?,
        audit_polynomial(
            model,
            &stage,
            &binding,
            band,
            "actual finest gamma-shifted stage Fourier representation",
            false,
        )?,
    ];
    let evidence = FiniteSpectralEvidence {
        schema: "metaclaw.finite-physical-periodic-spectral-evidence/1".into(),
        physical_model_band_hz: band,
        actual_grids: grids,
        finest_fourier_projection: projection,
        audits,
        relative_tail_limit: 1e-6,
        fixed_normalized_floor: 1e-3,
        alias_edge_limit: 1.25e-7,
        all_finite_checks_passed: true,
        continuous_spectral_tail_proved: false,
        total_physical_error_bound_established: false,
    };
    for orbit in orbits {
        orbit.spectral_verification = Some(Box::new(VerifiedOrbitWitness {
            saved: orbit.trajectory.clone(),
            options: serde_json::to_value(options).map_err(|_| Error::NonFinite)?,
            source_samples: orbit.source_samples.clone(),
            stage_source_samples: orbit.stage_source_samples.clone(),
            state_scales: orbit.state_scales.clone(),
            period_s: orbit.period_s,
            autonomous: orbit.autonomous,
            evidence: evidence.clone(),
        }));
    }
    Ok(evidence)
}
pub(crate) fn require_verified(
    model: &impl DaeModel,
    orbit: &crate::periodic::PeriodicOrbit,
    options: &crate::periodic::TimeOptions,
) -> Result<()> {
    let Some(saved) = &orbit.trajectory.periodic_reference else {
        return Ok(());
    };
    if saved.context.physical_spectral.is_none() {
        return Ok(());
    }
    let witness = orbit.spectral_verification.as_ref().ok_or_else(|| {
        Error::Unsupported(
            "finite spectral Floquet reference requires complete fresh fullstate/q/f tail evidence"
                .into(),
        )
    })?;
    let a = &orbit.trajectory;
    let b = &witness.saved;
    if a.states != b.states
        || a.stage_states != b.stage_states
        || a.method != b.method
        || a.start_time_s != b.start_time_s
        || a.step_s != b.step_s
        || a.periodic_reference != b.periodic_reference
        || orbit.source_samples != witness.source_samples
        || orbit.stage_source_samples != witness.stage_source_samples
        || orbit.state_scales != witness.state_scales
        || orbit.period_s != witness.period_s
        || orbit.autonomous != witness.autonomous
        || serde_json::to_value(options).map_err(|_| Error::NonFinite)? != witness.options
    {
        return Err(Error::InvalidInput(
            "stale verified spectral trajectory/options".into(),
        ));
    }
    crate::periodic_reference::admit_trajectory(model, a, options, crate::PeriodicPurpose::Floquet)
}
#[cfg(test)]
mod tests {
    use super::*;
    struct PolynomialDevice {
        kind: usize,
        dc: f64,
    }
    fn t9(x: f64) -> f64 {
        let (mut a, mut b) = (1., x);
        for _ in 2..=9 {
            (a, b) = (b, 2. * x * b - a);
        }
        b
    }
    impl DaeModel for PolynomialDevice {
        fn dimension(&self) -> usize {
            1
        }
        fn current(&self, x: &[f64], f: &mut [f64]) -> Result<()> {
            f[0] = x[0]
                + if self.kind == 1 {
                    1e-3 * t9(x[0] - self.dc)
                } else {
                    0.
                };
            Ok(())
        }
        fn charge(&self, x: &[f64], q: &mut [f64]) -> Result<()> {
            q[0] = 0.2 * x[0]
                + if self.kind == 2 {
                    1e-7 * t9(x[0] - self.dc)
                } else {
                    0.
                };
            Ok(())
        }
    }
    fn binding() -> PhysicalPeriodicBinding {
        let l = hb::Lattice::new_accelerated(vec![1.], vec![3], 2, &binding_limits()).unwrap();
        let f = l.frequencies_accelerated(&binding_limits()).unwrap();
        PhysicalPeriodicBinding {
            schema: "metaclaw.finite-physical-periodic-reference/1".into(),
            period_s: 1.,
            grids: [64, 128, 256],
            dimension: 1,
            state_scales: vec![1.],
            equation_scales: vec![1.],
            lattice: l,
            harmonic_ids: f.iter().map(|v| *v as i64).collect(),
            physical_frequencies_hz: f,
            source: vec![],
            controls: FiniteSpectralControls {
                reported_modes: vec![vec![1]],
                maximum_audit_samples: 65536,
                maximum_audit_workspace_bytes: 512 * 1024 * 1024,
            },
            expected_model_contracts: vec![],
        }
    }
    fn polynomial(dc: f64) -> Polynomial {
        Polynomial {
            coefficients: vec![vec![Z::new(0.5, 0.), Z::new(dc, 0.), Z::new(0.5, 0.)]],
            period: 1.,
            maximum: 1,
        }
    }
    #[test]
    fn dc_cannot_mask_f_or_derivative_weighted_q_tail() {
        for dc in [0., 1000.] {
            for kind in [1, 2] {
                let err = audit_polynomial(
                    &PolynomialDevice { kind, dc },
                    &polynomial(dc),
                    &binding(),
                    8.,
                    "manufactured nonlinear charge/current",
                    false,
                )
                .unwrap_err();
                let Error::AnalysisFailure { stage, receipt } = err else {
                    panic!("wrong refusal {err:?}")
                };
                assert_eq!(stage, "finite full-coordinate spectral tail/alias refusal");
                assert_eq!(
                    receipt["quantity"],
                    if kind == 1 { 1 } else { 3 },
                    "Q alone passes while jomegaQ must refuse"
                );
                assert!(receipt["row"]["outband_ratio"].as_f64().unwrap() > 1e-6);
            }
        }
    }
    #[test]
    fn no_observed_bins_remains_unobserved_instead_of_zero() {
        let b = binding();
        let states = (0..64)
            .map(|j| vec![(std::f64::consts::TAU * j as f64 / 64.).cos()])
            .collect::<Vec<_>>();
        let r = actual_rows(
            &PolynomialDevice { kind: 0, dc: 0. },
            &states,
            &b,
            1000.,
            false,
            true,
        )
        .unwrap();
        assert!(r[0].out_of_band_norms.is_none());
        assert!(r[0].ac_inband_norms[0] > 0.7);
    }
    #[test]
    fn high_state_tail_is_checked_even_when_equations_are_zero() {
        let mut p = polynomial(1000.);
        p.maximum = 9;
        p.coefficients = vec![vec![Z::new(0., 0.); 19]];
        p.coefficients[0][9] = Z::new(1000., 0.);
        p.coefficients[0][0] = Z::new(0.001, 0.);
        p.coefficients[0][18] = Z::new(0.001, 0.);
        let err = audit_polynomial(
            &PolynomialDevice { kind: 0, dc: 1000. },
            &p,
            &binding(),
            8.,
            "manufactured high state",
            false,
        )
        .unwrap_err();
        let Error::AnalysisFailure { receipt, .. } = err else {
            panic!()
        };
        assert_eq!(receipt["quantity"], 0);
    }
}
