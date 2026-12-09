//! Full-state periodic phase projection, including index-1 algebraic states.
//! The discrete adjoint uses implicit-step force matrices, not inverse C(x).
use super::noise_model::{self, NoiseModel};
use super::*;

#[derive(Clone, Debug)]
pub struct OscillatorNoiseResult {
    pub offset_frequencies_hz: Vec<f64>,
    /// TWO-SIDED small phase PSD in rad^2/Hz. Small-phase single-sideband L(f)
    /// has this same numerical value; no factor-of-two conversion is hidden.
    pub phase_two_sided_psd: Vec<f64>,
    pub ssb_dbc_per_hz: Vec<Option<f64>>,
    pub retained_input_orders: Vec<i32>,
    pub maximum_adjoint_normalization_error: f64,
    pub statistics: PeriodicLinearStatistics,
    pub omitted_sideband_error_bounded: bool,
}

/// Near-carrier phase noise of a stable autonomous full-state DAE orbit.
/// Correlated, colored and cyclostationary primitives are supplied explicitly
/// by NoiseModel. The complete periodic variational response is projected onto
/// the adjoint phase coordinate. Amplitude-noise/jitter/large-angle diffusion
/// and omitted frequency bands are not silently classified as phase noise.
pub fn autonomous_phase_noise(
    model: &impl DaeModel,
    orbit: &PeriodicOrbit,
    noise: &impl NoiseModel,
    offsets_hz: &[f64],
    input_orders: &[i32],
    options: &TimeOptions,
) -> Result<OscillatorNoiseResult> {
    crate::periodic_spectral::refuse_uncovered_sidebands(orbit)?;
    if !orbit.autonomous {
        return Err(Error::InvalidInput(
            "autonomous phase noise requires autonomous orbit".into(),
        ));
    }
    let identities = noise_model::names(noise, options.maximum_noise_channels)?;
    let channels = identities.len();
    if offsets_hz.is_empty()
        || offsets_hz.len() > 256
        || input_orders.is_empty()
        || input_orders.len() > 129
        || input_orders
            .iter()
            .enumerate()
            .any(|(i, k)| input_orders[..i].contains(k))
        || input_orders
            .len()
            .checked_mul(channels)
            .and_then(|n| n.checked_mul(offsets_hz.len()))
            .ok_or(Error::Budget)?
            > 4096
        || offsets_hz
            .iter()
            .any(|f| !f.is_finite() || *f <= 0. || *f >= 0.1 / orbit.period_s)
    {
        return Err(Error::InvalidInput(
            "phase-noise offsets/input-band budget".into(),
        ));
    }
    let n = model.dimension();
    let count = orbit.trajectory.states.len() - 1;
    let h = orbit.trajectory.step_s;
    noise_model::admit_workspace(n, orbit, channels, n, options)?;
    let mut prepared = PreparedPeriodicLinearization::new(model, orbit, options)?;
    let schur = Schur::try_new(prepared.monodromy().clone(), f64::EPSILON, 100_000).ok_or(
        Error::NonConverged {
            stage: "phase-noise Floquet Schur".into(),
            residual: f64::MAX,
        },
    )?;
    let eigenvalues = schur.complex_eigenvalues();
    let neutral = eigenvalues
        .iter()
        .filter(|z| (**z - Complex64::new(1., 0.)).norm() < 1e-4)
        .count();
    if neutral != 1
        || eigenvalues
            .iter()
            .any(|z| (*z - Complex64::new(1., 0.)).norm() >= 1e-4 && z.norm() >= 1. - 1e-4)
    {
        return Err(Error::Unsupported(
            "phase noise requires one neutral and stable transverse Floquet modes".into(),
        ));
    }
    let null = prepared.monodromy().transpose() - DMatrix::identity(n, n);
    let svd = null.svd(false, true);
    let vt = svd.v_t.ok_or(Error::Singular)?;
    let mut terminal = DVector::from_iterator(n, vt.row(n - 1).iter().copied());
    let states = &orbit.trajectory.states;
    let velocity = |i: usize| {
        let index = i % count;
        let previous = (index + count - 1) % count;
        let next = (index + 1) % count;
        DVector::from_iterator(
            n,
            (0..n).map(|j| (states[next][j] - states[previous][j]) / (2. * h)),
        )
    };
    let omega = TAU / orbit.period_s;
    let tangent = velocity(0);
    let normalization = terminal.dot(&tangent);
    if !normalization.is_finite() || normalization.abs() < 1e-10 * terminal.norm() * tangent.norm()
    {
        return Err(Error::Singular);
    }
    terminal *= omega / normalization;
    let mut adjoints = vec![DVector::zeros(n); count + 1];
    adjoints[count] = terminal;
    for i in (0..count).rev() {
        adjoints[i] = prepared.steps()[i].transition.transpose() * &adjoints[i + 1];
    }
    let error = (0..=count)
        .map(|i| (adjoints[i].dot(&velocity(i)) / omega - 1.).abs())
        .fold(0_f64, f64::max);
    if !error.is_finite() {
        return Err(Error::NonFinite);
    }
    if error > 0.005 {
        return Err(Error::NonConverged {
            stage: "full-state discrete phase-adjoint normalization; refine grid".into(),
            residual: error,
        });
    }
    let mut spectra = Vec::with_capacity(offsets_hz.len());
    for &offset in offsets_hz {
        let mut density = 0.;
        for &input in input_orders {
            let frequency = offset + input as f64 / orbit.period_s;
            model.admit_frequencies(&[frequency, offset])?;
            let psd = noise_model::spectrum(noise, frequency, channels)?;
            let profiles = states
                .iter()
                .enumerate()
                .map(|(i, x)| noise_model::coupling(noise, i as f64 * h, x, frequency, channels))
                .collect::<Result<Vec<_>>>()?;
            let mut transfer = DVector::<Complex64>::zeros(channels);
            let stage_profiles = orbit
                .trajectory
                .stage_states
                .iter()
                .enumerate()
                .map(|(i, x)| {
                    noise_model::coupling(
                        noise,
                        (i as f64 + super::trbdf2::GAMMA) * h,
                        x,
                        frequency,
                        channels,
                    )
                })
                .collect::<Result<Vec<_>>>()?;
            for channel in 0..channels {
                let profile = profiles
                    .iter()
                    .map(|b| b.column(channel).iter().copied().collect())
                    .collect::<Vec<Vec<_>>>();
                let output_order = input.checked_neg().ok_or(Error::Budget)?;
                let stage_profile = stage_profiles
                    .iter()
                    .map(|b| b.column(channel).iter().copied().collect())
                    .collect::<Vec<Vec<_>>>();
                let response = prepared.modulated_response_staged(
                    &profile,
                    &stage_profile,
                    frequency,
                    &[output_order],
                )?;
                let mut gain = Complex64::default();
                for (i, x) in response.linearized_states.iter().enumerate() {
                    let phase = x
                        .iter()
                        .zip(adjoints[i].iter())
                        .map(|(x, z)| x * z)
                        .sum::<Complex64>();
                    let weight = if i == 0 || i == count { 0.5 } else { 1. };
                    gain += phase
                        * Complex64::from_polar(
                            weight / count as f64,
                            -TAU * offset * i as f64 * h,
                        );
                }
                transfer[channel] = gain;
            }
            let value = (transfer.transpose() * &psd * transfer.conjugate())[(0, 0)];
            let scale = (transfer.norm_squared() * psd.norm()).max(f64::MIN_POSITIVE);
            if !value.re.is_finite() || !value.im.is_finite() {
                return Err(Error::NonFinite);
            }
            if value.re < -1e-12 * scale || value.im.abs() > 1e-10 * scale {
                return Err(Error::InvalidInput(
                    "nonpositive/nonreal projected phase PSD".into(),
                ));
            }
            density += value.re.max(0.);
        }
        if !density.is_finite() {
            return Err(Error::NonFinite);
        }
        spectra.push(density);
    }
    let dbc = spectra
        .iter()
        .map(|v| {
            if *v == 0. {
                None
            } else {
                Some(10. * v.log10())
            }
        })
        .collect();
    Ok(OscillatorNoiseResult {
        offset_frequencies_hz: offsets_hz.to_vec(),
        phase_two_sided_psd: spectra,
        ssb_dbc_per_hz: dbc,
        retained_input_orders: input_orders.to_vec(),
        maximum_adjoint_normalization_error: error,
        statistics: prepared.statistics().clone(),
        omitted_sideband_error_bounded: false,
    })
}
