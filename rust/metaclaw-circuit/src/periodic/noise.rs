//! Finite-sideband noise folding and restricted autonomous phase diffusion.
use super::linear::linear_steps;
use super::shooting::validate_orbit;
use super::*;

#[derive(Clone, Debug)]
pub struct NoiseSource {
    pub direction: Vec<f64>,
    /// Independent stationary source two-sided PSD in (equation-unit)^2/Hz,
    /// one value per explicitly retained input sideband. Correlated sources
    /// must first be factored into independent directions by the caller.
    pub two_sided_psd: Vec<f64>,
}
#[derive(Clone, Debug)]
pub struct PeriodicNoise {
    /// Full-state cross spectral density at the selected output sideband.
    pub covariance: Vec<Vec<Complex64>>,
    pub output_frequency_hz: f64,
    pub retained_input_orders: Vec<i32>,
    /// A finite sum is not proof that omitted noise sidebands are negligible.
    pub omitted_sideband_error_bounded: bool,
}
/// Finite-sideband stationary-noise folding through periodic linearization.
/// Does not invent compact-device noise or admit an autonomous neutral pole.
pub fn periodic_noise(
    model: &impl DaeModel,
    orbit: &PeriodicOrbit,
    offset_hz: f64,
    input_orders: &[i32],
    output_order: i32,
    sources: &[NoiseSource],
    options: &TimeOptions,
) -> Result<PeriodicNoise> {
    crate::periodic_spectral::refuse_uncovered_sidebands(orbit)?;
    let n = model.dimension();
    validate_orbit(model, orbit, options)?;
    if !offset_hz.is_finite() || !(offset_hz + output_order as f64 / orbit.period_s).is_finite() {
        return Err(Error::NonFinite);
    }
    if sources.is_empty()
        || sources.len() > 64
        || input_orders.is_empty()
        || input_orders.len() > 129
        || sources
            .len()
            .checked_mul(input_orders.len())
            .ok_or(Error::Budget)?
            > 512
        || input_orders
            .iter()
            .enumerate()
            .any(|(i, k)| input_orders[..i].contains(k))
    {
        return Err(Error::Budget);
    }
    let h = orbit.trajectory.step_s;
    if offset_hz.abs() * h >= 0.5
        || (offset_hz + output_order as f64 / orbit.period_s).abs() * h >= 0.5
        || input_orders
            .iter()
            .any(|k| (offset_hz + *k as f64 / orbit.period_s).abs() * h >= 0.5)
    {
        return Err(Error::InvalidInput(
            "noise sidebands exceed time-grid Nyquist".into(),
        ));
    }
    let mut covariance = vec![vec![Complex64::default(); n]; n];
    for source in sources {
        if source.direction.len() != n || source.two_sided_psd.len() != input_orders.len() {
            return Err(Error::Dimension);
        }
        finite(&source.direction)?;
        finite(&source.two_sided_psd)?;
        if source.two_sided_psd.iter().any(|s| *s < 0.) {
            return Err(Error::InvalidInput("negative source noise PSD".into()));
        }
        let drive: Vec<_> = source
            .direction
            .iter()
            .map(|&v| Complex64::new(v, 0.))
            .collect();
        for (&input, &psd) in input_orders.iter().zip(&source.two_sided_psd) {
            if psd == 0. {
                continue;
            }
            let relative = output_order.checked_sub(input).ok_or(Error::Budget)?;
            let response = periodic_small_signal(
                model,
                orbit,
                &drive,
                offset_hz + input as f64 / orbit.period_s,
                &[relative],
                options,
            )?;
            let transfer = &response.sideband_states[0];
            for i in 0..n {
                for j in 0..n {
                    covariance[i][j] += transfer[i] * transfer[j].conj() * psd;
                }
            }
        }
    }
    if covariance
        .iter()
        .flatten()
        .any(|z| !z.re.is_finite() || !z.im.is_finite())
    {
        return Err(Error::NonFinite);
    }
    Ok(PeriodicNoise {
        covariance,
        output_frequency_hz: offset_hz + output_order as f64 / orbit.period_s,
        retained_input_orders: input_orders.into(),
        omitted_sideband_error_bounded: false,
    })
}

#[derive(Clone, Debug)]
pub struct AdditiveWhiteNoise {
    /// Real additive equation-source direction, including its physical scale.
    pub direction: Vec<f64>,
    /// Two-sided stationary white PSD in source-unit squared per Hz.
    pub two_sided_psd: f64,
}

#[derive(Clone, Debug)]
pub struct PhaseDiffusion {
    /// White phase-rate two-sided PSD, radians squared per second.
    pub phase_rate_two_sided_psd: f64,
    pub maximum_adjoint_normalization_error: f64,
    pub offset_frequencies_hz: Vec<f64>,
    /// Small-phase SSB L(f) = S_phi,two-sided(f), linear units per Hz.
    pub ssb_linear_per_hz: Vec<f64>,
    /// None represents an exactly zero phase-noise PSD, not negative infinity.
    pub ssb_dbc_per_hz: Vec<Option<f64>>,
}

/// Near-carrier white-noise phase diffusion of a stable autonomous limit cycle.
/// This narrow method requires an invertible charge Jacobian, one neutral
/// Floquet mode, all other modes stable, and caller-supplied additive stationary
/// white current noise. It excludes flicker noise, compact-model noise
/// generation, amplitude-noise spectra and general far-offset phase noise.
pub fn autonomous_phase_diffusion(
    model: &impl DaeModel,
    orbit: &PeriodicOrbit,
    sources: &[AdditiveWhiteNoise],
    offsets_hz: &[f64],
    options: &TimeOptions,
) -> Result<PhaseDiffusion> {
    crate::periodic_spectral::refuse_uncovered_sidebands(orbit)?;
    if !orbit.autonomous {
        return Err(Error::InvalidInput(
            "phase diffusion requires autonomous orbit".into(),
        ));
    }
    if sources.is_empty()
        || sources.len() > 64
        || offsets_hz.is_empty()
        || offsets_hz.len() > 4096
        || offsets_hz
            .iter()
            .any(|f| !f.is_finite() || *f <= 0. || *f >= 0.1 / orbit.period_s)
    {
        return Err(Error::InvalidInput(
            "white phase diffusion source/near-carrier offsets".into(),
        ));
    }
    let n = model.dimension();
    for source in sources {
        if source.direction.len() != n {
            return Err(Error::Dimension);
        }
        finite(&source.direction)?;
        if !source.two_sided_psd.is_finite() || source.two_sided_psd < 0. {
            return Err(Error::InvalidInput("white noise PSD".into()));
        }
    }
    let stability = floquet(model, orbit, options)?;
    let neutral = stability
        .multipliers
        .iter()
        .filter(|z| (**z - Complex64::new(1., 0.)).norm() < 1e-4)
        .count();
    if neutral != 1
        || stability
            .multipliers
            .iter()
            .any(|z| (*z - Complex64::new(1., 0.)).norm() >= 1e-4 && z.norm() >= 1. - 1e-4)
    {
        return Err(Error::Unsupported(
            "phase diffusion requires exactly one neutral and stable transverse modes".into(),
        ));
    }
    let null = stability.monodromy.transpose() - DMatrix::identity(n, n);
    let svd = null.svd(false, true);
    let vt = svd.v_t.ok_or(Error::Singular)?;
    let mut adjoint = DVector::from_iterator(n, vt.row(n - 1).iter().copied());
    let charge_jacobian = |x: &[f64]| model_jacobian(model, x, true, options);
    let velocity = |x: &[f64], q: &DMatrix<f64>| -> Result<DVector<f64>> {
        let (_, f) = values(model, x)?;
        let rhs = DVector::from_iterator(n, f.iter().map(|f| -f));
        let v = q.clone().lu().solve(&rhs).ok_or(Error::Singular)?;
        if (q * &v - rhs).norm() > 1e-9 * (1. + norm(&f)) {
            return Err(Error::Singular);
        }
        finite(v.as_slice())?;
        Ok(v)
    };
    let q0 = charge_jacobian(&orbit.trajectory.states[0])?;
    let v0 = velocity(&orbit.trajectory.states[0], &q0)?;
    let omega = TAU / orbit.period_s;
    let normalization = adjoint.dot(&v0);
    if !normalization.is_finite() || normalization.abs() < 1e-10 * adjoint.norm() * v0.norm() {
        return Err(Error::Singular);
    }
    adjoint *= omega / normalization;
    let steps = linear_steps(model, orbit, options)?;
    let count = steps.len();
    let mut adjoints = vec![DVector::zeros(n); count + 1];
    adjoints[count] = adjoint;
    for i in (0..count).rev() {
        adjoints[i] = steps[i].transition.transpose() * &adjoints[i + 1];
    }
    let mut diffusion = 0.;
    let mut normalization_error = 0_f64;
    for (i, (x, z)) in orbit.trajectory.states.iter().zip(&adjoints).enumerate() {
        let q = charge_jacobian(x)?;
        let v = velocity(x, &q)?;
        normalization_error = normalization_error.max((z.dot(&v) / omega - 1.).abs());
        let lu = q.lu();
        let mut density = 0.;
        for source in sources {
            let direction = DVector::from_column_slice(&source.direction);
            let flow = lu.solve(&direction).ok_or(Error::Singular)?;
            let sensitivity = z.dot(&flow);
            density += sensitivity * sensitivity * source.two_sided_psd;
        }
        let weight = if i == 0 || i == count { 0.5 } else { 1. };
        diffusion += weight * density / count as f64;
    }
    if !diffusion.is_finite() || !normalization_error.is_finite() {
        return Err(Error::NonFinite);
    }
    if normalization_error > 0.005 {
        return Err(Error::NonConverged {
            stage: "adjoint phase normalization; refine time grid".into(),
            residual: normalization_error,
        });
    }
    let spectra: Vec<_> = offsets_hz
        .iter()
        .map(|f| diffusion / (TAU * f).powi(2))
        .collect();
    finite(&spectra)?;
    let dbc = spectra
        .iter()
        .map(|&s| if s > 0. { Some(10. * s.log10()) } else { None })
        .collect();
    Ok(PhaseDiffusion {
        phase_rate_two_sided_psd: diffusion,
        maximum_adjoint_normalization_error: normalization_error,
        offset_frequencies_hz: offsets_hz.into(),
        ssb_linear_per_hz: spectra,
        ssb_dbc_per_hz: dbc,
    })
}
