//! Correlated stationary primitive spectra with explicit periodic injection.
//!
//! The model supplies physical noise equations. The solver never guesses shot,
//! flicker, thermal or terminal correlations from a deterministic current model.
//! Primary LPTV noise reference: Phillips and Kundert, "Noise in Mixers,
//! Oscillators, Samplers, and Logic", https://designers-guide.org/theory/cyclo-paper.pdf.
use super::prepared::PreparedPeriodicLinearization;
use super::*;
#[cfg(test)]
#[path = "noise_range_tests.rs"]
mod noise_range_regressions;

/// A periodic noise representation eta(f) with stationary channel CSD S(f),
/// injected by B(t,x,f). Frequencies are signed and PSDs are TWO-SIDED per Hz.
/// Real processes require S(-f)=conj(S(f)), B(t,x,-f)=conj(B(t,x,f)).
pub trait NoiseModel {
    fn channel_names(&self) -> Vec<String>;
    /// Channel × channel cross PSD. Hermitian positive-semidefinite; physical
    /// units belong to each named primitive, and may differ between channels.
    fn stationary_covariance(&self, frequency_hz: f64) -> Result<Vec<Vec<Complex64>>>;
    /// Full equation × channel coupling, including conserved terminal signs and
    /// any state-dependent noise amplitudes/phase/delay supplied by the device.
    fn coupling(
        &self,
        time_s: f64,
        state: &[f64],
        frequency_hz: f64,
    ) -> Result<Vec<Vec<Complex64>>>;
}

pub(crate) fn names(noise: &impl NoiseModel, maximum_channels: usize) -> Result<Vec<String>> {
    if !(1..=128).contains(&maximum_channels) {
        return Err(Error::Budget);
    }
    let names = noise.channel_names();
    if names.is_empty()
        || names.len() > maximum_channels
        || names
            .iter()
            .enumerate()
            .any(|(i, s)| s.trim().is_empty() || s.len() > 1024 || names[..i].contains(s))
    {
        return Err(Error::InvalidInput(
            "unique physical noise-channel identities".into(),
        ));
    }
    Ok(names)
}
pub(super) fn admit_workspace(
    n: usize,
    orbit: &PeriodicOrbit,
    channels: usize,
    block: usize,
    options: &TimeOptions,
) -> Result<()> {
    let count = orbit
        .trajectory
        .states
        .len()
        .checked_sub(1)
        .ok_or(Error::Dimension)?;
    let samples = orbit
        .trajectory
        .states
        .len()
        .checked_add(orbit.trajectory.stage_states.len())
        .ok_or(Error::Budget)?;
    let matrices = super::linear::workspace_bytes(n, count, orbit.trajectory.method)?;
    let buffers = samples
        .checked_mul(n)
        .and_then(|v| v.checked_mul(channels.checked_add(8)?))
        .and_then(|v| v.checked_mul(std::mem::size_of::<Complex64>()))
        .ok_or(Error::Budget)?;
    let covariance = block
        .checked_mul(block)
        .and_then(|v| v.checked_mul(3 * std::mem::size_of::<Complex64>()))
        .ok_or(Error::Budget)?;
    let headers = samples
        .checked_mul(n + 4)
        .and_then(|v| v.checked_mul(std::mem::size_of::<Vec<Complex64>>()))
        .ok_or(Error::Budget)?;
    let total = matrices
        .checked_add(buffers)
        .and_then(|v| v.checked_add(covariance))
        .and_then(|v| v.checked_add(headers))
        .ok_or(Error::Budget)?;
    if total > options.maximum_linear_workspace_bytes {
        return Err(Error::Budget);
    }
    Ok(())
}
fn matrix(values: Vec<Vec<Complex64>>, rows: usize, columns: usize) -> Result<DMatrix<Complex64>> {
    if values.len() != rows || values.iter().any(|r| r.len() != columns) {
        return Err(Error::Dimension);
    }
    if values
        .iter()
        .flatten()
        .any(|z| !z.re.is_finite() || !z.im.is_finite())
    {
        return Err(Error::NonFinite);
    }
    Ok(DMatrix::from_fn(rows, columns, |r, c| values[r][c]))
}
fn relative_matrix_error(a: &DMatrix<Complex64>, b: &DMatrix<Complex64>) -> Result<f64> {
    if a.shape() != b.shape() {
        return Err(Error::Dimension);
    }
    let (left, right) = (matrix_norm(a), matrix_norm(b));
    // Preserve the original arithmetic exactly throughout its representable
    // range. A finite norm sum also bounds the exact component differences.
    if left.is_finite() && right.is_finite() && left <= f64::MAX - right {
        let difference = matrix_norm(&(a - b));
        if difference.is_finite() {
            let value = difference / (left + right).max(f64::from_bits(1));
            finite(&[value])?;
            return Ok(value);
        }
    }
    // A common component scale bounds subtraction and both norms, including
    // cases where finite inputs previously produced inf/inf or finite/inf.
    let mut scale = 0_f64;
    for z in a.iter().chain(b.iter()) {
        finite(&[z.re, z.im])?;
        scale = scale.max(z.re.abs()).max(z.im.abs());
    }
    if scale == 0. {
        return Ok(0.);
    }
    let (mut left, mut right, mut difference) = (0_f64, 0_f64, 0_f64);
    for (a, b) in a.iter().zip(b.iter()) {
        let (ar, ai, br, bi) = (a.re / scale, a.im / scale, b.re / scale, b.im / scale);
        left = left.hypot(ar).hypot(ai);
        right = right.hypot(br).hypot(bi);
        difference = difference.hypot(ar - br).hypot(ai - bi);
    }
    let value = difference / (left + right);
    finite(&[value])?;
    Ok(value)
}
fn matrix_norm(matrix: &DMatrix<Complex64>) -> f64 {
    matrix.iter().fold(0_f64, |n, z| n.hypot(z.re).hypot(z.im))
}
pub(crate) fn validate_psd(covariance: &DMatrix<Complex64>) -> Result<()> {
    if covariance.nrows() != covariance.ncols() {
        return Err(Error::Dimension);
    }
    if covariance
        .iter()
        .any(|z| !z.re.is_finite() || !z.im.is_finite())
    {
        return Err(Error::NonFinite);
    }
    let norm = matrix_norm(covariance);
    if !norm.is_finite() {
        return Err(Error::NonFinite);
    }
    if relative_matrix_error(covariance, &covariance.adjoint())? > 1e-12 {
        return Err(Error::InvalidInput("noise CSD must be Hermitian".into()));
    }
    if norm == 0. {
        return Ok(());
    }
    let eig = nalgebra::linalg::SymmetricEigen::try_new(
        covariance.map(|z| Complex64::new(z.re / norm, z.im / norm)),
        1e-14,
        100_000,
    )
    .ok_or(Error::NonConverged {
        stage: "noise CSD positivity eigensolve".into(),
        residual: f64::MAX,
    })?;
    if eig
        .eigenvalues
        .iter()
        .any(|&v| !v.is_finite() || v < -1e-12)
    {
        return Err(Error::InvalidInput(
            "noise CSD must be positive semidefinite".into(),
        ));
    }
    Ok(())
}
#[cfg(test)]
mod psd_range_tests {
    use super::*;
    #[test]
    fn covariance_positivity_and_hermiticity_cannot_underflow_to_zero() {
        for scale in [1e-300, 1., 1e300] {
            let valid = DMatrix::from_row_slice(
                2,
                2,
                &[
                    Complex64::new(scale, 0.),
                    Complex64::new(0., 0.5 * scale),
                    Complex64::new(0., -0.5 * scale),
                    Complex64::new(scale, 0.),
                ],
            );
            assert!(validate_psd(&valid).is_ok());
            let mut negative = valid.clone();
            negative[(1, 1)] = -scale * Complex64::new(1., 0.);
            assert!(validate_psd(&negative).is_err());
            let mut nonhermitian = valid;
            nonhermitian[(1, 0)] = Complex64::new(0., 0.5 * scale);
            assert!(validate_psd(&nonhermitian).is_err());
        }
    }
}
pub(crate) fn spectrum(
    noise: &impl NoiseModel,
    frequency: f64,
    channels: usize,
) -> Result<DMatrix<Complex64>> {
    if !frequency.is_finite() {
        return Err(Error::NonFinite);
    }
    let covariance = matrix(noise.stationary_covariance(frequency)?, channels, channels)?;
    validate_psd(&covariance)?;
    let negative = matrix(noise.stationary_covariance(-frequency)?, channels, channels)?;
    validate_psd(&negative)?;
    if relative_matrix_error(&negative, &covariance.conjugate())? > 1e-10 {
        return Err(Error::InvalidInput(
            "noise CSD negative-frequency real-process symmetry".into(),
        ));
    }
    Ok(covariance)
}
pub(crate) fn coupling(
    noise: &impl NoiseModel,
    time: f64,
    state: &[f64],
    frequency: f64,
    channels: usize,
) -> Result<DMatrix<Complex64>> {
    let positive = matrix(
        noise.coupling(time, state, frequency)?,
        state.len(),
        channels,
    )?;
    let negative = matrix(
        noise.coupling(time, state, -frequency)?,
        state.len(),
        channels,
    )?;
    if relative_matrix_error(&negative, &positive.conjugate())? > 1e-10 {
        return Err(Error::InvalidInput(
            "noise injection negative-frequency real-process symmetry".into(),
        ));
    }
    Ok(positive)
}

#[derive(Clone, Debug)]
pub struct CyclostationaryNoiseResult {
    /// Block order is [requested output sideband][full-state coordinate].
    /// Off-diagonal blocks retain correlations between translated frequencies.
    pub covariance: Vec<Vec<Complex64>>,
    pub output_orders: Vec<i32>,
    pub output_frequencies_hz: Vec<f64>,
    pub input_orders: Vec<i32>,
    pub input_frequencies_hz: Vec<f64>,
    pub channel_names: Vec<String>,
    pub statistics: PeriodicLinearStatistics,
    pub omitted_sideband_error_bounded: bool,
}
/// S_out = sum_k H_k S_eta(offset+k*f0) H_k^H. Each H includes the periodic
/// physical injection B(t,x,f), full internal device states, and every requested
/// output sideband. Independent input frequencies are summed incoherently;
/// channels and output frequencies retain their actual complex correlations.
pub fn cyclostationary_noise(
    model: &impl DaeModel,
    orbit: &PeriodicOrbit,
    noise: &impl NoiseModel,
    offset_hz: f64,
    input_orders: &[i32],
    output_orders: &[i32],
    options: &TimeOptions,
) -> Result<CyclostationaryNoiseResult> {
    crate::periodic_spectral::refuse_uncovered_sidebands(orbit)?;
    let identities = names(noise, options.maximum_noise_channels)?;
    let channels = identities.len();
    let n = model.dimension();
    let block = n.checked_mul(output_orders.len()).ok_or(Error::Budget)?;
    if input_orders.is_empty()
        || input_orders.len() > 129
        || output_orders.is_empty()
        || output_orders.len() > 129
        || channels
            .checked_mul(input_orders.len())
            .ok_or(Error::Budget)?
            > 512
        || block.checked_mul(block).ok_or(Error::Budget)? > HARD_VALUES / 2
        || input_orders
            .iter()
            .enumerate()
            .any(|(i, k)| input_orders[..i].contains(k))
        || output_orders
            .iter()
            .enumerate()
            .any(|(i, k)| output_orders[..i].contains(k))
    {
        return Err(Error::Budget);
    }
    admit_workspace(n, orbit, channels, block, options)?;
    let mut prepared = PreparedPeriodicLinearization::new(model, orbit, options)?;
    let mut covariance = DMatrix::<Complex64>::zeros(block, block);
    let mut input_frequencies = Vec::new();
    let mut output_frequencies = Vec::new();
    for &order in output_orders {
        output_frequencies.push(offset_hz + order as f64 / orbit.period_s);
    }
    for &input in input_orders {
        let frequency = offset_hz + input as f64 / orbit.period_s;
        input_frequencies.push(frequency);
        model.admit_frequencies(&[frequency])?;
        let psd = spectrum(noise, frequency, channels)?;
        let mut profiles = Vec::with_capacity(orbit.trajectory.states.len());
        for (i, state) in orbit.trajectory.states.iter().enumerate() {
            profiles.push(coupling(
                noise,
                i as f64 * orbit.trajectory.step_s,
                state,
                frequency,
                channels,
            )?);
        }
        let stage_profiles = orbit
            .trajectory
            .stage_states
            .iter()
            .enumerate()
            .map(|(i, x)| {
                coupling(
                    noise,
                    (i as f64 + super::trbdf2::GAMMA) * orbit.trajectory.step_s,
                    x,
                    frequency,
                    channels,
                )
            })
            .collect::<Result<Vec<_>>>()?;
        let relative = output_orders
            .iter()
            .map(|k| k.checked_sub(input).ok_or(Error::Budget))
            .collect::<Result<Vec<_>>>()?;
        let mut transfer = DMatrix::zeros(block, channels);
        for channel in 0..channels {
            let profile = profiles
                .iter()
                .map(|b| b.column(channel).iter().copied().collect())
                .collect::<Vec<Vec<_>>>();
            let stage_profile = stage_profiles
                .iter()
                .map(|b| b.column(channel).iter().copied().collect())
                .collect::<Vec<Vec<_>>>();
            let result = prepared.modulated_response_staged(
                &profile,
                &stage_profile,
                frequency,
                &relative,
            )?;
            for (output, values) in result.sideband_states.iter().enumerate() {
                for row in 0..n {
                    transfer[(output * n + row, channel)] = values[row];
                }
            }
        }
        covariance += &transfer * psd * transfer.adjoint();
    }
    validate_psd(&covariance)?;
    let values = (0..block)
        .map(|i| (0..block).map(|j| covariance[(i, j)]).collect())
        .collect();
    Ok(CyclostationaryNoiseResult {
        covariance: values,
        output_orders: output_orders.to_vec(),
        output_frequencies_hz: output_frequencies,
        input_orders: input_orders.to_vec(),
        input_frequencies_hz: input_frequencies,
        channel_names: identities,
        statistics: prepared.statistics().clone(),
        omitted_sideband_error_bounded: false,
    })
}
