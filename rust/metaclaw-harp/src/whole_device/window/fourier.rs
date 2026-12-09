//! Original uniform-roster CZT (Bluestein convolution), irregular direct DFT.
//! The FFT changes how the finite sum is evaluated; it does not zero-pad time,
//! extend the source window or omit the response endpoint correction.
use super::{SourceTransform, WindowError, check, finite};
use crate::whole_device::response::Complex64;
use rustfft::FftPlanner;

pub(super) fn uniform(f: &[f64]) -> bool {
    if f.len() < 2 {
        return false;
    }
    let peak = f.iter().copied().fold(0f64, f64::max);
    let spacing = f64::from_bits(peak.to_bits() + 1) - peak;
    let step = f[1] - f[0];
    f.windows(2)
        .all(|x| ((x[1] - x[0]) - step).abs() <= 8. * spacing + 1e-12 * step.abs())
}
fn fft_length(n: usize, m: usize) -> Result<usize, WindowError> {
    n.checked_add(m)
        .and_then(|v| v.checked_sub(1))
        .and_then(usize::checked_next_power_of_two)
        .ok_or(WindowError::Budget)
}
pub(super) fn workspace(n: usize, f: &[f64]) -> Result<usize, WindowError> {
    let extra = if uniform(f) {
        // Conservative aggregate: plans/twiddles, two FFT buffers, scratch,
        // chirps and transient planner data. Actual FFT scratch is checked too.
        fft_length(n, f.len())?.checked_mul(12 * 16).and_then(|v| {
            n.max(f.len())
                .checked_mul(16)
                .and_then(|x| v.checked_add(x))
        })
    } else {
        Some(0)
    };
    extra
        .and_then(|v| f.len().checked_mul(128).and_then(|x| v.checked_add(x)))
        .ok_or(WindowError::Budget)
}
pub(super) fn transform(
    source: &[f64],
    frequencies: &[f64],
    dt: f64,
    cancel: &mut impl FnMut() -> bool,
) -> Result<(Vec<Complex64>, SourceTransform), WindowError> {
    if frequencies
        .iter()
        .any(|f| !(core::f64::consts::TAU * f * dt * source.len() as f64).is_finite())
    {
        return Err(WindowError::NonFinite);
    }
    if !uniform(frequencies) {
        let mut values = Vec::with_capacity(frequencies.len());
        for &frequency in frequencies {
            check(cancel)?;
            let theta = core::f64::consts::TAU * frequency * dt;
            let mut value = Complex64::default();
            for (k, &sample) in source.iter().enumerate() {
                if k % 1024 == 0 {
                    check(cancel)?;
                }
                value += Complex64::from_polar(1., -theta * k as f64) * sample;
            }
            values.push(value);
        }
        return Ok((values, SourceTransform::DirectDft));
    }
    let n = source.len();
    let m = frequencies.len();
    let length = fft_length(n, m)?;
    let theta = core::f64::consts::TAU * (frequencies[1] - frequencies[0]) * dt;
    let w = Complex64::from_polar(1., -theta);
    let a = Complex64::from_polar(1., core::f64::consts::TAU * frequencies[0] * dt);
    let mut chirp = Vec::with_capacity(n.max(m));
    for k in 0..n.max(m) {
        if k % 1024 == 0 {
            check(cancel)?;
        }
        chirp.push(w.powf((k as f64).powi(2) * 0.5));
    }
    let mut left = vec![Complex64::default(); length];
    let mut right = left.clone();
    for k in 0..n {
        if k % 1024 == 0 {
            check(cancel)?;
        }
        left[k] = source[k] * a.powf(-(k as f64)) * chirp[k];
    }
    for k in 0..n - 1 {
        right[k] = Complex64::new(1., 0.) / chirp[n - 1 - k];
    }
    for k in 0..m {
        right[n - 1 + k] = Complex64::new(1., 0.) / chirp[k];
    }
    if left.iter().chain(&right).chain(&chirp).any(|z| !finite(*z)) {
        return Err(WindowError::NonFinite);
    }
    check(cancel)?;
    let mut planner = FftPlanner::<f64>::new();
    let forward = planner.plan_fft_forward(length);
    let inverse = planner.plan_fft_inverse(length);
    let scratch_len = forward
        .get_inplace_scratch_len()
        .max(inverse.get_inplace_scratch_len());
    if scratch_len > 2 * length {
        return Err(WindowError::Budget);
    }
    let mut scratch = vec![Complex64::default(); scratch_len];
    check(cancel)?;
    forward.process_with_scratch(&mut left, &mut scratch);
    check(cancel)?;
    forward.process_with_scratch(&mut right, &mut scratch);
    check(cancel)?;
    for (a, b) in left.iter_mut().zip(right) {
        *a *= b;
    }
    inverse.process_with_scratch(&mut left, &mut scratch);
    check(cancel)?;
    let values: Vec<_> = (0..m)
        .map(|k| left[n - 1 + k] * chirp[k] / length as f64)
        .collect();
    if values.iter().any(|z| !finite(*z)) {
        return Err(WindowError::NonFinite);
    }
    Ok((values, SourceTransform::UniformCzt))
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn czt_complete_source_sum_and_requested_frequencies_match_explicit_dft() {
        // Includes a production-sized source roster, but no physical solve or
        // timing claim. Both transforms consume exactly the same finite input.
        for (n, m, dt, start, step) in [
            (1, 3, 0.03, 0.2, 0.1),
            (93, 17, 0.003, 4., 0.5625),
            (23766, 121, 1e-13, 55e9, 1e10 / 120.),
        ] {
            let source: Vec<_> = (0..n)
                .map(|i| {
                    ((i as f64 * 0.137).sin() + 0.2 * (i as f64 * 0.073).cos())
                        * (-(i as f64) / 1000.).exp()
                })
                .collect();
            let frequencies: Vec<_> = (0..m).map(|i| start + i as f64 * step).collect();
            let (got, kind) = transform(&source, &frequencies, dt, &mut || false).unwrap();
            assert_eq!(kind, SourceTransform::UniformCzt);
            let expected: Vec<_> = frequencies
                .iter()
                .map(|f| {
                    source
                        .iter()
                        .enumerate()
                        .map(|(k, s)| {
                            Complex64::from_polar(*s, -core::f64::consts::TAU * f * dt * k as f64)
                        })
                        .sum::<Complex64>()
                })
                .collect();
            let peak = expected
                .iter()
                .map(|z| z.norm())
                .fold(f64::MIN_POSITIVE, f64::max);
            let error = got
                .iter()
                .zip(&expected)
                .map(|(a, b)| (a - b).norm())
                .fold(0f64, f64::max)
                / peak;
            assert!(error < 2e-11, "n={n} error={error:e}");
        }
    }
    #[test]
    fn frequency_classification_workspace_and_cancellation_are_explicit() {
        assert!(!uniform(&[4., 5., 6.1]));
        assert!(!uniform(&[4.]));
        assert!(uniform(&[4., 5., 6.]));
        assert!(workspace(usize::MAX, &[4., 5.]).is_err());
        assert_eq!(
            transform(&[1.; 2000], &[4., 5.], 0.01, &mut || true).err(),
            Some(WindowError::Cancelled)
        );
        assert_eq!(
            transform(&[1.; 2], &[f64::MAX], 1., &mut || false).err(),
            Some(WindowError::NonFinite)
        );
    }
}
