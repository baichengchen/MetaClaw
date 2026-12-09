//! Standalone port of native/whole_device_shifted.cpp and the
//! whole_device_shifted.ShiftedKernel admission. Exact complex128 descending
//! shifted triangular solves with every off-diagonal coupling kept, and the
//! modal endpoint recurrence of the finite window. Status codes and the failed
//! frequency index follow the original C ABI. No fitting, no mode deletion.
//! Arithmetic mirrors the strict (no contraction) original: Smith division and
//! textbook complex products, so results are reproducible across platforms.
use super::response::Complex64;

pub const IDENTITY: &str = "harp-shifted-complex128/1";
/// Original ABI return codes.
pub const OK: i32 = 0;
pub const SINGULAR: i32 = 1;
pub const NONFINITE_STATE: i32 = 2;
pub const NONFINITE_VOLTAGE: i32 = 3;
pub const INVALID: i32 = 4;

fn finite(z: Complex64) -> bool {
    z.re.is_finite() && z.im.is_finite()
}

/// std::complex<double> operator/ of the strict MSVC/CPython implementations.
pub(crate) fn divide(a: Complex64, b: Complex64) -> Complex64 {
    if b.im.abs() < b.re.abs() {
        let r = b.im / b.re;
        let d = b.re + r * b.im;
        Complex64::new((a.re + a.im * r) / d, (a.im - a.re * r) / d)
    } else {
        let r = b.re / b.im;
        let d = b.im + r * b.re;
        Complex64::new((a.re * r + a.im) / d, (a.im * r - a.re) / d)
    }
}

/// `harp_shifted`: row-major upper triangular `t` (n x n), complex drive and
/// observation vectors, positive frequencies. On status 0 `voltage[k]` holds
/// observe.T (i omega - T)^-1 drive and, when requested, `states[k*n..]` the
/// shifted solution. Returns (status, failed_frequency_index_or_minus_one).
#[allow(clippy::too_many_arguments)]
pub fn shifted(
    t: &[Complex64],
    drive: &[Complex64],
    observe: &[Complex64],
    frequencies: &[f64],
    norm_t: f64,
    voltage: &mut [Complex64],
    workspace: &mut [Complex64],
    mut states: Option<&mut [Complex64]>,
) -> (i32, i64) {
    let n = drive.len();
    let nf = frequencies.len();
    if n < 1
        || nf < 1
        || t.len() != n * n
        || observe.len() != n
        || voltage.len() != nf
        || workspace.len() != n
        || states.as_ref().is_some_and(|s| s.len() != n * nf)
        || !norm_t.is_finite()
    {
        return (INVALID, -1);
    }
    let eps = f64::EPSILON;
    for k in 0..nf {
        let omega = core::f64::consts::TAU * frequencies[k];
        let threshold = 8. * eps * norm_t.max(omega);
        if !omega.is_finite() || omega <= 0. {
            return (INVALID, k as i64);
        }
        for i in (0..n).rev() {
            let diagonal = Complex64::new(0., omega) - t[i * n + i];
            if diagonal.norm() <= threshold {
                return (SINGULAR, k as i64);
            }
            let mut value = drive[i];
            for j in i + 1..n {
                value += t[i * n + j] * workspace[j];
            }
            workspace[i] = divide(value, diagonal);
            if !finite(workspace[i]) {
                return (NONFINITE_STATE, k as i64);
            }
        }
        let mut value = Complex64::new(0., 0.);
        for i in 0..n {
            value += observe[i] * workspace[i];
        }
        if !finite(value) {
            return (NONFINITE_VOLTAGE, k as i64);
        }
        voltage[k] = value;
        if let Some(s) = states.as_deref_mut() {
            s[k * n..(k + 1) * n].copy_from_slice(workspace);
        }
    }
    (OK, -1)
}

/// ShiftedKernel.solve admission before the ABI call: bounded dimensions and a
/// finite nonnegative factor norm. Rust ownership rules exclude aliasing.
#[allow(clippy::too_many_arguments)]
pub fn solve(
    t: &[Complex64],
    drive: &[Complex64],
    observe: &[Complex64],
    frequencies: &[f64],
    norm_t: f64,
    voltage: &mut [Complex64],
    workspace: &mut [Complex64],
    states: Option<&mut [Complex64]>,
) -> Result<(i32, i64), String> {
    let n = drive.len();
    let nf = frequencies.len();
    if t.len() != n * n
        || observe.len() != n
        || voltage.len() != nf
        || workspace.len() != n
        || states.as_ref().is_some_and(|s| s.len() != n * nf)
    {
        return Err("Shifted ABI shape/dtype/layout mismatch".into());
    }
    if !(1..=4096).contains(&n) || !(1..=16384).contains(&nf) || !norm_t.is_finite() || norm_t < 0.
    {
        return Err("Shifted ABI dimensions/factor norm outside admission bounds".into());
    }
    Ok(shifted(
        t,
        drive,
        observe,
        frequencies,
        norm_t,
        voltage,
        workspace,
        states,
    ))
}

/// `harp_modal_endpoint`: x_{n+1} = lambda x_n + beta u_n for the active
/// samples, then the exactly zero suffix by one modal power. `reset` zeroes
/// the endpoint first. Returns the original ABI status.
pub fn modal_endpoint(
    lambda: &[Complex64],
    beta: &[Complex64],
    source: &[f64],
    total: usize,
    endpoint: &mut [Complex64],
    reset: bool,
) -> i32 {
    let r = lambda.len();
    let active = source.len();
    if r == 0 || total < active || beta.len() != r || endpoint.len() != r {
        return INVALID;
    }
    if reset {
        endpoint.fill(Complex64::new(0., 0.));
    }
    for &u in source {
        for j in 0..r {
            endpoint[j] = lambda[j] * endpoint[j] + beta[j] * u;
        }
    }
    if total > active {
        let power = (total - active) as f64;
        for j in 0..r {
            endpoint[j] *= lambda[j].powf(power);
        }
    }
    if endpoint.iter().any(|&z| !finite(z)) {
        return NONFINITE_STATE;
    }
    OK
}
