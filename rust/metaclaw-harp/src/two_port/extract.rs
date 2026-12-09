//! Terminal Fourier integrals and `multiport.extract_scattering`.
//!
//! Complex arithmetic follows NumPy's complex128 loops (real operands are
//! promoted to complex; division uses NumPy's scaled Smith form), so the
//! remaining differences against the original are summation order only.
use crate::filter_observers::numeric::pairwise_sum_by;
use crate::observe::{self, Complex64};

#[inline(always)]
fn c(re: f64, im: f64) -> Complex64 {
    Complex64 { re, im }
}
#[inline(always)]
fn add(a: Complex64, b: Complex64) -> Complex64 {
    c(a.re + b.re, a.im + b.im)
}
#[inline(always)]
fn sub(a: Complex64, b: Complex64) -> Complex64 {
    c(a.re - b.re, a.im - b.im)
}
#[inline(always)]
fn mul(a: Complex64, b: Complex64) -> Complex64 {
    c(a.re * b.re - a.im * b.im, a.re * b.im + a.im * b.re)
}
/// NumPy real-by-complex product: the real operand is promoted to complex.
#[inline(always)]
fn scale(r: f64, z: Complex64) -> Complex64 {
    mul(c(r, 0.), z)
}
#[inline(always)]
fn abs(z: Complex64) -> f64 {
    z.re.hypot(z.im)
}
#[inline(always)]
fn conj(z: Complex64) -> Complex64 {
    c(z.re, -z.im)
}

/// NumPy complex128 division (scaled Smith algorithm, `loops.c.src`).
pub fn complex_divide(a: Complex64, b: Complex64) -> Complex64 {
    let (br, bi) = (b.re.abs(), b.im.abs());
    if br >= bi {
        if br == 0. && bi == 0. {
            return c(a.re / br, a.im / br);
        }
        let rat = b.im / b.re;
        let scl = 1. / (b.re + b.im * rat);
        c((a.re + a.im * rat) * scl, (a.im - a.re * rat) * scl)
    } else {
        let rat = b.re / b.im;
        let scl = 1. / (b.im + b.re * rat);
        c((a.re * rat + a.im) * scl, (a.im * rat - a.re) * scl)
    }
}

/// Midpoint terminal spectra of one excitation, `exp(-i omega t)` at
/// `t=(n+1/2)dt`: `V[f][port] = sum_n phase_n V_n` and the driven Norton
/// current `I[f] = (sum_n phase_n source_n)/R`. `history[n][port]` holds
/// `(V, I, source)` per port in port order.
pub fn spectra(
    history: &[[[f64; 3]; 2]],
    driven: usize,
    frequencies: &[f64],
    dt: f64,
    resistance: f64,
) -> (Vec<[Complex64; 2]>, Vec<Complex64>) {
    let mut voltage = vec![[Complex64::default(); 2]; frequencies.len()];
    let mut source = vec![Complex64::default(); frequencies.len()];
    for (f, &frequency) in frequencies.iter().enumerate() {
        let (mut v0, mut v1, mut s) = (
            Complex64::default(),
            Complex64::default(),
            Complex64::default(),
        );
        for (n, row) in history.iter().enumerate() {
            let phase = observe::phase(frequency, n, dt, true);
            let weight = c(phase.re * dt, phase.im * dt);
            observe::accumulate(&mut v0, row[0][0], weight);
            observe::accumulate(&mut v1, row[1][0], weight);
            observe::accumulate(&mut s, row[driven][2], weight);
        }
        voltage[f] = [v0, v1];
        source[f] = complex_divide(s, c(resistance, 0.));
    }
    (voltage, source)
}

/// Extracted response and the original diagnostics, per frequency.
#[derive(Clone, Debug, PartialEq)]
pub struct Scattering {
    pub s: Vec<[[Complex64; 2]; 2]>,
    pub incident: Vec<[[Complex64; 2]; 2]>,
    pub reflected: Vec<[[Complex64; 2]; 2]>,
    pub current_into: Vec<[[Complex64; 2]; 2]>,
    pub incident_condition: Vec<f64>,
    pub power_identity_absolute_error: f64,
}

#[derive(Clone, Debug, PartialEq)]
pub enum ScatteringError {
    /// Nonfinite spectra or nonpositive resistance (`ValueError`).
    Invalid(&'static str),
    /// `cond(a) > condition_max` (`ValueError`).
    IllConditioned,
}

/// Two singular values of a complex 2x2 matrix, descending.
pub(crate) fn singular_values(m: &[[Complex64; 2]; 2]) -> [f64; 2] {
    let frobenius = m
        .iter()
        .flatten()
        .map(|z| z.re * z.re + z.im * z.im)
        .sum::<f64>();
    let det = abs(sub(mul(m[0][0], m[1][1]), mul(m[0][1], m[1][0])));
    let root = (frobenius * frobenius - 4. * det * det).max(0.).sqrt();
    let large = ((frobenius + root) / 2.).sqrt();
    let small = if large > 0. { det / large } else { 0. };
    [large, small]
}

/// LAPACK-style partial-pivoting solve of `A X = B` for 2x2 complex systems
/// (pivot on |re|+|im|, as `izamax`).
fn solve2(a: [[Complex64; 2]; 2], b: [[Complex64; 2]; 2]) -> [[Complex64; 2]; 2] {
    let cabs1 = |z: Complex64| z.re.abs() + z.im.abs();
    let (mut a, mut b) = (a, b);
    if cabs1(a[1][0]) > cabs1(a[0][0]) {
        a.swap(0, 1);
        b.swap(0, 1);
    }
    let l = complex_divide(a[1][0], a[0][0]);
    let u11 = sub(a[1][1], mul(l, a[0][1]));
    let mut x = [[Complex64::default(); 2]; 2];
    for col in 0..2 {
        let y1 = sub(b[1][col], mul(l, b[0][col]));
        x[1][col] = complex_divide(y1, u11);
        x[0][col] = complex_divide(sub(b[0][col], mul(a[0][1], x[1][col])), a[0][0]);
    }
    x
}

fn transpose(m: [[Complex64; 2]; 2]) -> [[Complex64; 2]; 2] {
    [[m[0][0], m[1][0]], [m[0][1], m[1][1]]]
}

/// N=2 independent Norton excitations with real shunts; `voltage[f][p][d]`
/// and `source[f][p][d]` are port-by-source matrices. Current into the passive
/// network subtracts the shunt; `S = b a^-1` via `solve(a.T, b.T).T`.
pub fn extract_scattering(
    voltage: &[[[Complex64; 2]; 2]],
    source: &[[[Complex64; 2]; 2]],
    resistances: [f64; 2],
    condition_max: f64,
) -> Result<Scattering, ScatteringError> {
    if voltage.len() != source.len() {
        return Err(ScatteringError::Invalid(
            "Complete aligned voltage/current port matrices required",
        ));
    }
    let finite = |m: &[[[Complex64; 2]; 2]]| {
        m.iter()
            .flatten()
            .flatten()
            .all(|z| z.re.is_finite() && z.im.is_finite())
    };
    if !finite(voltage) || !finite(source) || resistances.iter().any(|r| !r.is_finite() || *r <= 0.)
    {
        return Err(ScatteringError::Invalid(
            "Finite spectra and positive resistances required",
        ));
    }
    let mut out = Scattering {
        s: Vec::with_capacity(voltage.len()),
        incident: Vec::with_capacity(voltage.len()),
        reflected: Vec::with_capacity(voltage.len()),
        current_into: Vec::with_capacity(voltage.len()),
        incident_condition: Vec::with_capacity(voltage.len()),
        power_identity_absolute_error: 0.,
    };
    let zero = [[Complex64::default(); 2]; 2];
    for (v, isrc) in voltage.iter().zip(source) {
        let (mut inet, mut a, mut b) = (zero, zero, zero);
        for p in 0..2 {
            let r = resistances[p];
            let denominator = c(2. * r.sqrt(), 0.);
            for d in 0..2 {
                inet[p][d] = sub(isrc[p][d], complex_divide(v[p][d], c(r, 0.)));
                a[p][d] = complex_divide(add(v[p][d], scale(r, inet[p][d])), denominator);
                b[p][d] = complex_divide(sub(v[p][d], scale(r, inet[p][d])), denominator);
            }
        }
        let [large, small] = singular_values(&a);
        let condition = if small > 0. {
            large / small
        } else {
            f64::INFINITY
        };
        out.incident_condition.push(condition);
        out.s.push(transpose(solve2(transpose(a), transpose(b))));
        for p in 0..2 {
            for d in 0..2 {
                let power = abs(a[p][d]).powi(2) - abs(b[p][d]).powi(2);
                let accepted = mul(v[p][d], conj(inet[p][d])).re;
                let error = (power - accepted).abs();
                if error > out.power_identity_absolute_error || error.is_nan() {
                    out.power_identity_absolute_error = error;
                }
            }
        }
        out.incident.push(a);
        out.reflected.push(b);
        out.current_into.push(inet);
    }
    if out
        .incident_condition
        .iter()
        .any(|&x| x > condition_max || x.is_nan())
    {
        return Err(ScatteringError::IllConditioned);
    }
    Ok(out)
}

/// P1-only diagnostic column `2 V/(R I_src) - delta`, never a full matrix.
pub fn single_column(
    voltage: &[[Complex64; 2]],
    source: &[Complex64],
    resistance: f64,
) -> Vec<[Complex64; 2]> {
    voltage
        .iter()
        .zip(source)
        .map(|(v, &i)| {
            let denominator = scale(resistance, i);
            let mut column = [0, 1].map(|p| complex_divide(scale(2., v[p]), denominator));
            column[0] = sub(column[0], c(1., 0.));
            column
        })
        .collect()
}

/// `max |S01 - S10|` and the largest singular value over all frequencies.
pub(crate) fn reciprocity_and_passivity(s: &[[[Complex64; 2]; 2]]) -> (f64, f64) {
    let reciprocity = s
        .iter()
        .map(|m| abs(sub(m[0][1], m[1][0])))
        .fold(f64::NEG_INFINITY, f64::max);
    let passivity = s
        .iter()
        .map(|m| singular_values(m)[0])
        .fold(f64::NEG_INFINITY, f64::max);
    (reciprocity, passivity)
}

/// Dynamic full-port result. Two-port requests retain the original arithmetic.
#[derive(Clone, Debug, PartialEq)]
pub struct NScattering {
    pub s: Vec<Vec<Vec<Complex64>>>,
    pub incident: Vec<Vec<Vec<Complex64>>>,
    pub reflected: Vec<Vec<Vec<Complex64>>>,
    pub current_into: Vec<Vec<Vec<Complex64>>>,
    pub incident_condition: Vec<f64>,
    pub power_identity_absolute_error: f64,
}

pub fn spectra_n(
    history: &[Vec<[f64; 3]>],
    driven: usize,
    frequencies: &[f64],
    dt: f64,
    resistance: f64,
) -> (Vec<Vec<Complex64>>, Vec<Complex64>) {
    let n = history.first().map_or(0, Vec::len);
    if n == 2 {
        let fixed = history
            .iter()
            .map(|row| [row[0], row[1]])
            .collect::<Vec<_>>();
        let (v, i) = spectra(&fixed, driven, frequencies, dt, resistance);
        return (v.into_iter().map(Vec::from).collect(), i);
    }
    let mut voltage = vec![vec![Complex64::default(); n]; frequencies.len()];
    let mut source = vec![Complex64::default(); frequencies.len()];
    for (f, &frequency) in frequencies.iter().enumerate() {
        let mut s = Complex64::default();
        for (step, row) in history.iter().enumerate() {
            let phase = observe::phase(frequency, step, dt, true);
            let weight = c(phase.re * dt, phase.im * dt);
            for (v, value) in voltage[f].iter_mut().zip(row) {
                observe::accumulate(v, value[0], weight);
            }
            observe::accumulate(&mut s, row[driven][2], weight);
        }
        source[f] = complex_divide(s, c(resistance, 0.));
    }
    (voltage, source)
}

/// R6 diagnostic for one full measured excitation and its original 75% prefix.
#[derive(Debug)]
pub struct ApertureObservation {
    pub voltage: Vec<Vec<Complex64>>,
    pub source_current: Vec<Complex64>,
    pub prefix_voltage: Vec<Vec<Complex64>>,
    pub prefix_source_current: Vec<Complex64>,
    pub prefix_samples: usize,
    pub source_scale: f64,
    pub source_valid: Vec<bool>,
    pub last_tenth_voltage_over_peak: Option<f64>,
}

/// Observe an existing terminal trajectory without propagation or calibration.
/// Terminal histories store (voltage, current, source voltage), all FP64.
pub fn observe_aperture_history(
    history: &[Vec<[f64; 3]>],
    driven: usize,
    frequencies: &[f64],
    dt: f64,
    resistance: f64,
) -> Result<ApertureObservation, &'static str> {
    let steps = history.len();
    let ports = history.first().map_or(0, Vec::len);
    if !(1..=2).contains(&ports) || driven >= ports || history.iter().any(|row| row.len() != ports)
    {
        return Err("Complete aligned history for one or two ports required");
    }
    if frequencies.is_empty()
        || frequencies.iter().any(|&f| {
            !f.is_finite() || f <= 0. || !observe::phase_angle(f, steps - 1, dt, true).is_finite()
        })
        || !dt.is_finite()
        || dt <= 0.
        || !resistance.is_finite()
        || resistance <= 0.
    {
        return Err("Finite positive frequency, timestep and reference resistance required");
    }
    let prefix_samples = (3 * steps / 4).max(1);
    let tail_start = 9 * steps / 10;
    let mut peak: f64 = 0.0;
    let mut tail_peak: f64 = 0.0;
    for (step, row) in history.iter().enumerate() {
        for terminal in row {
            if terminal.iter().any(|x| !x.is_finite()) {
                return Err("Finite measured terminal history required");
            }
            let voltage = terminal[0].abs();
            peak = peak.max(voltage);
            if step >= tail_start {
                tail_peak = tail_peak.max(voltage);
            }
        }
    }
    let source_scale =
        pairwise_sum_by(steps, |step| history[step][driven][2].abs()) * dt / resistance;
    let (voltage, source_current) = spectra_n(history, driven, frequencies, dt, resistance);
    let (prefix_voltage, prefix_source_current) = spectra_n(
        &history[..prefix_samples],
        driven,
        frequencies,
        dt,
        resistance,
    );
    if !source_scale.is_finite()
        || voltage
            .iter()
            .flatten()
            .chain(source_current.iter())
            .chain(prefix_voltage.iter().flatten())
            .chain(prefix_source_current.iter())
            .any(|part| !part.re.is_finite() || !part.im.is_finite())
    {
        return Err("Nonfinite terminal observation");
    }
    let source_valid = source_current
        .iter()
        .map(|&s| abs(s) > 1e-6 * source_scale)
        .collect();
    Ok(ApertureObservation {
        voltage,
        source_current,
        prefix_voltage,
        prefix_source_current,
        prefix_samples,
        source_scale,
        source_valid,
        last_tenth_voltage_over_peak: (peak > 0.).then(|| tail_peak / peak),
    })
}

/// Real-reference power waves with +jwt convention. The existing Norton
/// extractor uses I_into=I_source-V/R and S=B A^-1, identical to the two-port
/// convention. Preserve the legacy 2x2 LU and singular-value path bit for bit.
pub fn extract_scattering_n(
    voltage: &[Vec<Vec<Complex64>>],
    source: &[Vec<Vec<Complex64>>],
    resistances: &[f64],
    condition_max: f64,
) -> Result<NScattering, ScatteringError> {
    let n = resistances.len();
    if n < 2
        || voltage.is_empty()
        || voltage.len() != source.len()
        || voltage
            .iter()
            .chain(source)
            .any(|m| m.len() != n || m.iter().any(|row| row.len() != n))
    {
        return Err(ScatteringError::Invalid(
            "Complete aligned voltage/current port matrices required",
        ));
    }
    if n == 2 {
        let fixed = |values: &[Vec<Vec<Complex64>>]| {
            values
                .iter()
                .map(|m| [[m[0][0], m[0][1]], [m[1][0], m[1][1]]])
                .collect::<Vec<_>>()
        };
        let old = extract_scattering(
            &fixed(voltage),
            &fixed(source),
            [resistances[0], resistances[1]],
            condition_max,
        )?;
        let dynamic = |values: Vec<[[Complex64; 2]; 2]>| {
            values
                .into_iter()
                .map(|m| m.into_iter().map(Vec::from).collect())
                .collect()
        };
        return Ok(NScattering {
            s: dynamic(old.s),
            incident: dynamic(old.incident),
            reflected: dynamic(old.reflected),
            current_into: dynamic(old.current_into),
            incident_condition: old.incident_condition,
            power_identity_absolute_error: old.power_identity_absolute_error,
        });
    }
    use crate::port_models::multiport::{C64, norton_extract_scattering};
    use nalgebra::DMatrix;
    let matrix = |values: &[Vec<Vec<Complex64>>]| {
        values
            .iter()
            .map(|m| DMatrix::from_fn(n, n, |i, j| C64::new(m[i][j].re, m[i][j].im)))
            .collect::<Vec<_>>()
    };
    let out = norton_extract_scattering(
        &matrix(voltage),
        &matrix(source),
        resistances,
        condition_max,
    )
    .map_err(|_| ScatteringError::Invalid("Invalid or ill-conditioned N-port Norton basis"))?;
    let dynamic = |values: Vec<DMatrix<C64>>| {
        values
            .into_iter()
            .map(|m| {
                (0..n)
                    .map(|i| (0..n).map(|j| c(m[(i, j)].re, m[(i, j)].im)).collect())
                    .collect()
            })
            .collect()
    };
    Ok(NScattering {
        s: dynamic(out.s),
        incident: dynamic(out.incident),
        reflected: dynamic(out.reflected),
        current_into: dynamic(out.current_into),
        incident_condition: out.incident_condition,
        power_identity_absolute_error: out.power_identity_absolute_error,
    })
}

pub(crate) fn reciprocity_and_passivity_n(s: &[Vec<Vec<Complex64>>]) -> (f64, f64) {
    if s.first().is_some_and(|m| m.len() == 2) {
        let fixed = s
            .iter()
            .map(|m| [[m[0][0], m[0][1]], [m[1][0], m[1][1]]])
            .collect::<Vec<_>>();
        return reciprocity_and_passivity(&fixed);
    }
    let mut reciprocal: f64 = 0.;
    let mut passive: f64 = 0.;
    for m in s {
        let n = m.len();
        for (i, row) in m.iter().enumerate() {
            for (j, &value) in row[..n].iter().enumerate() {
                reciprocal = reciprocal.max(abs(sub(value, m[j][i])));
            }
        }
        let matrix =
            nalgebra::DMatrix::from_fn(n, n, |i, j| nalgebra::Complex::new(m[i][j].re, m[i][j].im));
        passive = passive.max(matrix.singular_values().iter().copied().fold(0., f64::max));
    }
    (reciprocal, passive)
}
