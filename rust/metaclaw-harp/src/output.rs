//! Production output math for the finite-conductor Direct trajectory.
//! Incident normalization changes neither phase nor physical excitation. Powers
//! come from independent monitors; closure is reported, never forced to zero.
use crate::{Error, observe::Complex64 as C};

fn add(a: C, b: C) -> C {
    C {
        re: a.re + b.re,
        im: a.im + b.im,
    }
}
fn sub(a: C, b: C) -> C {
    C {
        re: a.re - b.re,
        im: a.im - b.im,
    }
}
fn scale(a: C, s: f64) -> C {
    C {
        re: a.re * s,
        im: a.im * s,
    }
}
fn mul(a: C, b: C) -> C {
    C {
        re: a.re * b.re - a.im * b.im,
        im: a.re * b.im + a.im * b.re,
    }
}
fn norm(a: C) -> f64 {
    a.re * a.re + a.im * a.im
}
fn finite(a: C) -> bool {
    a.re.is_finite() && a.im.is_finite()
}
fn div(a: C, b: C) -> Result<C, Error> {
    if !finite(a) || !finite(b) {
        return Err(Error::NonFinite);
    }
    // Smith division avoids squaring tiny/large denominator values.
    let out = if b.re.abs() >= b.im.abs() {
        if b.re == 0. {
            return Err(Error::InvalidCoefficient);
        }
        let r = b.im / b.re;
        let d = b.re + b.im * r;
        C {
            re: (a.re + a.im * r) / d,
            im: (a.im - a.re * r) / d,
        }
    } else {
        let r = b.re / b.im;
        let d = b.im + b.re * r;
        C {
            re: (a.re * r + a.im) / d,
            im: (a.im * r - a.re) / d,
        }
    };
    if finite(out) {
        Ok(out)
    } else {
        Err(Error::NonFinite)
    }
}
fn phase(angle: f64) -> C {
    C {
        re: angle.cos(),
        im: angle.sin(),
    }
}

#[derive(Clone, Debug)]
pub struct Rf {
    pub s11: C,
    pub zin: C,
    pub incident_spectrum: C,
    pub accepted_spectral: f64,
    pub incident_spectral: f64,
    pub source_law_relative_residual: f64,
}

/// Exact peak-phasor 1 W incident normalization used by patch_eng_v2_run.
/// Open-circuit infinity is explicitly refused for this mandatory finite-Z output
/// contract; callers cannot publish a finite substitute or a saved prior value.
pub fn rf(voltage: C, current: C, source: C, z0: f64) -> Result<Rf, Error> {
    if ![voltage, current, source].iter().all(|x| finite(*x)) || !z0.is_finite() || z0 <= 0. {
        return Err(Error::NonFinite);
    }
    let zi = scale(current, z0);
    let incoming = add(voltage, zi);
    let scale_max = voltage.re.hypot(voltage.im).max(zi.re.hypot(zi.im));
    if scale_max == 0. {
        return Err(Error::InvalidCoefficient);
    }
    let vn = scale(voltage, 1. / scale_max);
    let zn = scale(zi, 1. / scale_max);
    let s11 = div(sub(vn, zn), add(vn, zn))?;
    let zin = div(voltage, current)?;
    let incident = scale(incoming, 1. / (8. * z0).sqrt());
    let incident_spectral = norm(incident);
    let source_abs = source.re.hypot(source.im);
    if incident_spectral <= 1e-40 || !incident_spectral.is_finite() || source_abs == 0. {
        return Err(Error::InvalidCoefficient);
    }
    Ok(Rf {
        s11,
        zin,
        incident_spectrum: incident,
        incident_spectral,
        accepted_spectral: 0.5 * (voltage.re * current.re + voltage.im * current.im),
        source_law_relative_residual: sub(incoming, source).re.hypot(sub(incoming, source).im)
            / source_abs,
    })
}

/// One flux quadrature term, preserving native field interpolation and sum order.
#[derive(Clone, Copy)]
pub struct FluxTerm {
    pub e: usize,
    pub h0: usize,
    pub h1: usize,
    pub w0: f64,
    pub w1: f64,
    pub area: f64,
}

pub fn closed_flux(fields: &[C], terms: &[FluxTerm]) -> Result<f64, Error> {
    if fields.iter().any(|x| !finite(*x)) {
        return Err(Error::NonFinite);
    }
    let mut power = 0.;
    for t in terms {
        if [t.e, t.h0, t.h1].iter().any(|i| *i >= fields.len()) {
            return Err(Error::InvalidIndex);
        }
        if ![t.w0, t.w1, t.area].iter().all(|v| v.is_finite()) {
            return Err(Error::NonFinite);
        }
        let h = add(scale(fields[t.h0], t.w0), scale(fields[t.h1], t.w1));
        let e = fields[t.e];
        power += 0.5 * t.area * (e.re * h.re + e.im * h.im);
    }
    if power.is_finite() {
        Ok(power)
    } else {
        Err(Error::NonFinite)
    }
}

pub fn volume_loss(state: &[C], loss: &[f64]) -> Result<f64, Error> {
    if state.len() != loss.len() {
        return Err(Error::Shape);
    }
    let mut power = 0.;
    for (e, rate) in state.iter().zip(loss) {
        if !finite(*e) || !rate.is_finite() || *rate < 0. {
            return Err(Error::NonFinite);
        }
        power += rate * norm(*e);
    }
    let power = 0.5 * power;
    if power.is_finite() {
        Ok(power)
    } else {
        Err(Error::NonFinite)
    }
}

pub struct CopperSpectrum {
    pub completed: Vec<C>,
    pub truncated: Vec<C>,
    pub midpoint_truncated: Vec<C>,
    pub tail: Vec<C>,
    pub completed_power: f64,
    pub truncated_power: f64,
    pub midpoint_completed_power: f64,
    pub tail_relative_indicator: f64,
}

/// Algebraic passive-state tail completion from copper.auxiliary_spectra. Future
/// E is assumed zero for this indicator; this is not a temporal error bound.
#[allow(clippy::too_many_arguments)]
pub fn copper_spectrum(
    electric: &[C],
    electric_endpoint: &[f64],
    auxiliary_endpoint: &[f64],
    alpha: &[f64],
    beta: &[f64],
    coupling: &[f64],
    poles: &[f64],
    frequency: f64,
    dt: f64,
    steps: usize,
) -> Result<CopperSpectrum, Error> {
    let n = electric.len();
    let k = alpha.len();
    if k == 0
        || electric_endpoint.len() != n
        || beta.len() != k
        || poles.len() != k
        || coupling.len() != n * k
        || auxiliary_endpoint.len() != n * k
    {
        return Err(Error::Shape);
    }
    if steps == 0 || ![frequency, dt].iter().all(|v| v.is_finite() && *v > 0.) {
        return Err(Error::InvalidClock);
    }
    if electric.iter().any(|v| !finite(*v))
        || [
            electric_endpoint,
            auxiliary_endpoint,
            alpha,
            beta,
            coupling,
            poles,
        ]
        .iter()
        .any(|a| a.iter().any(|v| !v.is_finite()))
    {
        return Err(Error::NonFinite);
    }
    if alpha.iter().any(|x| x.abs() > 1.)
        || poles.iter().any(|x| *x <= 0.)
        || beta.iter().any(|x| *x <= 0.)
        || coupling.iter().any(|x| *x < 0.)
    {
        return Err(Error::InvalidCoefficient);
    }
    let z = phase(-core::f64::consts::TAU * frequency * dt);
    let one = C { re: 1., im: 0. };
    let endpoint_phase = phase(-core::f64::consts::TAU * frequency * dt * (steps as f64 + 1.));
    let mut out = CopperSpectrum {
        completed: Vec::with_capacity(n * k),
        truncated: Vec::with_capacity(n * k),
        midpoint_truncated: Vec::with_capacity(n * k),
        tail: Vec::with_capacity(n * k),
        completed_power: 0.,
        truncated_power: 0.,
        midpoint_completed_power: 0.,
        tail_relative_indicator: 0.,
    };
    for m in 0..n {
        for q in 0..k {
            let t = m * k + q;
            let denom = sub(one, scale(z, alpha[q]));
            let completed = div(
                mul(scale(add(one, z), beta[q] * coupling[t]), electric[m]),
                denom,
            )?;
            let endpoint =
                beta[q] * coupling[t] * electric_endpoint[m] + alpha[q] * auxiliary_endpoint[t];
            let tail = div(scale(endpoint_phase, dt * endpoint), denom)?;
            let truncated = sub(completed, tail);
            let midpoint = scale(
                sub(
                    mul(add(one, z), truncated),
                    scale(endpoint_phase, dt * auxiliary_endpoint[t]),
                ),
                0.5,
            );
            out.completed_power += poles[q] * norm(completed);
            out.truncated_power += poles[q] * norm(truncated);
            out.completed.push(completed);
            out.truncated.push(truncated);
            out.midpoint_truncated.push(midpoint);
            out.tail.push(tail);
        }
    }
    out.completed_power *= 0.5;
    out.truncated_power *= 0.5;
    out.midpoint_completed_power =
        out.completed_power * (core::f64::consts::PI * frequency * dt).cos().powi(2);
    if out.completed_power > 0. {
        out.tail_relative_indicator =
            (out.completed_power - out.truncated_power).abs() / out.completed_power;
    }
    if ![
        out.completed_power,
        out.truncated_power,
        out.midpoint_completed_power,
        out.tail_relative_indicator,
    ]
    .iter()
    .all(|x| x.is_finite())
    {
        return Err(Error::NonFinite);
    }
    Ok(out)
}

pub struct Powers {
    pub incident: f64,
    pub accepted: f64,
    pub radiation: f64,
    pub copper: f64,
    pub dielectric: f64,
    pub closure: f64,
}
pub fn normalized_powers(
    rf: &Rf,
    radiation: f64,
    copper: f64,
    dielectric: f64,
) -> Result<Powers, Error> {
    if ![radiation, copper, dielectric]
        .iter()
        .all(|x| x.is_finite())
        || copper < 0.
        || dielectric < 0.
    {
        return Err(Error::NonFinite);
    }
    let scale = rf.incident_spectral;
    Ok(Powers {
        incident: 1.,
        accepted: rf.accepted_spectral / scale,
        radiation: radiation / scale,
        copper: copper / scale,
        dielectric: dielectric / scale,
        closure: (rf.accepted_spectral - radiation - copper - dielectric) / scale,
    })
}

pub fn normalize_fields(
    raw: &[C],
    samples: &[u64],
    completed_steps: usize,
    incident: C,
) -> Result<Vec<C>, Error> {
    if raw.len() != samples.len()
        || samples.iter().any(|n| *n != completed_steps as u64)
        || completed_steps == 0
    {
        return Err(Error::InvalidClock);
    }
    raw.iter().map(|v| div(*v, incident)).collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn matched_port_and_independent_closure() {
        let r = rf(
            C { re: 10., im: 0. },
            C { re: 0.2, im: 0. },
            C { re: 20., im: 0. },
            50.,
        )
        .unwrap();
        assert_eq!(r.s11, C { re: 0., im: 0. });
        assert_eq!(r.zin, C { re: 50., im: 0. });
        assert_eq!(r.incident_spectral, 1.);
        let p = normalized_powers(&r, 0.8, 0.1, 0.08).unwrap();
        assert!((p.closure - 0.02).abs() < 1e-14);
    }
    #[test]
    fn no_source_or_partial_coverage_is_refused() {
        assert!(rf(C::default(), C::default(), C::default(), 50.).is_err());
        assert!(normalize_fields(&[C::default()], &[3], 4, C { re: 1., im: 0. }).is_err());
        assert_eq!(
            normalize_fields(&[C::default()], &[4], 4, C { re: 1., im: 0. }).unwrap(),
            vec![C::default()]
        );
    }
    #[test]
    fn field_normalization_preserves_complex_phase() {
        assert_eq!(
            normalize_fields(&[C { re: 0., im: 2. }], &[4], 4, C { re: 0., im: 1. }).unwrap(),
            vec![C { re: 2., im: 0. }]
        );
    }
}
