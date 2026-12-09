//! RMS power waves and full-rank multiport scattering extraction
//! (`ports.py`, and the Norton-source form of `multiport.py`).
//! Elementwise complex arithmetic follows NumPy's scalar formulas; SVD and
//! LU solves agree with LAPACK to rounding.
use super::{PortError, Result, fail, norton::condition_number};
use crate::Error;
use nalgebra::{Complex, DMatrix, DVector};
use serde_json::{Value, json};

pub type C64 = Complex<f64>;

pub const PORT_CONDITION_LIMIT: f64 = 1e10;
pub const SOURCE_ABSOLUTE_FLOOR: f64 = 1e-12;
pub const NORTON_CONDITION_MAX: f64 = 1e12;

/// NumPy's complex division (Smith's algorithm, `loops.c.src`).
pub fn numpy_divide(a: C64, b: C64) -> C64 {
    let (br_abs, bi_abs) = (b.re.abs(), b.im.abs());
    if br_abs >= bi_abs {
        if br_abs == 0. && bi_abs == 0. {
            C64::new(a.re / br_abs, a.im / br_abs)
        } else {
            let rat = b.im / b.re;
            let scl = 1.0 / (b.re + b.im * rat);
            C64::new((a.re + a.im * rat) * scl, (a.im - a.re * rat) * scl)
        }
    } else {
        let rat = b.re / b.im;
        let scl = 1.0 / (b.im + b.re * rat);
        C64::new((a.re * rat + a.im) * scl, (a.im * rat - a.re) * scl)
    }
}

/// A real factor promoted to complex, as NumPy promotes `float * complex`.
fn real_times(r: f64, z: C64) -> C64 {
    C64::new(r * z.re - 0. * z.im, r * z.im + 0. * z.re)
}

fn finite(values: impl IntoIterator<Item = C64>) -> bool {
    values
        .into_iter()
        .all(|z| z.re.is_finite() && z.im.is_finite())
}

/// `power_waves(voltage, current_entering, reference_ohms)` for port-first
/// arrays `(ports, columns)` row-major. `reference_ohm` holds one value
/// (broadcast) or one per port. Returns `(incident, reflected)`.
pub fn power_waves(
    voltage: &[C64],
    current: &[C64],
    ports: usize,
    reference_ohm: &[f64],
) -> Result<(Vec<C64>, Vec<C64>)> {
    if ports == 0
        || voltage.len() != current.len()
        || !voltage.len().is_multiple_of(ports)
        || voltage.is_empty()
        || !finite(voltage.iter().copied())
        || !finite(current.iter().copied())
    {
        return fail(
            Error::Shape,
            "finite voltage/current arrays must have identical port-first shape",
        );
    }
    let reference: Vec<f64> = match reference_ohm.len() {
        1 => vec![reference_ohm[0]; ports],
        n if n == ports => reference_ohm.to_vec(),
        _ => {
            return fail(
                Error::Shape,
                "reference resistances do not broadcast to the ports",
            );
        }
    };
    if reference.iter().any(|r| !r.is_finite() || *r <= 0.) {
        return fail(
            Error::InvalidCoefficient,
            "RMS power waves require real positive reference resistances",
        );
    }
    let columns = voltage.len() / ports;
    let mut a = Vec::with_capacity(voltage.len());
    let mut b = Vec::with_capacity(voltage.len());
    for (p, &r) in reference.iter().enumerate() {
        let denominator = C64::new(2. * r.sqrt(), 0.);
        for k in 0..columns {
            let i = p * columns + k;
            let ri = real_times(r, current[i]);
            a.push(numpy_divide(voltage[i] + ri, denominator));
            b.push(numpy_divide(voltage[i] - ri, denominator));
        }
    }
    Ok((a, b))
}

fn square(m: &DMatrix<C64>) -> bool {
    m.nrows() == m.ncols() && m.nrows() > 0
}

/// `scipy.linalg.solve(a.T, b.T).T`: X with X A = B.
fn right_solve(a: &DMatrix<C64>, b: &DMatrix<C64>) -> Result<DMatrix<C64>> {
    a.transpose()
        .lu()
        .solve(&b.transpose())
        .map(|x| x.transpose())
        .ok_or_else(|| PortError::new(Error::InvalidCoefficient, "singular matrix"))
}

fn singular_values(m: &DMatrix<C64>) -> Vec<f64> {
    m.singular_values().as_slice().to_vec()
}

/// `ports.extract_scattering(incident, reflected)`: S with S A = B and the
/// conditioning receipt.
pub fn extract_scattering(
    incident: &DMatrix<C64>,
    reflected: &DMatrix<C64>,
    condition_limit: f64,
    source_floor: f64,
) -> Result<(DMatrix<C64>, Value)> {
    if !square(incident) || reflected.shape() != incident.shape() {
        return fail(
            Error::Shape,
            "one full square independent excitation basis is required",
        );
    }
    if !finite(incident.iter().copied()) || !finite(reflected.iter().copied()) {
        return fail(Error::NonFinite, "nonfinite port basis");
    }
    let singular = singular_values(incident);
    let maximum = singular.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let minimum = singular.iter().copied().fold(f64::INFINITY, f64::min);
    if minimum <= source_floor {
        return fail(
            Error::InvalidCoefficient,
            "incident source basis is rank deficient or below spectral floor",
        );
    }
    let condition = maximum / minimum;
    if condition > condition_limit {
        return fail(
            Error::InvalidCoefficient,
            "incident source basis condition exceeds admission",
        );
    }
    let s = right_solve(incident, reflected)?;
    Ok((
        s,
        json!({
            "rank": singular.len(),
            "condition": condition,
            "minimum_incident_singular_value": minimum,
            "source_floor": source_floor,
            "condition_limit": condition_limit,
            "normalization": "RMS; current enters passive network",
        }),
    ))
}

/// `ports.admittance_to_scattering(admittance, reference_ohms)`.
pub fn admittance_to_scattering(
    admittance: &DMatrix<C64>,
    reference_ohm: &[f64],
) -> Result<DMatrix<C64>> {
    if !square(admittance) || !finite(admittance.iter().copied()) {
        return fail(
            Error::Shape,
            "admittance must be a finite square full-port matrix",
        );
    }
    let n = admittance.nrows();
    let r: Vec<f64> = match reference_ohm.len() {
        1 => vec![reference_ohm[0]; n],
        m if m == n => reference_ohm.to_vec(),
        _ => {
            return fail(
                Error::Shape,
                "reference resistances do not broadcast to the ports",
            );
        }
    };
    if r.iter().any(|x| !x.is_finite() || *x <= 0.) {
        return fail(
            Error::InvalidCoefficient,
            "real positive reference resistance required",
        );
    }
    let yn = DMatrix::from_fn(n, n, |i, j| {
        real_times(r[j].sqrt(), real_times(r[i].sqrt(), admittance[(i, j)]))
    });
    let eye = DMatrix::<C64>::identity(n, n);
    right_solve(&(&eye + &yn), &(&eye - &yn))
}

/// `ports.coherent_coefficients(incident_basis, target_incident)`.
pub fn coherent_coefficients(basis: &DMatrix<C64>, target: &[C64]) -> Result<Vec<C64>> {
    extract_scattering(
        basis,
        &DMatrix::zeros(basis.nrows(), basis.ncols()),
        PORT_CONDITION_LIMIT,
        SOURCE_ABSOLUTE_FLOOR,
    )?;
    if target.len() != basis.nrows() || !finite(target.iter().copied()) {
        return fail(
            Error::Shape,
            "coherent target must specify every incident port wave",
        );
    }
    basis
        .clone()
        .lu()
        .solve(&DVector::from_column_slice(target))
        .map(|x| x.as_slice().to_vec())
        .ok_or_else(|| PortError::new(Error::InvalidCoefficient, "singular matrix"))
}

/// `multiport.extract_scattering` result: one matrix per frequency.
#[derive(Clone, Debug, PartialEq)]
pub struct NortonScattering {
    pub s: Vec<DMatrix<C64>>,
    pub incident: Vec<DMatrix<C64>>,
    pub reflected: Vec<DMatrix<C64>>,
    pub current_into: Vec<DMatrix<C64>>,
    pub incident_condition: Vec<f64>,
    pub power_identity_absolute_error: f64,
}

/// `multiport.extract_scattering(voltage, source_current, resistances)`:
/// N independent Norton excitations with real shunts; arrays are
/// frequency x (port, source).
pub fn norton_extract_scattering(
    voltage: &[DMatrix<C64>],
    source_current: &[DMatrix<C64>],
    resistances: &[f64],
    condition_max: f64,
) -> Result<NortonScattering> {
    let p = resistances.len();
    if voltage.is_empty()
        || voltage.len() != source_current.len()
        || voltage
            .iter()
            .zip(source_current)
            .any(|(v, i)| v.shape() != (p, p) || i.shape() != (p, p))
    {
        return fail(
            Error::Shape,
            "Complete aligned voltage/current port matrices required",
        );
    }
    if voltage
        .iter()
        .chain(source_current)
        .any(|m| !finite(m.iter().copied()))
        || resistances.iter().any(|r| !r.is_finite() || *r <= 0.)
    {
        return fail(
            Error::InvalidCoefficient,
            "Finite spectra and positive resistances required",
        );
    }
    let mut out = NortonScattering {
        s: Vec::new(),
        incident: Vec::new(),
        reflected: Vec::new(),
        current_into: Vec::new(),
        incident_condition: Vec::new(),
        power_identity_absolute_error: 0.,
    };
    for (v, isrc) in voltage.iter().zip(source_current) {
        let inet = DMatrix::from_fn(p, p, |j, k| {
            isrc[(j, k)] - numpy_divide(v[(j, k)], C64::new(resistances[j], 0.))
        });
        let wave = |sign: f64| {
            DMatrix::from_fn(p, p, |j, k| {
                let r = resistances[j];
                let ri = real_times(r, inet[(j, k)]);
                let numerator = if sign > 0. {
                    v[(j, k)] + ri
                } else {
                    v[(j, k)] - ri
                };
                numpy_divide(numerator, C64::new(2. * r.sqrt(), 0.))
            })
        };
        let (a, b) = (wave(1.), wave(-1.));
        out.incident_condition
            .push(condition_number(&singular_values(&a)));
        out.incident.push(a);
        out.reflected.push(b);
        out.current_into.push(inet);
    }
    if out.incident_condition.iter().any(|c| *c > condition_max) {
        return fail(
            Error::InvalidCoefficient,
            "Incident basis ill-conditioned or rank deficient",
        );
    }
    for (f, v_f) in voltage.iter().enumerate() {
        out.s
            .push(right_solve(&out.incident[f], &out.reflected[f])?);
        for (k, (a, b)) in out.incident[f]
            .iter()
            .zip(out.reflected[f].iter())
            .enumerate()
        {
            let (v, i) = (v_f[k], out.current_into[f][k]);
            let power = a.norm().powi(2) - b.norm().powi(2);
            let real = v.re * i.re + v.im * i.im;
            out.power_identity_absolute_error =
                out.power_identity_absolute_error.max((power - real).abs());
        }
    }
    Ok(out)
}
