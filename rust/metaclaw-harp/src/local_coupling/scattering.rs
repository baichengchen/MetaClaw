//! RMS power-wave helpers consumed by local reduction qualification. These are
//! the `ports.py` equations used by `reduction.py` and
//! `reduction_embedding.py`; they identify no physical RF terminal.
use super::dense::{C64, CDense, LocalError, LocalResult};

pub const PORT_CONDITION_LIMIT: f64 = 1e10;
pub const SOURCE_ABSOLUTE_FLOOR: f64 = 1e-12;

/// `S = ((I + Yn)^T \ (I - Yn)^T)^T`, `Yn = sqrt(R) Y sqrt(R)`.
pub fn admittance_to_scattering(y: &CDense, reference_ohms: &[f64]) -> LocalResult<CDense> {
    let n = y.rows;
    if y.cols != n || !y.is_finite() {
        return Err(LocalError::Value(
            "admittance must be a finite square full-port matrix",
        ));
    }
    let r = broadcast(reference_ohms, n)?;
    let mut plus = CDense::zeros(n, n);
    let mut minus = CDense::zeros(n, n);
    for i in 0..n {
        for j in 0..n {
            let yn = C64::new(r[i].sqrt(), 0.) * y.get(i, j) * r[j].sqrt();
            let eye = if i == j { 1. } else { 0. };
            plus.data[i * n + j] = C64::new(eye, 0.) + yn;
            minus.data[i * n + j] = C64::new(eye, 0.) - yn;
        }
    }
    Ok(plus.transpose().solve(&minus.transpose())?.transpose())
}

fn broadcast(reference: &[f64], n: usize) -> LocalResult<Vec<f64>> {
    let r = match reference.len() {
        1 => vec![reference[0]; n],
        len if len == n => reference.to_vec(),
        _ => return Err(LocalError::Value("reference resistance does not broadcast")),
    };
    if r.iter().any(|x| !x.is_finite() || *x <= 0.) {
        return Err(LocalError::Value(
            "real positive reference resistance required",
        ));
    }
    Ok(r)
}

/// Port-first RMS waves `a=(v+Ri)/(2 sqrt R)`, `b=(v-Ri)/(2 sqrt R)`.
pub fn power_waves(
    voltage: &CDense,
    current_entering: &CDense,
    reference_ohms: &[f64],
) -> LocalResult<(CDense, CDense)> {
    if voltage.rows != current_entering.rows
        || voltage.cols != current_entering.cols
        || !voltage.is_finite()
        || !current_entering.is_finite()
    {
        return Err(LocalError::Value(
            "finite voltage/current arrays must have identical port-first shape",
        ));
    }
    let r = broadcast(reference_ohms, voltage.rows)?;
    let mut a = CDense::zeros(voltage.rows, voltage.cols);
    let mut b = a.clone();
    for i in 0..voltage.rows {
        let root = r[i].sqrt();
        for j in 0..voltage.cols {
            let v = voltage.get(i, j);
            let ri = current_entering.get(i, j) * r[i];
            a.data[i * voltage.cols + j] = (v + ri) / (2. * root);
            b.data[i * voltage.cols + j] = (v - ri) / (2. * root);
        }
    }
    Ok((a, b))
}

/// `S A = B` for one full independent excitation basis; returns S and the
/// incident singular-value condition.
pub fn extract_scattering(incident: &CDense, reflected: &CDense) -> LocalResult<(CDense, f64)> {
    let n = incident.rows;
    if incident.cols != n || reflected.rows != n || reflected.cols != n {
        return Err(LocalError::Value(
            "one full square independent excitation basis is required",
        ));
    }
    if !incident.is_finite() || !reflected.is_finite() {
        return Err(LocalError::Value("nonfinite port basis"));
    }
    let singular = incident.singular_values()?;
    let smallest = *singular.last().unwrap_or(&0.);
    if smallest <= SOURCE_ABSOLUTE_FLOOR {
        return Err(LocalError::Value(
            "incident source basis is rank deficient or below spectral floor",
        ));
    }
    let condition = singular[0] / smallest;
    if condition > PORT_CONDITION_LIMIT {
        return Err(LocalError::Value(
            "incident source basis condition exceeds admission",
        ));
    }
    let s = incident
        .transpose()
        .solve(&reflected.transpose())?
        .transpose();
    Ok((s, condition))
}
