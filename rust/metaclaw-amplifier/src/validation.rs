//! Original RMS power-wave and frequency-local compact-model checks.
use crate::Result;
use nalgebra::Matrix2;
use num_complex::Complex64 as C;
use serde_json::{Value, json};
pub fn complex(z: C) -> Value {
    json!({"re":z.re,"im":z.im})
}
pub fn matrix(v: &Matrix2<C>, i: &Matrix2<C>) -> Result<Matrix2<C>> {
    if v.iter()
        .chain(i.iter())
        .any(|z| !z.re.is_finite() || !z.im.is_finite())
    {
        return Err("Nonfinite native port vectors".into());
    }
    let a = (v + i.scale(50.)).scale(1. / (2. * 50f64.sqrt()));
    let b = (v - i.scale(50.)).scale(1. / (2. * 50f64.sqrt()));
    let singular = a.svd(false, false).singular_values;
    let lo = singular[0].min(singular[1]);
    let hi = singular[0].max(singular[1]);
    if lo == 0. || hi / lo > 1e10 {
        return Err("Singular or ill-conditioned incident-wave basis".into());
    }
    let result = a
        .transpose()
        .lu()
        .solve(&b.transpose())
        .ok_or("Incident-wave basis is singular")?
        .transpose();
    if result
        .iter()
        .any(|z| !z.re.is_finite() || !z.im.is_finite())
    {
        return Err("Nonfinite native two-port result".into());
    }
    Ok(result)
}
pub fn stability(matrices: &[Matrix2<C>]) -> Value {
    let mut k = vec![];
    let mut delta = vec![];
    let mut stable = vec![];
    for s in matrices {
        let d = s[(0, 0)] * s[(1, 1)] - s[(0, 1)] * s[(1, 0)];
        let denominator = 2. * (s[(0, 1)] * s[(1, 0)]).norm();
        let numerator = 1. - s[(0, 0)].norm_sqr() - s[(1, 1)].norm_sqr() + d.norm_sqr();
        let value = if denominator > 1e-15 {
            Some(numerator / denominator)
        } else {
            None
        };
        k.push(value);
        delta.push(d.norm());
        stable.push(value.is_some_and(|x| x > 1. && d.norm() < 1.));
    }
    json!({"k_factor":k,"delta_magnitude":delta,"unconditionally_stable":stable,"stability_scope":"Frequency-local linearized two-port condition K>1 and |Delta|<1; not large-signal stability."})
}
pub fn limits(vbe: f64, vce: f64, current: f64) -> Result<Vec<String>> {
    if [vbe, vce, current].iter().any(|v| !v.is_finite()) {
        return Err("Nonfinite transistor operating point".into());
    }
    let mut out = vec![];
    if !(0.65..=0.96).contains(&vbe) {
        out.push("VBE outside stated model-valid interval 0.65–0.96 V".into());
    }
    if !(0.4..=1.6).contains(&vce) {
        out.push("VCE outside admitted 0.4–1.6 V interval (1.6 V stated maximum)".into());
    }
    if !(0. ..0.003 * 10.).contains(&current) {
        out.push("Collector current outside stated model limit 0–3 mA/finger".into());
    }
    Ok(out)
}
