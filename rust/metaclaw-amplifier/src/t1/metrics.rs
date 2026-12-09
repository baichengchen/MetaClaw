//! Original T1 metrics. Search uses exact ranks; reporting tolerances never steer it.
use super::protocol::{BAND, FREQUENCIES, GUARD, closed, finite};
use crate::Result;
use nalgebra::Matrix2;
use num_complex::Complex64 as C;
use serde_json::{Value, json};
pub const SCOPE: &str = "Sampled mu and mu-prime at 14 fixture-conditional frequencies. Every sample uses fixed series resistance from Q=13 at 60 GHz, ideal bias tees and numerical return/substrate fixtures. Not all-frequency, internal-mode, large-signal or physical stability evidence.";
const BAND_KEYS: &[&str] = &[
    "frequency_Hz",
    "transducer_gain_dB",
    "s11_dB",
    "s22_dB",
    "mu",
    "mu_prime",
    "K",
    "delta_magnitude",
    "stability_defined",
];
const GUARD_KEYS: &[&str] = &[
    "frequency_Hz",
    "mu",
    "mu_prime",
    "K",
    "delta_magnitude",
    "stability_defined",
];
pub fn close(a: f64, b: f64) -> bool {
    (a - b).abs() <= 1e-12 * a.abs().max(b.abs()).max(1.)
}
fn optional(v: &Value) -> Result<Option<f64>> {
    if v.is_null() {
        Ok(None)
    } else {
        finite(v).map(Some)
    }
}
pub fn network(v: &Value) -> Result<Vec<Matrix2<C>>> {
    let a = v
        .as_array()
        .filter(|a| a.len() == 14)
        .ok_or("Complete 14-frequency network required")?;
    a.iter()
        .map(|m| {
            let rows = m
                .as_array()
                .filter(|a| a.len() == 2)
                .ok_or("2x2 network required")?;
            let mut out = Matrix2::zeros();
            for (r, row) in rows.iter().enumerate() {
                for (c, z) in row
                    .as_array()
                    .filter(|a| a.len() == 2)
                    .ok_or("2x2 network required")?
                    .iter()
                    .enumerate()
                {
                    closed(z, &["re", "im"])?;
                    // Original trial transport requires floating scalars rather than integer substitutes.
                    if !z["re"].is_f64() || !z["im"].is_f64() {
                        return Err("Complex network entries require re/im floats".into());
                    }
                    out[(r, c)] = C::new(finite(&z["re"])?, finite(&z["im"])?);
                }
            }
            Ok(out)
        })
        .collect()
}
pub fn transport(s: &[Matrix2<C>]) -> Result<Value> {
    let v = json!(
        s.iter()
            .map(|m| (0..2)
                .map(|r| (0..2)
                    .map(|c| crate::validation::complex(m[(r, c)]))
                    .collect::<Vec<_>>())
                .collect::<Vec<_>>())
            .collect::<Vec<_>>()
    );
    network(&v)?;
    Ok(v)
}
fn row(f: u64, s: &Matrix2<C>) -> Result<Value> {
    if s.iter().any(|z| !z.re.is_finite() || !z.im.is_finite()) {
        return Err("Nonfinite two-port network".into());
    }
    let (a, b, c, d) = (s[(0, 0)], s[(0, 1)], s[(1, 0)], s[(1, 1)]);
    let delta = a * d - b * c;
    let product = (b * c).norm();
    let ratio = |n: f64, d: f64| -> Result<Value> {
        if d <= 1e-15 {
            Ok(Value::Null)
        } else {
            let q = n / d;
            if !q.is_finite() {
                return Err("Nonfinite stability ratio".into());
            }
            Ok(json!(q))
        }
    };
    // Keep the original abs(z)**2 order instead of substituting re*re+im*im.
    let mu = ratio(
        1. - a.norm().powi(2),
        (d - delta * a.conj()).norm() + product,
    )?;
    let mup = ratio(
        1. - d.norm().powi(2),
        (a - delta * d.conj()).norm() + product,
    )?;
    let k = ratio(
        1. - a.norm().powi(2) - d.norm().powi(2) + delta.norm().powi(2),
        2. * product,
    )?;
    let db = |z: C| 20. * z.norm().max(1e-15).log10();
    let mut row = json!({"frequency_Hz":f,"transducer_gain_dB":db(c),"s11_dB":db(a),"s22_dB":db(d),"mu":mu,"mu_prime":mup,"K":k,"delta_magnitude":delta.norm(),"stability_defined":!mu.is_null() && !mup.is_null()});
    if !BAND.contains(&f) {
        for k in ["transducer_gain_dB", "s11_dB", "s22_dB"] {
            row.as_object_mut().unwrap().remove(k);
        }
    }
    Ok(row)
}
pub fn from_network(s: &[Matrix2<C>], pdc: f64) -> Result<Value> {
    if s.len() != 14 || !pdc.is_finite() || pdc < 0. {
        return Err("Complete T1 network and nonnegative finite DC power required".into());
    }
    let rows = FREQUENCIES
        .into_iter()
        .zip(s)
        .map(|(f, s)| row(f, s))
        .collect::<Result<Vec<_>>>()?;
    let band = rows
        .iter()
        .filter(|r| BAND.contains(&r["frequency_Hz"].as_u64().unwrap()))
        .cloned()
        .collect::<Vec<_>>();
    let guard = rows
        .into_iter()
        .filter(|r| GUARD.contains(&r["frequency_Hz"].as_u64().unwrap()))
        .collect::<Vec<_>>();
    derive(&band, &guard, pdc)
}
fn derive(band: &[Value], guard: &[Value], pdc: f64) -> Result<Value> {
    let mut terms = vec![];
    let mut defined = true;
    for (group, rows) in [band, guard].into_iter().enumerate() {
        for row in rows {
            if group == 0 {
                terms.extend([
                    (10. - finite(&row["transducer_gain_dB"])?).max(0.),
                    (finite(&row["s11_dB"])? + 10.).max(0.),
                    (finite(&row["s22_dB"])? + 10.).max(0.),
                ]);
            }
            for key in ["mu", "mu_prime"] {
                match optional(&row[key])? {
                    Some(v) => terms.push((1.05 - v).max(0.) / 0.05),
                    None => defined = false,
                }
            }
        }
    }
    terms.push((pdc - 0.04).max(0.) / 0.04);
    if terms.iter().any(|v| !v.is_finite()) {
        return Err("Nonfinite normalized metric".into());
    }
    let worst = terms.iter().copied().fold(0., f64::max);
    let mean = terms.iter().map(|x| x * x).sum::<f64>() / terms.len() as f64;
    if !mean.is_finite() {
        return Err("Nonfinite aggregate violation".into());
    }
    let min = |rows: &[Value], key: &str| -> Result<Value> {
        let mut out = f64::INFINITY;
        for row in rows {
            match optional(&row[key])? {
                Some(v) => out = out.min(v),
                None => return Ok(Value::Null),
            }
        }
        Ok(json!(out))
    };
    let max = |key: &str| -> Result<f64> {
        band.iter()
            .map(|r| finite(&r[key]))
            .try_fold(f64::NEG_INFINITY, |a, b| Ok(a.max(b?)))
    };
    Ok(
        json!({"band":band,"guard":guard,"Pdc_W":pdc,"min_band_gain_dB":min(band,"transducer_gain_dB")?,"worst_s11_dB":max("s11_dB")?,"worst_s22_dB":max("s22_dB")?,"min_mu_band":min(band,"mu")?,"min_mu_prime_band":min(band,"mu_prime")?,"min_mu_guard":min(guard,"mu")?,"min_mu_prime_guard":min(guard,"mu_prime")?,"stability_defined":defined,"feasible":defined && worst==0.,"worst_normalized_violation":worst,"mean_squared_normalized_violation":mean,"violation_terms":terms.len(),"guard_rule":"fixture_conditional_screen","stability_scope":SCOPE}),
    )
}
pub fn recheck(v: &Value) -> Result<Value> {
    let (band, guard) = (
        v["band"].as_array().ok_or("Band rows required")?,
        v["guard"].as_array().ok_or("Guard rows required")?,
    );
    for (rows, frequencies, keys) in [
        (band, BAND.as_slice(), BAND_KEYS),
        (guard, GUARD.as_slice(), GUARD_KEYS),
    ] {
        if rows.len() != frequencies.len() {
            return Err("Stored metric frequency roster differs".into());
        }
        for (r, f) in rows.iter().zip(frequencies) {
            closed(r, keys)?;
            if finite(&r["frequency_Hz"])? != *f as f64 {
                return Err("Stored metric frequency roster differs".into());
            }
            for key in &keys[1..keys.len() - 1] {
                if ["mu", "mu_prime", "K"].contains(key) {
                    optional(&r[*key])?;
                } else {
                    finite(&r[*key])?;
                }
            }
            if r["stability_defined"] != json!(!r["mu"].is_null() && !r["mu_prime"].is_null()) {
                return Err("Stored stability flag differs from its mu values".into());
            }
        }
    }
    let expected = derive(band, guard, finite(&v["Pdc_W"])?)?;
    let expected = expected.as_object().unwrap();
    if v.as_object().is_none_or(|v| v.len() != expected.len()) {
        return Err("Unexpected T1 metric fields".into());
    }
    for (k, e) in expected {
        let okay = if e.is_f64() {
            finite(&v[k]).is_ok_and(|n| close(n, e.as_f64().unwrap()))
        } else {
            v[k] == *e
        };
        if !okay {
            return Err(format!(
                "Stored metric {k} differs from its re-derived value"
            ));
        }
    }
    Ok(json!(expected))
}
pub fn classify(violations: &Value, m: &Value) -> Result<&'static str> {
    let v = violations
        .as_array()
        .ok_or("Operating-point violations require strings")?;
    if v.iter().any(|v| !v.is_string()) {
        return Err("Operating-point violations require strings".into());
    }
    Ok(if !v.is_empty() {
        "model_limit_violation"
    } else if m["stability_defined"] != true {
        "stability_undefined"
    } else {
        "completed"
    })
}
pub fn rank(m: &Value) -> Result<Value> {
    let m = recheck(m)?;
    if m["stability_defined"] != true {
        return Err("Undefined stability cannot be ranked".into());
    }
    Ok(if m["feasible"] == true {
        json!([0, 0.0, 0.0, -finite(&m["min_band_gain_dB"])?, m["Pdc_W"]])
    } else {
        json!([
            1,
            m["worst_normalized_violation"],
            m["mean_squared_normalized_violation"],
            0.0,
            m["Pdc_W"]
        ])
    })
}
pub fn verdict(a: Option<&[f64; 5]>, b: Option<&[f64; 5]>) -> Result<&'static str> {
    let (a, b) = match (a, b) {
        (None, None) => return Ok("tie"),
        (None, Some(_)) => return Ok("second_better"),
        (Some(_), None) => return Ok("first_better"),
        (Some(a), Some(b)) => (a, b),
    };
    if a.iter().chain(b).any(|v| !v.is_finite()) {
        return Err("Finite rank required".into());
    }
    let better = |yes| if yes { "first_better" } else { "second_better" };
    if a[0] != b[0] {
        return Ok(better(a[0] < b[0]));
    }
    if a[0] == 0. {
        if (a[3] - b[3]).abs() > 0.05 {
            return Ok(better(a[3] < b[3]));
        }
    } else {
        for i in [1, 2] {
            if (a[i] - b[i]).abs() > 0.02 {
                return Ok(better(a[i] < b[i]));
            }
        }
    }
    Ok(if (a[4] - b[4]).abs() > 1e-4 {
        better(a[4] < b[4])
    } else {
        "tie"
    })
}
