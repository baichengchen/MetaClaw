//! Shared original eight-array RF payload and strict finite-window comparison.
//! Mode/device/owner admission is the caller's separate responsibility.
use crate::{application_output::divide, observe::Complex64 as C};
use serde_json::{Value, json};
pub fn validate(v: &Value) -> Result<(), String> {
    let f = v["frequencies_hz"]
        .as_array()
        .filter(|a| !a.is_empty() && a.len() <= 10001)
        .ok_or("RF frequency roster")?;
    let mut previous = 0.;
    for item in f {
        let x = item
            .as_f64()
            .filter(|x| x.is_finite() && *x > previous)
            .ok_or("ordered positive RF frequency")?;
        previous = x;
    }
    let pair = |v: &Value| {
        v.as_array().is_some_and(|a| {
            a.len() == 2 && a.iter().all(|x| x.as_f64().is_some_and(f64::is_finite))
        })
    };
    for name in ["voltage", "current", "source_voltage", "s11"] {
        if v[name]
            .as_array()
            .is_none_or(|a| a.len() != f.len() || !a.iter().all(pair))
        {
            return Err(format!("incomplete finite-window {name}"));
        }
    }
    let z = v["impedance_ohm"]
        .as_array()
        .filter(|a| a.len() == f.len())
        .ok_or("impedance roster")?;
    let p = v["impedance_pole"]
        .as_array()
        .filter(|a| a.len() == f.len())
        .ok_or("pole roster")?;
    for (z, p) in z.iter().zip(p) {
        if !match p.as_bool() {
            Some(true) => z.is_null(),
            Some(false) => pair(z),
            None => false,
        } {
            return Err("RF impedance/pole binding".into());
        }
    }
    if v["excitation_valid"]
        .as_array()
        .is_none_or(|a| a.len() != f.len() || a.iter().any(|v| *v != true))
    {
        return Err("invalid RF excitation".into());
    }
    Ok(())
}
pub fn from_spectrum(frequencies: &[f64], spectrum: &[C], z0: f64) -> Result<Value, String> {
    if spectrum.len() != 3 * frequencies.len() || !z0.is_finite() || z0 <= 0. {
        return Err("RF spectrum shape/reference".into());
    }
    let (mut v, mut i, mut s, mut reflection, mut impedance, mut poles) =
        (vec![], vec![], vec![], vec![], vec![], vec![]);
    for row in spectrum.as_chunks::<3>().0 {
        let (voltage, current, source) = (row[0], row[1], row[2]);
        if row.iter().any(|z| !z.re.is_finite() || !z.im.is_finite()) {
            return Err("nonfinite RF spectrum".into());
        }
        // Original antenna_observables uses complex magnitudes for this scale.
        let zi = C {
            re: z0 * current.re,
            im: z0 * current.im,
        };
        let scale = voltage.re.hypot(voltage.im).max(zi.re.hypot(zi.im));
        if !scale.is_finite() || scale <= 0. {
            return Err("invalid incident wave".into());
        }
        let vn = C {
            re: voltage.re / scale,
            im: voltage.im / scale,
        };
        let zn = C {
            re: zi.re / scale,
            im: zi.im / scale,
        };
        let r = divide(
            C {
                re: vn.re - zn.re,
                im: vn.im - zn.im,
            },
            C {
                re: vn.re + zn.re,
                im: vn.im + zn.im,
            },
        )
        .map_err(str::to_owned)?;
        let pole = current.re == 0. && current.im == 0.;
        let z = if pole {
            Value::Null
        } else {
            let z = divide(voltage, current).map_err(str::to_owned)?;
            json!([z.re, z.im])
        };
        v.push([voltage.re, voltage.im]);
        i.push([current.re, current.im]);
        s.push([source.re, source.im]);
        reflection.push([r.re, r.im]);
        impedance.push(z);
        poles.push(pole);
    }
    let result = json!({"frequencies_hz":frequencies,"voltage":v,"current":i,"source_voltage":s,"s11":reflection,"impedance_ohm":impedance,"impedance_pole":poles,"excitation_valid":vec![true;frequencies.len()]});
    validate(&result)?;
    Ok(result)
}
pub fn compare(reference: &Value, candidate: &Value) -> Result<Value, String> {
    validate(reference)?;
    validate(candidate)?;
    if reference["frequencies_hz"] != candidate["frequencies_hz"] {
        return Err("qualification RF rosters differ".into());
    }
    let difference = |a: &Value, b: &Value| {
        (a[0].as_f64().unwrap() - b[0].as_f64().unwrap())
            .hypot(a[1].as_f64().unwrap() - b[1].as_f64().unwrap())
    };
    let error = reference["s11"]
        .as_array()
        .unwrap()
        .iter()
        .zip(candidate["s11"].as_array().unwrap())
        .map(|(a, b)| difference(a, b))
        .fold(0., f64::max);
    let poles = reference["impedance_pole"] == candidate["impedance_pole"];
    let mut zdiff: Option<f64> = None;
    for (a, b) in reference["impedance_ohm"]
        .as_array()
        .unwrap()
        .iter()
        .zip(candidate["impedance_ohm"].as_array().unwrap())
    {
        if !a.is_null() && !b.is_null() {
            zdiff = Some(zdiff.unwrap_or(0.).max(difference(a, b)));
        }
    }
    if !error.is_finite() || zdiff.is_some_and(|x| !x.is_finite()) {
        return Err("qualification error overflow".into());
    }
    Ok(
        json!({"maximum_complex_s11_error":error,"maximum_complex_s11_limit":0.0025,
        "pole_mask_match":poles,"all_s11_finite":true,"all_zin_finite_or_flagged_pole":true,"spectral_admission_passed":true,
        "passed":error<=0.0025 && poles,"zin_maximum_absolute_error_ohm":zdiff,"zin_acceptance_limit":null,
        "reference_kind":super::window_evidence::RESPONSE_KIND,"physical_convergence":"not_established","mathematical_certificate":false}),
    )
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn open_short_tiny_and_strict_s_gate_preserve_original_contract() {
        let a = from_spectrum(
            &[1., 2., 3.],
            &[
                C { re: 1., im: 0. },
                C { re: 0., im: 0. },
                C { re: 1., im: 0. },
                C { re: 0., im: 0. },
                C { re: 1., im: 0. },
                C { re: 50., im: 0. },
                C {
                    re: 50e-200,
                    im: 0.,
                },
                C { re: 1e-200, im: 0. },
                C {
                    re: 100e-200,
                    im: 0.,
                },
            ],
            50.,
        )
        .unwrap();
        assert_eq!(a["impedance_pole"], json!([true, false, false]));
        assert_eq!(a["s11"], json!([[1., 0.], [-1., 0.], [0., 0.]]));
        let mut b = a.clone();
        b["s11"][2][0] = json!(0.00250000001);
        assert_eq!(compare(&a, &b).unwrap()["passed"], false);
        b["s11"][2][0] = json!(0.0025);
        assert_eq!(compare(&a, &b).unwrap()["passed"], true);
        b["impedance_pole"][0] = json!(false);
        assert!(validate(&b).is_err());
        assert!(
            from_spectrum(
                &[1.],
                &[C { re: 50., im: 0. }, C { re: -1., im: 0. }, C::default()],
                50.
            )
            .is_err()
        );
    }
}
