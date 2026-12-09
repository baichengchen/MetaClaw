//! Original measured half-power cuts and bounded axial peak refinement.
//! The bounded minimizer follows SciPy 1.17.1; retained notice is in
//! rust/third-party/SCIPY_BSD.txt and must accompany distributed binaries.
use crate::{distant_model::Screen, distant_screen::Precision};
use metaclaw_contracts::ApiError;
use num_complex::Complex64 as C;
use serde_json::{Value, json};
use std::collections::BTreeMap;
type Result<T> = std::result::Result<T, ApiError>;
fn invalid(e: impl std::fmt::Display) -> ApiError {
    ApiError::invalid(e.to_string())
}
fn require(v: bool, s: &str) -> Result<()> {
    if v { Ok(()) } else { Err(invalid(s)) }
}
pub fn power(v: &[C; 3]) -> f64 {
    v.iter().map(|c| c.norm_sqr()).sum()
}
pub fn half_power(coordinate: &[f64], power: &[f64]) -> Result<Value> {
    require(
        coordinate.len() == power.len()
            && !coordinate.is_empty()
            && coordinate.iter().chain(power).all(|v| v.is_finite()),
        "Invalid half-power samples",
    )?;
    require(
        coordinate.windows(2).all(|v| v[1] > v[0]),
        "Half-power coordinates must increase",
    )?;
    let mut index = 0;
    for i in 1..power.len() {
        if power[i] > power[index] {
            index = i;
        }
    }
    if index == 0 || index == coordinate.len() - 1 {
        return Ok(
            json!({"peak":coordinate[index],"index":index,"kind":"boundary_maximum","crossings":[null,null],"width":null}),
        );
    }
    let half = power[index] / 2.;
    let left = (0..index).rev().find(|i| power[*i] <= half);
    let right = (index + 1..power.len()).find(|i| power[*i] <= half);
    let crossing = |a: usize, b: usize| {
        coordinate[a] + (half - power[a]) * (coordinate[b] - coordinate[a]) / (power[b] - power[a])
    };
    let a = left.map(|i| crossing(i, i + 1));
    let b = right.map(|i| crossing(i - 1, i));
    Ok(
        json!({"peak":coordinate[index],"index":index,"kind":"interior_local_peak","crossings":[a,b],"width":a.zip(b).map(|(a,b)|b-a)}),
    )
}
#[derive(Clone, Copy, Debug)]
pub struct Minimum {
    pub x: f64,
    pub value: f64,
    pub evaluations: usize,
    pub converged: bool,
}
/// SciPy-compatible bounded Brent iterations, original 500-call limit and
/// explicit caller tolerance. No approximate replacement objective is fitted.
pub fn minimize(
    lower: f64,
    upper: f64,
    tolerance: f64,
    f: &mut dyn FnMut(f64) -> Result<f64>,
) -> Result<Minimum> {
    require(
        lower.is_finite()
            && upper.is_finite()
            && lower <= upper
            && tolerance.is_finite()
            && tolerance > 0.,
        "Invalid minimizer bounds/tolerance",
    )?;
    let sqrt_eps = (2.2e-16f64).sqrt();
    let golden_mean = 0.5 * (3. - 5f64.sqrt());
    let (mut a, mut b) = (lower, upper);
    let mut fulc = a + golden_mean * (b - a);
    let (mut nfc, mut xf) = (fulc, fulc);
    let (mut rat, mut e) = (0f64, 0f64);
    let mut fx = f(xf)?;
    let mut count = 1;
    require(fx.is_finite(), "Non-finite minimization objective")?;
    let (mut ffulc, mut fnfc) = (fx, fx);
    let mut xm = 0.5 * (a + b);
    let mut tol1 = sqrt_eps * xf.abs() + tolerance / 3.;
    let mut tol2 = 2. * tol1;
    let sign = |v: f64| if v < 0. { -1. } else { 1. };
    while (xf - xm).abs() > tol2 - 0.5 * (b - a) {
        let mut golden = true;
        if e.abs() > tol1 {
            golden = false;
            let r = (xf - nfc) * (fx - ffulc);
            let mut q = (xf - fulc) * (fx - fnfc);
            let mut p = (xf - fulc) * q - (xf - nfc) * r;
            q = 2. * (q - r);
            if q > 0. {
                p = -p;
            }
            q = q.abs();
            let r = e;
            e = rat;
            if p.abs() < (0.5 * q * r).abs() && p > q * (a - xf) && p < q * (b - xf) {
                rat = (p + 0.) / q;
                let x = xf + rat;
                if x - a < tol2 || b - x < tol2 {
                    rat = tol1 * sign(xm - xf);
                }
            } else {
                golden = true;
            }
        }
        if golden {
            e = if xf >= xm { a - xf } else { b - xf };
            rat = golden_mean * e;
        }
        let x = xf + sign(rat) * rat.abs().max(tol1);
        let fu = f(x)?;
        count += 1;
        require(fu.is_finite(), "Non-finite minimization objective")?;
        if fu <= fx {
            if x >= xf {
                a = xf;
            } else {
                b = xf;
            }
            fulc = nfc;
            ffulc = fnfc;
            nfc = xf;
            fnfc = fx;
            xf = x;
            fx = fu;
        } else {
            if x < xf {
                a = x;
            } else {
                b = x;
            }
            if fu <= fnfc || nfc == xf {
                fulc = nfc;
                ffulc = fnfc;
                nfc = x;
                fnfc = fu;
            } else if fu <= ffulc || fulc == xf || fulc == nfc {
                fulc = x;
                ffulc = fu;
            }
        }
        xm = 0.5 * (a + b);
        tol1 = sqrt_eps * xf.abs() + tolerance / 3.;
        tol2 = 2. * tol1;
        if count >= 500 {
            return Ok(Minimum {
                x: xf,
                value: fx,
                evaluations: count,
                converged: false,
            });
        }
    }
    Ok(Minimum {
        x: xf,
        value: fx,
        evaluations: count,
        converged: true,
    })
}
pub struct Measured {
    pub data: Value,
    pub fields: BTreeMap<String, Vec<[C; 3]>>,
    pub coordinates: BTreeMap<String, Vec<f64>>,
    pub dense_shape: Option<[usize; 2]>,
}
pub fn measured_case(
    screen: &Screen,
    target: [f64; 3],
    axial_coordinate: &[f64],
    extent: f64,
    step: f64,
    keep_dense: bool,
    check: &mut dyn FnMut() -> Result<()>,
) -> Result<Measured> {
    check()?;
    let points = axial_coordinate
        .iter()
        .map(|z| [target[0], target[1], *z])
        .collect::<Vec<_>>();
    let axial_field = screen.field(&points, check)?;
    let axial_power = axial_field.iter().map(power).collect::<Vec<_>>();
    let mut axial = half_power(axial_coordinate, &axial_power)?;
    if axial["kind"] == "interior_local_peak" {
        let i = axial["index"].as_u64().unwrap() as usize;
        let fit = minimize(
            axial_coordinate[i - 1],
            axial_coordinate[i + 1],
            1e-6,
            &mut |z| {
                check()?;
                Ok(-power(
                    &screen.field(&[[target[0], target[1], z]], check)?[0],
                ))
            },
        )?;
        axial["peak"] = json!(fit.x);
    }
    let plane = screen.plane(
        target[2],
        [target[0], target[1]],
        extent,
        step,
        1.,
        Precision::Complex128,
        check,
    )?;
    let n = plane.x.len();
    let powers = plane.fields.iter().map(power).collect::<Vec<_>>();
    let mut peak = 0;
    for i in 1..powers.len() {
        if powers[i] > powers[peak] {
            peak = i;
        }
    }
    let (iy, ix) = (peak / n, peak % n);
    let xcut = powers[iy * n..(iy + 1) * n].to_vec();
    let ycut = (0..n).map(|y| powers[y * n + ix]).collect::<Vec<_>>();
    let xwidth = half_power(&plane.x, &xcut)?;
    let ywidth = half_power(&plane.y, &ycut)?;
    let target_field = screen.field(&[target], check)?;
    let metrics = json!({"axial_peak_m":axial["peak"],"axial_peak_kind":axial["kind"],"transverse_peak_m":[plane.x[ix],plane.y[iy]],"axial_half_power_m":axial["crossings"],"axial_fwhm_m":axial["width"],"transverse_fwhm_m":[xwidth["width"],ywidth["width"]],"target_power":power(&target_field[0]),"identical_drive_improvement_dB":null});
    let size: [f64; 2] = serde_json::from_value(screen.lens["size_m"].clone()).map_err(invalid)?;
    let data = json!({"axial":{"coordinate_m":axial_coordinate,"power":axial_power},"transverse_x":{"coordinate_m":plane.x,"power":xcut},"transverse_y":{"coordinate_m":plane.y,"power":ycut},"metrics":metrics,"measurement":{"dense_plane_shape":[n,n],"dense_step_m":step,"surface_samples":screen.count,"linear_convolution_padded_shape":[plane.padded,plane.padded],"physical_surface_pitch_m":size.map(|v|v/screen.count as f64),"cut_reference":"Principal cuts through the measured target-plane maximum","axial_reference":"Direct probes along the requested target X/Y; not a global three-dimensional peak search","peak_refinement":"Bounded direct-integral optimization inside adjacent axial samples"}});
    let mut fields = BTreeMap::from([
        ("axial_E".into(), axial_field),
        (
            "transverse_x_E".into(),
            plane.fields[iy * n..(iy + 1) * n].to_vec(),
        ),
        (
            "transverse_y_E".into(),
            (0..n).map(|y| plane.fields[y * n + ix]).collect(),
        ),
        ("target_E".into(), target_field),
    ]);
    let mut coordinates = BTreeMap::new();
    if keep_dense {
        fields.insert("plane_E".into(), plane.fields);
        coordinates.insert("x_m".into(), plane.x);
        coordinates.insert("y_m".into(), plane.y);
    }
    Ok(Measured {
        data,
        fields,
        coordinates,
        dense_shape: keep_dense.then_some([n, n]),
    })
}
