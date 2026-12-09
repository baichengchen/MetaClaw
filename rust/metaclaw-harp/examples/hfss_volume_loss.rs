//! Independent saved-field dielectric absorption diagnostic; no solver or fitted scale.
use metaclaw_harp::physical::EPS0;
use serde_json::{Value, json};
const P: f64 = 1.2491352416666667e-3;
const HEIGHTS: [f64; 4] = [0.001, 0.0015, 0.002, 0.0025];
fn scalar(v: &Value) -> Result<f64, String> {
    v.as_f64()
        .filter(|x| x.is_finite())
        .ok_or("nonfinite/missing scalar".into())
}
fn loss_density(e: [[f64; 2]; 3], f: f64, er: f64, td: f64) -> Result<f64, String> {
    if ![f, er, td].iter().all(|x| x.is_finite() && *x > 0.)
        || e.iter().flatten().any(|x| !x.is_finite())
    {
        return Err("invalid field/material".into());
    }
    let norm = e.iter().flatten().fold(0.0_f64, |a, b| a.hypot(*b));
    let value = core::f64::consts::PI * f * EPS0 * er * td * norm * norm;
    if !value.is_finite() {
        return Err("power overflow".into());
    }
    Ok(value)
}
fn point(cell: usize, x: usize, y: usize, z: usize, n: usize) -> [f64; 3] {
    [
        (cell % 2) as f64 * P - P + (x as f64 + 0.5) * P / n as f64,
        (cell / 2) as f64 * P - P + (y as f64 + 0.5) * P / n as f64,
        (z as f64 + 0.5) * HEIGHTS[cell] / n as f64,
    ]
}
fn integrate(r: &Value) -> Result<Value, String> {
    if r["schema"] != "metaclaw.hfss.pla-volume-fields/1"
        || r["frequency_hz"] != 60e9
        || r["phasor_convention"] != "exp(+i omega t)"
        || r["field_kind"] != "total"
        || r["electric_units"] != "V/m"
        || r["amplitude_convention"] != "peak"
        || r["epsilon_r"] != 2.57
        || r["loss_tangent"] != 0.015
        || r["pitch_m"] != P
        || r["heights_m"] != json!(HEIGHTS)
    {
        return Err("frozen geometry/material/field convention mismatch".into());
    }
    let n = r["subdivisions"]
        .as_u64()
        .filter(|x| [8, 12, 16].contains(x))
        .ok_or("subdivision ladder mismatch")? as usize;
    let count = 4 * n * n * n;
    let points = r["points_m"]
        .as_array()
        .filter(|a| a.len() == count)
        .ok_or("point count mismatch")?;
    let fields = r["E_ri"]
        .as_array()
        .filter(|a| a.len() == count)
        .ok_or("field count mismatch")?;
    let mut powers = [0.; 4];
    let mut index = 0;
    for cell in 0..4 {
        let dv = P * P * HEIGHTS[cell] / (n * n * n) as f64;
        let mut correction = 0.;
        for x in 0..n {
            for y in 0..n {
                for z in 0..n {
                    let expected = point(cell, x, y, z, n);
                    let p = points[index]
                        .as_array()
                        .filter(|a| a.len() == 3)
                        .ok_or("invalid point")?;
                    for k in 0..3 {
                        if (scalar(&p[k])? - expected[k]).abs() > 1e-14 {
                            return Err(format!("roster mismatch at {index}"));
                        }
                    }
                    let a = fields[index]
                        .as_array()
                        .filter(|a| a.len() == 3)
                        .ok_or("invalid E vector")?;
                    let mut e = [[0.; 2]; 3];
                    for c in 0..3 {
                        let v = a[c]
                            .as_array()
                            .filter(|a| a.len() == 2)
                            .ok_or("invalid complex E")?;
                        e[c] = [scalar(&v[0])?, scalar(&v[1])?];
                    }
                    let term = loss_density(e, 60e9, 2.57, 0.015)? * dv - correction;
                    let sum = powers[cell] + term;
                    correction = (sum - powers[cell]) - term;
                    powers[cell] = sum;
                    index += 1;
                }
            }
        }
    }
    let total = powers.iter().sum::<f64>();
    let native = scalar(&r["native_absorption_w"])?;
    if native <= 0. || !total.is_finite() {
        return Err("invalid integrated/native power".into());
    }
    Ok(
        json!({"schema":"metaclaw.hfss.independent-volume-loss/1","input_source":r["source"],"subdivisions":n,"sample_count":count,"frequency_hz":60e9,"epsilon_r":2.57,"loss_tangent":0.015,"epsilon0_F_m":EPS0,"formula":"omega*epsilon0*epsilon_r*tan_delta/2 * integral(sum complex E component modulus squared) dV","normalization":"TOTAL peak SI E, midpoint volume quadrature, no scale or phase fit","cell_order":"j outer,i inner; then x,y,z fastest","cell_absorption_w":powers,"independent_absorption_w":total,"native_absorption_w":native,"relative_native_difference":(total-native).abs()/native,"overall_physical_qualification_passed":false,"limitations":["Saved fields may have finite-element discretization/interpolation error","Midpoint ladder convergence and independent flux closure required"]}),
    )
}
fn main() -> Result<(), Box<dyn std::error::Error>> {
    let path = std::env::args()
        .nth(1)
        .ok_or("saved volume field JSON required")?;
    if std::fs::metadata(&path)?.len() > 16 * 1024 * 1024 {
        return Err("input exceeds unchanged16MiB cap".into());
    }
    let text = std::fs::read_to_string(&path)?;
    let r: Value = serde_json::from_str(text.trim_start_matches('\u{feff}'))?;
    let mut out = integrate(&r)?;
    if std::env::args().nth(2).as_deref() == Some("--verified-plane-extinction") {
        add_extinction(&r, &mut out)?;
    }
    out["input_receipt"] = json!(path);
    println!("{out}");
    Ok(())
}
#[cfg(test)]
mod tests {
    use super::*;
    fn fixture(n: usize) -> Value {
        let mut points = Vec::new();
        let mut fields = Vec::new();
        for c in 0..4 {
            for x in 0..n {
                for y in 0..n {
                    for z in 0..n {
                        points.push(point(c, x, y, z, n));
                        fields.push([[1., 2.], [3., 4.], [5., 6.]]);
                    }
                }
            }
        }
        json!({"schema":"metaclaw.hfss.pla-volume-fields/1","frequency_hz":60e9,"phasor_convention":"exp(+i omega t)","field_kind":"total","electric_units":"V/m","amplitude_convention":"peak","epsilon_r":2.57,"loss_tangent":0.015,"pitch_m":P,"heights_m":HEIGHTS,"subdivisions":n,"points_m":points,"E_ri":fields,"native_absorption_w":1.})
    }
    #[test]
    fn constant_field_all_levels() {
        let expected = core::f64::consts::PI
            * 60e9
            * EPS0
            * 2.57
            * 0.015
            * 91.
            * P
            * P
            * HEIGHTS.iter().sum::<f64>();
        for n in [8, 12, 16] {
            let out = integrate(&fixture(n)).unwrap();
            assert!(
                (out["independent_absorption_w"].as_f64().unwrap() / expected - 1.).abs() < 1e-14
            );
        }
    }
    #[test]
    fn units_roster_nonfinite_refused() {
        let mut r = fixture(8);
        r["electric_units"] = json!("mV/m");
        assert!(integrate(&r).is_err());
        r["electric_units"] = json!("V/m");
        r["points_m"][0][0] = json!(1.);
        assert!(integrate(&r).is_err());
        assert!(loss_density([[f64::INFINITY, 0.]; 3], 60e9, 2.57, 0.015).is_err());
        assert!(loss_density([[1e308, 0.]; 3], 60e9, 2.57, 0.015).is_err());
    }
}

fn extinction_density(ex: [f64; 2], z: f64) -> Result<f64, String> {
    use rustfft::num_complex::Complex64 as C;
    if ex.iter().any(|v| !v.is_finite()) || !z.is_finite() {
        return Err("nonfinite extinction input".into());
    }
    let omega = 2. * core::f64::consts::PI * 60e9;
    let chi = C::new(2.57 - 1., -2.57 * 0.015);
    let current = C::new(0., omega * EPS0) * chi * C::new(ex[0], ex[1]);
    let incident_conjugate = C::from_polar(1., omega / 299792458. * z);
    let result = 0.5 * (current * incident_conjugate).re;
    if !result.is_finite() {
        return Err("extinction overflow".into());
    }
    Ok(result)
}
fn add_extinction(r: &Value, out: &mut Value) -> Result<(), String> {
    // integrate() has already validated the exact full roster, material and SI convention.
    let n = r["subdivisions"].as_u64().ok_or("missing subdivision")? as usize;
    let points = r["points_m"].as_array().ok_or("missing points")?;
    let fields = r["E_ri"].as_array().ok_or("missing fields")?;
    let mut powers = [0.; 4];
    let mut correction = [0.; 4];
    for (index, p) in points.iter().enumerate() {
        let cell = index / (n * n * n);
        let dv = P * P * HEIGHTS[cell] / (n * n * n) as f64;
        let ex = [scalar(&fields[index][0][0])?, scalar(&fields[index][0][1])?];
        let term = extinction_density(ex, scalar(&p[2])?)? * dv - correction[cell];
        let sum = powers[cell] + term;
        correction[cell] = (sum - powers[cell]) - term;
        powers[cell] = sum;
    }
    let total = powers.iter().sum::<f64>();
    if !total.is_finite() {
        return Err("extinction sum overflow".into());
    }
    out["extinction_diagnostic"] = json!({"cell_extinction_w":powers,"extinction_w":total,"extinction_minus_absorption_w":total-scalar(&out["independent_absorption_w"])?,"formula":"0.5 Re integral Jpol dot conj(Einc) dV; Jpol=i*omega*epsilon0*((epsilon_r-1)-i*epsilon_r*tan_delta)*Etotal","phasor_convention":"exp(+i omega t)","incident_Ex":"exp(-i*2*pi*60GHz*z/c) V/m; +z, origin0, unit peak amplitude","source_verification":"explicit caller flag; verify native source before invocation","source_provenance":r["source_provenance"],"physical_qualification_passed":false});
    Ok(())
}
#[cfg(test)]
mod extinction_tests {
    use super::*;
    #[test]
    fn plane_and_constant_field_conventions() {
        let omega = 2. * core::f64::consts::PI * 60e9;
        let conductive = 0.5 * omega * EPS0 * 2.57 * 0.015;
        assert!((extinction_density([1., 0.], 0.).unwrap() / conductive - 1.).abs() < 1e-14);
        let reactive = -0.5 * omega * EPS0 * (2.57 - 1.);
        assert!((extinction_density([0., 1.], 0.).unwrap() / reactive - 1.).abs() < 1e-14);
        for z in [-0.005, 0., 0.0007, 0.0025] {
            let phase = omega / 299792458. * z;
            assert!(
                (extinction_density([phase.cos(), -phase.sin()], z).unwrap() / conductive - 1.)
                    .abs()
                    < 1e-13
            );
            let analytic =
                0.5 * omega * EPS0 * (2.57 * 0.015 * phase.cos() - (2.57 - 1.) * phase.sin());
            assert!((extinction_density([1., 0.], z).unwrap() - analytic).abs() < 1e-12);
        }
        assert!(extinction_density([f64::NAN, 0.], 0.).is_err());
    }
}
