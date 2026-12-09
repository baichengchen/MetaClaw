use super::*;
fn microstrip(w: f64, h: f64, er: f64, t: f64, f: f64) -> Value {
    let w = w / 1000.;
    let h = h / 1000.;
    let t = t / 1000.;
    let u = w / h;
    let u = if t > 0. {
        u + (t / PI)
            * (1.
                + (4. * std::f64::consts::E
                    / ((t / h).powi(2) + (t / (w * PI + 1.1 * t * PI)).powi(2)).sqrt())
                .ln())
            / h
    } else {
        u
    };
    let a = 1.
        + (1. / 49.) * ((u.powi(4) + (u / 52.).powi(2)) / (u.powi(4) + 0.432)).ln()
        + (1. / 18.7) * (1. + (u / 18.1).powi(3)).ln();
    let b = 0.564 * ((er - 0.9) / (er + 3.)).powf(0.053);
    let effective = (er + 1.) / 2. + (er - 1.) / 2. * (1. + 10. / u).powf(-a * b);
    let fu = 6. + (2. * PI - 6.) * (-(30.666 / u).powf(0.7528)).exp();
    let z =
        (376.73 / (2. * PI * effective.sqrt())) * (fu / u + (1. + (2. / u).powi(2)).sqrt()).ln();
    let wl = C0 / (f * 1e9 * effective.sqrt());
    let rs = (PI * f * 1e9 * MU0 / 5.8e7).sqrt();
    let ac = rs / (z * w);
    let ad = if er > 1. {
        PI * f * 1e9 * effective.sqrt() * 0.02 / C0
            * (er / effective)
            * ((effective - 1.) / (er - 1.))
    } else {
        0.
    };
    json!({"Z0_ohm":r(z,2),"eps_eff":r(effective,4),"wavelength_mm":r(wl*1000.,3),"phase_velocity_mps":r(C0/effective.sqrt(),0),"loss_db_per_mm":r((ac+ad)*8.686/1000.,6),"w_mm":w*1000.,"h_mm":h*1000.,"eps_r":er,"freq_ghz":f})
}
pub(super) fn agm(mut a: f64, mut b: f64) -> Result<f64> {
    for _ in 0..64 {
        let next = (a + b) / 2.;
        b = (a * b).sqrt();
        a = next;
        if (a - b).abs() <= 2e-15 * a {
            return Ok(a);
        }
    }
    Err("Elliptic integral did not converge".into())
}
fn log_sinh(x: f64) -> f64 {
    x + (-(-2. * x).exp_m1()).ln() - 2f64.ln()
}
fn log_cosh(x: f64) -> f64 {
    x + (-2. * x).exp().ln_1p() - 2f64.ln()
}
fn ratio(k: f64, log_complement: f64) -> Result<f64> {
    if log_complement < -350. {
        Ok((4f64.ln() - log_complement) / (PI / 2.))
    } else {
        Ok(agm(1., k)? / agm(1., log_complement.exp())?)
    }
}
fn cpw(w: f64, gap: f64, h: f64, er: f64) -> Result<Value> {
    if !(1. ..=1000.).contains(&er) {
        return Err("Relative permittivity must be between 1 and 1000".into());
    }
    for x in [w, gap, h] {
        if !(1e-6..=1000.).contains(&x) {
            return Err("CPW dimension must be between 1e-6 and 1000 mm".into());
        }
    }
    let b = w + 2. * gap;
    let k = w / b;
    let kp = 0.5 * ((2. * gap).ln() + (2. * w + 2. * gap).ln()) - b.ln();
    let a1 = PI * w / (4. * h);
    let b1 = PI * b / (4. * h);
    let k1 = a1.tanh() / b1.tanh();
    let k1p = 0.5
        * (log_sinh(PI * gap / (2. * h)) + log_sinh(a1 + b1)
            - 2. * log_cosh(a1)
            - 2. * log_sinh(b1));
    let r0 = ratio(k, kp)?;
    let r1 = ratio(k1, 0f64.min(k1p))?;
    let er_eff = (r0 + er * r1) / (r0 + r1);
    let z = 60. * PI / (er_eff.sqrt() * (r0 + r1));
    if !z.is_finite() || z <= 0. || !(1. ..=er).contains(&er_eff) {
        return Err("Geometry is outside the numerically supported model range".into());
    }
    Ok(
        json!({"calculator":"grounded_coplanar_waveguide","status":"calculated","Z0_ohm":z,"eps_eff":er_eff,"inputs":{"width_mm":w,"gap_mm":gap,"height_mm":h,"eps_r":er},"model":"quasi-static grounded coplanar waveguide; zero conductor thickness","source":"https://chemandy.com/calculators/coplanar-waveguide-with-ground-calculator.htm","limitations":["Infinite side grounds and continuous bottom ground are assumed.","No conductor thickness, via placement, material loss, or frequency dispersion correction.","Check the manufactured stackup and discontinuities with a field solver."]}),
    )
}
pub(super) fn calculate(id: &str, p: &Value) -> Result<Value> {
    match id {
        "microstrip_impedance" => {
            let mut v = microstrip(
                n(p, "w_mm"),
                n(p, "h_mm"),
                n(p, "eps_r"),
                n(p, "t_mm"),
                n(p, "freq_ghz"),
            );
            v["w_mm"] = p["w_mm"].clone();
            v["h_mm"] = p["h_mm"].clone();
            Ok(v)
        }
        "microstrip_width" => {
            let (mut lo, mut hi) = (0.01, 100.);
            let target = n(p, "z0_target");
            let mut result = json!({});
            for _ in 0..100 {
                let mid = (lo + hi) / 2.;
                result = microstrip(mid, n(p, "h_mm"), n(p, "eps_r"), n(p, "t_mm"), 1.);
                result["w_mm"] = json!(mid);
                result["h_mm"] = p["h_mm"].clone();
                let z = n(&result, "Z0_ohm");
                if z > target {
                    lo = mid;
                } else {
                    hi = mid;
                }
                if (z - target).abs() < 0.01 {
                    break;
                }
            }
            if (n(&result, "Z0_ohm") - target).abs() > 0.011 {
                return Err("Target impedance is not reachable within the existing microstrip width search bounds (0.01 to 100 mm)".into());
            }
            result["target_Z0"] = json!(target);
            Ok(result)
        }
        "grounded_coplanar_waveguide" => cpw(
            n(p, "width_mm"),
            n(p, "gap_mm"),
            n(p, "height_mm"),
            n(p, "eps_r"),
        ),
        "grounded_coplanar_synthesis" => {
            let solve = s(p, "solve_for");
            let fixed = if solve == "width" {
                "gap_mm"
            } else {
                "width_mm"
            };
            let solved = if solve == "width" {
                "width_mm"
            } else {
                "gap_mm"
            };
            if p.get(fixed).is_none() || p.get(solved).is_some() {
                return Err("Supply only the fixed dimension for CPW synthesis".into());
            }
            let original = [n(p, "minimum_mm"), n(p, "maximum_mm")];
            let (mut lo, mut hi) = (original[0], original[1]);
            if lo >= hi {
                return Err("minimum_mm must be smaller than maximum_mm".into());
            }
            let eval = |x| {
                cpw(
                    if solve == "width" {
                        x
                    } else {
                        n(p, "width_mm")
                    },
                    if solve == "gap" { x } else { n(p, "gap_mm") },
                    n(p, "height_mm"),
                    n(p, "eps_r"),
                )
            };
            let mut result = eval(lo)?;
            let zlo = n(&result, "Z0_ohm");
            let zhi = n(&eval(hi)?, "Z0_ohm");
            let target = n(p, "target_ohm");
            if target < zlo.min(zhi) || target > zlo.max(zhi) {
                return Err("Target impedance is not reachable within CPW synthesis bounds".into());
            }
            let mut count = 0;
            for i in 1..=80 {
                count = i;
                let mid = (lo + hi) / 2.;
                result = eval(mid)?;
                let z = n(&result, "Z0_ohm");
                if (z - target).abs() <= 1e-10 * target.max(1.) {
                    break;
                }
                if (z < target) == (zhi > zlo) {
                    lo = mid;
                } else {
                    hi = mid;
                }
            }
            result["synthesis"] = json!({"solve_for":solve,"target_ohm":target,"residual_ohm":n(&result,"Z0_ohm")-target,"iterations":count,"bounds_mm":original});
            Ok(result)
        }
        _ => Err("Unknown transmission-line calculator".into()),
    }
}
