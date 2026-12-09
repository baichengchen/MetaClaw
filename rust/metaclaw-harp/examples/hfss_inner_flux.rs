//! Read-only native HFSS inner-box flux diagnostic. No solver or fitted normalization.
use metaclaw_harp::incident_field::{Fields, PlaneWave, scattered_interference_power_sample};
use rustfft::num_complex::Complex64 as C;
use serde_json::{Value, json};
pub(crate) fn scalar(v: &Value) -> Result<f64, String> {
    v.as_f64()
        .filter(|x| x.is_finite())
        .ok_or("expected finite number".into())
}
pub(crate) fn vector(v: &Value) -> Result<[f64; 3], String> {
    let a = v
        .as_array()
        .filter(|a| a.len() == 3)
        .ok_or("expected3vector")?;
    Ok([scalar(&a[0])?, scalar(&a[1])?, scalar(&a[2])?])
}
pub(crate) fn flux(f: Fields, n: [f64; 3], area: f64) -> f64 {
    (0..3)
        .map(|a| {
            let b = (a + 1) % 3;
            let c = (a + 2) % 3;
            0.5 * n[a] * area * (f.e[b] * f.h[c].conj() - f.e[c] * f.h[b].conj()).re
        })
        .sum()
}
fn main() -> Result<(), Box<dyn std::error::Error>> {
    let path = std::env::args()
        .nth(1)
        .ok_or("need HFSS native field receipt path")?;
    let bytes = std::fs::metadata(&path)?.len();
    if bytes > 16 * 1024 * 1024 {
        return Err("input exceeds16MiB read-only diagnostic budget".into());
    }
    let text = std::fs::read_to_string(&path)?;
    let r: Value = serde_json::from_str(text.trim_start_matches('\u{feff}'))?;
    if r["schema"] != "metaclaw.hfss.inner-box-native-fields/1"
        || r["frequency_hz"] != 60e9
        || r["phasor_convention"] != "exp(+i omega t)"
        || r["components"] != json!(["Ex", "Ey", "Ez", "Hx", "Hy", "Hz"])
    {
        return Err("unrecognized source, frequency or field convention".into());
    }
    let (lo, hi) = selected_box(&r)?;
    let points = r["probe_points_m"].as_array().ok_or("missingpoints")?;
    let values = r["window_b"].as_array().ok_or("missingphasors")?;
    let panels = (points.len() as f64 / 6.).sqrt().round() as usize;
    if ![16, 24, 32, 48, 64].contains(&panels)
        || points.len() != 6 * panels * panels
        || values.len() != 6 * points.len()
    {
        return Err("roster/budget mismatch".into());
    }
    if r.get("surface_name").is_some() && panels != 64 {
        return Err("named nested surface requires q64".into());
    }
    let loss = scalar(&r["mean_material_loss_w"])?;
    if loss <= 0. {
        return Err("positive native absorption required".into());
    }
    let plane = PlaneWave::new(
        60e9,
        [0., 0., 1.],
        [0.; 3],
        [C::new(1., 0.), C::new(0., 0.), C::new(0., 0.)],
        "continuum +z Ex1V/m origin0; independent HFSS pointwise flux diagnostic",
    )?;
    let mut raw = 0.;
    let mut incident = 0.;
    let mut scattered = 0.;
    let mut v2 = 0.;
    let mut face_flux = [0.; 6];
    let mut index = 0;
    for axis in 0..3 {
        let a = (axis + 1) % 3;
        let b = (axis + 2) % 3;
        let da = (hi[a] - lo[a]) / panels as f64;
        let db = (hi[b] - lo[b]) / panels as f64;
        for side in 0..2 {
            let mut normal = [0.; 3];
            normal[axis] = if side == 0 { -1. } else { 1. };
            for i in 0..panels {
                for j in 0..panels {
                    let mut point = lo;
                    point[axis] = if side == 0 { lo[axis] } else { hi[axis] };
                    point[a] += (i as f64 + 0.5) * da;
                    point[b] += (j as f64 + 0.5) * db;
                    let actual = vector(&points[index])?;
                    if (0..3).any(|q| (actual[q] - point[q]).abs() > 1e-15) {
                        return Err(format!("native roster differs at point{index}").into());
                    }
                    let mut z = [C::new(0., 0.); 6];
                    for q in 0..6 {
                        let pair = values[6 * index + q]
                            .as_array()
                            .filter(|p| p.len() == 2)
                            .ok_or("badphasor")?;
                        z[q] = C::new(scalar(&pair[0])?, scalar(&pair[1])?);
                    }
                    let total = Fields {
                        e: [z[0], z[1], z[2]],
                        h: [z[3], z[4], z[5]],
                    };
                    let f = plane.field(point)?;
                    let inc = Fields {
                        e: f.e.map(|v| v.conj()),
                        h: f.h.map(|v| v.conj()),
                    };
                    let sc = Fields {
                        e: std::array::from_fn(|q| total.e[q] - inc.e[q]),
                        h: std::array::from_fn(|q| total.h[q] - inc.h[q]),
                    };
                    let power = flux(total, normal, da * db);
                    raw += power;
                    face_flux[2 * axis + side] += power;
                    incident += flux(inc, normal, da * db);
                    scattered += flux(sc, normal, da * db);
                    v2 += scattered_interference_power_sample(total, inc, inc, normal, da * db)?;
                    index += 1;
                }
            }
        }
    }
    let residual = raw + loss;
    let relative = residual.abs() / loss;
    println!(
        "{}",
        json!({"schema":"metaclaw.harp.hfss-inner-flux-diagnostic/1","input_receipt":path,"surface_name":r["surface_name"],"native_vacuum_proof":r["native_vacuum_proof"],"native_source":r["source"],"frequency_hz":60e9,"phasor_convention":"exp(+i omega t)","source_model":"continuum +z Ex1V/m; phaseorigin0; k=2pi*f/c","normalization":"coherent peakSI E/H; time-average factor1/2; no phase/amplitude fit","enclosing_box_m":[lo,hi],"panels":panels,"point_count":points.len(),"face_order":["-x","+x","-y","+y","-z","+z"],"face_total_flux_w":face_flux,"raw_total_outward_flux_w":raw,"analytic_incident_closed_flux_w":incident,"scattered_outward_flux_w":scattered,"interference_outward_flux_w":v2-scattered,"scattered_plus_interference_flux_w":v2,"decomposition_identity_error_w":raw-incident-v2,"native_absorption_w":loss,"balance_residual_w":residual,"relative_absorption_balance_error":relative,"unchanged_closure_gate":0.03,"closure_gate_passed":relative<=0.03,"overall_physical_qualification_passed":false,"limitations":["Pointwise analytic incident decomposition only; HFSS native incident interpolation operator was not separately exported","Independent HFSS mesh/exterior convergence remains required","Read-only postprocessing: no Analyze or field fit"]})
    );
    Ok(())
}

pub(crate) fn selected_box(r: &Value) -> Result<([f64; 3], [f64; 3]), String> {
    let roster = [
        ("A", [-0.0025, -0.0025, -0.0005], [0.0025, 0.0025, 0.003]),
        ("B", [-0.003, -0.003, -0.001], [0.003, 0.003, 0.0035]),
        ("C", [-0.004, -0.004, -0.002], [0.004, 0.004, 0.0045]),
    ];
    for (name, lo, hi) in roster {
        if r["enclosing_box_m"] == json!([lo, hi]) {
            if let Some(actual) = r.get("surface_name") {
                if actual != name {
                    return Err("surface name/bounds mismatch".into());
                }
            } else if name != "A" {
                return Err("named nested surface required".into());
            }
            return Ok((lo, hi));
        }
    }
    Err("box differs from predeclared A/B/C roster".into())
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn nested_roster_is_exact_and_named() {
        for (name, lo, hi) in [
            ("A", [-0.0025, -0.0025, -0.0005], [0.0025, 0.0025, 0.003]),
            ("B", [-0.003, -0.003, -0.001], [0.003, 0.003, 0.0035]),
            ("C", [-0.004, -0.004, -0.002], [0.004, 0.004, 0.0045]),
        ] {
            let mut r = json!({"surface_name":name,"enclosing_box_m":[lo,hi]});
            assert_eq!(selected_box(&r).unwrap(), (lo, hi));
            r["surface_name"] = json!("wrong");
            assert!(selected_box(&r).is_err());
            r["surface_name"] = json!(name);
            r["enclosing_box_m"][0][0] = json!(-0.0041);
            assert!(selected_box(&r).is_err());
        }
    }
}
