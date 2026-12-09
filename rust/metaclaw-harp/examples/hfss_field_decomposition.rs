//! No-fit saved native Total/Incident/Scattered decomposition diagnostic.
#[allow(dead_code)]
#[path = "hfss_inner_flux.rs"]
mod observer;
use metaclaw_harp::incident_field::{Fields, PlaneWave};
use observer::{flux, scalar, selected_box, vector};
use rustfft::num_complex::Complex64 as C;
use serde_json::{Value, json};
fn read(path: &std::path::Path, kind: &str, selector: &str) -> Result<Value, String> {
    if std::fs::metadata(path).map_err(|e| e.to_string())?.len() > 16 * 1024 * 1024 {
        return Err("input exceeds16MiB".into());
    }
    let text = std::fs::read_to_string(path).map_err(|e| e.to_string())?;
    let r: Value =
        serde_json::from_str(text.trim_start_matches('\u{feff}')).map_err(|e| e.to_string())?;
    if r["schema"] != "metaclaw.hfss.inner-box-native-fields/1"
        || r["frequency_hz"] != 60e9
        || r["phasor_convention"] != "exp(+i omega t)"
        || r["components"] != json!(["Ex", "Ey", "Ez", "Hx", "Hy", "Hz"])
        || r["field_kind"] != kind
        || r["native_selector_readback"]["field_type"] != selector
        || r["native_selector_readback"]["magnitudes"] != json!(["1V_per_meter"])
        || r["native_selector_readback"]["phases"] != json!(["0deg"])
        || r["native_selector_readback"]["names"] != json!(["reference_plane_wave"])
    {
        return Err("native convention/selector mismatch".into());
    }
    Ok(r)
}
fn field(r: &Value, index: usize) -> Result<Fields, String> {
    let values = r["window_b"].as_array().ok_or("missing fields")?;
    let mut a = [C::new(0., 0.); 6];
    for c in 0..6 {
        let v = values[6 * index + c]
            .as_array()
            .filter(|v| v.len() == 2)
            .ok_or("complex vector mismatch")?;
        a[c] = C::new(scalar(&v[0])?, scalar(&v[1])?);
    }
    Ok(Fields {
        e: [a[0], a[1], a[2]],
        h: [a[3], a[4], a[5]],
    })
}
fn norm(v: [C; 3]) -> f64 {
    v.iter().fold(0.0_f64, |a, z| a.hypot(z.re).hypot(z.im))
}
fn cross_power(i: Fields, s: Fields, n: [f64; 3], area: f64) -> f64 {
    (0..3)
        .map(|a| {
            let b = (a + 1) % 3;
            let c = (a + 2) % 3;
            0.5 * n[a]
                * area
                * (i.e[b] * s.h[c].conj() - i.e[c] * s.h[b].conj() + s.e[b] * i.h[c].conj()
                    - s.e[c] * i.h[b].conj())
                .re
        })
        .sum()
}
/// Exact additive export29 roster. No inferred/rounded panel counts or new
/// default selection; receipt and manifest byte budgets remain unchanged.
fn quadrature_panels(count: usize) -> Result<usize, &'static str> {
    [16usize, 32, 64, 80]
        .into_iter()
        .find(|n| 6 * n * n == count)
        .ok_or("predeclared quadrature mismatch")
}
fn main() -> Result<(), Box<dyn std::error::Error>> {
    let dir = std::env::args().nth(1).ok_or("directory required")?;
    let name = std::env::args().nth(2).ok_or("A/B/C required")?;
    if !["A", "B", "C"].contains(&name.as_str()) {
        return Err("surface roster mismatch".into());
    }
    let dir = std::path::Path::new(&dir);
    let manifest_path = std::env::args()
        .nth(3)
        .map(std::path::PathBuf::from)
        .unwrap_or_else(|| dir.join("manifest.json"));
    if std::fs::metadata(&manifest_path)?.len() > 1024 * 1024 {
        return Err("manifest exceeds1MiB".into());
    }
    let manifest: Value = serde_json::from_str(&std::fs::read_to_string(&manifest_path)?)?;
    if manifest["restored_exactly"] != true
        || manifest["original_state"] != manifest["restored_state"]
    {
        return Err("native restoration not verified".into());
    }
    let t = read(
        &dir.join(format!("TotalFields_{name}.json")),
        "total",
        "TotalFields",
    )?;
    let i = read(
        &dir.join(format!("IncidentFields_{name}.json")),
        "incident",
        "IncidentFields",
    )?;
    let s = read(
        &dir.join(format!("ScatteredFields_{name}.json")),
        "scattered",
        "ScatteredFields",
    )?;
    let (lo, hi) = selected_box(&t)?;
    let count = t["probe_points_m"]
        .as_array()
        .ok_or("missing roster")?
        .len();
    let panels = quadrature_panels(count)?;
    for r in [&t, &i, &s] {
        if r["surface_name"] != name
            || selected_box(r)? != (lo, hi)
            || r["probe_points_m"] != t["probe_points_m"]
            || r["probe_points_m"].as_array().map(Vec::len) != Some(count)
            || r["window_b"].as_array().map(Vec::len) != Some(6 * count)
        {
            return Err("shared exact roster mismatch".into());
        }
    }
    let plane = PlaneWave::new(
        60e9,
        [0., 0., 1.],
        [0.; 3],
        [C::new(1., 0.), C::new(0., 0.), C::new(0., 0.)],
        "verified native unit+z source",
    )?;
    let mut max_decomp = [0.0_f64; 2];
    let mut max_inc = [0.0_f64; 2];
    let mut decomp_norm = [0.0_f64; 2];
    let mut total_norm = [0.0_f64; 2];
    let mut inc_error = [0.0_f64; 2];
    let mut inc_norm = [0.0_f64; 2];
    let mut powers = [0.; 7];
    let mut index = 0;
    for axis in 0..3 {
        let a = (axis + 1) % 3;
        let b = (axis + 2) % 3;
        let da = (hi[a] - lo[a]) / panels as f64;
        let db = (hi[b] - lo[b]) / panels as f64;
        for side in 0..2 {
            let mut normal = [0.; 3];
            normal[axis] = if side == 0 { -1. } else { 1. };
            for x in 0..panels {
                for y in 0..panels {
                    let mut p = lo;
                    p[axis] = if side == 0 { lo[axis] } else { hi[axis] };
                    p[a] += (x as f64 + 0.5) * da;
                    p[b] += (y as f64 + 0.5) * db;
                    let observed = vector(&t["probe_points_m"][index])?;
                    if (0..3).any(|c| (observed[c] - p[c]).abs() > 1e-14) {
                        return Err("midpoint coordinate mismatch".into());
                    }
                    let ft = field(&t, index)?;
                    let fi = field(&i, index)?;
                    let fs = field(&s, index)?;
                    let fa = plane.field(p)?;
                    let fa = Fields {
                        e: fa.e.map(|z| z.conj()),
                        h: fa.h.map(|z| z.conj()),
                    };
                    for (slot, (vt, vi, vs, va)) in
                        [(ft.e, fi.e, fs.e, fa.e), (ft.h, fi.h, fs.h, fa.h)]
                            .into_iter()
                            .enumerate()
                    {
                        let residual = norm(core::array::from_fn(|c| vt[c] - vi[c] - vs[c]));
                        let err = norm(core::array::from_fn(|c| vi[c] - va[c]));
                        let tn = norm(vt);
                        let an = norm(va);
                        max_decomp[slot] = max_decomp[slot].max(residual / tn.max(0.05 * an));
                        max_inc[slot] = max_inc[slot].max(err / an);
                        decomp_norm[slot] = decomp_norm[slot].hypot(residual);
                        total_norm[slot] = total_norm[slot].hypot(tn);
                        inc_error[slot] = inc_error[slot].hypot(err);
                        inc_norm[slot] = inc_norm[slot].hypot(an);
                    }
                    powers[0] += flux(ft, normal, da * db);
                    powers[1] += flux(fi, normal, da * db);
                    powers[2] += flux(fs, normal, da * db);
                    powers[3] += cross_power(fi, fs, normal, da * db);
                    powers[4] += flux(fa, normal, da * db);
                    powers[5] += cross_power(fa, fs, normal, da * db);
                    powers[6] += flux(reconstruct(fa, fs), normal, da * db);
                    index += 1;
                }
            }
        }
    }
    let loss = scalar(&t["mean_material_loss_w"])?;
    if max_decomp.iter().any(|e| !e.is_finite() || *e > 1e-4) {
        return Err("native total/incident/scattered consistency gate failed".into());
    }
    println!(
        "{}",
        json!({"schema":"metaclaw.hfss.native-field-reconstruction-diagnostic/2","reconstruction":{"method":"native ScatteredFields plus independently prescribed analytic incident; no fit, no native arrays changed","native_consistency_gate":1e-4,"scattered_outward_flux_w":powers[2],"analytic_incident_interference_w":powers[5],"reconstructed_total_outward_flux_w":powers[6],"relative_absorption_closure":(powers[6]+loss).abs()/loss,"hfss_1pct_gate_passed":(powers[6]+loss).abs()/loss<=0.01,"harp_3pct_gate_passed":(powers[6]+loss).abs()/loss<=0.03,"overall_physical_qualification_passed":false},"input_manifest":manifest_path,"surface":name,"panels":panels,"point_count":count,"normalization":"peak SI, exp(+i omega t), no fit","max_point_decomposition_relative_E_H":max_decomp,"max_point_incident_analytic_relative_E_H":max_inc,"aggregate_decomposition_relative_E_H":[decomp_norm[0]/total_norm[0],decomp_norm[1]/total_norm[1]],"aggregate_incident_analytic_relative_E_H":[inc_error[0]/inc_norm[0],inc_error[1]/inc_norm[1]],"total_outward_flux_w":powers[0],"native_incident_outward_flux_w":powers[1],"native_scattered_outward_flux_w":powers[2],"native_interference_outward_flux_w":powers[3],"analytic_incident_outward_flux_w":powers[4],"native_split_identity_residual_w":powers[0]-powers[1]-powers[2]-powers[3],"native_absorption_w":loss,"raw_closure_relative":(powers[0]+loss).abs()/loss,"overall_physical_qualification_passed":false})
    );
    Ok(())
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn exact_algebraic_cross_identity() {
        let i = Fields {
            e: [C::new(1., 2.); 3],
            h: [C::new(3., -4.); 3],
        };
        let s = Fields {
            e: [C::new(-1., 1.), C::new(2., 0.), C::new(0., 3.)],
            h: [C::new(1., 0.), C::new(-2., 2.), C::new(4., 1.)],
        };
        let t = Fields {
            e: core::array::from_fn(|c| i.e[c] + s.e[c]),
            h: core::array::from_fn(|c| i.h[c] + s.h[c]),
        };
        for a in 0..3 {
            let mut n = [0.; 3];
            n[a] = 1.;
            assert!(
                (flux(t, n, 0.1) - flux(i, n, 0.1) - flux(s, n, 0.1) - cross_power(i, s, n, 0.1))
                    .abs()
                    < 1e-14
            );
        }
    }
}
fn reconstruct(incident: Fields, scattered: Fields) -> Fields {
    Fields {
        e: core::array::from_fn(|c| incident.e[c] + scattered.e[c]),
        h: core::array::from_fn(|c| incident.h[c] + scattered.h[c]),
    }
}
#[cfg(test)]
mod reconstruction_tests {
    use super::*;
    #[test]
    fn distorted_incident_vacuum_and_dipole_sphere() {
        use metaclaw_harp::incident_field::Dipole;
        let dipole = Dipole::from_power(
            [0.; 3],
            60e9,
            1.,
            [C::new(1., 0.), C::new(0., 0.), C::new(0., 0.)],
            "analytic enclosed-source test",
        )
        .unwrap();
        let plane = PlaneWave::new(
            60e9,
            [0., 0., 1.],
            [0.; 3],
            [C::new(1., 0.), C::new(0., 0.), C::new(0., 0.)],
            "analytic plane",
        )
        .unwrap();
        for has_scatter in [false, true] {
            let mut corrected = 0.;
            let mut raw = 0.;
            let mut exact = 0.;
            let mut reference_dipole = 0.;
            let nt = 48;
            let np = 96;
            let radius = 0.02;
            let dtheta = core::f64::consts::PI / nt as f64;
            let dphi = 2. * core::f64::consts::PI / np as f64;
            for ti in 0..nt {
                let theta = (ti as f64 + 0.5) * dtheta;
                for pi in 0..np {
                    let phi = (pi as f64 + 0.5) * dphi;
                    let n = [
                        theta.sin() * phi.cos(),
                        theta.sin() * phi.sin(),
                        theta.cos(),
                    ];
                    let p = n.map(|v| radius * v);
                    let area = radius * radius * theta.sin() * dtheta * dphi;
                    let d = dipole.field(p).unwrap();
                    let d = Fields {
                        e: d.e.map(|z| z.conj()),
                        h: d.h.map(|z| z.conj()),
                    };
                    let a = plane.field(p).unwrap();
                    let a = Fields {
                        e: a.e.map(|z| z.conj()),
                        h: a.h.map(|z| z.conj()),
                    };
                    let zero = Fields {
                        e: [C::new(0., 0.); 3],
                        h: [C::new(0., 0.); 3],
                    };
                    let scattered = if has_scatter { d } else { zero };
                    let distortion = Fields {
                        e: d.e.map(|z| z * 0.2),
                        h: d.h.map(|z| z * 0.2),
                    };
                    let native_incident = reconstruct(a, distortion);
                    let native_total = reconstruct(native_incident, scattered);
                    raw += flux(native_total, n, area);
                    corrected += flux(reconstruct(a, scattered), n, area);
                    reference_dipole += flux(d, n, area);
                    exact += flux(a, n, area)
                        + flux(scattered, n, area)
                        + cross_power(a, scattered, n, area);
                }
            }
            assert!((reference_dipole - dipole.radiated_power_w()).abs() < 0.001);
            assert!((corrected - exact).abs() < 1e-12);
            if has_scatter {
                assert!((corrected - 1.).abs() < 0.001);
                assert!((raw - corrected).abs() > 0.4);
            } else {
                assert!(corrected.abs() < 1e-12);
                assert!(raw > 0.039);
            }
        }
    }
}

#[cfg(test)]
mod quadrature_roster_tests {
    use super::quadrature_panels;
    #[test]
    fn q80_is_exact_and_previous_rosters_are_unchanged() {
        for (count, panels) in [(1536, 16), (6144, 32), (24576, 64), (38400, 80)] {
            assert_eq!(quadrature_panels(count), Ok(panels));
            assert!(quadrature_panels(count - 1).is_err());
            assert!(quadrature_panels(count + 1).is_err());
        }
        for count in [
            0,
            1,
            6 * 24 * 24,
            6 * 48 * 48,
            6 * 79 * 79,
            6 * 81 * 81,
            6 * 96 * 96,
            usize::MAX,
        ] {
            assert!(quadrature_panels(count).is_err());
        }
    }
}
