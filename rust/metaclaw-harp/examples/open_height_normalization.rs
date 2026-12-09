use metaclaw_harp::{
    copper_edit::C64,
    incident_field::{Dipole, reciprocal_electric_weights},
};
use serde_json::json;
fn main() -> Result<(), Box<dyn std::error::Error>> {
    let path = std::env::args()
        .nth(1)
        .ok_or("explicit result JSONL path required")?;
    if std::fs::metadata(&path)?.len() > 1 << 20 {
        return Err("bounded receipt input".into());
    }
    let dipole = Dipole::new(
        [0., 0., -5.],
        60e9,
        [C64::new(1e-15, 0.), C64::new(0., 0.), C64::new(0., 0.)],
        "same fixed optimizer source",
    )?;
    let direct = dipole.field([0., 0., 3000.])?.e[0].conj();
    let power = dipole.radiated_power_w();
    let eps0 = metaclaw_harp::physical::EPS0;
    let c = 299792458.;
    let impedance = 1. / (eps0 * c);
    let distance = 3005.;
    let far_intensity =
        2. * impedance * power * 1.5 / (4. * std::f64::consts::PI * distance * distance);
    let normalization_error = (direct.norm_sqr() - far_intensity).abs() / far_intensity;
    if normalization_error > 1e-10 {
        return Err("independent power/finite-range amplitude check failed".into());
    }
    let mut decompositions = Vec::new();
    for line in std::fs::read_to_string(path)?.lines() {
        let v: serde_json::Value = serde_json::from_str(line)?;
        if let Some(a) = v["result"]["target_Ex_v_m"].as_array() {
            let total = C64::new(a[0].as_f64().ok_or("real")?, a[1].as_f64().ok_or("imag")?);
            let enclosed = total - direct;
            decompositions.push(json!({"stage":v["stage"],"heights_m":v["result"]["heights_m"],"direct_Ex_v_m":[direct.re,direct.im],"enclosed_projected_Ex_v_m":[enclosed.re,enclosed.im],"total_Ex_v_m":[total.re,total.im],"enclosed_to_direct_amplitude_ratio":enclosed.norm()/direct.norm(),"total_intensity_relative_to_direct":total.norm_sqr()/direct.norm_sqr(),"interpretation":"enclosed discrete projected contribution; may include numerical/quadrature error, not independently qualified scattered field"}));
        }
    }
    let bounds = [[-0.003, 0.003], [-0.003, 0.003], [-0.001, 0.004]];
    let mut leakage = Vec::new();
    for panels in [4usize, 8, 16] {
        let mut sum = C64::new(0., 0.);
        for axis in 0..3 {
            let transverse: Vec<_> = (0..3).filter(|a| *a != axis).collect();
            for side in 0..2 {
                let mut normal = [0.; 3];
                normal[axis] = if side == 0 { -1. } else { 1. };
                for u in 0..panels {
                    for v in 0..panels {
                        let mut point = [0.; 3];
                        point[axis] = bounds[axis][side];
                        for (a, i) in [(transverse[0], u), (transverse[1], v)] {
                            point[a] = bounds[a][0]
                                + (i as f64 + 0.5) * (bounds[a][1] - bounds[a][0]) / panels as f64;
                        }
                        let area = (bounds[transverse[0]][1] - bounds[transverse[0]][0])
                            * (bounds[transverse[1]][1] - bounds[transverse[1]][0])
                            / (panels * panels) as f64;
                        let weights = reciprocal_electric_weights(
                            60e9,
                            [0., 0., 3000.],
                            point,
                            normal,
                            area,
                            0,
                        )?;
                        let f = dipole.field(point)?;
                        for j in 0..3 {
                            sum += weights[j] * f.e[j] + weights[j + 3] * f.h[j];
                        }
                    }
                }
            }
        }
        let sum = sum.conj();
        leakage.push(json!({"panels_per_face_axis":panels,"analytic_incident_only_closed_surface_leakage_Ex_v_m":[sum.re,sum.im],"amplitude_relative_to_direct":sum.norm()/direct.norm()}));
    }
    println!(
        "{}",
        serde_json::to_string_pretty(
            &json!({"source_position_m":[0.,0.,-5.],"target_position_m":[0.,0.,3000.],"source_to_target_distance_m":distance,"dipole_moment_peak_C_m":[[1e-15,0.],[0.,0.],[0.,0.]],"frequency_hz":60e9,"radiated_power_w":power,"phasor_convention":"exp(+i omega t), explicit conjugation of incident API","direct_Ex_v_m":[direct.re,direct.im],"direct_abs_Ex_squared":direct.norm_sqr(),"independent_power_amplitude_relative_error":normalization_error,"decompositions":decompositions,"analytic_incident_surface_cancellation":leakage,"qualification":"normalization and diagnostic decomposition only; no physical focusing claim or bound on full-wave discretization error"})
        )?
    );
    Ok(())
}
