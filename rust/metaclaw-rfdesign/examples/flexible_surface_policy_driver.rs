use metaclaw_rfdesign::flexible_surface::{self as s, C};
use serde_json::{Value, json};
use std::io::{self, BufRead};
fn run(v: Value) -> Result<Value, Box<dyn std::error::Error>> {
    if v["action"] == "adaptive" {
        let triangles: Vec<s::Triangle> = serde_json::from_value(v["triangles"].clone())?;
        let (areas, normals) = s::quadrature::triangle_geometry(&triangles)?;
        let count = triangles.len();
        let b = s::basis::Basis {
            vertices_m: triangles.iter().flatten().copied().collect(),
            triangles: (0..count).map(|i| [i * 3, i * 3 + 1, i * 3 + 2]).collect(),
            triangle_vertices_m: triangles,
            areas_m2: areas,
            normals,
            triangle_basis: vec![[0, 1, 2]; count],
            triangle_signs: vec![[1.; 3]; count],
            basis_triangles: vec![],
            basis_edges: vec![],
        };
        let sources: Vec<usize> = serde_json::from_value(v["sources"].clone())?;
        let config = s::adaptive::Config {
            relative_tolerance: v["tolerance"].as_f64().unwrap_or(1e-4),
            absolute_ratio: 1e-10,
            max_depth: v["depth"].as_u64().unwrap_or(6) as usize,
            max_panels: v["panels"].as_u64().unwrap_or(4096) as usize,
        };
        let mut diagnostics = Default::default();
        let local = s::adaptive::local(
            &b,
            0,
            &sources,
            2.4e9,
            C(1., 0.),
            v["order"].as_u64().unwrap_or(4) as usize,
            config,
            &mut diagnostics,
            &|| false,
        )?;
        return Ok(
            json!({"electric":local.electric,"magnetic":local.magnetic,"curl":local.curl,"diagnostics":diagnostics}),
        );
    }
    let d = s::compile::compile(&serde_json::from_value(v["config"].clone())?)?;
    let pairs: Vec<[f64; 2]> = serde_json::from_value(v["coefficients"].clone())?;
    let x: Vec<C> = pairs.into_iter().map(|p| C(p[0], p[1])).collect();
    let nc = d.conductor_basis_indices.len();
    let nd = d.basis.count();
    if x.len() != nc + 2 * nd {
        return Err("coefficient dimensions".into());
    }
    let current = d
        .port_vector
        .iter()
        .zip(&x)
        .fold(C::ZERO, |a, (w, c)| a + *c * *w);
    let voltage = C(20., 0.) - current * 50.;
    let solution = s::dense::Solution {
        coefficients_c_a: x[..nc].to_vec(),
        coefficients_d_a: x[nc..nc + nd].to_vec(),
        coefficients_m_v: x[nc + nd..].to_vec(),
        port: s::dense::Port {
            scale: voltage,
            port_voltage_v: voltage,
            port_current_a: current,
            s11: (voltage - current * 50.) / 20.,
            accepted_power_w: (voltage * current.conj()).0 * 0.5,
        },
        input_impedance_ohm: voltage / current,
        true_scaled_relative_residual: 0.,
        relative_residual_target: 1e-6,
        formulation: v["formulation"].as_str().ok_or("formulation")?.into(),
        scientifically_qualified: false,
    };
    if v["action"] == "power" {
        return Ok(serde_json::to_value(s::postprocess::power(
            &d,
            &solution,
            v["radiated"].as_f64().ok_or("radiated")?,
        )?)?);
    }
    let out = s::postprocess::evaluate(
        &d,
        &solution,
        None,
        s::postprocess::Config {
            frequency_hz: 2.4e9,
            epsilon_r: 2.2,
            quadrature_order: 4,
            angular_order: 16,
            port_only: true,
        },
        &|| false,
    )?;
    Ok(serde_json::to_value(out)?)
}
fn main() {
    for line in io::stdin().lock().lines() {
        let r = line
            .map_err(|e| e.to_string())
            .and_then(|s| serde_json::from_str(&s).map_err(|e| e.to_string()))
            .and_then(|v| run(v).map_err(|e| e.to_string()));
        println!(
            "{}",
            match r {
                Ok(v) => json!({"ok":true,"value":v}),
                Err(e) => json!({"ok":false,"error":e}),
            }
        );
    }
}
