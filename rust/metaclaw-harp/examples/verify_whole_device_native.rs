//! Replay CPU-only original descriptor/projection fixtures, no native worker.
use metaclaw_harp::{
    physical::{CpmlSettings, Material, PhysicalMesh, Solid, cpml_profiles},
    scene::ScenePlan,
    whole_device::{
        accuracy::FrozenEvidence,
        native::{Descriptor, Limits},
        offline::Projection,
        preparation::Limits as ReducedLimits,
        residual::{Limits as ResidualLimits, ResidualFactor},
        response::Complex64,
        width::WidthFamily,
    },
};
use serde_json::{Value, json};
fn floats(v: &Value) -> Vec<f64> {
    v.as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_f64().unwrap())
        .collect()
}
fn ints(v: &Value) -> Vec<usize> {
    v.as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_u64().unwrap() as usize)
        .collect()
}
fn compare(
    label: &str,
    actual: &[f64],
    expected: &Value,
    rows: &mut Vec<Value>,
) -> Result<(), String> {
    let expected = floats(expected);
    if actual.len() != expected.len() {
        return Err(format!("{label}: shape"));
    }
    let peak = expected
        .iter()
        .fold(0f64, |a, b| a.max(b.abs()))
        .max(f64::MIN_POSITIVE);
    let error = actual
        .iter()
        .zip(&expected)
        .fold(0f64, |a, (x, y)| a.max((x - y).abs()))
        / peak;
    rows.push(json!({"array":label,"count":actual.len(),"relative_to_peak":error}));
    if !error.is_finite() || error > 2e-12 {
        return Err(format!("{label}: error {error}"));
    }
    Ok(())
}
fn main() -> Result<(), Box<dyn std::error::Error>> {
    let path = std::env::args().nth(1).ok_or("fixture path required")?;
    let fixture: Value = serde_json::from_slice(&std::fs::read(path)?)?;
    let request = &fixture["request"];
    let expected = &fixture["expected"];
    let plan = ScenePlan::from_request(
        &request["scene"],
        request.get("candidate"),
        &request["settings"],
    )
    .map_err(|e| format!("baseline scene: {e}"))?;
    let p = plan.prepare_forward(0)?;
    if p.dispersive.is_some() {
        return Err("dispersive dielectric is unsupported by the whole-device native diagnostic".into());
    }
    let profiles = cpml_profiles(
        &p.mesh,
        p.dt,
        [[1, 1]; 3],
        CpmlSettings {
            reflection: 1e-6,
            kappa: 1.,
            alpha_rate: 0.,
            grading_order: 3.,
        },
    )
    .map_err(|e| format!("{e:?}"))?;
    let d = Descriptor::prepare(
        p.config(),
        &p.mesh,
        &profiles,
        &p.g_geometry,
        Limits::default(),
        || false,
    )
    .map_err(|e| format!("{e:?}"))?;
    for (key, actual) in [
        ("electric", d.electric_indices()),
        ("magnetic", d.magnetic_indices()),
        ("offsets", d.curl_offsets()),
        ("columns", d.curl_columns()),
    ] {
        if actual != ints(&expected[key]) {
            return Err(format!("{key}: exact index mismatch").into());
        }
    }
    let mut rows = vec![];
    for (key, actual) in [
        ("values", d.curl_values()),
        ("b", d.terminal()),
        ("loss", d.baseline_loss()),
    ] {
        compare(key, actual, &expected[key], &mut rows)?;
    }
    let z = floats(&expected["input"]);
    let mut j = vec![0.; d.dimension()];
    d.j_action(&z, &mut j).map_err(|e| format!("{e:?}"))?;
    compare("j_action", &j, &expected["j_action"], &mut rows)?;
    let ve = floats(&expected["electric_basis"]);
    let vh = floats(&expected["magnetic_basis"]);
    let projection =
        Projection::prepare(&d, &ve, 4, &vh, 3, 1 << 20, || false).map_err(|e| format!("{e:?}"))?;
    compare("skew", projection.skew(), &expected["skew"], &mut rows)?;
    compare(
        "terminal",
        projection.terminal(),
        &expected["terminal"],
        &mut rows,
    )?;
    let material = Material {
        id: "insert-material".into(),
        epsilon_r: [6.; 3],
        mu_r: [1.; 3],
        sigma_s_m: 0.005,
    };
    let mut background =
        PhysicalMesh::compile(p.mesh.axes.clone(), &[], &[], &[]).map_err(|e| format!("{e:?}"))?;
    background.pec.clone_from(&p.mesh.pec);
    let background_g: Vec<_> = p
        .indices
        .iter()
        .zip(&p.g_geometry)
        .map(|(&i, &v)| v * p.mesh.mass[i].sqrt() / background.mass[i].sqrt())
        .collect();
    let family = WidthFamily::prepare(
        &d,
        &background,
        &background_g,
        &p.indices,
        &Solid {
            id: "insert".into(),
            material: 0,
            bounds: [-0.005, 0.005, -0.004, 0.004, 0., 0.004],
        },
        &material,
        [9.5, 12.5],
    )
    .map_err(|e| format!("{e:?}"))?;
    if let Some(knots) = expected.get("knots_mm")
        && family.knots() != floats(knots)
    {
        return Err("exact width knot mismatch".into());
    }
    for case in expected["cases"].as_array().unwrap() {
        let width = case["width_mm"].as_f64().unwrap();
        let mut mass = vec![0.; d.dimension()];
        let mut loss = mass.clone();
        family
            .coefficients_into(width, &mut mass, &mut loss)
            .map_err(|e| format!("{e:?}"))?;
        compare(
            &format!("{width}:width_law_mass"),
            &mass,
            &case["mass"],
            &mut rows,
        )?;
        compare(
            &format!("{width}:width_law_loss"),
            &loss,
            &case["loss"],
            &mut rows,
        )?;
        // Original offline family explicitly permits unaligned dielectric
        // interfaces. Keep the general ScenePlan's stricter guard unchanged.
        let mesh = PhysicalMesh::compile(
            p.mesh.axes.clone(),
            &[Material {
                id: "insert-material".into(),
                epsilon_r: [6.; 3],
                mu_r: [1.; 3],
                sigma_s_m: 0.005,
            }],
            &[Solid {
                id: "insert".into(),
                material: 0,
                bounds: [-width * 0.0005, width * 0.0005, -0.004, 0.004, 0., 0.004],
            }],
            &[],
        );
        let mut mr = vec![0.; 49];
        let mut rr = vec![0.; 49];
        projection
            .endpoint_into(&mass, &loss, &mut mr, &mut rr, || false)
            .map_err(|e| format!("{e:?}"))?;
        compare(
            &format!("{width}:projected_mass"),
            &mr,
            &case["projected_mass"],
            &mut rows,
        )?;
        compare(
            &format!("{width}:projected_loss"),
            &rr,
            &case["projected_loss"],
            &mut rows,
        )?;
        if let Ok(mut mesh) = mesh {
            mesh.pec.clone_from(&p.mesh.pec);
            let g: Vec<_> = p
                .indices
                .iter()
                .zip(&p.g_geometry)
                .map(|(&i, &v)| v * p.mesh.mass[i].sqrt() / mesh.mass[i].sqrt())
                .collect();
            let (direct_mass, direct_loss) = d
                .coefficients(&mesh, &p.indices, &g)
                .map_err(|e| format!("{e:?}"))?;
            compare(
                &format!("{width}:independent_rust_mass"),
                &direct_mass,
                &case["mass"],
                &mut rows,
            )?;
            compare(
                &format!("{width}:independent_rust_loss"),
                &direct_loss,
                &case["loss"],
                &mut rows,
            )?;
            let mut e = vec![0.; mesh.mass.len()];
            let mut h = vec![0.; mesh.sh.len()];
            d.fixed_to_native(&z, &mesh, &p.indices, &g, &mut e, &mut h)
                .map_err(|e| format!("{e:?}"))?;
            compare(
                &format!("{width}:reconstructed_e"),
                &e,
                &case["reconstructed_e"],
                &mut rows,
            )?;
            compare(
                &format!("{width}:reconstructed_h"),
                &h,
                &case["reconstructed_h"],
                &mut rows,
            )?;
        } else if p.mesh.axes[0]
            .iter()
            .any(|v| (*v - width * 0.0005).abs() < 1e-14)
        {
            return Err("aligned endpoint unexpectedly refused".into());
        }
    }
    let mut residual_reports = vec![];
    if let Some(factors) = fixture.get("residual_factors").and_then(Value::as_array) {
        let mut masses = vec![];
        let mut losses = vec![];
        for &width in family.knots() {
            let mut mass = vec![0.; d.dimension()];
            let mut loss = mass.clone();
            family
                .coefficients_into(width, &mut mass, &mut loss)
                .map_err(|e| format!("{e:?}"))?;
            let mut mr = vec![0.; 49];
            let mut rr = mr.clone();
            projection
                .endpoint_into(&mass, &loss, &mut mr, &mut rr, || false)
                .map_err(|e| format!("{e:?}"))?;
            masses.extend(mr);
            losses.extend(rr);
        }
        let model = projection
            .admit_exact_piecewise_affine(
                family.knots(),
                &masses,
                &losses,
                "original-cavity-coefficient-oracle",
                [4e9, 8e9],
                ReducedLimits::default(),
            )
            .map_err(|e| format!("{e:?}"))?;
        for factor in factors {
            let index = factor["index"].as_u64().unwrap() as usize;
            let actual = ResidualFactor::prepare(
                &projection,
                &family,
                index,
                ResidualLimits {
                    row_chunk: 128,
                    maximum_additional_bytes: 64 * 1024 * 1024,
                    ..ResidualLimits::default()
                },
                || false,
            )
            .map_err(|e| format!("{e:?}"))?;
            let input = actual.input_for(&model).map_err(|e| format!("{e:?}"))?;
            let proof =
                FrozenEvidence::bind_offline_evidence(&model, &[input], None, 64 * 1024 * 1024)
                    .map_err(|e| format!("{e:?}"))?;
            for (i, probe) in factor["probes"].as_array().unwrap().iter().enumerate() {
                let state: Vec<_> = probe["state"]
                    .as_array()
                    .unwrap()
                    .iter()
                    .map(|v| Complex64::new(v[0].as_f64().unwrap(), v[1].as_f64().unwrap()))
                    .collect();
                let mut features = vec![Complex64::default(); 36];
                let mut products = features.clone();
                let norm = proof
                    .residual_norm(
                        probe["width_mm"].as_f64().unwrap(),
                        probe["frequency_hz"].as_f64().unwrap(),
                        &state,
                        &mut features,
                        &mut products,
                    )
                    .map_err(|e| format!("{e:?}"))?;
                compare(
                    &format!("residual{index}:probe{i}"),
                    &[norm],
                    &json!([probe["norm"]]),
                    &mut rows,
                )?;
            }
            let report = actual.report();
            residual_reports.push(json!({"interval":index,"rank":report.rank,"full_rows":report.full_dimension,"columns":report.columns,"rows":report.rows,"row_blocks":report.blocks,"additional_bytes_estimate":report.additional_bytes_estimate,"factor_bytes":report.factor_bytes,"online_binding":"exact model endpoint/operator comparison"}));
        }
    }
    println!(
        "{}",
        json!({"status":"PASS","states":d.dimension(),"electric":d.electric_indices().len(),"magnetic":d.magnetic_indices().len(),"curl_nnz":d.curl_values().len(),"exact_index_checks":4,"knots_mm":family.knots(),"comparisons":rows,"residual_reports":residual_reports,"new_propagation_steps":0,"gpu_calls":0})
    );
    Ok(())
}
