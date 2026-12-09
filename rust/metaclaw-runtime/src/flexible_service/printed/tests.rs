use super::*;
#[test]
fn printed_profile_original_all_states_admitted_and_scope_unchanged() {
    let p = profile::get().unwrap();
    assert_eq!(p["states"].as_array().unwrap().len(), 31);
    assert_eq!(profile::PROBES.len(), 6);
    assert_eq!(points().len(), 16647);
    assert_eq!(
        p["scope"],
        "ideal_lossless_finite_laminate_2p4ghz_31states_reference_probes"
    );
    let mut v = p.clone();
    v["states"][0]["passed"] = json!(false);
    assert!(profile::validate(&v).is_err());
    v = p.clone();
    v["states"][30]["errors"]["shared_probe_count"] = json!(5);
    assert!(profile::validate(&v).is_err());
    v = p.clone();
    v["independent_reference_suite"]["hard_pair_case_count"] = json!(10);
    assert!(profile::validate(&v).is_err());
    v = p.clone();
    v["default_numerical_policy"]["memory_budget_bytes"] = json!(512 << 20);
    assert!(profile::validate(&v).is_err());
}
#[test]
fn printed_native_policy_matches_original_profile_without_tuning() {
    let c = surface::solve::original_policy();
    let p = profile::policy();
    let v = serde_json::to_value(&c).unwrap();
    for (k, x) in p["numerical"].as_object().unwrap() {
        let actual = match k.as_str() {
            "max_step_m" | "mesh_policy" | "local_refinement" => &v["geometry"][k],
            "relative_residual_target" => &v["relative_residual"],
            "formulation" => continue,
            "operator_kernel_revision" | "field_kernel_revision" => {
                assert_eq!(x, surface::quadrature::KERNEL_REVISION);
                continue;
            }
            _ => &v[k],
        };
        assert!(
            metaclaw_studio::model::same_data(actual, x),
            "{k}: {actual} vs {x}"
        );
    }
    assert_eq!(c.formulation, "direct_sheet");
    assert_eq!(c.memory_budget_bytes as u64, resources::PRINTED_BYTES);
    assert_eq!(c.assembly_workers, 2);
}

#[test]
#[ignore = "Explicit retained production frame adapter replay; no matrix assembly or solve"]
fn printed_retained_full_frame_adapter_and_live_binder() {
    fn floats(v: &Value, shape: &[usize]) -> Vec<f64> {
        contract::arrays::floats(v, Some(shape), false).unwrap()
    }
    fn complex(v: &Value, n: usize) -> Vec<surface::C> {
        floats(v, &[n, 2])
            .chunks_exact(2)
            .map(|v| surface::C(v[0], v[1]))
            .collect()
    }
    fn pair(v: &Value) -> surface::C {
        surface::C(v[0].as_f64().unwrap(), v[1].as_f64().unwrap())
    }
    fn field(v: &Value, n: usize) -> Vec<[surface::C; 3]> {
        floats(v, &[n, 3, 2])
            .chunks_exact(6)
            .map(|r| {
                [
                    surface::C(r[0], r[1]),
                    surface::C(r[2], r[3]),
                    surface::C(r[4], r[5]),
                ]
            })
            .collect()
    }
    let directory = PathBuf::from(
        std::env::var("METACLAW_PRINTED_REPLAY").expect("Explicit retained replay directory"),
    );
    let old: Value =
        serde_json::from_slice(&std::fs::read(directory.join("ORIGINAL_FRAME.json")).unwrap())
            .unwrap();
    let state = old["state_index"].as_u64().unwrap() as usize;
    contract::frame::admit(&old, &old["project"], state, old["run_id"].as_str()).unwrap();
    let mut c = surface::solve::original_policy();
    c.geometry.curvature_m_inv = contract::curvature(state).unwrap();
    let d = surface::compile::compile(&c.geometry).unwrap();
    let nc = d.conductor_basis_indices.len();
    let nd = d.basis.count();
    let currents = complex(&old["currents"], nc + 2 * nd);
    let s = surface::dense::Solution {
        coefficients_c_a: currents[..nc].to_vec(),
        coefficients_d_a: currents[nc..nc + nd].to_vec(),
        coefficients_m_v: currents[nc + nd..].to_vec(),
        port: surface::dense::Port {
            scale: surface::C(
                old["diagnostics"]["normalization_real"].as_f64().unwrap(),
                old["diagnostics"]["normalization_imag"].as_f64().unwrap(),
            ),
            port_voltage_v: pair(&old["port"]["voltage_peak_v"]),
            port_current_a: pair(&old["port"]["current_peak_a"]),
            s11: pair(&old["port"]["s11"]),
            accepted_power_w: old["port"]["accepted_power_w"].as_f64().unwrap(),
        },
        input_impedance_ohm: pair(&old["port"]["impedance_ohm"]),
        true_scaled_relative_residual: old["diagnostics"]["true_scaled_relative_residual"]
            .as_f64()
            .unwrap(),
        relative_residual_target: 1e-6,
        formulation: "direct_sheet".into(),
        scientifically_qualified: false,
    };
    let mut e = field(&old["e_v_per_m"], 16641);
    let mut h = field(&old["h_a_per_m"], 16641);
    e.extend(field(&old["reference_probes"]["e_v_per_m"], 6));
    h.extend(field(&old["reference_probes"]["h_a_per_m"], 6));
    let mut mask = contract::arrays::bytes(&old["valid"], "|u1", Some(&[16641])).unwrap();
    mask.extend(
        contract::arrays::bytes(&old["reference_probes"]["valid"], "|u1", Some(&[6])).unwrap(),
    );
    let far = &old["far_field"];
    let n = far["quadrature"]["point_count"].as_u64().unwrap() as usize;
    let a = &far["arrays"];
    let directions = floats(&a["directions"]["values"], &[n, 3])
        .chunks_exact(3)
        .map(|p| [p[0], p[1], p[2]])
        .collect();
    let pattern = surface::fields::Pattern {
        directions,
        solid_angle_weights_sr: floats(&a["solid_angle_weights"]["values"], &[n]),
        electric_far_v: field(&a["electric_far_amplitude"]["values"], n),
        eta_ohm: far["eta_ohm"].as_f64().unwrap(),
        angular_order: far["quadrature"]["z_order"].as_u64().unwrap() as usize,
        source_quadrature_order: far["source_quadrature_order"].as_u64().unwrap() as usize,
        radiated_power_w: far["radiated_power_w"].as_f64().unwrap(),
    };
    let r = surface::solve::Output {
        discretization: d,
        solution: s,
        postprocessing: surface::postprocess::Output {
            points_m: points(),
            fields: Some(surface::fields::Fields {
                electric_v_m: e,
                magnetic_a_m: h,
            }),
            classification: Some(surface::fields::Classification {
                valid: mask.iter().map(|v| *v == 1).collect(),
                reasons: vec!["retained exact mask"; mask.len()],
            }),
            pattern: Some(pattern),
            diagnostics: old["diagnostics"].clone(),
        },
        diagnostics: old["diagnostics"].clone(),
    };
    let started = Instant::now();
    let f = pack(
        &r,
        &old["project"],
        old["run_id"].as_str().unwrap(),
        state,
        old["host_peak_rss_bytes"].as_u64().unwrap(),
        started,
        &|| false,
    )
    .unwrap();
    std::fs::write(
        directory.join("RUST_FRAME.json"),
        serde_json::to_vec(&f).unwrap(),
    )
    .unwrap();
    assert_eq!(
        f["qualification"]["qualified"], true,
        "{}",
        f["qualification"]
    );
    for key in [
        "geometry",
        "current_basis",
        "currents",
        "e_v_per_m",
        "h_a_per_m",
        "valid",
        "reference_probes",
        "timings_s",
    ] {
        assert!(
            metaclaw_studio::model::same_data(&old[key], &f[key]),
            "Retained {key} changed"
        );
    }
    for (key, value) in old["port"].as_object().unwrap() {
        if key == "radiated_power_w" {
            let reference = value.as_f64().unwrap();
            let actual = f["port"][key].as_f64().unwrap();
            assert!(
                (actual - reference).abs() / reference <= 1e-6,
                "Derived radiated power exceeds original declared binding tolerance"
            );
        } else {
            assert!(
                metaclaw_studio::model::same_data(value, &f["port"][key]),
                "Retained port {key} changed"
            );
        }
    }
    let receipt = json!({"passed":true,"original_run_id":old["run_id"],"new_adapter_solution_id":f["solution_id"],"state_index":state,
        "geometry_unknowns":nc+2*nd,"observation_count":16647,"native_solves":0,"operator_assembly":false,
        "full_near_fields_reconstructed":false,"live_current_spot_checks":f["qualification"]["live_field_grid_current_spot_checks"],
        "far_field_current_spot_checks":f["far_field"]["current_coherence"]["sample_indices"].as_array().unwrap().len(),
        "adapter_and_binder_elapsed_s":started.elapsed().as_secs_f64(),"qualification":f["qualification"],
        "scope":"Retained production frame adapter/readback; not a fresh printed worker solve"});
    std::fs::write(
        directory.join("RUST_RESULT.json"),
        serde_json::to_vec_pretty(&receipt).unwrap(),
    )
    .unwrap();
}
