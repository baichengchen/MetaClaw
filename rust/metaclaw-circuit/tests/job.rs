use metaclaw_circuit::job::{self, Request};
#[test]
fn public_json_entry_solves_real_diode_and_preserves_evidence_boundary() {
    let request: Request = serde_json::from_str(include_str!("../examples/diode-hb.json")).unwrap();
    let result = job::execute(request).unwrap();
    assert_eq!(result["status"], "numerical_converged");
    assert_eq!(result["physical_qualified"], false);
    assert_eq!(result["installed_runtime_admitted"], false);
    assert!(
        result["result"]["numerical"]["residual_norm"]
            .as_f64()
            .unwrap()
            < 1e-8
    );
}
#[test]
fn json_entry_rejects_unknown_fields_duplicate_sources_and_unsafe_scaling() {
    let original: serde_json::Value =
        serde_json::from_str(include_str!("../examples/diode-hb.json")).unwrap();
    let mut bad = original.clone();
    bad["bogus"] = true.into();
    assert!(serde_json::from_value::<Request>(bad).is_err());
    let mut bad = original.clone();
    let duplicate = bad["analysis"]["source"][0].clone();
    bad["analysis"]["source"]
        .as_array_mut()
        .unwrap()
        .push(duplicate);
    assert!(job::execute(serde_json::from_value(bad).unwrap()).is_err());
    let mut bad = original;
    bad["equation_scales"][0] = 0.into();
    assert!(job::execute(serde_json::from_value(bad).unwrap()).is_err());
}
#[test]
fn source_job_ac_preserves_physical_si_scaling_and_phase() {
    let request: Request = serde_json::from_str(include_str!("../examples/rc-ac.json")).unwrap();
    let result = job::execute(request).unwrap();
    assert_eq!(result["result"]["linear_statistics"]["linearizations"], 1);
    assert_eq!(result["result"]["linear_statistics"]["factorizations"], 3);
    for entry in result["result"]["responses"].as_array().unwrap() {
        let f = entry["frequency_hz"].as_f64().unwrap();
        let c = &entry["physical_state"][0];
        let actual =
            num_complex::Complex64::new(c["re"].as_f64().unwrap(), c["im"].as_f64().unwrap());
        let expected = num_complex::Complex64::new(1., 0.)
            / num_complex::Complex64::new(1., std::f64::consts::TAU * f * 1e-6);
        assert!((actual - expected).norm() < 1e-9);
    }
}

#[test]
fn sparse_ac_and_accelerated_hb_are_real_json_analyses() {
    let mut ac: serde_json::Value =
        serde_json::from_str(include_str!("../examples/rc-ac.json")).unwrap();
    ac["analysis"]["backend"] = "sparse".into();
    let result = job::execute(serde_json::from_value(ac).unwrap()).unwrap();
    assert_eq!(
        result["result"]["linear_statistics"]["symbolic_analyses"],
        1
    );
    let mut hb: serde_json::Value =
        serde_json::from_str(include_str!("../examples/diode-hb.json")).unwrap();
    hb["analysis"]["kind"] = "hb_accelerated".into();
    let result = job::execute(serde_json::from_value(hb).unwrap()).unwrap();
    assert!(
        result["result"]["numerical"]["solution"]["residual_norm"]
            .as_f64()
            .unwrap()
            < 1e-8
    );
    assert!(
        result["result"]["numerical"]["statistics"]["jacobian_vector_products"]
            .as_u64()
            .unwrap()
            > 0
    );
    assert_eq!(result["installed_runtime_admitted"], false);
}

fn adaptive_request(scale: f64) -> serde_json::Value {
    let mut request: serde_json::Value =
        serde_json::from_str(include_str!("../examples/rc-ac.json")).unwrap();
    let mut options = metaclaw_circuit::adaptive::Options::for_dimension(1);
    options.absolute_state_tolerances = vec![1e-9];
    options.relative_tolerance = 1e-7;
    options.initial_step_s = 1e-7;
    options.minimum_step_s = 1e-12;
    options.maximum_step_s = 1e-6;
    request["state_scales"] = serde_json::json!([scale]);
    request["analysis"] = serde_json::json!({"kind":"adaptive_transient","source":{"dc":[0.001],"cosines":[]},"initial":[0.],"duration_s":5e-6,"options":options});
    request
}
#[test]
fn adaptive_job_physical_tolerances_survive_scaling_and_failures_retain_work() {
    for scale in [1., 0.01] {
        let result =
            job::execute(serde_json::from_value(adaptive_request(scale)).unwrap()).unwrap();
        let points = result["result"]["physical_points"].as_array().unwrap();
        let final_state = points.last().unwrap()["state"][0].as_f64().unwrap();
        assert!(
            (final_state - (1. - (-5f64).exp())).abs() < 2e-6,
            "scale={scale}, final_state={final_state}"
        );
        assert_eq!(points.last().unwrap()["time_s"], 5e-6);
    }
    let mut request = adaptive_request(1.);
    request["analysis"]["options"]["maximum_accepted_steps"] = 1.into();
    request["analysis"]["options"]["maximum_attempts"] = 1.into();
    let error = job::execute(serde_json::from_value(request).unwrap()).unwrap_err();
    let metaclaw_circuit::Error::AnalysisFailure { receipt, .. } = error else {
        panic!("expected preserved adaptive receipt")
    };
    assert_eq!(receipt["completed"], false);
    assert!(receipt["cost"]["implicit_step_attempts"].as_u64().unwrap() > 0);
}

#[test]
fn sparse_transient_and_harmonic_continuation_preserve_physical_results() {
    let original: serde_json::Value =
        serde_json::from_str(include_str!("../examples/rc-ac.json")).unwrap();
    let mut transient = original.clone();
    let options = metaclaw_circuit::periodic::TimeOptions {
        method: metaclaw_circuit::periodic::IntegrationMethod::BackwardEuler,
        ..Default::default()
    };
    transient["analysis"] = serde_json::json!({"kind":"transient_sparse","source":{"dc":[0.001],"cosines":[]},"initial":[0.],"duration_s":5e-6,"steps":32,"options":options});
    let result = job::execute(serde_json::from_value(transient).unwrap()).unwrap();
    let points = result["result"]["physical_states"].as_array().unwrap();
    let expected = 1. - (1. + 5. / 32f64).powi(-32);
    assert!((points.last().unwrap()[0].as_f64().unwrap() - expected).abs() < 1e-9);
    assert_eq!(result["result"]["numerical"]["symbolic_analyses"], 1);
    let mut sweep = original;
    sweep["analysis"] = serde_json::json!({"kind":"hb_sweep","lattice":{"fundamentals_hz":[1e5],"orders":[1],"oversample":2},"dc_source":[{"equation":0,"mode":[0],"re":0.001,"im":0.}],"rf_source":[{"equation":0,"mode":[1],"re":0.0001,"im":0.}],"parameters":[0.,0.5,1.],"options":{"solver":metaclaw_circuit::hb::Options::default(),"source_policy":"fixed_dc_rf_amplitude","family_identity":"json-rc-v1","branch_identity":"passive-root","maximum_points":4}});
    let result = job::execute(serde_json::from_value(sweep).unwrap()).unwrap();
    for (point, amplitude) in result["result"]["physical_points"]
        .as_array()
        .unwrap()
        .iter()
        .zip([0., 0.5, 1.])
    {
        let coefficients = point["spectrum"]["coefficients"].as_array().unwrap();
        assert!((coefficients[1]["re"].as_f64().unwrap() - 1.).abs() < 1e-9);
        let actual = num_complex::Complex64::new(
            coefficients[2]["re"].as_f64().unwrap(),
            coefficients[2]["im"].as_f64().unwrap(),
        );
        let expected = num_complex::Complex64::new(0.1 * amplitude, 0.)
            / num_complex::Complex64::new(1., std::f64::consts::TAU * 1e5 * 1e-6);
        assert!((actual - expected).norm() < 1e-9);
    }
}

#[test]
fn accelerated_envelope_json_keeps_charge_form_step() {
    let mut request: serde_json::Value =
        serde_json::from_str(include_str!("../examples/rc-ac.json")).unwrap();
    request["analysis"] = serde_json::json!({"kind":"envelope_accelerated","lattice":{"fundamentals_hz":[1e5],"orders":[1],"oversample":2},"initial_source":[{"equation":0,"mode":[0],"re":0.001,"im":0.}],"sequence":[{"time_s":1e-7,"coefficients":[{"equation":0,"mode":[0],"re":0.0011,"im":0.}]},{"time_s":2e-7,"coefficients":[{"equation":0,"mode":[0],"re":0.0012,"im":0.}]}],"options":metaclaw_circuit::envelope::AcceleratedOptions::default()});
    let result = job::execute(serde_json::from_value(request).unwrap()).unwrap();
    let mut state = 1.;
    for (point, source) in result["result"]["physical_points"]
        .as_array()
        .unwrap()
        .iter()
        .zip([0.0011, 0.0012])
    {
        state = (0.01 * state + source) / 0.011;
        assert!(
            (point["spectrum"]["coefficients"][1]["re"].as_f64().unwrap() - state).abs() < 1e-9
        );
    }
}
