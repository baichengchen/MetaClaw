use circuit::job;
use metaclaw_circuit as circuit;
use serde_json::json;
#[path = "support/advanced_guard_fixtures.rs"]
mod fixtures;
use fixtures::{analysis, autonomous_input, base, strip_observers};
#[test]
fn all_sixteen_non_autonomous_routes_check_real_semiconductors_and_preserve_default_core() {
    for kind in [
        "dc",
        "ac",
        "scattering",
        "hb",
        "hb_accelerated",
        "hb_refined",
        "hb_sweep",
        "envelope",
        "envelope_accelerated",
        "bandlimited_envelope",
        "transient",
        "transient_sparse",
        "adaptive_transient",
        "driven_pss",
        "periodic_rf",
        "power_characterization",
    ] {
        let input = base(analysis(kind, 0.), 0.);
        let request: job::Request = serde_json::from_value(input.clone()).unwrap();
        let round = serde_json::to_value(&request).unwrap();
        if ["hb", "hb_sweep", "envelope", "envelope_accelerated"].contains(&kind) {
            assert!(round["analysis"].get("initial_physical_state").is_none());
        }
        let mut guarded = job::execute(request).unwrap_or_else(|e| panic!("{kind}: {e:?}"));
        let evidence = &guarded["result"]["operating_limits"];
        assert_eq!(evidence["all_passed"], true, "{kind}");
        assert_eq!(evidence["declared_semiconductor_count"], 1, "{kind}");
        assert!(evidence["checked_samples"].as_u64().unwrap() > 0, "{kind}");
        if !["dc", "ac", "scattering", "hb_accelerated"].contains(&kind) {
            assert_eq!(evidence["scope"], "all_actual_analysis_members");
            assert_member_references(&evidence["evidence"]);
        }
        let mut legacy = input;
        legacy
            .as_object_mut()
            .unwrap()
            .remove("require_operating_limits");
        let serialized =
            serde_json::to_value(serde_json::from_value::<job::Request>(legacy.clone()).unwrap())
                .unwrap();
        assert!(serialized.get("require_operating_limits").is_none());
        let mut plain = job::execute(serde_json::from_value(legacy).unwrap()).unwrap();
        assert!(plain["result"].get("operating_limits").is_none());
        strip_observers(&mut guarded);
        strip_observers(&mut plain);
        compare_added_extrema(&mut guarded, &plain);
        assert_eq!(guarded, plain, "guard changes core {kind}");
        // This is only preservation of the intrinsic diode refusal. New guard
        // negatives are the caller-owned provider tests in job::advanced_guard_tests.
        assert!(
            job::execute(serde_json::from_value(base(analysis(kind, 0.2), 0.2)).unwrap()).is_err(),
            "old intrinsic {kind} must refuse"
        );
    }
}

fn assert_member_references(value: &serde_json::Value) {
    match value {
        serde_json::Value::Object(o) => {
            if o.get("schema").and_then(serde_json::Value::as_str)
                == Some("metaclaw.circuit-operating-limit-member/1")
            {
                assert_eq!(value["required"], true);
                assert_eq!(value["all_passed"], true);
                assert_eq!(value["member"]["scope"], value["scope"]);
                assert_eq!(
                    value["model_contracts_reference"],
                    "result.operating_limits.model_contracts"
                );
                assert!(o.get("model_contracts").is_none());
                assert!(value["checked_samples"].as_u64().is_some());
                assert_eq!(value["physical_qualified"], false);
                assert_eq!(value["continuous_time_bound"], false);
            }
            for v in o.values() {
                assert_member_references(v);
            }
        }
        serde_json::Value::Array(a) => a.iter().for_each(assert_member_references),
        _ => {}
    }
}

#[test]
fn thirteen_ideal_counterparts_keep_zero_contract_checks_and_actual_grid_visits() {
    for kind in [
        "hb",
        "hb_refined",
        "hb_sweep",
        "envelope",
        "envelope_accelerated",
        "bandlimited_envelope",
        "transient",
        "transient_sparse",
        "adaptive_transient",
        "driven_pss",
        "periodic_rf",
        "autonomous_rf",
        "power_characterization",
    ] {
        let input = fixtures::ideal_input(if kind == "autonomous_rf" {
            autonomous_input()
        } else {
            base(analysis(kind, 0.), 0.)
        });
        let mut guarded = job::execute(serde_json::from_value(input.clone()).unwrap())
            .unwrap_or_else(|e| panic!("ideal {kind}: {e:?}"));
        let certificate = &guarded["result"]["operating_limits"];
        assert_eq!(
            certificate["status"], "not_applicable_ideal_elements",
            "{kind}"
        );
        assert_eq!(certificate["checked_samples"], 0);
        assert_eq!(certificate["declared_semiconductor_count"], 0);
        assert!(
            certificate["model_contracts"]
                .as_array()
                .unwrap()
                .is_empty()
        );
        assert_member_references(&certificate["evidence"]);
        if ["periodic_rf", "autonomous_rf"].contains(&kind) {
            let grids = guarded["result"]["sampled_model_domain"]
                .as_array()
                .unwrap();
            assert_eq!(grids.len(), 3);
            for (index, grid) in grids.iter().enumerate() {
                assert!(grid["domain"]["checked_state_samples"].as_u64().unwrap() > 0);
                assert_eq!(grid["domain"]["checked_device_samples"], 0);
                assert_eq!(
                    grid["steps"],
                    if kind == "periodic_rf" {
                        32usize << index
                    } else {
                        64usize << index
                    }
                );
                assert!(grid["period_s"].as_f64().unwrap() > 0.);
                assert!(grid["method"].is_string());
            }
            let mut strict = input.clone();
            strict["analysis"]["request"]["require_model_limits"] = json!(true);
            let failure = job::execute(serde_json::from_value(strict).unwrap()).unwrap_err();
            let circuit::Error::AnalysisFailure { receipt, .. } = failure else {
                panic!("expected retained absence receipt")
            };
            let refusal = find_absent_contract_refusal(&receipt)
                .expect("retain actual missing-contract cause");
            assert_eq!(refusal["all_passed"], false);
            assert!(refusal["checked_samples"].is_null());
            assert_eq!(refusal["scope"], format!("{kind}_actual_grid"));
            assert_eq!(
                refusal["member"]["steps"],
                if kind == "periodic_rf" { 32 } else { 64 }
            );
        }
        let mut plain = input;
        plain["require_operating_limits"] = json!(false);
        let mut plain = job::execute(serde_json::from_value(plain).unwrap()).unwrap();
        strip_observers(&mut guarded);
        strip_observers(&mut plain);
        assert_eq!(guarded, plain, "ideal core {kind}");
    }
}
fn find_absent_contract_refusal(value: &serde_json::Value) -> Option<&serde_json::Value> {
    if value["schema"] == "metaclaw.circuit-operating-limits-refusal/1"
        && value["original_stage"]
            == "Unsupported(\"requested periodic model-domain contract is absent\")"
    {
        return Some(value);
    }
    match value {
        serde_json::Value::Object(o) => o.values().find_map(find_absent_contract_refusal),
        serde_json::Value::Array(a) => a.iter().find_map(find_absent_contract_refusal),
        _ => None,
    }
}
#[test]
fn optional_physical_initializers_are_consumed_and_invalid_dimensions_refuse() {
    for kind in ["hb", "hb_sweep", "envelope", "envelope_accelerated"] {
        let mut input = base(analysis(kind, 0.), 0.);
        input["analysis"]["initial_physical_state"] = json!([0.25, 0.]);
        let result = job::execute(serde_json::from_value(input.clone()).unwrap()).unwrap();
        assert_eq!(
            result["result"]["initialization"]["initial_physical_state_consumed"],
            true
        );
        assert!(
            result["result"]["initialization"]["dc_residual_norm"]
                .as_f64()
                .unwrap()
                .is_finite()
        );
        assert!(
            result["result"]["initialization"]["dc_iterations"]
                .as_u64()
                .unwrap()
                > 0,
            "nonzero supplied guess must reach actual DC iteration"
        );
        input["analysis"]["initial_physical_state"] = json!([0.]);
        assert!(job::execute(serde_json::from_value(input).unwrap()).is_err());
    }
}
#[test]
fn guarded_autonomous_lc_motion_is_sampled_on_all_three_grids_without_stability_claim() {
    // Lossless LC has an analytic periodic motion and two neutral modes. This
    // is a finite motion/guard fixture, never an attracting oscillator claim.
    let mut input = autonomous_input();
    let result = job::execute(serde_json::from_value(input.clone()).unwrap()).unwrap();
    assert_eq!(result["result"]["operating_limits"]["all_passed"], true);
    assert_eq!(
        result["result"]["operating_limits"]["evidence"]["members"][0]["evidence"]["members"]
            .as_array()
            .unwrap()
            .len(),
        3
    );
    let mut legacy = input.clone();
    legacy
        .as_object_mut()
        .unwrap()
        .remove("require_operating_limits");
    let mut plain = job::execute(serde_json::from_value(legacy).unwrap()).unwrap();
    let mut compared = result.clone();
    strip_observers(&mut plain);
    strip_observers(&mut compared);
    assert_eq!(plain, compared);
    input["analysis"]["request"]["dc_source"][1] = json!(0.2);
    input["analysis"]["request"]["initial"][1] = json!(0.2);
    assert!(job::execute(serde_json::from_value(input).unwrap()).is_err());
}

#[test]
fn homogeneous_lc_phase_plane_retains_the_existing_stationary_refusal() {
    let mut input = autonomous_input();
    input["require_operating_limits"] = json!(false);
    input["analysis"]["request"]["phase_normal"] = json!([0., 0., 1.]);
    let error = job::execute(serde_json::from_value(input).unwrap()).unwrap_err();
    assert!(
        error
            .to_string()
            .contains("stationary state is not an autonomous limit cycle")
    );
}

#[test]
fn historical_sixteen_step_bandlimited_fixture_remains_an_explicit_preflight_refusal() {
    let mut input = base(analysis("bandlimited_envelope", 0.), 0.);
    input["analysis"]["options"]["steps_per_period"] = json!(16);
    let error = job::execute(serde_json::from_value(input).unwrap()).unwrap_err();
    assert!(
        matches!(error,circuit::Error::InvalidInput(ref message) if message=="envelope times must increase within the slow-step limit")
    );
}

fn compare_added_extrema(guarded: &mut serde_json::Value, plain: &serde_json::Value) {
    if let (Some(g), Some(p)) = (guarded.get_mut("model_domain"), plain.get("model_domain")) {
        let old = p["device_extrema"].as_object().unwrap();
        let new = g["device_extrema"].as_object().unwrap();
        for (id, value) in old {
            assert_eq!(new.get(id), Some(value), "preexisting provider changed");
        }
        let added = new
            .keys()
            .filter(|id| !old.contains_key(*id))
            .collect::<Vec<_>>();
        assert_eq!(added, vec!["element:5:elementary-diode"]);
        let row = new["element:5:elementary-diode"].as_object().unwrap();
        assert_eq!(row.len(), 2);
        assert_eq!(row["temperature_k"], json!([300., 300.]));
        for range in row.values() {
            let range = range.as_array().unwrap();
            assert_eq!(range.len(), 2);
            for value in range {
                assert!(value.as_f64().unwrap().is_finite());
            }
        }
        for value in row["junction_voltage_v"].as_array().unwrap() {
            assert!((-0.1..=0.1).contains(&value.as_f64().unwrap()));
        }
        g["device_extrema"] = p["device_extrema"].clone();
    }
    match guarded {
        serde_json::Value::Object(g) => {
            if let Some(p) = plain.as_object() {
                for (key, value) in g {
                    if let Some(old) = p.get(key) {
                        compare_added_extrema(value, old);
                    }
                }
            }
        }
        serde_json::Value::Array(g) => {
            if let Some(p) = plain.as_array() {
                for (value, old) in g.iter_mut().zip(p) {
                    compare_added_extrema(value, old);
                }
            }
        }
        _ => {}
    }
}
#[test]
fn historical_sparse_trapezoid_remains_an_explicit_method_refusal() {
    let mut input = base(analysis("transient_sparse", 0.), 0.);
    input["analysis"]["options"]["method"] = json!("trapezoidal");
    let error = job::execute(serde_json::from_value(input).unwrap()).unwrap_err();
    assert!(format!("{error:?}").contains("sparse transient requires explicit backward Euler"));
}
